"""
Riemannian Spinor Filtering & Geometric Tracking Control on T(SU(2) x R^3)
for Non-Cooperative Orbital Rendezvous and Proximity Operations (RPO).
"""
import math
import torch
import torch.nn as nn

def quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dim=-1)

def quat_conj(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([w, -x, -y, -z], dim=-1)

def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    return torch.stack([
        1 - 2*(yy + zz), 2*(xy - wz),     2*(xz + wy),
        2*(xy + wz),     1 - 2*(xx + zz), 2*(yz - wx),
        2*(xz - wy),     2*(yz + wx),     1 - 2*(xx + yy),
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)

def canonicalize_su2(q: torch.Tensor) -> torch.Tensor:
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-8)
    sign = torch.where(q[..., :1] < 0, -1.0, 1.0)
    return q * sign

def su2_geodesic_angle_deg(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    dot = torch.abs((q1 * q2).sum(dim=-1)).clamp(0.0, 1.0)
    return 2.0 * torch.acos(dot) * (180.0 / math.pi)

def su2_log_error(q_cur: torch.Tensor, q_des: torch.Tensor) -> torch.Tensor:
    q_err = canonicalize_su2(quat_mul(quat_conj(q_des), q_cur))
    w = q_err[..., :1].clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    v = q_err[..., 1:]
    sin_half = torch.linalg.norm(v, dim=-1, keepdim=True).clamp(min=1e-7)
    angle = 2.0 * torch.atan2(sin_half, w)
    return (angle / sin_half) * v

class AlgebraicGlareDetector(nn.Module):
    def __init__(self, sat_thresh: float = 0.94, dark_thresh: float = 0.04):
        super().__init__()
        self.sat_thresh = sat_thresh
        self.dark_thresh = dark_thresh

    @torch.no_grad()
    def compute_glare_certificate(self, img_gray: torch.Tensor) -> dict:
        sat_mask = (img_gray > self.sat_thresh).float()
        dark_mask = (img_gray < self.dark_thresh).float()
        gx = torch.abs(img_gray[:, :, 1:] - img_gray[:, :, :-1])
        gy = torch.abs(img_gray[:, 1:, :] - img_gray[:, :-1, :])
        valid_gx = (sat_mask[:, :, 1:] == 0) & (sat_mask[:, :, :-1] == 0)
        valid_gy = (sat_mask[:, 1:, :] == 0) & (sat_mask[:, :-1, :] == 0)
        clean_edge = (gx * valid_gx).mean(dim=(1, 2)) + (gy * valid_gy).mean(dim=(1, 2))
        raw_edge = gx.mean(dim=(1, 2)) + gy.mean(dim=(1, 2))
        purity = (clean_edge / raw_edge.clamp(min=1e-5)).clamp(0.0, 1.0)
        return {
            "sat_ratio": sat_mask.mean(dim=(1, 2)),
            "dark_ratio": dark_mask.mean(dim=(1, 2)),
            "edge_purity": purity,
        }

class RiemannianSpinorRPOController:
    """
    Singularity-free Geometric Tracking Controller on T(SU(2) x R^3)
    with Astroscale ELSA-d parameters (175 kg Servicer, 550 km LEO orbit).
    """
    def __init__(self, mean_motion_n: float = 0.0011, mass: float = 175.0):
        self.n = mean_motion_n
        self.mass = mass
        self.J = torch.diag(torch.tensor([28.0, 34.0, 24.0]))
        self.kp_pos = 0.18
        self.kd_pos = 0.90
        self.kp_rot = 2.60
        self.kd_rot = 3.40

    def cw_acceleration(self, pos: torch.Tensor, vel: torch.Tensor) -> torch.Tensor:
        x, y, z = pos.unbind(-1)
        vx, vy, vz = vel.unbind(-1)
        n = self.n
        return torch.stack([
            3.0 * (n ** 2) * x + 2.0 * n * vy,
            -2.0 * n * vx,
            -(n ** 2) * z,
        ], dim=-1)

    def compute_control(self, pos, vel, q_cur, omega_cur, pos_des, vel_des, q_des, omega_des, glare_purity):
        trust = (0.35 + 0.65 * glare_purity).unsqueeze(-1)
        e_pos = pos - pos_des
        e_vel = vel - vel_des
        a_cw = self.cw_acceleration(pos, vel)
        u_force = torch.clamp(self.mass * (-trust * self.kp_pos * e_pos - self.kd_pos * e_vel - a_cw), -15.0, 15.0)

        e_R = su2_log_error(q_cur, q_des)
        R_cur = quat_to_rotmat(q_cur)
        R_des = quat_to_rotmat(q_des)
        omega_des_body = torch.matmul(torch.matmul(R_cur.transpose(-1, -2), R_des), omega_des.unsqueeze(-1)).squeeze(-1)
        e_omega = omega_cur - omega_des_body

        J = self.J.to(pos.device)
        coriolis = torch.cross(omega_cur, torch.matmul(J, omega_cur.unsqueeze(-1)).squeeze(-1), dim=-1)
        tau = torch.clamp(-trust * self.kp_rot * e_R - self.kd_rot * e_omega + coriolis, -2.5, 2.5)
        return u_force, tau
