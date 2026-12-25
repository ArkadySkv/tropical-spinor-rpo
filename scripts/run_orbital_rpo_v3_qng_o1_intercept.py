import math
import torch
from models.spinor_glare_rpo import (
    canonicalize_su2,
    quat_mul,
    quat_conj,
    quat_to_rotmat,
    su2_geodesic_angle_deg,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def align_hemisphere(q: torch.Tensor, q_ref: torch.Tensor) -> torch.Tensor:
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-8)
    dot = (q * q_ref).sum(dim=-1, keepdim=True)
    return torch.where(dot < 0.0, -q, q)

def su2_exp_o1(omega: torch.Tensor, dt) -> torch.Tensor:
    w_norm = torch.linalg.norm(omega, dim=-1, keepdim=True).clamp(min=1e-8)
    dt_t = dt if isinstance(dt, torch.Tensor) else torch.tensor(dt, device=omega.device)
    if dt_t.ndim < omega.ndim:
        dt_t = dt_t.unsqueeze(-1)
    half_angle = 0.5 * w_norm * dt_t
    return torch.cat([torch.cos(half_angle), (omega / w_norm) * torch.sin(half_angle)], dim=-1)

def su2_to_local_cayley(q_rel: torch.Tensor) -> torch.Tensor:
    q_id = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=q_rel.device)
    q_rel = align_hemisphere(q_rel, q_id)
    return q_rel[..., 1:] / q_rel[..., :1].clamp(min=0.25)

class BelavkinSpinorFilter:
    def __init__(self, B: int, device: torch.device):
        self.q_est = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(B, 4).clone()
        self.omega_est = torch.zeros(B, 3, device=device)
        self.pos_est = torch.zeros(B, 3, device=device)
        self.vel_est = torch.zeros(B, 3, device=device)
        self.initialized = False

    def step(self, pos_meas: torch.Tensor, q_meas: torch.Tensor, glare_purity: torch.Tensor, dt: float):
        if not self.initialized:
            self.pos_est = pos_meas.clone()
            self.q_est = canonicalize_su2(q_meas.clone())
            self.initialized = True
            return self.pos_est, self.vel_est, self.q_est, self.omega_est

        q_pred = quat_mul(self.q_est, su2_exp_o1(self.omega_est, dt))
        q_pred = q_pred / torch.linalg.norm(q_pred, dim=-1, keepdim=True).clamp(min=1e-8)
        pos_pred = self.pos_est + self.vel_est * dt

        q_meas_aligned = align_hemisphere(q_meas, q_pred)
        k_spin = (glare_purity ** 2).unsqueeze(-1) * 0.45
        k_pos = (glare_purity ** 2).unsqueeze(-1) * 0.35

        q_new = (1.0 - k_spin) * q_pred + k_spin * q_meas_aligned
        q_new = q_new / torch.linalg.norm(q_new, dim=-1, keepdim=True).clamp(min=1e-8)

        dq_step = quat_mul(quat_conj(self.q_est), q_new)
        omega_obs = (2.0 * su2_to_local_cayley(dq_step)) / dt
        self.omega_est = (1.0 - k_spin * 0.55) * self.omega_est + (k_spin * 0.55) * omega_obs

        pos_new = pos_pred + k_pos * (pos_meas - pos_pred)
        self.vel_est = (1.0 - k_pos * 0.5) * self.vel_est + (k_pos * 0.5) * ((pos_new - self.pos_est) / dt)
        self.pos_est = pos_new
        self.q_est = q_new
        return self.pos_est, self.vel_est, self.q_est, self.omega_est

class QuantumNaturalWaypointPlanner:
    def __init__(self, mean_motion_n: float = 0.0011, mass: float = 175.0):
        self.n = mean_motion_n
        self.mass = mass
        self.J = torch.diag(torch.tensor([28.0, 34.0, 24.0]))
        self.tau_max = 2.5
        self.wp_pos_start = None
        self.wp_t_start = 0.0
        self.wp_duration = 15.0
        self.wp_pos_goal = None

    def plan_qng_waypoint(self, pos_cur, q_cur, q_tgt_est, omega_tgt_est, t_sec, t_total):
        rem_t = max(2.0, t_total - t_sec)
        q_dock_pred = quat_mul(q_tgt_est, su2_exp_o1(omega_tgt_est, rem_t))
        bures_dist = torch.acos(torch.abs((q_cur * q_dock_pred).sum(dim=-1)).clamp(0.0, 1.0))
        f_qfi = (4.0 * torch.sin(bures_dist).pow(2)).clamp(min=0.15)

        T_wp = torch.full_like(bures_dist, min(15.0, rem_t))
        for _ in range(6):
            grad = -3.0 / (T_wp ** 4) + 2.0 * (bures_dist ** 2) / (T_wp ** 3)
            T_wp = (T_wp - 0.35 * (grad / f_qfi)).clamp(min=3.0, max=rem_t)

        self.wp_pos_start = pos_cur.clone()
        self.wp_t_start = t_sec
        self.wp_duration = T_wp.mean().item()
        progress_next = min(1.0, (t_sec + self.wp_duration) / 52.0)
        r_goal = 12.0 * (1.0 - progress_next) + 1.5 * progress_next
        self.wp_pos_goal = torch.stack([
            torch.full_like(pos_cur[:, 0], r_goal),
            torch.zeros_like(pos_cur[:, 1]),
            torch.zeros_like(pos_cur[:, 2]),
        ], dim=-1)

    def evaluate_quintic_scurve(self, t_sec: float):
        tau = min(1.0, max(0.0, (t_sec - self.wp_t_start) / max(self.wp_duration, 1e-3)))
        s = 10.0 * (tau ** 3) - 15.0 * (tau ** 4) + 6.0 * (tau ** 5)
        ds_dt = (30.0 * (tau ** 2) - 60.0 * (tau ** 3) + 30.0 * (tau ** 4)) / max(self.wp_duration, 1e-3)
        pos_ref = self.wp_pos_start + s * (self.wp_pos_goal - self.wp_pos_start)
        vel_ref = ds_dt * (self.wp_pos_goal - self.wp_pos_start)
        return pos_ref, vel_ref

    def compute_control(self, pos, vel, q_cur, omega_cur, pos_ref, vel_ref, q_des, omega_des):
        x, y, z = pos.unbind(-1)
        vx, vy, vz = vel.unbind(-1)
        n = self.n
        a_cw = torch.stack([3.0*(n**2)*x + 2.0*n*vy, -2.0*n*vx, -(n**2)*z], dim=-1)

        e_pos = pos - pos_ref
        e_vel = vel - vel_ref
        u_force = self.mass * (-0.35 * e_pos - 1.25 * e_vel - a_cw)
        u_force = torch.where(torch.linalg.norm(e_pos, dim=-1, keepdim=True) < 0.008, torch.zeros_like(u_force), u_force)
        u_force = torch.clamp(u_force, -15.0, 15.0)

        q_err = quat_mul(quat_conj(q_des), q_cur)
        e_R = 2.0 * su2_to_local_cayley(q_err)

        R_cur = quat_to_rotmat(q_cur)
        R_des = quat_to_rotmat(q_des)
        omega_des_body = torch.matmul(torch.matmul(R_cur.transpose(-1, -2), R_des), omega_des.unsqueeze(-1)).squeeze(-1)
        e_omega = omega_cur - omega_des_body

        J = self.J.to(pos.device)
        coriolis = torch.cross(omega_cur, torch.matmul(J, omega_cur.unsqueeze(-1)).squeeze(-1), dim=-1)
        tau = torch.clamp(-4.2 * e_R - 4.8 * e_omega + coriolis, -self.tau_max, self.tau_max)
        return u_force, tau

def integrate_rigid_body(pos, vel, q, omega, force, torque, mass, J_diag, dt):
    acc = force / mass
    pos_next = pos + vel * dt + 0.5 * acc * (dt ** 2)
    vel_next = vel + acc * dt
    w_dot = (torque - torch.cross(omega, omega * J_diag, dim=-1)) / J_diag
    omega_next = omega + w_dot * dt
    q_next = quat_mul(q, su2_exp_o1(omega_next, dt))
    q_next = q_next / torch.linalg.norm(q_next, dim=-1, keepdim=True).clamp(min=1e-8)
    return pos_next, vel_next, q_next, omega_next

def main():
    torch.manual_seed(42)
    B, steps, dt = 256, 600, 0.1
    t_total = steps * dt
    ctrl = QuantumNaturalWaypointPlanner(mean_motion_n=0.0011, mass=175.0)
    J_diag = ctrl.J.diag().to(device)
    b_filter = BelavkinSpinorFilter(B, device)

    q_tgt_0 = canonicalize_su2(torch.randn(B, 4, device=device))
    omega_tgt = torch.tensor([[0.035, -0.042, 0.028]], device=device).expand(B, 3)

    pos_0 = torch.tensor([[12.0, 2.5, -1.8]], device=device).expand(B, 3) + torch.randn(B, 3, device=device) * 0.5
    vel_0 = torch.randn(B, 3, device=device) * 0.05
    dq_init = canonicalize_su2(torch.cat([torch.ones(B, 1, device=device), torch.randn(B, 3, device=device) * 0.08], dim=-1))
    q_0 = quat_mul(q_tgt_0, dq_init)
    omega_0 = torch.zeros(B, 3, device=device)

    pos, vel, q, omega = pos_0.clone(), vel_0.clone(), q_0.clone(), omega_0.clone()
    q_tgt = q_tgt_0.clone()
    delta_v_total = torch.zeros(B, device=device)
    los_violations = torch.zeros(B, device=device)

    for t in range(steps):
        t_sec = t * dt
        _, _, q_tgt, _ = integrate_rigid_body(
            torch.zeros_like(pos), torch.zeros_like(vel), q_tgt, omega_tgt,
            torch.zeros_like(pos), torch.zeros_like(pos), 17.0, J_diag * 0.25, dt
        )

        glare_spike = ((t % 40) < 10)
        glare_purity = torch.full((B,), 0.25 if glare_spike else 0.96, device=device)
        meas_noise_p = torch.randn_like(pos) * (0.35 if glare_spike else 0.02)
        meas_noise_q = torch.randn_like(q) * (0.08 if glare_spike else 0.005)
        q_tgt_meas = q_tgt + meas_noise_q

        _, _, q_tgt_est, omega_tgt_est = b_filter.step(pos + meas_noise_p, q_tgt_meas, glare_purity, dt)

        if t == 0 or (t_sec - ctrl.wp_t_start) >= ctrl.wp_duration:
            ctrl.plan_qng_waypoint(pos, q, q_tgt_est, omega_tgt_est, t_sec, t_total)

        pos_ref, vel_ref = ctrl.evaluate_quintic_scurve(t_sec)
        force, torque = ctrl.compute_control(pos, vel, q, omega, pos_ref, vel_ref, q_tgt_est, omega_tgt_est)
        pos, vel, q, omega = integrate_rigid_body(pos, vel, q, omega, force, torque, ctrl.mass, J_diag, dt)

        delta_v_total += (torch.linalg.norm(force, dim=-1) / ctrl.mass) * dt
        los_violations += (su2_geodesic_angle_deg(q, q_tgt) > 10.0).float()

    pos_des_final = torch.tensor([[1.5, 0.0, 0.0]], device=device).expand(B, 3)
    print("\n=== APPROACH 3: O(1) GEODESIC INTERCEPT + QNG WAYPOINTS + QUINTIC S-CURVE ===")
    print(f"  Terminal Position Error   : {torch.linalg.norm(pos - pos_des_final, dim=-1).mean().item() * 100.0:.2f} cm  (vs 4.60 cm Approach 1)")
    print(f"  Terminal Geodesic Rot Err : {su2_geodesic_angle_deg(q, q_tgt).mean().item():.3f} deg (vs 3.107 deg Approach 1 | RemoveDEBRIS limit < 1.50 deg)")
    print(f"  Fuel Cost (Total Delta-V) : {delta_v_total.mean().item():.3f} m/s (vs 2.644 m/s Approach 1)")
    print(f"  Line-of-Sight Compliance  : {(1.0 - los_violations / steps).mean().item() * 100.0:.2f}%  (vs 42.36% Approach 1)")

if __name__ == "__main__":
    main()
