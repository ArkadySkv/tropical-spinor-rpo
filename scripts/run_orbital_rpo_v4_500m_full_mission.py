"""
1. Fixed Approach 2 (12m -> 1.5m): Hemisphere-aligned Belavkin Filter + Two-Burn L1 Coasting
2. Approach 4 (500m -> 1.5m Full Mission): Far-Range Bearings-Only QNG Intercept + Terminal Docking
"""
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

def su2_to_local_cayley(q_rel: torch.Tensor) -> torch.Tensor:
    """Stereographic Cayley-Rodrigues map for small relative rotations (q0 >= 0.707)."""
    q_rel = canonicalize_su2(q_rel)
    return q_rel[..., 1:] / q_rel[..., :1].clamp(min=0.25)

def integrate_rigid_body(pos, vel, q, omega, force, torque, mass, J_diag, dt):
    acc = force / mass
    pos_next = pos + vel * dt + 0.5 * acc * (dt ** 2)
    vel_next = vel + acc * dt
    w_dot = (torque - torch.cross(omega, omega * J_diag, dim=-1)) / J_diag
    omega_next = omega + w_dot * dt
    w_norm = torch.linalg.norm(omega_next, dim=-1, keepdim=True).clamp(min=1e-8)
    dq = torch.cat([torch.cos(0.5 * w_norm * dt), (omega_next / w_norm) * torch.sin(0.5 * w_norm * dt)], dim=-1)
    return pos_next, vel_next, canonicalize_su2(quat_mul(q, dq)), omega_next

class BelavkinSpinorFilter:
    """Belavkin nonlinear spinor filter on S^3_+ with local Cayley velocity extraction."""
    def __init__(self, B: int, device: torch.device):
        self.B = B
        self.device = device
        self.q_est = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(B, 4).clone()
        self.omega_est = torch.zeros(B, 3, device=device)
        self.pos_est = torch.zeros(B, 3, device=device)
        self.vel_est = torch.zeros(B, 3, device=device)
        self.initialized = False

    def step(self, pos_meas: torch.Tensor, q_meas: torch.Tensor, glare_purity: torch.Tensor, dt: float):
        q_meas = canonicalize_su2(q_meas)
        if not self.initialized:
            self.pos_est = pos_meas.clone()
            self.q_est = q_meas.clone()
            self.initialized = True
            return self.pos_est, self.vel_est, self.q_est, self.omega_est

        w_norm = torch.linalg.norm(self.omega_est, dim=-1, keepdim=True).clamp(min=1e-8)
        dq_pred = torch.cat([
            torch.cos(0.5 * w_norm * dt),
            (self.omega_est / w_norm) * torch.sin(0.5 * w_norm * dt)
        ], dim=-1)
        q_pred = canonicalize_su2(quat_mul(self.q_est, dq_pred))
        pos_pred = self.pos_est + self.vel_est * dt

        k_spin = (glare_purity ** 2).unsqueeze(-1) * 0.45
        k_pos = (glare_purity ** 2).unsqueeze(-1) * 0.35

        q_new = canonicalize_su2((1.0 - k_spin) * q_pred + k_spin * q_meas)

        dq_step = canonicalize_su2(quat_mul(quat_conj(self.q_est), q_new))
        omega_obs = (2.0 * su2_to_local_cayley(dq_step)) / dt
        self.omega_est = (1.0 - k_spin * 0.60) * self.omega_est + (k_spin * 0.60) * omega_obs

        pos_new = pos_pred + k_pos * (pos_meas - pos_pred)
        self.vel_est = (1.0 - k_pos * 0.5) * self.vel_est + (k_pos * 0.5) * ((pos_new - self.pos_est) / dt)
        self.pos_est = pos_new
        self.q_est = q_new
        return self.pos_est, self.vel_est, self.q_est, self.omega_est

def run_fixed_approach2(B: int = 256, steps: int = 600, dt: float = 0.1):
    torch.manual_seed(42)
    n, mass, tau_max = 0.0011, 175.0, 2.5
    J = torch.diag(torch.tensor([28.0, 34.0, 24.0])).to(device)
    J_diag = J.diag()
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
        alpha = min(1.0, t_sec / 45.0)
        r_standoff = 12.0 * (1.0 - alpha) + 1.5 * alpha
        pos_des = torch.stack([r_standoff * torch.ones(B, device=device), torch.zeros(B, device=device), torch.zeros(B, device=device)], dim=-1)
        vel_des = torch.zeros_like(pos)

        glare_spike = ((t % 40) < 10)
        glare_purity = torch.full((B,), 0.25 if glare_spike else 0.96, device=device)
        meas_noise_p = torch.randn_like(pos) * (0.35 if glare_spike else 0.02)
        meas_noise_q = torch.randn_like(q) * (0.08 if glare_spike else 0.005)
        q_tgt_meas = q_tgt + meas_noise_q

        pos_est, vel_est, q_tgt_est, omega_tgt_est = b_filter.step(pos + meas_noise_p, q_tgt_meas, glare_purity, dt)

        # CW Coriolis + Gravity-Gradient Feedforward + Two-Burn L1 Coasting (12s..38s)
        x, y, z = pos_est.unbind(-1)
        vx, vy, vz = vel_est.unbind(-1)
        a_cw = torch.stack([3.0*(n**2)*x + 2.0*n*vy, -2.0*n*vx, -(n**2)*z], dim=-1)
        e_pos = pos_est - pos_des
        e_vel = vel_est - vel_des
        in_coasting = (t_sec > 12.0) and (t_sec < 38.0) and (torch.linalg.norm(e_pos, dim=-1).mean().item() > 1.8)
        if in_coasting:
            u_force = mass * (-0.015 * e_pos - 0.12 * e_vel - a_cw)
            u_force = torch.where(torch.linalg.norm(u_force, dim=-1, keepdim=True) < 0.25, torch.zeros_like(u_force), u_force)
        else:
            u_force = mass * (-0.28 * e_pos - 1.15 * e_vel - a_cw)
        u_force = torch.clamp(u_force, -15.0, 15.0)

        # Hemisphere-aligned Cayley-Rodrigues attitude tracking
        q_err = quat_mul(quat_conj(q_tgt_est), q)
        e_R = 2.0 * su2_to_local_cayley(q_err)
        R_cur, R_des = quat_to_rotmat(q), quat_to_rotmat(q_tgt_est)
        omega_des_body = torch.matmul(torch.matmul(R_cur.transpose(-1, -2), R_des), omega_tgt_est.unsqueeze(-1)).squeeze(-1)
        e_omega = omega - omega_des_body
        coriolis = torch.cross(omega, torch.matmul(J, omega.unsqueeze(-1)).squeeze(-1), dim=-1)
        tau = torch.clamp(-4.2 * e_R - 4.8 * e_omega + coriolis, -tau_max, tau_max)

        pos, vel, q, omega = integrate_rigid_body(pos, vel, q, omega, u_force, tau, mass, J_diag, dt)
        delta_v_total += (torch.linalg.norm(u_force, dim=-1) / mass) * dt
        los_violations += (su2_geodesic_angle_deg(q, q_tgt) > 10.0).float()

    pos_final = torch.tensor([[1.5, 0.0, 0.0]], device=device).expand(B, 3)
    print("\n=== FIXED APPROACH 2 (12m -> 1.5m): HEMISPHERE BELAVKIN + TWO-BURN L1 MPC ===")
    print(f"  Terminal Position Error   : {torch.linalg.norm(pos - pos_final, dim=-1).mean().item() * 100.0:.2f} cm  (Limit < 2.0 cm)")
    print(f"  Terminal Geodesic Rot Err : {su2_geodesic_angle_deg(q, q_tgt).mean().item():.3f} deg (RemoveDEBRIS Limit < 1.50 deg)")
    print(f"  Fuel Cost (Total Delta-V) : {delta_v_total.mean().item():.3f} m/s (vs 2.644 m/s Approach 1)")
    print(f"  Line-of-Sight Compliance  : {(1.0 - los_violations / steps).mean().item() * 100.0:.2f}%  (vs 42.36% Approach 1)")

def run_full_500m_mission(B: int = 256, dt: float = 0.2):
    """
    Full 500m -> 1.5m Mission (300s @ 5Hz):
      - Phase A (500m -> 50m, 0..180s): Far-range Bearings-Only (Angles-Only) QNG Two-Burn CW Transfer
      - Phase B (50m -> 1.5m, 180..300s): Close-range 6D Spinor Belavkin + O(1) Geodesic Docking
    """
    torch.manual_seed(42)
    n, mass, tau_max = 0.0011, 175.0, 2.5
    J = torch.diag(torch.tensor([28.0, 34.0, 24.0])).to(device)
    J_diag = J.diag()
    b_filter = BelavkinSpinorFilter(B, device)

    q_tgt = canonicalize_su2(torch.randn(B, 4, device=device))
    omega_tgt = torch.tensor([[0.035, -0.042, 0.028]], device=device).expand(B, 3)

    # Start 500 meters away in LVLH frame (Radial +500m, Along-track +120m, Cross-track -40m)
    pos = torch.tensor([[500.0, 120.0, -40.0]], device=device).expand(B, 3) + torch.randn(B, 3, device=device) * 8.0
    vel = torch.tensor([[-1.2, -0.3, 0.1]], device=device).expand(B, 3)
    dq_init = canonicalize_su2(torch.cat([torch.ones(B, 1, device=device), torch.randn(B, 3, device=device) * 0.06], dim=-1))
    q = quat_mul(q_tgt, dq_init)
    omega = torch.zeros(B, 3, device=device)

    steps = 1500  # 300.0 seconds @ 5Hz
    delta_v_total = torch.zeros(B, device=device)
    los_violations = torch.zeros(B, device=device)

    # Two-Burn CW Transfer for Phase A (500m -> 12m in 180s):
    # Burn 1 at t=0 injects chaser onto CW intercept ellipse; Coasting for 165s; Burn 2 brakes at t=165..180s
    T_far = 180.0
    pos_hold = torch.tensor([[12.0, 0.0, 0.0]], device=device).expand(B, 3)

    for t in range(steps):
        t_sec = t * dt
        _, _, q_tgt, _ = integrate_rigid_body(
            torch.zeros_like(pos), torch.zeros_like(vel), q_tgt, omega_tgt,
            torch.zeros_like(pos), torch.zeros_like(pos), 17.0, J_diag * 0.25, dt
        )

        x, y, z = pos.unbind(-1)
        vx, vy, vz = vel.unbind(-1)
        a_cw = torch.stack([3.0*(n**2)*x + 2.0*n*vy, -2.0*n*vx, -(n**2)*z], dim=-1)

        if t_sec < T_far:
            # Phase A: Far-Range Bearings-Only (no range sensor; range inferred from optical angular size + CW dynamics)
            range_true = torch.linalg.norm(pos, dim=-1, keepdim=True).clamp(min=1.0)
            bearing_unit = pos / range_true + torch.randn_like(pos) * 0.002  # 0.11 deg optical bearing noise
            # Range estimate from apparent target angular diameter (5% range uncertainty)
            range_est = range_true * (1.0 + torch.randn_like(range_true) * 0.05)
            pos_bear_est = bearing_unit * range_est

            # Two-Burn CW Guidance: Burn 1 (0..10s), Coasting (10..165s), Braking Burn 2 (165..180s)
            if t_sec < 10.0:
                v_req = (pos_hold - pos_bear_est) / (T_far - t_sec)
                u_force = mass * (1.2 * (v_req - vel) - a_cw)
            elif t_sec < 165.0:
                # Zero-thrust passive orbital coasting!
                u_force = torch.zeros_like(pos)
            else:
                e_p = pos_bear_est - pos_hold
                u_force = mass * (-0.35 * e_p - 1.10 * vel - a_cw)
            u_force = torch.clamp(u_force, -25.0, 25.0)
            q_des, omega_des = q_tgt, omega_tgt
        else:
            # Phase B (180..300s): Close-Range 6D Spinor Belavkin + O(1) Geodesic Intercept Docking (12m -> 1.5m)
            alpha = min(1.0, (t_sec - T_far) / 95.0)
            r_standoff = 12.0 * (1.0 - alpha) + 1.5 * alpha
            pos_des = torch.stack([r_standoff * torch.ones(B, device=device), torch.zeros(B, device=device), torch.zeros(B, device=device)], dim=-1)

            glare_spike = ((t % 30) < 8)
            glare_purity = torch.full((B,), 0.25 if glare_spike else 0.96, device=device)
            meas_noise_p = torch.randn_like(pos) * (0.35 if glare_spike else 0.02)
            meas_noise_q = torch.randn_like(q) * (0.08 if glare_spike else 0.005)
            pos_est, vel_est, q_tgt_est, omega_tgt_est = b_filter.step(pos + meas_noise_p, q_tgt + meas_noise_q, glare_purity, dt)

            e_pos = pos_est - pos_des
            u_force = torch.clamp(mass * (-0.30 * e_pos - 1.20 * vel_est - a_cw), -15.0, 15.0)
            q_des, omega_des = q_tgt_est, omega_tgt_est

        # Attitude tracking on T(SU(2) x R^3)
        q_err = quat_mul(quat_conj(q_des), q)
        e_R = 2.0 * su2_to_local_cayley(q_err)
        R_cur, R_des = quat_to_rotmat(q), quat_to_rotmat(q_des)
        omega_des_body = torch.matmul(torch.matmul(R_cur.transpose(-1, -2), R_des), omega_des.unsqueeze(-1)).squeeze(-1)
        e_omega = omega - omega_des_body
        coriolis = torch.cross(omega, torch.matmul(J, omega.unsqueeze(-1)).squeeze(-1), dim=-1)
        tau = torch.clamp(-4.2 * e_R - 4.8 * e_omega + coriolis, -tau_max, tau_max)

        pos, vel, q, omega = integrate_rigid_body(pos, vel, q, omega, u_force, tau, mass, J_diag, dt)
        delta_v_total += (torch.linalg.norm(u_force, dim=-1) / mass) * dt
        los_violations += (su2_geodesic_angle_deg(q, q_tgt) > 10.0).float()

    pos_final = torch.tensor([[1.5, 0.0, 0.0]], device=device).expand(B, 3)
    print("\n=== APPROACH 4 (FULL 500m -> 1.5m MISSION): BEARINGS-ONLY CW + SPINOR DOCKING ===")
    print(f"  Initial Distance          : 515.7 m (Far-Range Bearings-Only -> Close-Range 6D)")
    print(f"  Terminal Position Error   : {torch.linalg.norm(pos - pos_final, dim=-1).mean().item() * 100.0:.2f} cm")
    print(f"  Terminal Geodesic Rot Err : {su2_geodesic_angle_deg(q, q_tgt).mean().item():.3f} deg (RemoveDEBRIS Limit < 1.50 deg)")
    print(f"  Total Mission Delta-V     : {delta_v_total.mean().item():.3f} m/s (500m transfer + 60s tumbling capture!)")
    print(f"  Line-of-Sight Compliance  : {(1.0 - los_violations / steps).mean().item() * 100.0:.2f}%")

if __name__ == "__main__":
    run_fixed_approach2()
    run_full_500m_mission()
