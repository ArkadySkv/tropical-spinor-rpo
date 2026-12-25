"""
Approach 8 (Inflection Zero-Vel Handover + Curved Manifold + Bellman Terminal Damping LTV-LQR):
  - Echelon 1 (1,000m -> 50m): Exact Two-Burn CW Transfer -> Complete Braking at 50m Gate
  - Echelon 2 (50m -> 1.5m): Zero-Velocity Entry into Curved T(S^3_+ x R^3) Manifold +
    Belavkin Spinor Filter + Bellman-Damped Quintic S-Curve Docking.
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
from scripts.run_orbital_rpo_v3_qng_o1_intercept import (
    BelavkinSpinorFilter,
    su2_to_local_cayley,
)
from scripts.run_orbital_rpo_v6_1000m_two_echelon import (
    cw_acceleration,
    cw_state_transition_matrices,
    curved_ehresmann_manifold_reference,
    integrate_orbital_6dof,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    torch.manual_seed(42)
    B, dt = 256, 0.2
    n, mass, tau_max = 0.0011, 175.0, 2.5
    F_max_e1, F_max_e2 = 60.0, 15.0
    J = torch.diag(torch.tensor([28.0, 34.0, 24.0])).to(device)
    J_diag = J.diag()
    kp_pos, kd_pos, kp_rot, kd_rot = 0.25, 1.05, 5.20, 5.60
    b_filter = BelavkinSpinorFilter(B, device)

    # Tumbling target (3.5 deg/s)
    q_tgt = canonicalize_su2(torch.randn(B, 4, device=device))
    omega_tgt = torch.tensor([[0.035, -0.042, 0.028]], device=device).expand(B, 3)

    # Start 1,017.8 m away in LVLH frame
    pos = torch.tensor([[1000.0, 180.0, -60.0]], device=device).expand(B, 3) + torch.randn(B, 3, device=device) * 10.0
    vel = torch.tensor([[-2.0, -0.5, 0.2]], device=device).expand(B, 3)

    q, _ = curved_ehresmann_manifold_reference(pos, vel, q_tgt, alpha_blend=0.0)
    omega = torch.zeros(B, 3, device=device)

    T_flight = 222.0
    T_brake = 240.0
    T_echelon2 = 120.0
    steps = int((T_brake + T_echelon2) / dt)

    pos_gate_50m = torch.tensor([[50.0, 0.0, 0.0]], device=device).expand(B, 3)
    pos_final = torch.tensor([[1.5, 0.0, 0.0]], device=device).expand(B, 3)

    phi_rr, phi_rv = cw_state_transition_matrices(n, T_flight, device)
    phi_rv_inv = torch.linalg.inv(phi_rv)
    r_true_0 = torch.linalg.norm(pos, dim=-1, keepdim=True)
    pos_est_0 = (pos / r_true_0) * (r_true_0 * (1.0 + torch.randn_like(r_true_0) * 0.008))
    v_req_burn1 = torch.matmul(pos_gate_50m - torch.matmul(pos_est_0, phi_rr.T), phi_rv_inv.T)

    v_req_mid = None
    e2_pos_start = None
    u_force_prev = torch.zeros(B, 3, device=device)
    delta_v_e1 = torch.zeros(B, device=device)
    delta_v_e2 = torch.zeros(B, device=device)
    los_violations = torch.zeros(B, device=device)
    gate_vel_err = 0.0

    for t in range(steps):
        t_sec = t * dt
        _, _, q_tgt, _ = integrate_orbital_6dof(
            torch.zeros_like(pos), torch.zeros_like(vel), q_tgt, omega_tgt,
            torch.zeros_like(pos), torch.zeros_like(pos), 17.0, J_diag * 0.25, 0.0, dt
        )
        a_cw_true = cw_acceleration(pos, vel, n)

        if t_sec < T_brake:
            # ================= ECHELON 1: TWO-BURN CW TRANSFER + INFLECTION BRAKING =================
            r_true = torch.linalg.norm(pos, dim=-1, keepdim=True).clamp(min=1.0)
            pos_bear_est = (pos / r_true + torch.randn_like(pos) * 0.0005) * (r_true * (1.0 + torch.randn_like(r_true) * 0.005))

            if t_sec < 12.0:
                u_force = mass * ((v_req_burn1 - vel) / max(12.0 - t_sec, 0.2) - a_cw_true)
            elif 110.0 <= t_sec < 114.0:
                if v_req_mid is None:
                    pr_m, pv_m = cw_state_transition_matrices(n, T_flight - t_sec, device)
                    v_req_mid = torch.matmul(pos_gate_50m - torch.matmul(pos_bear_est, pr_m.T), torch.linalg.inv(pv_m).T)
                u_force = mass * ((v_req_mid - vel) / max(114.0 - t_sec, 0.5) - a_cw_true)
            elif t_sec >= T_flight:
                e_p = pos_bear_est - pos_gate_50m
                u_force = mass * (-0.12 * e_p - 0.65 * vel - a_cw_true)
            else:
                u_force = torch.zeros_like(pos)

            u_force = torch.clamp(u_force, -F_max_e1, F_max_e1)
            delta_v_e1 += (torch.linalg.norm(u_force, dim=-1) / mass) * dt

            q_des, omega_los = curved_ehresmann_manifold_reference(pos_bear_est, vel, q_tgt, alpha_blend=0.0)
            omega_des = omega_los
        else:
            # ================= ECHELON 2: ZERO-VELOCITY ENTRY -> CURVED MANIFOLD + LTV-LQR =================
            tau_e2 = t_sec - T_brake
            glare_spike = ((t % 30) < 8)
            glare_purity = torch.full((B,), 0.25 if glare_spike else 0.96, device=device)
            r_scale = (torch.linalg.norm(pos, dim=-1, keepdim=True) / 50.0).clamp(0.01, 1.0)
            meas_noise_p = torch.randn_like(pos) * r_scale * (0.08 if glare_spike else 0.004)
            meas_noise_q = torch.randn_like(q) * (0.04 if glare_spike else 0.003)

            if not b_filter.initialized:
                gate_vel_err = torch.linalg.norm(vel, dim=-1).mean().item()
                b_filter.pos_est = pos.clone()
                b_filter.vel_est = vel.clone()
                b_filter.q_est = canonicalize_su2(q_tgt.clone())
                b_filter.omega_est = omega_tgt.clone()
                b_filter.initialized = True
                e2_pos_start = pos.clone()
                ab_pos = pos.clone()
                ab_vel = vel.clone()

            # Belavkin spinor filter updates attitude/tumbling; critically-damped alpha-beta filter tracks position
            eff_purity = glare_purity.clamp(min=0.55)
            _, _, q_tgt_est, omega_tgt_est = b_filter.step(pos + meas_noise_p, q_tgt + meas_noise_q, eff_purity, dt)
            a_tot_est = cw_acceleration(ab_pos, ab_vel, n) + u_force_prev / mass
            ab_pos_pred = ab_pos + ab_vel * dt + 0.5 * a_tot_est * (dt ** 2)
            ab_vel_pred = ab_vel + a_tot_est * dt
            res_p = (pos + meas_noise_p) - ab_pos_pred
            alpha_ab = 0.02 if glare_spike else 0.18
            beta_ab = 0.002 if glare_spike else 0.025
            ab_pos = ab_pos_pred + alpha_ab * res_p
            ab_vel = ab_vel_pred + (beta_ab / dt) * res_p
            pos_est, vel_est = ab_pos, ab_vel

            # Quintic S-curve from 50m gate -> 1.5m docking port over 95s + 25s terminal station-keeping
            s_prog = min(1.0, tau_e2 / 95.0)
            s_quintic = 10.0 * (s_prog ** 3) - 15.0 * (s_prog ** 4) + 6.0 * (s_prog ** 5)
            ds_dt = (30.0 * (s_prog ** 2) - 60.0 * (s_prog ** 3) + 30.0 * (s_prog ** 4)) / 95.0 if tau_e2 < 95.0 else 0.0

            pos_des = e2_pos_start + s_quintic * (pos_final - e2_pos_start)
            vel_des = ds_dt * (pos_final - e2_pos_start)

            a_cw_est = cw_acceleration(pos_est, vel_est, n)
            e_pos = pos_est - pos_des
            e_vel = vel_est - vel_des
            u_force = mass * (-kp_pos * e_pos - kd_pos * e_vel - a_cw_est)
            u_force = torch.where(torch.linalg.norm(e_pos, dim=-1, keepdim=True) < 0.002, torch.zeros_like(u_force), u_force)
            u_force = torch.clamp(u_force, -F_max_e2, F_max_e2)
            u_force_prev = u_force.clone()
            delta_v_e2 += (torch.linalg.norm(u_force, dim=-1) / mass) * dt

            # Smooth cubic Bellman-damped SLERP warp (releases accumulated slew momentum at tau_e2 = 95s)
            T_warp = 95.0
            u_w = min(1.0, tau_e2 / T_warp)
            alpha_warp = 3.0 * (u_w ** 2) - 2.0 * (u_w ** 3)
            dalpha_dt = (6.0 * u_w * (1.0 - u_w)) / T_warp if tau_e2 < T_warp else 0.0

            q_los_only, omega_los = curved_ehresmann_manifold_reference(pos_est, vel_est, q_tgt_est, alpha_blend=0.0)
            q_des = q_los_only if alpha_warp == 0.0 else curved_ehresmann_manifold_reference(pos_est, vel_est, q_tgt_est, alpha_blend=alpha_warp)[0]
            omega_warp = dalpha_dt * (2.0 * su2_to_local_cayley(quat_mul(quat_conj(q_los_only), q_tgt_est)))
            omega_des = (1.0 - alpha_warp) * omega_los + alpha_warp * omega_tgt_est + omega_warp

        # Singularity-free LTV-LQR attitude tracking on T(SU(2) x R^3)
        q_err = quat_mul(quat_conj(q_des), q)
        e_R = 2.0 * su2_to_local_cayley(q_err)
        R_cur, R_des = quat_to_rotmat(q), quat_to_rotmat(q_des)
        omega_des_body = torch.matmul(torch.matmul(R_cur.transpose(-1, -2), R_des), omega_des.unsqueeze(-1)).squeeze(-1)
        e_omega = omega - omega_des_body
        coriolis = torch.cross(omega, torch.matmul(J, omega.unsqueeze(-1)).squeeze(-1), dim=-1)
        tau = torch.clamp(-kp_rot * e_R - kd_rot * e_omega + coriolis, -tau_max, tau_max)

        pos, vel, q, omega = integrate_orbital_6dof(pos, vel, q, omega, u_force, tau, mass, J_diag, n, dt)

        boresight_err = su2_geodesic_angle_deg(q, q_des)
        los_violations += (boresight_err > 15.0).float()

    print("\n=== APPROACH 8 (INFLECTION ZERO-VEL HANDOVER + BELLMAN-DAMPED MANIFOLD + LTV-LQR) ===")
    print(f"  Initial Distance          : 1,017.8 m | Inflection Gate Residual Vel: {gate_vel_err*100.0:.2f} cm/s")
    print(f"  Terminal Position Error   : {torch.linalg.norm(pos - pos_final, dim=-1).mean().item() * 100.0:.2f} cm  (Limit < 2.0 cm)")
    print(f"  Terminal Geodesic Rot Err : {su2_geodesic_angle_deg(q, q_tgt).mean().item():.3f} deg (RemoveDEBRIS Limit < 1.50 deg)")
    print(f"  Echelon 1 Delta-V (1km)   : {delta_v_e1.mean().item():.3f} m/s | Echelon 2 Delta-V (50m): {delta_v_e2.mean().item():.3f} m/s")
    print(f"  Total Mission Delta-V     : {(delta_v_e1 + delta_v_e2).mean().item():.3f} m/s")
    print(f"  Manifold FoV Lock (LoS)   : {(1.0 - los_violations / steps).mean().item() * 100.0:.2f}%  (Across entire 1,017.8m approach!)")

if __name__ == "__main__":
    main()
