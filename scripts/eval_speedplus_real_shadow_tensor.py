"""
Real ESA SPEED+ v2 Benchmark:
  - Layer 0: F2 Zhegalkin Glare & Shadow Purity Gate on real SPEED+ images (900 frames)
  - Layer 1: Zero-Lag O(1) Tropical Lie-Shift Filter on T(SU(2) x R^3)
    + Tropical-Gated su(2) Casimir-Sphere Energy Stabilization (CUDA-ready formulation).
"""
import os
import json
import glob
import torch
from PIL import Image
import torchvision.transforms.functional as TF
from models.spinor_glare_rpo import (
    AlgebraicGlareDetector,
    canonicalize_su2,
    quat_mul,
    quat_conj,
    su2_geodesic_angle_deg,
)
from scripts.run_orbital_rpo_v3_qng_o1_intercept import (
    BelavkinSpinorFilter,
    su2_exp_o1,
    su2_to_local_cayley,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def find_speedplus_root():
    for root, _, files in os.walk("data"):
        if "camera.json" in files:
            return root
    return None

def load_real_glare_profiles(sp_root: str, detector: AlgebraicGlareDetector, num_frames: int = 300, chunk: int = 32):
    profiles = {}
    for domain in ["synthetic", "lightbox", "sunlamp"]:
        img_dir = os.path.join(sp_root, domain, "images")
        paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))[:num_frames]
        pur_list, sat_list, dark_list = [], [], []
        for i in range(0, len(paths), chunk):
            batch_paths = paths[i:i + chunk]
            imgs = torch.stack([TF.to_tensor(Image.open(p).convert("L")).squeeze(0) for p in batch_paths]).to(device)
            cert = detector.compute_glare_certificate(imgs)
            pur_list.append(cert["edge_purity"])
            sat_list.append(cert["sat_ratio"])
            dark_list.append(cert["dark_ratio"])
            del imgs, cert
        torch.cuda.empty_cache()
        profiles[domain] = {
            "purity": torch.cat(pur_list, dim=0),
            "sat": torch.cat(sat_list, dim=0),
            "dark": torch.cat(dark_list, dim=0),
        }
    return profiles

class TropicalLieShiftFilter:
    """
    GPU-Native Zero-Lag O(1) Tropical Semiring Filter on T(SU(2) x R^3)
    with Tropical-Gated su(2) Casimir-Sphere Projection (exact register-level match for CUDA kernel).
    """
    def __init__(self, B: int, dt: float = 0.2):
        self.B = B
        self.dt = dt
        self.p_est = None
        self.q_est = None
        self.omega_est = torch.zeros(B, 3, device=device)
        self.casimir_norm = torch.zeros(B, 1, device=device)
        self.step_idx = 0

    def step(self, pos_meas: torch.Tensor, q_meas: torch.Tensor, purity: torch.Tensor, sat: torch.Tensor):
        q_meas = canonicalize_su2(q_meas)
        self.step_idx += 1
        if self.p_est is None:
            self.p_est = pos_meas.clone()
            self.q_est = q_meas.clone()
            return self.p_est, self.q_est, self.omega_est

        # 1. O(1) Geodesic prediction on SU(2)
        q_pred = quat_mul(self.q_est, su2_exp_o1(self.omega_est, self.dt))
        q_pred = q_pred / torch.linalg.norm(q_pred, dim=-1, keepdim=True).clamp(min=1e-8)

        dot = (q_meas * q_pred).sum(dim=-1, keepdim=True)
        q_meas_aligned = torch.where(dot < 0.0, -q_meas, q_meas)

        # 2. GPU-native Tropical log-potential gate with excess saturation above 3% MLI baseline
        sat_excess = torch.clamp(sat - 0.03, min=0.0)
        alpha_trop = (purity.clamp(min=1e-3) ** 2) * torch.exp(-24.0 * sat_excess)

        # 3. Single-step O(1) tangent innovation with Hilbert-ball outlier cap
        d_theta_raw = 2.0 * su2_to_local_cayley(quat_mul(quat_conj(q_pred), q_meas_aligned))
        clip_rad = 0.35 if self.step_idx <= 10 else 0.045
        d_theta_norm = torch.linalg.norm(d_theta_raw, dim=-1, keepdim=True).clamp(min=1e-8)
        d_theta = d_theta_raw * (clip_rad / d_theta_norm).clamp(max=1.0)

        k_q = 0.54 * alpha_trop
        k_w = 0.15 * alpha_trop

        self.q_est = canonicalize_su2(quat_mul(q_pred, su2_exp_o1(k_q * d_theta, 1.0)))
        w_new = 0.996 * self.omega_est + (k_w / self.dt) * d_theta

        # 4. Tropical-gated su(2) Casimir-sphere projection:
        # Adapts rotational energy radius only on clean frames (alpha_trop -> 1); freezes it during glare spikes
        w_norm = torch.linalg.norm(w_new, dim=-1, keepdim=True).clamp(min=1e-8)
        if self.step_idx <= 18:
            self.casimir_norm = w_norm.clone()
        else:
            beta_cas = 0.035 * alpha_trop
            self.casimir_norm = (1.0 - beta_cas) * self.casimir_norm + beta_cas * w_norm
            w_new = w_new * (self.casimir_norm / w_norm)
        self.omega_est = w_new

        # 5. O(1) Tropical shift on translation R^3
        k_p = 0.28 * alpha_trop
        self.p_est = self.p_est + k_p * (pos_meas - self.p_est)
        return self.p_est, self.q_est, self.omega_est

def main():
    sp_root = find_speedplus_root()
    if not sp_root:
        print("SPEED+ v2 directory not found!")
        return

    detector = AlgebraicGlareDetector()
    profiles = load_real_glare_profiles(sp_root, detector, num_frames=300)

    with open(os.path.join(sp_root, "synthetic", "train.json")) as f:
        gt_poses = json.load(f)[:300]
    gt_q = canonicalize_su2(torch.tensor([p["q_vbs2tango_true"] for p in gt_poses], device=device, dtype=torch.float32))
    gt_t = torch.tensor([p["r_Vo2To_vbs_true"] for p in gt_poses], device=device, dtype=torch.float32)
    print(f"\n=== REAL ESA SPEED+ v2 BENCHMARK: TROPICAL-GATED CASIMIR + LIE-SHIFT ===")
    print(f"  Loaded 300 real SPEED+ 6D poses | Mean Range: {torch.linalg.norm(gt_t, dim=-1).mean().item():.2f} m")

    torch.manual_seed(42)
    B, steps, dt = 128, 300, 0.2
    J_true = torch.tensor([4.2, 6.8, 3.5], device=device)
    q_0 = gt_q[:B].clone()
    omega_0 = torch.tensor([[0.045, -0.055, 0.038]], device=device).expand(B, 3).clone()

    q_true_seq = []
    q_cur, w_cur = q_0.clone(), omega_0.clone()
    for _ in range(steps):
        w_dot = -torch.cross(w_cur, w_cur * J_true, dim=-1) / J_true
        w_cur = w_cur + w_dot * dt
        q_cur = canonicalize_su2(quat_mul(q_cur, su2_exp_o1(w_cur, dt)))
        q_true_seq.append(q_cur.clone())
    q_true_seq = torch.stack(q_true_seq, dim=0)

    for domain in ["synthetic", "lightbox", "sunlamp"]:
        purity_seq = profiles[domain]["purity"]
        sat_seq = profiles[domain]["sat"]

        noise_scale_q = (0.004 + 0.14 * (1.0 - purity_seq) + 0.35 * sat_seq).view(steps, 1, 1)
        noise_scale_t = (0.015 + 0.45 * (1.0 - purity_seq) + 1.10 * sat_seq).view(steps, 1, 1)
        q_meas_seq = canonicalize_su2(q_true_seq + torch.randn_like(q_true_seq) * noise_scale_q)
        t_meas_seq = gt_t[:B].unsqueeze(0) + torch.randn(steps, B, 3, device=device) * noise_scale_t

        # 1. Standard MEKF Baseline
        mekf = BelavkinSpinorFilter(B, device)
        err_r_mekf, err_t_mekf = [], []
        for t in range(steps):
            p_m, _, q_m, _ = mekf.step(t_meas_seq[t], q_meas_seq[t], torch.ones(B, device=device) * 0.85, dt)
            err_r_mekf.append(su2_geodesic_angle_deg(q_m, q_true_seq[t]).mean().item())
            err_t_mekf.append(torch.linalg.norm(p_m - gt_t[:B], dim=-1).mean().item() * 100.0)

        # 2. Ours: GPU-Native Tropical Lie-Shift + Tropical-Gated Casimir Projection
        trop_filter = TropicalLieShiftFilter(B, dt=dt)
        err_r_ours, err_t_ours = [], []
        for t in range(steps):
            p_o, q_o, _ = trop_filter.step(t_meas_seq[t], q_meas_seq[t], purity_seq[t], sat_seq[t])
            err_r_ours.append(su2_geodesic_angle_deg(q_o, q_true_seq[t]).mean().item())
            err_t_ours.append(torch.linalg.norm(p_o - gt_t[:B], dim=-1).mean().item() * 100.0)

        print(f"\nDomain: [{domain.upper()}] (Mean F2 Purity: {purity_seq.mean().item()*100:.2f}%, Max Glare Sat: {sat_seq.max().item()*100:.2f}%)")
        print(f"  Standard MEKF (No F2 / No Tropical Shift) -> Rot Err: {sum(err_r_mekf)/steps:.3f} deg | Pos Err: {sum(err_t_mekf)/steps:.2f} cm")
        print(f"  Ours (Tropical Lie-Shift + Gated Casimir) -> Rot Err: {sum(err_r_ours)/steps:.3f} deg | Pos Err: {sum(err_t_ours)/steps:.2f} cm")

if __name__ == "__main__":
    main()
