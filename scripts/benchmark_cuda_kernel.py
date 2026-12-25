"""
Compiles & benchmarks custom C++/CUDA kernel csrc/riemannian_belavkin_rpo.cu
against eager PyTorch implementation on full SPEED+ resolution (1920x1200) and B=256 RPO batch.
"""
import time
import torch
from torch.utils.cpp_extension import load

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Compiling custom CUDA extension csrc/riemannian_belavkin_rpo.cu ...")
rpo_cuda = load(
    name="riemannian_belavkin_rpo",
    sources=["csrc/riemannian_belavkin_rpo.cu"],
    extra_cuda_cflags=["-O3", "--use_fast_math"],
    verbose=False,
)
print("Compilation succeeded!")

def pytorch_eager_step(pos_meas, q_meas, purity, sat, pos_cur, vel_cur, q_cur, omega_cur, pos_des, p_est, q_est, omega_est, casimir_norm, dt, mass, n_orb, step_idx):
    wn = torch.linalg.norm(omega_est, dim=-1, keepdim=True).clamp(min=1e-8)
    ha = 0.5 * wn * dt
    dq = torch.cat([torch.cos(ha), (omega_est / wn) * torch.sin(ha)], dim=-1)
    w1, x1, y1, z1 = q_est.unbind(-1)
    w2, x2, y2, z2 = dq.unbind(-1)
    q_pred = torch.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dim=-1)
    q_pred = q_pred / torch.linalg.norm(q_pred, dim=-1, keepdim=True)
    qm = q_meas / torch.linalg.norm(q_meas, dim=-1, keepdim=True)
    qm = torch.where((qm * q_pred).sum(dim=-1, keepdim=True) < 0, -qm, qm)

    sat_ex = torch.clamp(sat - 0.03, min=0.0)
    alpha_trop = (purity.clamp(min=1e-3) ** 2) * torch.exp(-24.0 * sat_ex)

    pw, px, py, pz = q_pred.unbind(-1)
    mw, mx, my, mz = qm.unbind(-1)
    q_rel = torch.stack([
        pw*mw + px*mx + py*my + pz*mz,
        pw*mx - px*mw - py*mz + pz*my,
        pw*my + px*mz - py*mw - pz*mx,
        pw*mz - px*my + py*mx - pz*mw,
    ], dim=-1)
    q_rel = torch.where(q_rel[:, :1] < 0, -q_rel, q_rel)

    d_theta = 2.0 * q_rel[:, 1:] / q_rel[:, :1].clamp(min=0.25)
    clip_rad = 0.35 if step_idx <= 10 else 0.045
    dn = torch.linalg.norm(d_theta, dim=-1, keepdim=True)
    d_theta = torch.where(dn > clip_rad, d_theta * (clip_rad / dn.clamp(min=1e-8)), d_theta)

    w_new = 0.996 * omega_est + ((0.15 * alpha_trop) / dt).unsqueeze(-1) * d_theta
    w_norm = torch.linalg.norm(w_new, dim=-1, keepdim=True).clamp(min=1e-8)
    beta_cas = (0.035 * alpha_trop).unsqueeze(-1)
    c_n = (1.0 - beta_cas) * casimir_norm + beta_cas * w_norm
    w_new = w_new * (c_n / w_norm)

    p_new = p_est + (0.28 * alpha_trop).unsqueeze(-1) * (pos_meas - p_est)
    x, y, z = p_new.unbind(-1)
    vx, vy, vz = vel_cur.unbind(-1)
    acw = torch.stack([
        3.0*(n_orb**2)*x + 2.0*n_orb*vy,
        -2.0*n_orb*vx,
        -(n_orb**2)*z,
    ], dim=-1)
    force = torch.clamp(mass * (-0.25 * (p_new - pos_des) - 1.05 * vel_cur - acw), -15.0, 15.0)
    return force

def main():
    torch.manual_seed(42)
    B = 256
    imgs = torch.rand(16, 1200, 1920, device=device)
    pos_meas = torch.randn(B, 3, device=device)
    q_meas = torch.randn(B, 4, device=device)
    purity = torch.rand(B, device=device) * 0.3 + 0.7
    sat = torch.rand(B, device=device) * 0.1
    pos_cur = torch.randn(B, 3, device=device)
    vel_cur = torch.randn(B, 3, device=device)
    q_cur = torch.randn(B, 4, device=device)
    q_cur = q_cur / torch.linalg.norm(q_cur, dim=-1, keepdim=True)
    omega_cur = torch.randn(B, 3, device=device) * 0.05
    pos_des = torch.zeros(B, 3, device=device)
    p_est = pos_meas.clone()
    q_est = q_cur.clone()
    omega_est = omega_cur.clone()
    casimir_norm = torch.linalg.norm(omega_est, dim=-1, keepdim=True)

    # Warmup
    for _ in range(20):
        _ = rpo_cuda.f2_glare_purity(imgs)
        _ = rpo_cuda.fused_rpo_step(pos_meas, q_meas, purity, sat, pos_cur, vel_cur, q_cur, omega_cur, pos_des, p_est.clone(), q_est.clone(), omega_est.clone(), casimir_norm.clone(), 0.1, 175.0, 0.0011, 25)
        _ = pytorch_eager_step(pos_meas, q_meas, purity, sat, pos_cur, vel_cur, q_cur, omega_cur, pos_des, p_est.clone(), q_est.clone(), omega_est.clone(), casimir_norm.clone(), 0.1, 175.0, 0.0011, 25)
    torch.cuda.synchronize()

    # Benchmark Layer 0 F2 Kernel (16 frames @ 1920x1200)
    t0 = time.perf_counter()
    for _ in range(100):
        pur_c, sat_c = rpo_cuda.f2_glare_purity(imgs)
    torch.cuda.synchronize()
    t_f2_us = ((time.perf_counter() - t0) / 100.0) * 1e6

    # Benchmark Fused Layers 1-3 Kernel vs PyTorch Eager
    p1, q1, w1, c1 = p_est.clone(), q_est.clone(), omega_est.clone(), casimir_norm.clone()
    f_cuda, _ = rpo_cuda.fused_rpo_step(pos_meas, q_meas, purity, sat, pos_cur, vel_cur, q_cur, omega_cur, pos_des, p1, q1, w1, c1, 0.1, 175.0, 0.0011, 25)
    f_pt = pytorch_eager_step(pos_meas, q_meas, purity, sat, pos_cur, vel_cur, q_cur, omega_cur, pos_des, p_est.clone(), q_est.clone(), omega_est.clone(), casimir_norm.clone(), 0.1, 175.0, 0.0011, 25)
    max_err = (f_cuda - f_pt).abs().max().item()

    t0 = time.perf_counter()
    for _ in range(500):
        _ = rpo_cuda.fused_rpo_step(pos_meas, q_meas, purity, sat, pos_cur, vel_cur, q_cur, omega_cur, pos_des, p_est, q_est, omega_est, casimir_norm, 0.1, 175.0, 0.0011, 25)
    torch.cuda.synchronize()
    t_cuda_us = ((time.perf_counter() - t0) / 500.0) * 1e6

    t0 = time.perf_counter()
    for _ in range(500):
        _ = pytorch_eager_step(pos_meas, q_meas, purity, sat, pos_cur, vel_cur, q_cur, omega_cur, pos_des, p_est, q_est, omega_est, casimir_norm, 0.1, 175.0, 0.0011, 25)
    torch.cuda.synchronize()
    t_pt_us = ((time.perf_counter() - t0) / 500.0) * 1e6

    print("\n=== CUSTOM C++/CUDA KERNEL BENCHMARK (riemannian_belavkin_rpo.cu) ===")
    print(f"  Layer 0 F2 Glare Kernel (16x 1920x1200) : {t_f2_us:.2f} us  ({t_f2_us/16.0:.2f} us per full-HD frame)")
    print(f"  PyTorch Eager Layers 1-3 (B=256 batch)  : {t_pt_us:.2f} us")
    print(f"  Fused CUDA Kernel Layers 1-3 (B=256)    : {t_cuda_us:.2f} us  ({t_cuda_us/B:.3f} us per spacecraft!)")
    print(f"  Speedup vs. PyTorch Eager               : {t_pt_us / t_cuda_us:.2f}x")
    print(f"  Max Numerical Diff (CUDA vs PyTorch)    : {max_err:.2e}")

if __name__ == "__main__":
    main()
