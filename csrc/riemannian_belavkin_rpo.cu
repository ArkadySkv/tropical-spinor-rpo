#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <vector>

// Kernel 1: Layer 0 Boolean Zhegalkin (F2) Glare & Shadow Edge Purity Certificate
__global__ void f2_glare_purity_kernel(
    const float* __restrict__ img,
    float* __restrict__ out_purity,
    float* __restrict__ out_sat,
    int B, int H, int W
) {
    int b = blockIdx.x;
    if (b >= B) return;

    __shared__ unsigned int s_sat[256];
    __shared__ unsigned int s_clean_edge[256];
    __shared__ unsigned int s_all_edge[256];

    int tid = threadIdx.x;
    unsigned int local_sat = 0;
    unsigned int local_clean_edge = 0;
    unsigned int local_all_edge = 0;

    int total_px = (H - 1) * (W - 1);
    const float* frame = img + b * H * W;

    for (int idx = tid; idx < total_px; idx += blockDim.x) {
        int y = idx / (W - 1);
        int x = idx % (W - 1);
        int offset = y * W + x;

        float p00 = frame[offset];
        float p01 = frame[offset + 1];
        float p10 = frame[offset + W];

        unsigned int is_sat = (p00 > 0.96f) ? 1u : 0u;
        unsigned int is_dark = (p00 < 0.03f) ? 1u : 0u;
        unsigned int corrupt = is_sat | is_dark;

        float gx = fabsf(p01 - p00);
        float gy = fabsf(p10 - p00);
        unsigned int is_edge = ((gx + gy) > 0.08f) ? 1u : 0u;

        local_sat += is_sat;
        local_all_edge += is_edge;
        local_clean_edge += (is_edge & (1u ^ corrupt));
    }

    s_sat[tid] = local_sat;
    s_clean_edge[tid] = local_clean_edge;
    s_all_edge[tid] = local_all_edge;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sat[tid] += s_sat[tid + stride];
            s_clean_edge[tid] += s_clean_edge[tid + stride];
            s_all_edge[tid] += s_all_edge[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float denom_px = static_cast<float>(total_px);
        float denom_edge = fmaxf(static_cast<float>(s_all_edge[0]), 1.0f);
        out_sat[b] = static_cast<float>(s_sat[0]) / denom_px;
        out_purity[b] = static_cast<float>(s_clean_edge[0]) / denom_edge;
    }
}

__device__ __forceinline__ void quat_mul_dev(const float a[4], const float b[4], float out[4]) {
    out[0] = a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3];
    out[1] = a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2];
    out[2] = a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1];
    out[3] = a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0];
}

__device__ __forceinline__ void su2_exp_dev(const float w[3], float dt, float q_out[4]) {
    float wn = sqrtf(w[0]*w[0] + w[1]*w[1] + w[2]*w[2]);
    float ha = 0.5f * wn * dt;
    float s = (wn > 1e-8f) ? (sinf(ha) / wn) : (0.5f * dt);
    q_out[0] = cosf(ha);
    q_out[1] = w[0] * s;
    q_out[2] = w[1] * s;
    q_out[3] = w[2] * s;
}

// Kernel 2: Layers 1-3 Fused Tropical Lie-Shift + Gated Casimir Projection + LTV-LQR
__global__ void fused_tropical_riemannian_rpo_step_kernel(
    const float* __restrict__ pos_meas,
    const float* __restrict__ q_meas,
    const float* __restrict__ purity,
    const float* __restrict__ sat,
    const float* __restrict__ pos_cur,
    const float* __restrict__ vel_cur,
    const float* __restrict__ q_cur,
    const float* __restrict__ omega_cur,
    const float* __restrict__ pos_des,
    float* __restrict__ p_est,
    float* __restrict__ q_est,
    float* __restrict__ omega_est,
    float* __restrict__ casimir_norm,
    float* __restrict__ out_force,
    float* __restrict__ out_torque,
    float dt, float mass, float n_orb, int step_idx,
    int B
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    int i3 = b * 3;
    int i4 = b * 4;

    // 1. O(1) Geodesic prediction on SU(2)
    float qe[4] = {q_est[i4], q_est[i4+1], q_est[i4+2], q_est[i4+3]};
    float we[3] = {omega_est[i3], omega_est[i3+1], omega_est[i3+2]};
    float dq_pred[4], q_pred[4];
    su2_exp_dev(we, dt, dq_pred);
    quat_mul_dev(qe, dq_pred, q_pred);

    float qn = rsqrtf(q_pred[0]*q_pred[0] + q_pred[1]*q_pred[1] + q_pred[2]*q_pred[2] + q_pred[3]*q_pred[3] + 1e-12f);
    for (int k = 0; k < 4; ++k) q_pred[k] *= qn;

    // Hemisphere alignment
    float qm[4] = {q_meas[i4], q_meas[i4+1], q_meas[i4+2], q_meas[i4+3]};
    float qmn = rsqrtf(qm[0]*qm[0] + qm[1]*qm[1] + qm[2]*qm[2] + qm[3]*qm[3] + 1e-12f);
    float dot = 0.0f;
    for (int k = 0; k < 4; ++k) {
        qm[k] *= qmn;
        dot += qm[k] * q_pred[k];
    }
    if (dot < 0.0f) {
        for (int k = 0; k < 4; ++k) qm[k] = -qm[k];
    }

    // 2. Excess-saturation tropical log-potential gate
    float pur = fmaxf(purity[b], 1e-3f);
    float sat_ex = fmaxf(sat[b] - 0.03f, 0.0f);
    float alpha_trop = (pur * pur) * expf(-24.0f * sat_ex);

    // 3. Relative quaternion & Hilbert-metric ball cap
    float q_pred_conj[4] = {q_pred[0], -q_pred[1], -q_pred[2], -q_pred[3]};
    float q_rel[4];
    quat_mul_dev(q_pred_conj, qm, q_rel);
    if (q_rel[0] < 0.0f) {
        for (int k = 0; k < 4; ++k) q_rel[k] = -q_rel[k];
    }
    float inv_q0 = 2.0f / fmaxf(q_rel[0], 0.25f);
    float d_theta[3] = {q_rel[1] * inv_q0, q_rel[2] * inv_q0, q_rel[3] * inv_q0};

    float clip_rad = (step_idx <= 10) ? 0.35f : 0.045f;
    float dn = sqrtf(d_theta[0]*d_theta[0] + d_theta[1]*d_theta[1] + d_theta[2]*d_theta[2]);
    if (dn > clip_rad) {
        float scale = clip_rad / fmaxf(dn, 1e-8f);
        for (int k = 0; k < 3; ++k) d_theta[k] *= scale;
    }

    float k_q = 0.54f * alpha_trop;
    float k_w = 0.15f * alpha_trop;
    float dq_corr[4], q_new[4];
    float step_rot[3] = {k_q * d_theta[0], k_q * d_theta[1], k_q * d_theta[2]};
    su2_exp_dev(step_rot, 1.0f, dq_corr);
    quat_mul_dev(q_pred, dq_corr, q_new);
    float qnn = rsqrtf(q_new[0]*q_new[0] + q_new[1]*q_new[1] + q_new[2]*q_new[2] + q_new[3]*q_new[3] + 1e-12f);
    for (int k = 0; k < 4; ++k) {
        q_new[k] *= qnn;
        q_est[i4 + k] = q_new[k];
    }

    for (int k = 0; k < 3; ++k) {
        we[k] = 0.996f * we[k] + (k_w / dt) * d_theta[k];
    }

    // 4. Tropical-gated su(2) Casimir-sphere stabilization
    float w_norm = fmaxf(sqrtf(we[0]*we[0] + we[1]*we[1] + we[2]*we[2]), 1e-8f);
    if (step_idx <= 18) {
        casimir_norm[b] = w_norm;
    } else {
        float beta_cas = 0.035f * alpha_trop;
        float c_n = (1.0f - beta_cas) * casimir_norm[b] + beta_cas * w_norm;
        casimir_norm[b] = c_n;
        float ratio = c_n / w_norm;
        for (int k = 0; k < 3; ++k) we[k] *= ratio;
    }
    for (int k = 0; k < 3; ++k) omega_est[i3 + k] = we[k];

    // 5. Tropical shift on R^3 & LTV-LQR thruster/wheel commands
    float k_p = 0.28f * alpha_trop;
    float pe[3];
    for (int k = 0; k < 3; ++k) {
        pe[k] = p_est[i3 + k] + k_p * (pos_meas[i3 + k] - p_est[i3 + k]);
        p_est[i3 + k] = pe[k];
    }

    float vx = vel_cur[i3], vy = vel_cur[i3+1], vz = vel_cur[i3+2];
    float acw[3] = {
        3.0f * n_orb * n_orb * pe[0] + 2.0f * n_orb * vy,
        -2.0f * n_orb * vx,
        -n_orb * n_orb * pe[2]
    };

    for (int k = 0; k < 3; ++k) {
        float ep = pe[k] - pos_des[i3 + k];
        float f_cmd = mass * (-0.25f * ep - 1.05f * vel_cur[i3 + k] - acw[k]);
        out_force[i3 + k] = fminf(fmaxf(f_cmd, -15.0f), 15.0f);
    }

    float qc[4] = {q_cur[i4], q_cur[i4+1], q_cur[i4+2], q_cur[i4+3]};
    float q_new_conj[4] = {q_new[0], -q_new[1], -q_new[2], -q_new[3]};
    float q_err[4];
    quat_mul_dev(q_new_conj, qc, q_err);
    if (q_err[0] < 0.0f) {
        for (int k = 0; k < 4; ++k) q_err[k] = -q_err[k];
    }
    float inv_qe0 = 2.0f / fmaxf(q_err[0], 0.25f);
    float J_diag[3] = {28.0f, 34.0f, 24.0f};
    float wc[3] = {omega_cur[i3], omega_cur[i3+1], omega_cur[i3+2]};
    float cor[3] = {
        wc[1] * (J_diag[2] * wc[2]) - wc[2] * (J_diag[1] * wc[1]),
        wc[2] * (J_diag[0] * wc[0]) - wc[0] * (J_diag[2] * wc[2]),
        wc[0] * (J_diag[1] * wc[1]) - wc[1] * (J_diag[0] * wc[0])
    };

    for (int k = 0; k < 3; ++k) {
        float er = q_err[k + 1] * inv_qe0;
        float ew = wc[k] - we[k];
        float tau_cmd = -5.20f * er - 5.60f * ew + cor[k];
        out_torque[i3 + k] = fminf(fmaxf(tau_cmd, -2.5f), 2.5f);
    }
}

std::vector<torch::Tensor> f2_glare_purity_cuda(torch::Tensor img) {
    int B = img.size(0);
    int H = img.size(1);
    int W = img.size(2);
    auto opts = img.options();
    auto out_purity = torch::zeros({B}, opts);
    auto out_sat = torch::zeros({B}, opts);

    f2_glare_purity_kernel<<<B, 256>>>(
        img.data_ptr<float>(),
        out_purity.data_ptr<float>(),
        out_sat.data_ptr<float>(),
        B, H, W
    );
    return {out_purity, out_sat};
}

std::vector<torch::Tensor> fused_rpo_step_cuda(
    torch::Tensor pos_meas, torch::Tensor q_meas,
    torch::Tensor purity, torch::Tensor sat,
    torch::Tensor pos_cur, torch::Tensor vel_cur,
    torch::Tensor q_cur, torch::Tensor omega_cur,
    torch::Tensor pos_des,
    torch::Tensor p_est, torch::Tensor q_est, torch::Tensor omega_est,
    torch::Tensor casimir_norm,
    double dt, double mass, double n_orb, int step_idx
) {
    int B = pos_meas.size(0);
    auto opts = pos_meas.options();
    auto out_force = torch::zeros({B, 3}, opts);
    auto out_torque = torch::zeros({B, 3}, opts);

    int threads = 128;
    int blocks = (B + threads - 1) / threads;
    fused_tropical_riemannian_rpo_step_kernel<<<blocks, threads>>>(
        pos_meas.data_ptr<float>(), q_meas.data_ptr<float>(),
        purity.data_ptr<float>(), sat.data_ptr<float>(),
        pos_cur.data_ptr<float>(), vel_cur.data_ptr<float>(),
        q_cur.data_ptr<float>(), omega_cur.data_ptr<float>(),
        pos_des.data_ptr<float>(),
        p_est.data_ptr<float>(), q_est.data_ptr<float>(), omega_est.data_ptr<float>(),
        casimir_norm.data_ptr<float>(),
        out_force.data_ptr<float>(), out_torque.data_ptr<float>(),
        static_cast<float>(dt), static_cast<float>(mass),
        static_cast<float>(n_orb), step_idx, B
    );
    return {out_force, out_torque};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("f2_glare_purity", &f2_glare_purity_cuda, "Layer 0 F2 Glare & Shadow Edge Purity (CUDA)");
    m.def("fused_rpo_step", &fused_rpo_step_cuda, "Layers 1-3 Fused Tropical-Casimir Riemannian RPO Step (CUDA)");
}
