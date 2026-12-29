#pragma once
// DouApex C++17 极速深度学习推理引擎
// 支持:
// 1. Conv1D + BatchNorm1D 无损融合推理 + Shared Prefix Conv1 优化（39 个公共状态通道仅卷积 1 次！）
// 2. #ifdef _BOTZONE_ONLINE 自动使用 Botzone 内置 Eigen/Dense SIMD GEMM；离线环境零依赖纯 C++ 展开 GEMM
// 3. 完整支持 3 x ResnetCardNet (含双头 WP+ADP 融合) + BotzoneBidNet + BeliefNet
// 4. IEEE 754 FP16 查表极速解码（总权重文件仅 ~23 MB，加载耗时 < 50ms）

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "rules.hpp"
#include "ftt_engine.hpp"
#include "open_value_engine.hpp"

#ifdef _BOTZONE_ONLINE
#include <Eigen/Dense>
#define DOU_USE_EIGEN 1
#else
#define DOU_USE_EIGEN 0
#endif

namespace ddz {

// 预计算 IEEE 754 FP16 -> FP32 查表 (65536 项, 256KB)
inline const float* fp16_lut() {
    static float lut[65536];
    static bool inited = false;
    if (!inited) {
        for (uint32_t h = 0; h < 65536; ++h) {
            uint32_t sign = (h & 0x8000u) << 16;
            uint32_t exp = (h >> 10) & 0x1Fu;
            uint32_t mant = h & 0x03FFu;
            uint32_t f_bits = 0;
            if (exp == 0) {
                if (mant == 0) {
                    f_bits = sign;
                } else {
                    exp = 1;
                    while ((mant & 0x0400u) == 0) {
                        mant <<= 1;
                        exp--;
                    }
                    mant &= 0x03FFu;
                    f_bits = sign | ((exp + 112) << 23) | (mant << 13);
                }
            } else if (exp == 31) {
                f_bits = sign | 0x7F800000u | (mant << 13);
            } else {
                f_bits = sign | ((exp + 112) << 23) | (mant << 13);
            }
            float val;
            std::memcpy(&val, &f_bits, 4);
            lut[h] = val;
        }
        inited = true;
    }
    return lut;
}

inline void read_tensor(std::ifstream& in, std::vector<float>& dst, size_t count, bool is_fp16) {
    dst.resize(count);
    if (is_fp16) {
        std::vector<uint16_t> tmp(count);
        in.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(count * 2));
        const float* lut = fp16_lut();
        for (size_t i = 0; i < count; ++i) dst[i] = lut[tmp[i]];
    } else {
        in.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(count * 4));
    }
}

struct Conv1DLayer {
    int out_c = 0, in_c = 0, k = 0, stride = 1, pad = 0;
    std::vector<float> w; // (out_c, in_c * k) 行优先存储
    std::vector<float> b; // (out_c,)

    void load(std::ifstream& in, bool is_fp16) {
        int meta[5];
        in.read(reinterpret_cast<char*>(meta), sizeof(meta));
        out_c = meta[0]; in_c = meta[1]; k = meta[2]; stride = meta[3]; pad = meta[4];
        read_tensor(in, w, static_cast<size_t>(out_c) * in_c * k, is_fp16);
        read_tensor(in, b, static_cast<size_t>(out_c), false);
    }
};

struct LinearLayer {
    int out_f = 0, in_f = 0;
    std::vector<float> w; // (out_f, in_f) 行优先
    std::vector<float> b; // (out_f,)

    void load(std::ifstream& in, bool is_fp16) {
        int meta[2];
        in.read(reinterpret_cast<char*>(meta), sizeof(meta));
        out_f = meta[0]; in_f = meta[1];
        read_tensor(in, w, static_cast<size_t>(out_f) * in_f, is_fp16);
        read_tensor(in, b, static_cast<size_t>(out_f), false);
    }
};

struct ResBlock1D {
    Conv1DLayer conv1;
    Conv1DLayer conv2;
    bool has_sc = false;
    Conv1DLayer sc;

    void load(std::ifstream& in, bool is_fp16) {
        conv1.load(in, is_fp16);
        conv2.load(in, is_fp16);
        int flag = 0;
        in.read(reinterpret_cast<char*>(&flag), sizeof(flag));
        has_sc = (flag != 0);
        if (has_sc) sc.load(in, is_fp16);
    }
};

// =========================================================================
// 核心矩阵乘法与 1D 卷积算子（Eigen SIMD 或手写 4 路展开）
// =========================================================================

// Y(M, N) = X(M, K) * W^T(K, N) + b(N)
// 其中 X 是行优先 (M, K)，W 是行优先 (N, K)，Y 是行优先 (M, N)
inline void gemm_nt_bias(const float* X, const float* W, const float* b, float* Y, int M, int K, int N) {
    ftt_gemm_nt(X, W, Y, M, K, N);
    for (int m = 0; m < M; ++m) {
        float* y_row = Y + static_cast<size_t>(m) * N;
        for (int n = 0; n < N; ++n) y_row[n] += b[n];
    }
}

// 批量 Conv1D: 输入 X 布局为 (B, in_c, L_in)，输出 Y 布局为 (B, out_c, L_out)
// 通过 im2col 将单个 batch 或全部 batch 转为 GEMM：
// col 布局为 (B * L_out, in_c * k)，则 out_tmp = col * W^T + b -> (B * L_out, out_c)，再转置回 (B, out_c, L_out)
inline void conv1d_batch(
    const Conv1DLayer& layer,
    const float* X,
    int B,
    int L_in,
    std::vector<float>& Y_out,
    std::vector<float>& col_buf,
    std::vector<float>& tmp_out
) {
    const int L_out = (L_in + 2 * layer.pad - layer.k) / layer.stride + 1;
    const int K_dim = layer.in_c * layer.k;
    const int M = B * L_out;
    col_buf.resize(static_cast<size_t>(M) * K_dim);
    tmp_out.resize(static_cast<size_t>(M) * layer.out_c);
    Y_out.resize(static_cast<size_t>(B) * layer.out_c * L_out);

    // 构建 im2col 矩阵: 对每个 (b, lo) 收集 in_c * k 个值
    for (int b = 0; b < B; ++b) {
        const float* xb = X + static_cast<size_t>(b) * layer.in_c * L_in;
        for (int lo = 0; lo < L_out; ++lo) {
            float* col_row = col_buf.data() + static_cast<size_t>(b * L_out + lo) * K_dim;
            int base_in = lo * layer.stride - layer.pad;
            for (int ic = 0; ic < layer.in_c; ++ic) {
                const float* xic = xb + static_cast<size_t>(ic) * L_in;
                float* dst = col_row + ic * layer.k;
                for (int ki = 0; ki < layer.k; ++ki) {
                    int pos = base_in + ki;
                    dst[ki] = (pos >= 0 && pos < L_in) ? xic[pos] : 0.0f;
                }
            }
        }
    }

    gemm_nt_bias(col_buf.data(), layer.w.data(), layer.b.data(), tmp_out.data(), M, K_dim, layer.out_c);

    // 转置 (B, L_out, out_c) -> (B, out_c, L_out)
    for (int b = 0; b < B; ++b) {
        float* yb = Y_out.data() + static_cast<size_t>(b) * layer.out_c * L_out;
        const float* tb = tmp_out.data() + static_cast<size_t>(b * L_out) * layer.out_c;
        for (int lo = 0; lo < L_out; ++lo) {
            const float* trow = tb + static_cast<size_t>(lo) * layer.out_c;
            for (int oc = 0; oc < layer.out_c; ++oc) {
                yb[static_cast<size_t>(oc) * L_out + lo] = trow[oc];
            }
        }
    }
}

inline void relu_inplace(std::vector<float>& v) {
    for (float& x : v) if (x < 0.0f) x = 0.0f;
}

inline void leaky_relu_inplace(std::vector<float>& v, float slope = 0.01f) {
    for (float& x : v) if (x < 0.0f) x *= slope;
}

inline float gelu_scalar(float x) {
    // 精确 erf GELU (与 PyTorch F.gelu 默认完全一致)
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
}

inline float mish_scalar(float x) {
    float sp = (x > 20.0f) ? x : std::log1p(std::exp(x));
    return x * std::tanh(sp);
}

inline void mish_inplace(std::vector<float>& v) {
    for (float& x : v) x = mish_scalar(x);
}

inline float sigmoid_scalar(float x) {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = std::exp(x);
        return e / (1.0f + e);
    }
}

inline float logit_scalar(float p) {
    if (p < 1e-4f) p = 1e-4f;
    if (p > 1.0f - 1e-4f) p = 1.0f - 1e-4f;
    return std::log(p / (1.0f - p));
}

inline void counts_to_54(const uint8_t cnts[15], float out[54]);

// =========================================================================
// 三个网络定义: ResnetCardModel / BidModel / BeliefModel
// =========================================================================

struct ResnetCardModel {
    Conv1DLayer conv1;
    ResBlock1D blocks[6]; // layer1(0,1), layer2(2,3), layer3(4,5)
    LinearLayer linear1, linear2, linear3, linear4;
    bool has_wp = false;
    float wp_alpha = 0.0f;
    LinearLayer wp_head;

    void load(std::ifstream& in, bool is_fp16) {
        conv1.load(in, is_fp16);
        for (int i = 0; i < 6; ++i) blocks[i].load(in, is_fp16);
        linear1.load(in, is_fp16);
        linear2.load(in, is_fp16);
        linear3.load(in, is_fp16);
        linear4.load(in, false);
        int hw = 0;
        in.read(reinterpret_cast<char*>(&hw), sizeof(hw));
        in.read(reinterpret_cast<char*>(&wp_alpha), sizeof(wp_alpha));
        has_wp = (hw != 0);
        if (has_wp) wp_head.load(in, false);
    }

    // 高效批量前向：
    // z_base: (39, 54) 公共状态特征 (对应 Python z[:, 1:40, :])
    // actions_54: (B, 54) B 个候选动作编码 (对应 Python z[:, 0, :])
    // x_base: (15,) 角色固定特征
    // 输出: out_score (融合得分), out_wp (校准后胜率概率 [0,1])
    void forward_batch(
        const float* z_base39,
        const float* actions_54,
        const float* x_base15,
        int B,
        std::vector<float>& out_score,
        std::vector<float>& out_wp,
        float alpha_override = -1.0f,
        float adp_temp = 8.0f
    ) const {
        // Shared Prefix Conv1 优化：对公共的 39 通道 (ic = 1..39) 仅卷积 1 次，得到 base_c1(80, 27)！
        const int L1 = 27;
        float base_c1[80 * 27];
        for (int oc = 0; oc < 80; ++oc) {
            const float* w_oc = conv1.w.data() + static_cast<size_t>(oc) * (40 * 3);
            float bias = conv1.b[oc];
            for (int lo = 0; lo < L1; ++lo) {
                int base_in = lo * 2 - 1;
                float acc = bias;
                for (int ic = 1; ic < 40; ++ic) {
                    const float* xic = z_base39 + static_cast<size_t>(ic - 1) * 54;
                    const float* w_ic = w_oc + ic * 3;
                    if (base_in >= 0) acc += xic[base_in] * w_ic[0];
                    acc += xic[base_in + 1] * w_ic[1];
                    if (base_in + 2 < 54) acc += xic[base_in + 2] * w_ic[2];
                }
                base_c1[oc * L1 + lo] = acc;
            }
        }

        // 加上每个动作独有的 ic=0 通道并 ReLU，得到 h(B, 80, 27)
        std::vector<float> h(static_cast<size_t>(B) * 80 * L1);
        for (int b = 0; b < B; ++b) {
            const float* act = actions_54 + static_cast<size_t>(b) * 54;
            float* hb = h.data() + static_cast<size_t>(b) * 80 * L1;
            for (int oc = 0; oc < 80; ++oc) {
                const float* w0 = conv1.w.data() + static_cast<size_t>(oc) * (40 * 3);
                const float* bc_row = base_c1 + oc * L1;
                float* dst = hb + oc * L1;
                for (int lo = 0; lo < L1; ++lo) {
                    int base_in = lo * 2 - 1;
                    float acc = bc_row[lo];
                    if (base_in >= 0) acc += act[base_in] * w0[0];
                    acc += act[base_in + 1] * w0[1];
                    if (base_in + 2 < 54) acc += act[base_in + 2] * w0[2];
                    dst[lo] = acc > 0.0f ? acc : 0.0f;
                }
            }
        }

        std::vector<float> buf1, buf2, sc_buf, col_buf, tmp_out;
        int cur_L = 27;
        const int next_L[6] = {14, 14, 7, 7, 4, 4};

        for (int bi = 0; bi < 6; ++bi) {
            const ResBlock1D& blk = blocks[bi];
            conv1d_batch(blk.conv1, h.data(), B, cur_L, buf1, col_buf, tmp_out);
            relu_inplace(buf1);
            conv1d_batch(blk.conv2, buf1.data(), B, next_L[bi], buf2, col_buf, tmp_out);
            if (blk.has_sc) {
                conv1d_batch(blk.sc, h.data(), B, cur_L, sc_buf, col_buf, tmp_out);
                for (size_t i = 0; i < buf2.size(); ++i) {
                    float v = buf2[i] + sc_buf[i];
                    buf2[i] = v > 0.0f ? v : 0.0f;
                }
            } else {
                for (size_t i = 0; i < buf2.size(); ++i) {
                    float v = buf2[i] + h[i];
                    buf2[i] = v > 0.0f ? v : 0.0f;
                }
            }
            h.swap(buf2);
            cur_L = next_L[bi];
        }

        // 拼接 [x, x, x, x, h_flat] -> (B, 1340)
        const int feat_dim = 320 * 4;
        const int fc_in_dim = feat_dim + 60;
        std::vector<float> fc_in(static_cast<size_t>(B) * fc_in_dim);
        for (int b = 0; b < B; ++b) {
            float* dst = fc_in.data() + static_cast<size_t>(b) * fc_in_dim;
            for (int rep = 0; rep < 4; ++rep) {
                std::memcpy(dst + rep * 15, x_base15, 15 * sizeof(float));
            }
            std::memcpy(dst + 60, h.data() + static_cast<size_t>(b) * feat_dim, feat_dim * sizeof(float));
        }

        std::vector<float> f1(static_cast<size_t>(B) * 1024);
        gemm_nt_bias(fc_in.data(), linear1.w.data(), linear1.b.data(), f1.data(), B, fc_in_dim, 1024);
        leaky_relu_inplace(f1, 0.01f);

        std::vector<float> f2(static_cast<size_t>(B) * 512);
        gemm_nt_bias(f1.data(), linear2.w.data(), linear2.b.data(), f2.data(), B, 1024, 512);
        leaky_relu_inplace(f2, 0.01f);

        std::vector<float> f3(static_cast<size_t>(B) * 256);
        gemm_nt_bias(f2.data(), linear3.w.data(), linear3.b.data(), f3.data(), B, 512, 256);
        leaky_relu_inplace(f3, 0.01f);

        std::vector<float> adp(static_cast<size_t>(B));
        gemm_nt_bias(f3.data(), linear4.w.data(), linear4.b.data(), adp.data(), B, 256, 1);
        leaky_relu_inplace(adp, 0.01f);

        out_score.resize(B);
        out_wp.resize(B);

        if (has_wp) {
            std::vector<float> wp_logit(static_cast<size_t>(B));
            gemm_nt_bias(f3.data(), wp_head.w.data(), wp_head.b.data(), wp_logit.data(), B, 256, 1);
            float eff_a = (alpha_override >= 0.0f) ? alpha_override : wp_alpha;
            for (int b = 0; b < B; ++b) {
                float wp = sigmoid_scalar(wp_logit[b]);
                float adp_p = sigmoid_scalar(adp[b] * adp_temp);
                out_wp[b] = wp;
                out_score[b] = eff_a * wp + (1.0f - eff_a) * adp_p;
            }
        } else {
            for (int b = 0; b < B; ++b) {
                out_score[b] = adp[b];
                // 标定到严格 [0, 1] 胜率空间 (adp ∈ [-0.28, 0.30] -> adp * 10 ∈ [-2.8, 3.0] -> sigmoid ∈ [0.06, 0.95])
                out_wp[b] = sigmoid_scalar(adp[b] * 10.0f);
            }
        }
    }
};

struct SEResBlock1D {
    Conv1DLayer conv1;
    Conv1DLayer conv2;
    LinearLayer se_fc0;
    LinearLayer se_fc2;
    bool has_sc = false;
    Conv1DLayer sc;

    void load(std::ifstream& in, bool is_fp16) {
        conv1.load(in, is_fp16);
        conv2.load(in, is_fp16);
        se_fc0.load(in, false);
        se_fc2.load(in, false);
        int flag = 0;
        in.read(reinterpret_cast<char*>(&flag), sizeof(flag));
        has_sc = (flag != 0);
        if (has_sc) sc.load(in, is_fp16);
    }
};

struct AlphaDouSeatBidNet {
    SEResBlock1D blocks[9]; // layer1(0..2), layer2(3..5), layer3(6..8)
    LinearLayer linear1, linear2, linear3, linear4;

    void load(std::ifstream& in, bool is_fp16) {
        for (int i = 0; i < 9; ++i) blocks[i].load(in, is_fp16);
        linear1.load(in, is_fp16);
        linear2.load(in, is_fp16);
        linear3.load(in, is_fp16);
        linear4.load(in, false);
    }

    // 批量评估 B 个合法叫分动作，z_in 布局为 (B, 5, 54)，输出 out_adp(B) 与 out_wp(B)
    void forward_batch(const float* z_in, int B, std::vector<float>& out_adp, std::vector<float>& out_wp) const {
        std::vector<float> h(z_in, z_in + static_cast<size_t>(B) * 5 * 54);
        std::vector<float> buf1, buf2, sc_buf, col_buf, tmp_out;
        int cur_L = 54;
        const int next_L[9] = {27, 27, 27, 14, 14, 14, 7, 7, 7};

        for (int bi = 0; bi < 9; ++bi) {
            const SEResBlock1D& blk = blocks[bi];
            const int nL = next_L[bi];
            const int C = blk.conv2.out_c;
            conv1d_batch(blk.conv1, h.data(), B, cur_L, buf1, col_buf, tmp_out);
            mish_inplace(buf1);
            conv1d_batch(blk.conv2, buf1.data(), B, nL, buf2, col_buf, tmp_out);

            // Squeeze-and-Excitation (AdaptiveAvgPool1d -> fc0 -> ReLU -> fc2 -> Sigmoid)
            std::vector<float> pool(static_cast<size_t>(B) * C);
            for (int b = 0; b < B; ++b) {
                const float* bb = buf2.data() + static_cast<size_t>(b) * C * nL;
                for (int c = 0; c < C; ++c) {
                    float s = 0.0f;
                    const float* row = bb + static_cast<size_t>(c) * nL;
                    for (int l = 0; l < nL; ++l) s += row[l];
                    pool[static_cast<size_t>(b) * C + c] = s / static_cast<float>(nL);
                }
            }
            const int C_mid = blk.se_fc0.out_f;
            std::vector<float> se1(static_cast<size_t>(B) * C_mid), se2(static_cast<size_t>(B) * C);
            gemm_nt_bias(pool.data(), blk.se_fc0.w.data(), blk.se_fc0.b.data(), se1.data(), B, C, C_mid);
            relu_inplace(se1);
            gemm_nt_bias(se1.data(), blk.se_fc2.w.data(), blk.se_fc2.b.data(), se2.data(), B, C_mid, C);
            for (int b = 0; b < B; ++b) {
                float* bb = buf2.data() + static_cast<size_t>(b) * C * nL;
                for (int c = 0; c < C; ++c) {
                    float scale = sigmoid_scalar(se2[static_cast<size_t>(b) * C + c]);
                    float* row = bb + static_cast<size_t>(c) * nL;
                    for (int l = 0; l < nL; ++l) row[l] *= scale;
                }
            }

            if (blk.has_sc) {
                conv1d_batch(blk.sc, h.data(), B, cur_L, sc_buf, col_buf, tmp_out);
                for (size_t i = 0; i < buf2.size(); ++i) buf2[i] = mish_scalar(buf2[i] + sc_buf[i]);
            } else {
                for (size_t i = 0; i < buf2.size(); ++i) buf2[i] = mish_scalar(buf2[i] + h[i]);
            }
            h.swap(buf2);
            cur_L = nL;
        }

        // flatten (B, 20 * 7 = 140) -> linear1(256) -> linear2(256) -> linear3(128) -> linear4(3)
        std::vector<float> f1(static_cast<size_t>(B) * 256), f2(static_cast<size_t>(B) * 256);
        std::vector<float> f3(static_cast<size_t>(B) * 128), f4(static_cast<size_t>(B) * 3);
        gemm_nt_bias(h.data(), linear1.w.data(), linear1.b.data(), f1.data(), B, 140, 256);
        leaky_relu_inplace(f1, 0.01f);
        gemm_nt_bias(f1.data(), linear2.w.data(), linear2.b.data(), f2.data(), B, 256, 256);
        leaky_relu_inplace(f2, 0.01f);
        gemm_nt_bias(f2.data(), linear3.w.data(), linear3.b.data(), f3.data(), B, 256, 128);
        leaky_relu_inplace(f3, 0.01f);
        gemm_nt_bias(f3.data(), linear4.w.data(), linear4.b.data(), f4.data(), B, 128, 3);

        out_adp.resize(B);
        out_wp.resize(B);
        for (int b = 0; b < B; ++b) {
            float wr = f4[b * 3 + 0];
            float win = f4[b * 3 + 1];
            float lose = f4[b * 3 + 2];
            float wp = (std::tanh(wr) + 1.0f) * 0.5f;
            out_wp[b] = wp;
            out_adp[b] = wp * win + (1.0f - wp) * lose;
        }
    }
};

struct BidModel {
    bool loaded = false;
    int bid_ver = 0; // 1=BidV1(92MLP), 2=BidV2(Conv+167MLP), 3=AD+SL 异构双雄融合!
    // v2/v3 Conv1D 视觉主干 (SLBidNet 同构)
    Conv1DLayer conv1;
    LinearLayer dense1, dense2, dense3, dense4, dense5;
    // v1/v2 公共残差策略头 (v1: in_f=92; v2: in_f=167)
    LinearLayer in_proj, res1_a, res1_b, res2_a, res2_b, head_elo, head_wp;
    // v3 AlphaDou 3 座位 SE-ResNet + 异构融合参数
    AlphaDouSeatBidNet ad_seat[3];
    float fusion_bias0 = 0.045f;
    float fusion_w_sl = 0.50f;
    float sl_th[3] = {-0.05f, 0.15f, 0.40f};

    void load(std::ifstream& in, bool is_fp16 = true) {
        int present = 0;
        in.read(reinterpret_cast<char*>(&present), sizeof(present));
        bid_ver = present;
        loaded = (present != 0);
        if (!loaded) return;
        if (bid_ver == 2 || bid_ver == 3) {
            conv1.load(in, false);
            dense1.load(in, is_fp16);
            dense2.load(in, is_fp16);
            dense3.load(in, is_fp16);
            dense4.load(in, is_fp16);
            dense5.load(in, false);
        }
        if (bid_ver == 1 || bid_ver == 2) {
            in_proj.load(in, false);
            res1_a.load(in, false);
            res1_b.load(in, false);
            res2_a.load(in, false);
            res2_b.load(in, false);
            head_elo.load(in, false);
            head_wp.load(in, false);
        } else if (bid_ver == 3) {
            for (int s = 0; s < 3; ++s) ad_seat[s].load(in, false);
            float fparams[5];
            in.read(reinterpret_cast<char*>(fparams), sizeof(fparams));
            fusion_bias0 = fparams[0];
            fusion_w_sl = fparams[1];
            sl_th[0] = fparams[2];
            sl_th[1] = fparams[3];
            sl_th[2] = fparams[4];
        }
    }

    void forward_head(const float* head_in, int in_dim, float elo_q[4], float wp_probs[2]) const {
        const int H = in_proj.out_f;
        std::vector<float> h(H), t1(H), t2(H);
        gemm_nt_bias(head_in, in_proj.w.data(), in_proj.b.data(), h.data(), 1, in_dim, H);
        for (float& v : h) v = gelu_scalar(v);

        gemm_nt_bias(h.data(), res1_a.w.data(), res1_a.b.data(), t1.data(), 1, H, H);
        for (float& v : t1) v = gelu_scalar(v);
        gemm_nt_bias(t1.data(), res1_b.w.data(), res1_b.b.data(), t2.data(), 1, H, H);
        for (int i = 0; i < H; ++i) h[i] += gelu_scalar(t2[i]);

        gemm_nt_bias(h.data(), res2_a.w.data(), res2_a.b.data(), t1.data(), 1, H, H);
        for (float& v : t1) v = gelu_scalar(v);
        gemm_nt_bias(t1.data(), res2_b.w.data(), res2_b.b.data(), t2.data(), 1, H, H);
        for (int i = 0; i < H; ++i) h[i] += gelu_scalar(t2[i]);

        gemm_nt_bias(h.data(), head_elo.w.data(), head_elo.b.data(), elo_q, 1, H, 4);
        float wp_logits[2];
        gemm_nt_bias(h.data(), head_wp.w.data(), head_wp.b.data(), wp_logits, 1, H, 2);
        wp_probs[0] = sigmoid_scalar(wp_logits[0]);
        wp_probs[1] = sigmoid_scalar(wp_logits[1]);
    }

    float eval_sl_backbone(const uint8_t hand_cnt[15], std::vector<float>& out_h128) const {
        float xi60[60];
        for (int k = 0; k < 4; ++k) {
            for (int r = 0; r < 15; ++r) {
                xi60[k * 15 + r] = (hand_cnt[r] > k) ? 1.0f : 0.0f;
            }
        }
        float c_in[1020];
        for (int oc = 0; oc < 16; ++oc) {
            const float* w_oc = conv1.w.data() + oc * 3;
            float bias = conv1.b[oc];
            float* dst = c_in + oc * 60;
            for (int pos = 0; pos < 60; ++pos) {
                float acc = bias;
                if (pos > 0) acc += xi60[pos - 1] * w_oc[0];
                acc += xi60[pos] * w_oc[1];
                if (pos + 1 < 60) acc += xi60[pos + 1] * w_oc[2];
                dst[pos] = (acc >= 0.0f) ? acc : (acc * 0.01f);
            }
        }
        std::memcpy(c_in + 960, xi60, 60 * sizeof(float));

        std::vector<float> d1(1024), d2(512), d3(256);
        out_h128.resize(128);
        gemm_nt_bias(c_in, dense1.w.data(), dense1.b.data(), d1.data(), 1, 1020, 1024);
        leaky_relu_inplace(d1, 0.01f);
        gemm_nt_bias(d1.data(), dense2.w.data(), dense2.b.data(), d2.data(), 1, 1024, 512);
        leaky_relu_inplace(d2, 0.01f);
        gemm_nt_bias(d2.data(), dense3.w.data(), dense3.b.data(), d3.data(), 1, 512, 256);
        leaky_relu_inplace(d3, 0.01f);
        gemm_nt_bias(d3.data(), dense4.w.data(), dense4.b.data(), out_h128.data(), 1, 256, 128);
        leaky_relu_inplace(out_h128, 0.01f);
        float val1 = 0.0f;
        gemm_nt_bias(out_h128.data(), dense5.w.data(), dense5.b.data(), &val1, 1, 128, 1);
        return val1;
    }

    void forward(
        const uint8_t hand_cnt[15],
        int seat,
        const std::vector<int>& bid_hist,
        const std::vector<int>& legal_bids,
        const float feat92[92],
        float elo_q[4],
        float wp_probs[2]
    ) const {
        if (bid_ver == 1) {
            forward_head(feat92, 92, elo_q, wp_probs);
            return;
        }
        std::vector<float> h128;
        float sl_val = eval_sl_backbone(hand_cnt, h128);
        if (bid_ver == 2) {
            float inp167[167];
            std::memcpy(inp167, h128.data(), 128 * sizeof(float));
            inp167[128] = sl_val;
            std::memcpy(inp167 + 129, feat92 + 54, 38 * sizeof(float));
            forward_head(inp167, 167, elo_q, wp_probs);
            return;
        }
        // bid_ver == 3: AlphaDou 3 座位 SE-ResNet + SLBidNet 异构双雄融合 (7,200 局验证双线稳赢!)
        for (int b = 0; b < 4; ++b) elo_q[b] = -1e9f;
        wp_probs[0] = 0.5f;
        wp_probs[1] = 0.5f;
        float hc54[54];
        counts_to_54(hand_cnt, hc54);
        float binfo[3] = {-1.0f, -1.0f, -1.0f};
        for (size_t j = 0; j < bid_hist.size() && j < 3; ++j) binfo[j] = static_cast<float>(bid_hist[j]);

        const int B = static_cast<int>(legal_bids.size());
        std::vector<float> z_in(static_cast<size_t>(B) * 5 * 54);
        for (int i = 0; i < B; ++i) {
            float* zb = z_in.data() + static_cast<size_t>(i) * 5 * 54;
            float act = static_cast<float>(legal_bids[i]);
            for (int k = 0; k < 54; ++k) zb[0 * 54 + k] = act;
            std::memcpy(zb + 1 * 54, hc54, 54 * sizeof(float));
            for (int c = 0; c < 3; ++c) {
                for (int k = 0; k < 54; ++k) zb[(2 + c) * 54 + k] = binfo[c];
            }
        }
        std::vector<float> adp_out, wp_out;
        ad_seat[seat].forward_batch(z_in.data(), B, adp_out, wp_out);
        for (int i = 0; i < B; ++i) {
            int act = legal_bids[i];
            float qv = adp_out[i];
            if (act == 0) {
                qv += fusion_bias0;
                wp_probs[1] = wp_out[i];
            } else {
                qv += fusion_w_sl * 0.10f * (sl_val - sl_th[act - 1]);
                wp_probs[0] = std::max(wp_probs[0], wp_out[i]);
            }
            elo_q[act] = qv;
        }
    }
};

struct BeliefModel {
    bool loaded = false;
    LinearLayer fc1, fc2, fc3, fc4;

    void load(std::ifstream& in) {
        int present = 0;
        in.read(reinterpret_cast<char*>(&present), sizeof(present));
        loaded = (present != 0);
        if (!loaded) return;
        fc1.load(in, false);
        fc2.load(in, false);
        fc3.load(in, false);
        fc4.load(in, false);
    }

    void forward(const float feat408[408], float probs15[15]) const {
        const int H = fc1.out_f;
        std::vector<float> h(H), t(H), h3(128);
        gemm_nt_bias(feat408, fc1.w.data(), fc1.b.data(), h.data(), 1, 408, H);
        relu_inplace(h);
        gemm_nt_bias(h.data(), fc2.w.data(), fc2.b.data(), t.data(), 1, H, H);
        for (int i = 0; i < H; ++i) h[i] += (t[i] > 0.0f ? t[i] : 0.0f);
        gemm_nt_bias(h.data(), fc3.w.data(), fc3.b.data(), h3.data(), 1, H, 128);
        relu_inplace(h3);
        float logits[15];
        gemm_nt_bias(h3.data(), fc4.w.data(), fc4.b.data(), logits, 1, 128, 15);
        for (int r = 0; r < 15; ++r) probs15[r] = sigmoid_scalar(logits[r]);
    }
};

struct DouApexWeights {
    ResnetCardModel card[3];   // 主模型 A: 0=landlord, 1=landlord_down, 2=landlord_up
    BidModel bid;
    BeliefModel belief;

    // v2/v3 扩展: 通用多模型异构集成 (支持双模型或三模型: WP-ResNet + VRPO-v2 + VRPO-r1)
    float ens_w_a = 1.0f;
    std::vector<float> extra_w;
    std::vector<std::array<ResnetCardModel, 3>> extra_cards;

    // v2/v3 扩展: 去偏置标定蒙特卡洛底牌叫分参数 (Debiased MC Auction)
    bool has_mc_cal = false;
    float mc_c0 = 0.0f, mc_cbid = 1.0f, mc_cmcwp = 0.0f, mc_cmcsc = 0.0f;
    float mc_gamma = 0.0f, mc_delta0 = 0.0f;
    int mc_num = 12;

    // v4 扩展: 参数化炸弹态势门控与 ADP 温度 (零硬编码，向下兼容 v1/v2 默认值)
    float adp_temp = 8.0f;
    float alpha_no_bomb = 0.12f;
    float alpha_bomb_ll = 0.35f;
    float alpha_bomb_fm = 0.30f;

    // v5 扩展: 跨代异构双脑 Field-Time Transformer (FTT-L6, MIT ysyms/HyperDou)
    bool has_ftt = false;
    FTTActorEngine ftt_actor;
    int ftt_rule_mode = 0;     // 0=PurePlay ZeroOOD, 1=Bid123 ZeroOOD
    float ftt_beta = 0.014f;   // 有界概率融合权重: S = Q_ResNet + ftt_beta * P_FTT
    float ftt_temp = 1.0f;     // FTT softmax 温度
    int ftt_top_k = 4;         // ResNet Top-K 精确多微步链式展开数

    // v5 可选扩展: 开局纯胜率网络 OpeningValueNetV6 (2.27 MB BF16) Botzone 胜率制三雄叫分
    bool has_open_val = false;
    OpeningValueEngine open_val;
    float open_w = 0.0f;
    float open_s2_gain = 0.0f;
    int open_particles = 32;

    bool load_from_file(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in.is_open()) return false;
        char magic[8];
        in.read(magic, 8);
        if (std::memcmp(magic, "DOUAPEX1", 8) != 0) return false;
        uint32_t ver = 0, flags = 0;
        in.read(reinterpret_cast<char*>(&ver), 4);
        in.read(reinterpret_cast<char*>(&flags), 4);
        bool is_fp16 = (flags & 1u) != 0;
        for (int i = 0; i < 3; ++i) card[i].load(in, is_fp16);
        bid.load(in, is_fp16);
        belief.load(in);
        ens_w_a = 1.0f;
        extra_w.clear();
        extra_cards.clear();
        has_mc_cal = false;
        adp_temp = 8.0f;
        alpha_no_bomb = 0.12f;
        alpha_bomb_ll = 0.35f;
        alpha_bomb_fm = 0.30f;
        has_ftt = false;
        ftt_rule_mode = 0;
        ftt_beta = 0.014f;
        ftt_temp = 1.0f;
        ftt_top_k = 4;
        has_open_val = false;
        open_w = 0.0f;
        open_s2_gain = 0.0f;
        open_particles = 32;
        if (ver == 2 && in.good()) {
            int hcb = 0;
            float wb = 0.0f;
            in.read(reinterpret_cast<char*>(&hcb), 4);
            in.read(reinterpret_cast<char*>(&wb), 4);
            if (hcb != 0) {
                ens_w_a = 1.0f - wb;
                extra_w.push_back(wb);
                extra_cards.emplace_back();
                for (int i = 0; i < 3; ++i) extra_cards.back()[i].load(in, is_fp16);
            }
            int hmc = 0;
            in.read(reinterpret_cast<char*>(&hmc), 4);
            has_mc_cal = (hmc != 0);
            if (has_mc_cal) {
                float params[6];
                in.read(reinterpret_cast<char*>(params), sizeof(params));
                in.read(reinterpret_cast<char*>(&mc_num), 4);
                mc_c0 = params[0]; mc_cbid = params[1];
                mc_cmcwp = params[2]; mc_cmcsc = params[3];
                mc_gamma = params[4]; mc_delta0 = params[5];
            }
        } else if (ver >= 3 && in.good()) {
            int num_extra = 0;
            in.read(reinterpret_cast<char*>(&num_extra), 4);
            in.read(reinterpret_cast<char*>(&ens_w_a), 4);
            for (int e = 0; e < num_extra; ++e) {
                float we = 0.0f;
                in.read(reinterpret_cast<char*>(&we), 4);
                extra_w.push_back(we);
                extra_cards.emplace_back();
                for (int i = 0; i < 3; ++i) extra_cards.back()[i].load(in, is_fp16);
            }
            int hmc = 0;
            in.read(reinterpret_cast<char*>(&hmc), 4);
            has_mc_cal = (hmc != 0);
            if (has_mc_cal) {
                float params[6];
                in.read(reinterpret_cast<char*>(params), sizeof(params));
                in.read(reinterpret_cast<char*>(&mc_num), 4);
                mc_c0 = params[0]; mc_cbid = params[1];
                mc_cmcwp = params[2]; mc_cmcsc = params[3];
                mc_gamma = params[4]; mc_delta0 = params[5];
            }
            if (ver >= 4 && in.good()) {
                float gate[4];
                in.read(reinterpret_cast<char*>(gate), sizeof(gate));
                if (in.good()) {
                    adp_temp = gate[0];
                    alpha_no_bomb = gate[1];
                    alpha_bomb_ll = gate[2];
                    alpha_bomb_fm = gate[3];
                }
            }
            if (ver >= 5 && in.good()) {
                int hftt = 0;
                in.read(reinterpret_cast<char*>(&hftt), 4);
                if (hftt != 0 && in.good()) {
                    if (!ftt_actor.load_from_stream(in)) return false;
                    int fmode = 0, ftopk = 4;
                    float fbeta = 0.020f, ftemp = 1.0f;
                    in.read(reinterpret_cast<char*>(&fmode), 4);
                    in.read(reinterpret_cast<char*>(&fbeta), 4);
                    in.read(reinterpret_cast<char*>(&ftemp), 4);
                    in.read(reinterpret_cast<char*>(&ftopk), 4);
                    if (in.good()) {
                        has_ftt = true;
                        ftt_rule_mode = fmode;
                        ftt_beta = fbeta;
                        ftt_temp = ftemp;
                        ftt_top_k = ftopk;
                    }
                }
                int hop = 0;
                in.read(reinterpret_cast<char*>(&hop), 4);
                if (in.good() && hop != 0) {
                    if (!open_val.load_from_stream(in)) return false;
                    float ow = 0.0f, os2 = 0.0f;
                    int opart = 32;
                    in.read(reinterpret_cast<char*>(&ow), 4);
                    in.read(reinterpret_cast<char*>(&os2), 4);
                    in.read(reinterpret_cast<char*>(&opart), 4);
                    if (in.good()) {
                        has_open_val = true;
                        open_w = ow;
                        open_s2_gain = os2;
                        open_particles = opart;
                    }
                }
            }
        }
        return in.good() || in.eof();
    }
};

// =========================================================================
// 特征编码工具函数（与 Python ml/features.py 100% 比特级对齐）
// =========================================================================

inline void counts_to_54(const uint8_t cnts[15], float out[54]) {
    std::memset(out, 0, 54 * sizeof(float));
    for (int r = 0; r < 13; ++r) {
        int c = cnts[r];
        for (int k = 0; k < c; ++k) out[r * 4 + k] = 1.0f;
    }
    if (cnts[13]) out[52] = 1.0f;
    if (cnts[14]) out[53] = 1.0f;
}

inline void encode_bid_features_cpp(
    const uint8_t hand_cnt[15],
    int seat,
    const std::vector<int>& bid_history,
    float out[92]
) {
    std::memset(out, 0, 92 * sizeof(float));
    counts_to_54(hand_cnt, out);
    float* f = out + 54;
    int total = 0;
    for (int r = 0; r < 15; ++r) total += hand_cnt[r];
    f[0] = total / 20.0f;
    f[1] = static_cast<float>(hand_cnt[14]);
    f[2] = static_cast<float>(hand_cnt[13]);
    f[3] = (hand_cnt[13] && hand_cnt[14]) ? 1.0f : 0.0f;
    f[4] = hand_cnt[12] / 4.0f;
    f[5] = hand_cnt[11] / 4.0f;
    f[6] = hand_cnt[10] / 4.0f;
    f[7] = hand_cnt[9] / 4.0f;

    int num_bombs = 0, num_triples = 0, num_pairs = 0, num_singles = 0;
    for (int r = 0; r < 15; ++r) {
        if (r < 13) {
            if (hand_cnt[r] == 4) num_bombs++;
            else if (hand_cnt[r] == 3) num_triples++;
            else if (hand_cnt[r] == 2) num_pairs++;
            else if (hand_cnt[r] == 1) num_singles++;
        } else if (hand_cnt[r] == 1) {
            num_singles++;
        }
    }
    f[8] = num_bombs / 3.0f;
    f[9] = num_triples / 4.0f;
    f[10] = num_pairs / 6.0f;
    f[11] = num_singles / 10.0f;

    float control = hand_cnt[14] * 3.0f + hand_cnt[13] * 2.2f + hand_cnt[12] * 1.4f +
                    hand_cnt[11] * 0.7f + num_bombs * 3.5f + ((hand_cnt[13] && hand_cnt[14]) ? 2.5f : 0.0f);
    f[12] = control / 15.0f;

    int max_st = 0, cur = 0;
    for (int r = 0; r < 12; ++r) { if (hand_cnt[r] >= 1) { if (++cur > max_st) max_st = cur; } else cur = 0; }
    f[13] = max_st / 12.0f;

    int max_ps = 0; cur = 0;
    for (int r = 0; r < 12; ++r) { if (hand_cnt[r] >= 2) { if (++cur > max_ps) max_ps = cur; } else cur = 0; }
    f[14] = max_ps / 8.0f;

    int max_pl = 0; cur = 0;
    for (int r = 0; r < 12; ++r) { if (hand_cnt[r] >= 3) { if (++cur > max_pl) max_pl = cur; } else cur = 0; }
    f[15] = max_pl / 4.0f;

    int small_s = 0, small_c = 0;
    for (int r = 0; r < 5; ++r) {
        if (hand_cnt[r] == 1) small_s++;
        small_c += hand_cnt[r];
    }
    f[16] = small_s / 5.0f;
    f[17] = small_c / 10.0f;

    int present = 0, rsum = 0;
    for (int r = 0; r < 15; ++r) {
        if (hand_cnt[r] > 0) present++;
        rsum += r * hand_cnt[r];
    }
    f[18] = present / 15.0f;
    if (total > 0) f[19] = rsum / (14.0f * total);

    uint8_t rem[15];
    std::memcpy(rem, hand_cnt, 15);
    int turns = 0;
    if (rem[13] && rem[14]) { rem[13] = rem[14] = 0; turns++; }
    for (int r = 0; r < 13; ++r) if (rem[r] == 4) { rem[r] = 0; turns++; }
    while (true) {
        int best_s = -1, best_l = 0, s = 0;
        while (s < 12) {
            if (rem[s] >= 1) {
                int e = s;
                while (e < 12 && rem[e] >= 1) e++;
                if (e - s >= 5 && e - s > best_l) { best_s = s; best_l = e - s; }
                s = e;
            } else s++;
        }
        if (best_l >= 5) {
            for (int r = best_s; r < best_s + best_l; ++r) rem[r]--;
            turns++;
        } else break;
    }
    int rt = 0, rp = 0, rs = 0;
    for (int r = 0; r < 15; ++r) {
        if (r < 13 && rem[r] == 3) rt++;
        else if (r < 13 && rem[r] == 2) rp++;
        else if (rem[r] == 1) rs++;
    }
    int absorb = std::min(rt, rs + rp);
    turns += rt + rp + rs - absorb;
    f[20] = turns / 12.0f;
    f[21] = (hand_cnt[12] >= 2) ? 1.0f : 0.0f;
    f[22] = (hand_cnt[11] >= 2) ? 1.0f : 0.0f;
    f[23] = (hand_cnt[14] && hand_cnt[12] >= 2) ? 1.0f : 0.0f;

    float* seat_oh = out + 78;
    seat_oh[seat] = 1.0f;

    float* bv = out + 81;
    int max_b = 0;
    if (bid_history.size() >= 1) { bv[bid_history[0]] = 1.0f; max_b = std::max(max_b, bid_history[0]); }
    if (bid_history.size() >= 2) { bv[4 + bid_history[1]] = 1.0f; max_b = std::max(max_b, bid_history[1]); }
    bv[8] = max_b / 3.0f;
    bv[9] = (!bid_history.empty() && max_b == 0) ? 1.0f : 0.0f;
    bv[10] = (max_b < 3) ? ((max_b + 1) / 3.0f) : 1.0f;
}

} // namespace ddz
