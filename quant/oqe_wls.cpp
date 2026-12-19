#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <omp.h>

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t m = h & 0x3FF;
    uint32_t out;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            e = 127 - 14;
            while ((m & 0x400) == 0) { m <<= 1; e--; }
            m &= 0x3FF;
            out = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000 | (m << 13);
    } else {
        out = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000;
    int32_t e = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFF;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m = (m | 0x800000) >> (1 - e);
        return (uint16_t)(s | ((m + 0x1000) >> 13));
    } else if (e >= 31) {
        return (uint16_t)(s | 0x7BFF); // clamp to finite max fp16
    }
    uint32_t h = s | ((uint32_t)e << 10) | ((m + 0x1000) >> 13);
    if ((h & 0x7FFF) >= 0x7C00) h = s | 0x7BFF;
    return (uint16_t)h;
}

static inline float quant_fp16(float f) {
    return fp16_to_f32(f32_to_fp16(f));
}

// Dequantize GGML Q8_0: block of 32 weights = {fp16 d, int8_t qs[32]} (34 bytes per 32 elems)
extern "C" void dequant_q8_0(const uint8_t* src, float* dst, int64_t n_elems) {
    int64_t n_blocks = n_elems / 32;
    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < n_blocks; ++b) {
        const uint8_t* p = src + b * 34;
        uint16_t dh;
        std::memcpy(&dh, p, 2);
        float d = fp16_to_f32(dh);
        const int8_t* qs = (const int8_t*)(p + 2);
        float* o = dst + b * 32;
        for (int i = 0; i < 32; ++i) {
            o[i] = d * (float)qs[i];
        }
    }
}

// oQe imatrix-weighted least-squares affine quantizer (exact oMLX _weighted_lsq_refit algorithm!)
// Computes optimal fp16 scales & biases per group of `gs` along K, optionally packs MLX uint32 codes,
// and returns total imatrix-weighted squared error (double).
// If packed_out == nullptr, only evaluates error (super fast for Pareto scoring!).
extern "C" double oqe_quantize_affine(
    const float* w,         // [N, K]
    const float* imp,       // [K] importance per input channel (or nullptr -> uniform 1.0)
    int64_t N,
    int64_t K,
    int bits,               // 2, 3, 4, or 8
    int gs,                 // 64 or 128
    int n_starts,           // 8 for full oQe (or 4 for fast)
    int n_rounds,           // 5 for full oQe
    uint32_t* packed_out,   // [N, K * bits / 32] or nullptr
    uint16_t* scales_out,   // fp16 [N, K / gs] or nullptr
    uint16_t* biases_out    // fp16 [N, K / gs] or nullptr
) {
    static const float START_FACTORS[7] = {0.55f, 0.65f, 0.75f, 0.85f, 0.95f, 1.05f, 1.15f};
    const float nb = (float)((1 << bits) - 1);
    const float tiny = 1e-7f;
    const int64_t ng = K / gs;
    const int64_t words_per_row = (K * bits) / 32;
    const int64_t words_per_grp = (gs * bits) / 32;

    double total_err = 0.0;

    #pragma omp parallel for reduction(+:total_err) schedule(static)
    for (int64_t row = 0; row < N; ++row) {
        const float* wr = w + row * K;
        uint32_t* pr = packed_out ? (packed_out + row * words_per_row) : nullptr;
        uint16_t* sr = scales_out ? (scales_out + row * ng) : nullptr;
        uint16_t* br = biases_out ? (biases_out + row * ng) : nullptr;

        double row_err = 0.0;
        uint32_t codes_buf[128];

        for (int64_t g = 0; g < ng; ++g) {
            const int64_t col0 = g * gs;
            const float* vg = wr + col0;
            const float* ig = imp ? (imp + col0) : nullptr;

            float w_min = vg[0], w_max = vg[0];
            float sum_w = 0.0f, sum_v = 0.0f;
            for (int i = 0; i < gs; ++i) {
                float v = vg[i];
                float wi = ig ? ig[i] : 1.0f;
                if (v < w_min) w_min = v;
                if (v > w_max) w_max = v;
                sum_w += wi;
                sum_v += wi * v;
            }
            if (sum_w < tiny) sum_w = tiny;

            // Initial minmax start
            float s0 = std::max((w_max - w_min) / nb, tiny);
            float b0 = w_min;
            float best_s = quant_fp16(s0);
            float best_b = quant_fp16(b0);
            if (std::fabs(best_s) < tiny) best_s = quant_fp16(tiny);

            float best_err = 1e30f;
            auto eval_start = [&](float s, float b) {
                float inv_s = 1.0f / s;
                float e = 0.0f;
                for (int i = 0; i < gs; ++i) {
                    float c = std::nearbyintf((vg[i] - b) * inv_s);
                    if (c < 0.0f) c = 0.0f;
                    else if (c > nb) c = nb;
                    float d = vg[i] - (c * s + b);
                    float wi = ig ? ig[i] : 1.0f;
                    e += wi * d * d;
                }
                return e;
            };
            best_err = eval_start(best_s, best_b);

            int actual_starts = (bits == 8) ? 1 : std::min(n_starts, 8);
            int actual_rounds = (bits == 8) ? 1 : n_rounds;

            for (int st = 0; st < actual_starts; ++st) {
                float s, b;
                if (st == 0) {
                    s = best_s;
                    b = best_b;
                } else {
                    float fac = START_FACTORS[st - 1];
                    s = std::max((w_max - w_min) * fac / nb, tiny);
                    b = (w_max + w_min) * 0.5f - nb * 0.5f * s;
                    s = quant_fp16(s);
                    b = quant_fp16(b);
                    if (std::fabs(s) < tiny) s = quant_fp16(tiny);
                }

                for (int rd = 0; rd < actual_rounds; ++rd) {
                    float inv_s = 1.0f / s;
                    float pe = 0.0f, pc = 0.0f, pcc = 0.0f, pcv = 0.0f;
                    for (int i = 0; i < gs; ++i) {
                        float v = vg[i];
                        float wi = ig ? ig[i] : 1.0f;
                        float c = std::nearbyintf((v - b) * inv_s);
                        if (c < 0.0f) c = 0.0f;
                        else if (c > nb) c = nb;
                        float d = v - (c * s + b);
                        pe += wi * d * d;
                        pc += wi * c;
                        pcc += wi * c * c;
                        pcv += wi * c * v;
                    }
                    if (pe < best_err) {
                        best_err = pe;
                        best_s = s;
                        best_b = b;
                    }
                    float denom = pcc - (pc * pc) / sum_w;
                    if (denom > tiny) {
                        float ns = (pcv - pc * sum_v / sum_w) / denom;
                        if (std::fabs(ns) > tiny) {
                            float nb_val = (sum_v - ns * pc) / sum_w;
                            float qs = quant_fp16(ns);
                            float qb = quant_fp16(nb_val);
                            if (std::fabs(qs) > tiny) {
                                s = qs;
                                b = qb;
                            }
                        }
                    }
                }
            }

            row_err += (double)best_err;

            if (pr) {
                float inv_s = 1.0f / best_s;
                for (int i = 0; i < gs; ++i) {
                    float c = std::nearbyintf((vg[i] - best_b) * inv_s);
                    if (c < 0.0f) c = 0.0f;
                    else if (c > nb) c = nb;
                    codes_buf[i] = (uint32_t)c;
                }
                sr[g] = f32_to_fp16(best_s);
                br[g] = f32_to_fp16(best_b);

                uint32_t* pg = pr + g * words_per_grp;
                if (bits == 4) {
                    for (int widx = 0; widx < words_per_grp; ++widx) {
                        int base = widx * 8;
                        uint32_t word = 0;
                        for (int j = 0; j < 8; ++j) word |= (codes_buf[base + j] << (4 * j));
                        pg[widx] = word;
                    }
                } else if (bits == 2) {
                    for (int widx = 0; widx < words_per_grp; ++widx) {
                        int base = widx * 16;
                        uint32_t word = 0;
                        for (int j = 0; j < 16; ++j) word |= (codes_buf[base + j] << (2 * j));
                        pg[widx] = word;
                    }
                } else if (bits == 8) {
                    for (int widx = 0; widx < words_per_grp; ++widx) {
                        int base = widx * 4;
                        uint32_t word = 0;
                        for (int j = 0; j < 4; ++j) word |= (codes_buf[base + j] << (8 * j));
                        pg[widx] = word;
                    }
                } else if (bits == 3) {
                    // Pack 32 consecutive 3-bit codes into 3 uint32 words (exact MLX affine 3-bit layout!)
                    int n_chunks = gs / 32;
                    for (int ch = 0; ch < n_chunks; ++ch) {
                        const uint32_t* c = codes_buf + ch * 32;
                        uint32_t w0 = 0, w1 = 0, w2 = 0;
                        for (int k = 0; k < 32; ++k) {
                            uint32_t v = c[k] & 7u;
                            int bitpos = k * 3;
                            int wi = bitpos >> 5;
                            int sh = bitpos & 31;
                            if (wi == 0) {
                                w0 |= (v << sh);
                                if (sh > 29) w1 |= (v >> (32 - sh));
                            } else if (wi == 1) {
                                w1 |= (v << sh);
                                if (sh > 29) w2 |= (v >> (32 - sh));
                            } else {
                                w2 |= (v << sh);
                            }
                        }
                        pg[ch * 3 + 0] = w0;
                        pg[ch * 3 + 1] = w1;
                        pg[ch * 3 + 2] = w2;
                    }
                }
            }
        }
        total_err += row_err;
    }
    return total_err;
}
