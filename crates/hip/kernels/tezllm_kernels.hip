// tezllm HIP kernels — P0 bring-up set.
//
// Design notes:
// - Wave-agnostic: all reductions go through shared memory (RDNA runs wave32 or
//   wave64 depending on driver state; no __shfl assumptions).
// - Quant layouts mirror ggml exactly (verified against ggml-quants.c):
//     Q4_0: 18 B / 32 vals  = fp16 d + 16 B nibbles (value = (nib - 8) * d)
//     Q8_0: 34 B / 32 vals  = fp16 d + 32 x int8   (value = q * d)
//     Q4_K: 144 B / 256 vals = fp16 d, fp16 dmin, 12 B scales, 128 B qs
//           sub-block j (32 vals): scale/min via get_scale_min_k4(j)
//           value = d * sc * nib - dmin * m
//     Q6_K: 210 B / 256 vals = ql[128] @0, qh[64] @128, int8 scales[16] @192,
//           fp16 d @208 (offset verified empirically against ggml-quants.c
//           dequantize_row_q6_K + real file bytes). Sub-block = 16 vals.
// - Every host entry point checks hipGetLastError and is synchronous on the
//   default stream from the caller's perspective (launch only; the Rust side
//   syncs at forward-pass boundaries, or per call with TEZLLM_SYNC=1).

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstddef>
#include <cstring>

#define TEZLLM_HOST __host__
#define TEZLLM_DEV __device__

// ---------------------------------------------------------------------------
// dtype codes passed from Rust (GGUF type enum values)
// ---------------------------------------------------------------------------
#define MODE_F32 0
#define MODE_F16 1
#define MODE_BF16 2
#define MODE_Q4_0 3
#define MODE_Q8_0 4
#define MODE_Q4_K 5
#define MODE_Q6_K 6

// ---------------------------------------------------------------------------
// half-precision conversions (bit-exact, no cuda_fp16.h dependency)
// ---------------------------------------------------------------------------
TEZLLM_DEV __forceinline__ float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t em = h & 0x7FFFu;
    uint32_t bits;
    if (em >= 0x7C00u) {                 // inf / nan
        bits = sign | 0x7F800000u | (em << 13);
    } else if (em >= 0x0400u) {         // normal
        bits = sign | (((em >> 10) + 112u) << 23) | ((em & 0x3FFu) << 13);
    } else if (em > 0) {                // subnormal: value = man * 2^-24
        uint32_t m = em;
        uint32_t k = 10;
        while (!(m & 0x400u)) { m <<= 1; k -= 1; }
        bits = sign | ((103u + k) << 23) | ((m & 0x3FFu) << 13);
    } else {                             // zero
        bits = sign;
    }
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

TEZLLM_DEV __forceinline__ float bf16_to_fp32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
// dequantization at element `i` of a row (row base pointer per dtype layout)
// ---------------------------------------------------------------------------
template <int MODE>
TEZLLM_DEV __forceinline__ float dequant_at(const uint8_t* __restrict__ row, long long i) {
    if constexpr (MODE == MODE_F32) {
        return reinterpret_cast<const float*>(row)[i];
    } else if constexpr (MODE == MODE_F16) {
        return fp16_to_fp32(reinterpret_cast<const uint16_t*>(row)[i]);
    } else if constexpr (MODE == MODE_BF16) {
        return bf16_to_fp32(reinterpret_cast<const uint16_t*>(row)[i]);
    } else if constexpr (MODE == MODE_Q4_0) {
        long long b = i >> 5, r = i & 31;
        const uint8_t* blk = row + b * 18;
        float d = fp16_to_fp32((uint16_t)(blk[0] | (blk[1] << 8)));
        uint8_t byte = blk[2 + (r >> 1)];
        int nib = (r & 1) ? (byte >> 4) : (byte & 0xF);
        return (float)(nib - 8) * d;
    } else if constexpr (MODE == MODE_Q8_0) {
        long long b = i >> 5, r = i & 31;
        const uint8_t* blk = row + b * 34;
        float d = fp16_to_fp32((uint16_t)(blk[0] | (blk[1] << 8)));
        return (float)(int8_t)blk[2 + r] * d;
    } else if constexpr (MODE == MODE_Q4_K) {
        long long b = i / 256, r = i % 256;
        const uint8_t* blk = row + b * 144;
        float d = fp16_to_fp32((uint16_t)(blk[0] | (blk[1] << 8)));
        float dmin = fp16_to_fp32((uint16_t)(blk[2] | (blk[3] << 8)));
        const uint8_t* sc = blk + 4;
        const uint8_t* qs = blk + 16;
        int j = (int)(r / 32);          // sub-block 0..7
        uint8_t s, m;
        if (j < 4) {
            s = sc[j] & 63;
            m = sc[j + 4] & 63;
        } else {
            s = (uint8_t)((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4));
            m = (uint8_t)((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
        }
        int g = (int)(r / 64);          // 64-value group 0..3
        int l = (int)(r % 64);
        uint8_t byte = qs[g * 32 + (l & 31)];
        int nib = (l < 32) ? (byte & 0xF) : (byte >> 4);
        return d * (float)s * (float)nib - dmin * (float)m;
    } else {  // MODE_Q6_K
        long long b = i / 256, r = i % 256;
        const uint8_t* blk = row + b * 210;
        float d = fp16_to_fp32((uint16_t)(blk[208] | (blk[209] << 8)));
        const uint8_t* ql = blk;                        // 128 B
        const uint8_t* qh = blk + 128;                  // 64 B
        const int8_t*  sc = (const int8_t*)(blk + 192); // 16 B
        int n = (int)(r / 128);          // half: 0 or 1
        int li = (int)(r % 128);
        int g = li / 32;                 // group 0..3 within the half
        int l = li % 32;
        int is = l / 16;                 // scale sub-block 0..1
        uint8_t byte = ql[n * 64 + l + ((g & 1) ? 32 : 0)];
        int low = (g < 2) ? (byte & 0xF) : (byte >> 4);  // low nibble for g=0,1
        int high = (qh[n * 32 + l] >> (2 * g)) & 3;
        int q = (int)((low | (high << 4)) - 32);        // 6-bit signed, -32..31
        return d * (float)sc[n * 8 + is + 2 * g] * (float)q;
    }
}

// ---------------------------------------------------------------------------
// shared-memory block reduction (wave-agnostic)
// ---------------------------------------------------------------------------
template <int BLOCK>
TEZLLM_DEV float block_sum(float v, float* red) {
    red[threadIdx.x] = v;
    __syncthreads();
#pragma unroll
    for (int s = BLOCK / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    return red[0];
}

// ---------------------------------------------------------------------------
// GEMV: y[o] = sum_i W[o, i] * x[i];  W row-major [rows, cols], row_bytes/row
//
// For the K-quants (Q4_K/Q6_K) — the bulk of every model's weights — the
// per-block scale products are computed ONCE per 256-value block into shared
// memory instead of being recomputed for every element:
//   Q4_K: value = d*s*nib - dmin*m  ->  A[j]=d*s, B[j]=dmin*m  (value = A[j]*nib - B[j])
//   Q6_K: value = d*sc*q            ->  P[t]=d*sc[t]           (value = P[t]*q)
// Float `*` is left-associative, so (d*s)*nib is exactly the original
// d*s*nib: results are bit-identical to dequant_at, just faster (no per-element
// fp16 conversion or scale-bit extraction). Other dtypes take the scalar path.
// ---------------------------------------------------------------------------
template <int MODE>
__global__ void gemv_kernel(const uint8_t* __restrict__ W,
                             const float* __restrict__ x,
                             float* __restrict__ y,
                             int rows, int cols, long long row_bytes,
                             int n_blocks) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const uint8_t* wrow = W + (long long)row * row_bytes;

    // Dynamic shared memory: [0 .. scale_floats) = per-block scale products,
    // [scale_floats .. +128) = the block-reduction buffer.
    extern __shared__ float smem[];
    int scale_floats = 0;
    if constexpr (MODE == MODE_Q4_K || MODE == MODE_Q6_K) {
        scale_floats = n_blocks * 16;
        if constexpr (MODE == MODE_Q4_K) {
            for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
                const uint8_t* blk = wrow + (long long)b * 144;
                float d = fp16_to_fp32((uint16_t)(blk[0] | (blk[1] << 8)));
                float dmin = fp16_to_fp32((uint16_t)(blk[2] | (blk[3] << 8)));
                const uint8_t* sc = blk + 4;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t s, m;
                    if (j < 4) {
                        s = sc[j] & 63;
                        m = sc[j + 4] & 63;
                    } else {
                        s = (uint8_t)((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4));
                        m = (uint8_t)((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
                    }
                    smem[b * 16 + j]     = d * (float)s;     // A[j]
                    smem[b * 16 + 8 + j] = dmin * (float)m;  // B[j]
                }
            }
        } else {  // MODE_Q6_K
            for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
                const uint8_t* blk = wrow + (long long)b * 210;
                float d = fp16_to_fp32((uint16_t)(blk[208] | (blk[209] << 8)));
                const int8_t* sc = (const int8_t*)(blk + 192);
                #pragma unroll
                for (int t = 0; t < 16; ++t) {
                    smem[b * 16 + t] = d * (float)sc[t];     // P[t]
                }
            }
        }
    }
    __syncthreads();

    float* red = smem + scale_floats;
    float acc = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float w;
        if constexpr (MODE == MODE_Q4_K) {
            int b = i / 256, r = i % 256;
            const uint8_t* blk = wrow + (long long)b * 144;
            int j = r / 32;                  // sub-block 0..7
            int g = r / 64, l = r % 64;      // 64-value group 0..3, offset in group
            uint8_t byte = blk[16 + g * 32 + (l & 31)];      // qs = blk + 16
            int nib = (l < 32) ? (byte & 0xF) : (byte >> 4);
            w = smem[b * 16 + j] * (float)nib - smem[b * 16 + 8 + j];
        } else if constexpr (MODE == MODE_Q6_K) {
            int b = i / 256, r = i % 256;
            const uint8_t* blk = wrow + (long long)b * 210;
            int n = r / 128;                 // half: 0 or 1
            int li = r % 128;
            int g = li / 32;                 // group 0..3 within the half
            int l = li % 32;
            int is = l / 16;                 // scale sub-block 0..1
            uint8_t byte = blk[n * 64 + l + ((g & 1) ? 32 : 0)];       // ql
            int low = (g < 2) ? (byte & 0xF) : (byte >> 4);             // low nibble for g=0,1
            int high = (blk[128 + n * 32 + l] >> (2 * g)) & 3;          // qh
            int q = (low | (high << 4)) - 32;                           // 6-bit signed
            w = smem[b * 16 + (n * 8 + is + 2 * g)] * (float)q;
        } else {
            w = dequant_at<MODE>(wrow, i);
        }
        acc += w * x[i];
    }
    float s = block_sum<128>(acc, red);
    if (threadIdx.x == 0) y[row] = s;
}

// ---------------------------------------------------------------------------
// Vectorized K-quant GEMV — same math and shared-memory scale cache as
// gemv_kernel, but each thread loads 4 bytes (uint32) per step instead of 1:
//   Q4_K: 1 uint32 = 8 values (4 low nibbles + 4 high nibbles of one 32B group)
//   Q6_K: 1 ql-uint32 + 1 qh-uint32 = 4 values (4-bit low + 2-bit high)
// 4x the bytes in flight per thread -> latency-bound rate becomes bandwidth-
// bound. Accumulation order differs from gemv_kernel (different thread -> value
// mapping), so results differ by ~1 ulp; well inside the 2e-3 tolerance gate.
// Requires cols % 256 == 0; 256 threads/block, 1 block/row.
// ---------------------------------------------------------------------------
__global__ void gemv_q4k_kernel(const uint8_t* __restrict__ W,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                int rows, int cols, long long row_bytes,
                                int n_blocks) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const uint8_t* wrow = W + (long long)row * row_bytes;

    extern __shared__ float smem[];
    int scale_floats = n_blocks * 16;
    for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        const uint8_t* blk = wrow + (long long)b * 144;
        float d = fp16_to_fp32((uint16_t)(blk[0] | (blk[1] << 8)));
        float dmin = fp16_to_fp32((uint16_t)(blk[2] | (blk[3] << 8)));
        const uint8_t* sc = blk + 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t s, m;
            if (j < 4) {
                s = sc[j] & 63;
                m = sc[j + 4] & 63;
            } else {
                s = (uint8_t)((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4));
                m = (uint8_t)((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4));
            }
            smem[b * 16 + j]     = d * (float)s;     // A[j]
            smem[b * 16 + 8 + j] = dmin * (float)m;  // B[j]
        }
    }
    __syncthreads();

    float* red = smem + scale_floats;
    int t  = threadIdx.x;
    int m  = t & 31;           // uint32 slot in the superblock's 128B qs region
    int s  = t >> 5;           // superblock slot 0..7 (8 superblocks/iteration)
    int g  = m >> 3;           // 64-value group within the superblock (0..3)
    int b4 = (m & 7) << 2;     // byte offset within the 32B group

    float acc = 0.f;
    for (int sb0 = 0; sb0 < n_blocks; sb0 += 8) {
        int sb = sb0 + s;
        if (sb < n_blocks) {
            uint32_t u = *reinterpret_cast<const uint32_t*>(wrow + (long long)sb * 144 + 16 + (m << 2));
            int rlo = sb * 256 + (g << 6) + b4;
            float4 xl = *reinterpret_cast<const float4*>(x + rlo);
            float4 xh = *reinterpret_cast<const float4*>(x + rlo + 32);
            float Alo = smem[sb * 16 + (g << 1)];
            float Blo = smem[sb * 16 + 8 + (g << 1)];
            float Ahi = smem[sb * 16 + (g << 1) + 1];
            float Bhi = smem[sb * 16 + 8 + (g << 1) + 1];
            // 4 low-nibble values: w = A*nib - B; acc += w*x
            acc = fmaf(fmaf(Alo, (float)(u & 0xFu),          -Blo), xl.x, acc);
            acc = fmaf(fmaf(Alo, (float)((u >> 8)  & 0xFu),  -Blo), xl.y, acc);
            acc = fmaf(fmaf(Alo, (float)((u >> 16) & 0xFu),  -Blo), xl.z, acc);
            acc = fmaf(fmaf(Alo, (float)((u >> 24) & 0xFu),  -Blo), xl.w, acc);
            // 4 high-nibble values
            acc = fmaf(fmaf(Ahi, (float)((u >> 4)  & 0xFu),  -Bhi), xh.x, acc);
            acc = fmaf(fmaf(Ahi, (float)((u >> 12) & 0xFu),  -Bhi), xh.y, acc);
            acc = fmaf(fmaf(Ahi, (float)((u >> 20) & 0xFu),  -Bhi), xh.z, acc);
            acc = fmaf(fmaf(Ahi, (float)(u >> 28),           -Bhi), xh.w, acc);
        }
    }
    float sum = block_sum<256>(acc, red);
    if (t == 0) y[row] = sum;
}

__global__ void gemv_q6k_kernel(const uint8_t* __restrict__ W,
                                const float* __restrict__ x,
                                float* __restrict__ y,
                                int rows, int cols, long long row_bytes,
                                int n_blocks) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const uint8_t* wrow = W + (long long)row * row_bytes;

    extern __shared__ float smem[];
    int scale_floats = n_blocks * 16;
    for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        const uint8_t* blk = wrow + (long long)b * 210;
        float d = fp16_to_fp32((uint16_t)(blk[208] | (blk[209] << 8)));
        const int8_t* sc = (const int8_t*)(blk + 192);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            smem[b * 16 + j] = d * (float)sc[j];     // P[t]
        }
    }
    __syncthreads();

    float* red = smem + scale_floats;
    // 210-byte blocks are only 2-byte aligned, so load uint16 (2 quant bytes =
    // 2 values) instead of uint32. 128 chunks of 2 values per superblock;
    // 256 threads cover 2 superblocks per iteration.
    int t = threadIdx.x;
    int c = t & 127;          // chunk within the superblock (128 chunks)
    int s = t >> 7;           // superblock slot 0..1
    int n = c >> 6;           // half 0..1
    int g = (c >> 4) & 3;     // 32-value group within the half (0..3)
    int m = c & 15;           // 2-value chunk within the group
    int l = m << 1;           // offset within the group (0,2,..,30)

    float acc = 0.f;
    for (int sb0 = 0; sb0 < n_blocks; sb0 += 2) {
        int sb = sb0 + s;
        if (sb < n_blocks) {
            const uint8_t* blk = wrow + (long long)sb * 210;
            uint32_t ql = *reinterpret_cast<const uint16_t*>(blk + n * 64 + l + ((g & 1) ? 32 : 0));
            uint32_t qh = *reinterpret_cast<const uint16_t*>(blk + 128 + n * 32 + l);
            int r = sb * 256 + n * 128 + (g << 5) + l;
            float2 xv = *reinterpret_cast<const float2*>(x + r);
            float P = smem[sb * 16 + n * 8 + (m >> 3) + (g << 1)];
            int sh = 2 * g;                    // qh 2-bit field offset
            bool low = g < 2;                  // ql low nibble for g=0,1
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t qb = (ql >> (8 * j)) & 0xFF;
                uint32_t hb = (qh >> (8 * j + sh)) & 3;
                int q6 = (int)((low ? (qb & 0xF) : (qb >> 4)) | (hb << 4)) - 32;
                float w = P * (float)q6;
                acc = fmaf(w, j == 0 ? xv.x : xv.y, acc);
            }
        }
    }
    float sum = block_sum<256>(acc, red);
    if (t == 0) y[row] = sum;
}

// ---------------------------------------------------------------------------
// embedding gather: out[0..cols) = dequant(table[token])
// ---------------------------------------------------------------------------
template <int MODE>
__global__ void embed_kernel(const uint8_t* __restrict__ table,
                             int token, int cols, long long row_bytes,
                             float* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cols) {
        out[i] = dequant_at<MODE>(table + (long long)token * row_bytes, i);
    }
}

// ---------------------------------------------------------------------------
// RMSNorm over rows: y[r, 0..n) = x[r, 0..n) * rsqrt(mean(x^2)+eps) * w
// ---------------------------------------------------------------------------
__global__ void rmsnorm_kernel(const float* __restrict__ x,
                               const float* __restrict__ w,
                               float* __restrict__ y,
                               int n_cols, long long x_stride, long long y_stride,
                               float eps) {
    int row = blockIdx.x;
    const float* xr = x + (long long)row * x_stride;
    float* yr = y + (long long)row * y_stride;
    float acc = 0.f;
    for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
        float v = xr[i];
        acc += v * v;
    }
    __shared__ float red[256];
    float ss = block_sum<256>(acc, red);
    float scale = rsqrtf(ss / (float)n_cols + eps);
    for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
        yr[i] = xr[i] * scale * w[i];
    }
}

// ---------------------------------------------------------------------------
// elementwise: c = a + b (may alias a or b)
// ---------------------------------------------------------------------------
__global__ void add_kernel(const float* __restrict__ a,
                           const float* __restrict__ b,
                           float* __restrict__ c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// ---------------------------------------------------------------------------
// SwiGLU: out = silu(gate) * up
// ---------------------------------------------------------------------------
__global__ void swiglu_kernel(const float* __restrict__ gate,
                              const float* __restrict__ up,
                              float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = g / (1.f + __expf(-g)) * up[i];
    }
}

// ---------------------------------------------------------------------------
// RoPE (NeoX style, full head_dim rotation), in place.
// x is [n_heads, head_dim]; rotates pairs (i, i + head_dim/2) at position pos.
// ---------------------------------------------------------------------------
__global__ void rope_kernel(float* __restrict__ x,
                            int n_heads, int head_dim, int pos, float theta) {
    int head = blockIdx.x;
    if (head >= n_heads) return;
    int half = head_dim >> 1;
    int i = threadIdx.x;
    if (i >= half) return;
    float* row = x + (long long)head * head_dim;
    float freq = pos * __powf(theta, -2.0f * (float)i / (float)head_dim);
    float s, c;
    __sincosf(freq, &s, &c);
    float x0 = row[i];
    float x1 = row[i + half];
    row[i] = x0 * c - x1 * s;
    row[i + half] = x0 * s + x1 * c;
}

// ---------------------------------------------------------------------------
// KV cache write: cache[pos, 0..n) = src
// ---------------------------------------------------------------------------
__global__ void cache_write_kernel(float* __restrict__ cache,
                                   const float* __restrict__ src,
                                   int pos, int n, long long row_stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) cache[(long long)pos * row_stride + i] = src[i];
}

// ---------------------------------------------------------------------------
// causal attention, online-softmax (flash-style), single query position.
//   q:       [n_heads_q * head_dim]           (post-RoPE, current token)
//   k/v cache: [max_seq, n_heads_kv, head_dim] fp32, rows 0..=pos valid
//   out:     [n_heads_q * head_dim]
// One block per query head; thread t owns dimension t (t < head_dim).
// ---------------------------------------------------------------------------
__global__ void attn_kernel(const float* __restrict__ q,
                            const float* __restrict__ k_cache,
                            const float* __restrict__ v_cache,
                            float* __restrict__ out,
                            int n_heads_q, int n_heads_kv, int head_dim,
                            int pos, float scale, long long kv_row_stride) {
    int h = blockIdx.x;
    if (h >= n_heads_q) return;
    int t = threadIdx.x;                       // dimension index (0..255)
    int gqa = n_heads_q / n_heads_kv;
    int hkv = h / gqa;
    const float* qrow = q + (long long)h * head_dim;
    float qv = (t < head_dim) ? qrow[t] : 0.f;
    float acc = 0.f;
    float m = -INFINITY;
    float l = 0.f;
    __shared__ float red[256];
    for (int j = 0; j <= pos; j++) {
        const float* krow = k_cache + (long long)j * kv_row_stride + (long long)hkv * head_dim;
        const float* vrow = v_cache + (long long)j * kv_row_stride + (long long)hkv * head_dim;
        float kv = (t < head_dim) ? krow[t] : 0.f;
        float s = block_sum<256>(qv * kv, red) * scale;
        float m_new = fmaxf(m, s);
        float corr = __expf(m - m_new);        // exp(-inf) = 0 on first iter
        float e = __expf(s - m_new);
        l = l * corr + e;
        float vv = (t < head_dim) ? vrow[t] : 0.f;
        acc = acc * corr + e * vv;
        m = m_new;
    }
    if (t < head_dim) out[(long long)h * head_dim + t] = acc / l;
}

// ---------------------------------------------------------------------------
// host API
// ---------------------------------------------------------------------------
static inline int launch_ok() {
    hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : (int)e;
}

static int mode_of(int32_t dtype, int* mode) {
    switch (dtype) {
        case 0:  *mode = MODE_F32;  return 0;
        case 1:  *mode = MODE_F16;  return 0;
        case 30: *mode = MODE_BF16; return 0;
        case 2:  *mode = MODE_Q4_0; return 0;
        case 8:  *mode = MODE_Q8_0; return 0;
        case 12: *mode = MODE_Q4_K; return 0;
        case 14: *mode = MODE_Q6_K; return 0;
        default: return -1;
    }
}

// bytes per row for a given dtype/cols
static long long row_bytes_of(int32_t dtype, int64_t cols) {
    switch (dtype) {
        case 0:  return cols * 4;
        case 1:  return cols * 2;
        case 30: return cols * 2;
        case 2:  return cols / 32 * 18;
        case 8:  return cols / 32 * 34;
        case 12: return cols / 256 * 144;
        case 14: return cols / 256 * 210;
        default: return -1;
    }
}

extern "C" {

int32_t tezllm_gemv(const void* w, int32_t dtype, int32_t rows, int32_t cols,
                    const float* x, float* y) {
    long long rb = row_bytes_of(dtype, cols);
    if (rb < 0) return -(int32_t)dtype;  // unsupported dtype
    int mode;
    if (mode_of(dtype, &mode) < 0) return -(int32_t)dtype;
    dim3 grid((unsigned)rows), block(128);
    // K-quants cache per-block scale products in shared memory (16 floats/block);
    // every mode also reserves the 128-float block-reduction buffer.
    int n_blocks = (mode == MODE_Q4_K || mode == MODE_Q6_K) ? (cols / 256) : 0;
    size_t smem = (size_t)n_blocks * 16 * sizeof(float) + 128 * sizeof(float);
    // Vectorized K-quant path: 256-thread blocks, 4B/2B loads per thread.
    // Needs cols % 256 == 0 and 16B-aligned x (hipMalloc buffers are 256B).
    bool vec = (mode == MODE_Q4_K || mode == MODE_Q6_K) && (cols % 256) == 0;
    if (vec) {
        size_t vsmem = (size_t)n_blocks * 16 * sizeof(float) + 256 * sizeof(float);
        if (mode == MODE_Q4_K) {
            gemv_q4k_kernel<<<dim3((unsigned)rows), dim3(256), vsmem>>>(
                (const uint8_t*)w, x, y, rows, cols, rb, n_blocks);
        } else {
            gemv_q6k_kernel<<<dim3((unsigned)rows), dim3(256), vsmem>>>(
                (const uint8_t*)w, x, y, rows, cols, rb, n_blocks);
        }
        return launch_ok();
    }
    switch (mode) {
        case MODE_F32:  gemv_kernel<MODE_F32><<<grid, block, smem>>>( (const uint8_t*)w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_F16:  gemv_kernel<MODE_F16><<<grid, block, smem>>>( (const uint8_t*)w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_BF16: gemv_kernel<MODE_BF16><<<grid, block, smem>>>( (const uint8_t*)w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_Q4_0: gemv_kernel<MODE_Q4_0><<<grid, block, smem>>>( (const uint8_t*)w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_Q8_0: gemv_kernel<MODE_Q8_0><<<grid, block, smem>>>( (const uint8_t*)w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_Q4_K: gemv_kernel<MODE_Q4_K><<<grid, block, smem>>>( (const uint8_t*)w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_Q6_K: gemv_kernel<MODE_Q6_K><<<grid, block, smem>>>( (const uint8_t*)w, x, y, rows, cols, rb, n_blocks); break;
    }
    return launch_ok();
}

int32_t tezllm_embed(const void* table, int32_t dtype, int32_t token,
                     int32_t cols, float* out) {
    long long rb = row_bytes_of(dtype, cols);
    if (rb < 0) return -(int32_t)dtype;
    int mode;
    if (mode_of(dtype, &mode) < 0) return -(int32_t)dtype;
    dim3 grid((unsigned)((cols + 255) / 256)), block(256);
    switch (mode) {
        case MODE_F32:  embed_kernel<MODE_F32><<<grid, block>>>((const uint8_t*)table, token, cols, rb, out); break;
        case MODE_F16:  embed_kernel<MODE_F16><<<grid, block>>>((const uint8_t*)table, token, cols, rb, out); break;
        case MODE_BF16: embed_kernel<MODE_BF16><<<grid, block>>>((const uint8_t*)table, token, cols, rb, out); break;
        case MODE_Q4_0: embed_kernel<MODE_Q4_0><<<grid, block>>>((const uint8_t*)table, token, cols, rb, out); break;
        case MODE_Q8_0: embed_kernel<MODE_Q8_0><<<grid, block>>>((const uint8_t*)table, token, cols, rb, out); break;
        case MODE_Q4_K: embed_kernel<MODE_Q4_K><<<grid, block>>>((const uint8_t*)table, token, cols, rb, out); break;
        case MODE_Q6_K: embed_kernel<MODE_Q6_K><<<grid, block>>>((const uint8_t*)table, token, cols, rb, out); break;
    }
    return launch_ok();
}

int32_t tezllm_rmsnorm(const float* x, const float* w, float* y,
                       int32_t n_rows, int32_t n_cols,
                       int64_t x_stride, int64_t y_stride, float eps) {
    dim3 grid((unsigned)n_rows), block(256);
    rmsnorm_kernel<<<grid, block>>>(x, w, y, n_cols, x_stride, y_stride, eps);
    return launch_ok();
}

int32_t tezllm_add(const float* a, const float* b, float* c, int32_t n) {
    dim3 grid((unsigned)((n + 255) / 256)), block(256);
    add_kernel<<<grid, block>>>(a, b, c, n);
    return launch_ok();
}

int32_t tezllm_swiglu(const float* gate, const float* up, float* out, int32_t n) {
    dim3 grid((unsigned)((n + 255) / 256)), block(256);
    swiglu_kernel<<<grid, block>>>(gate, up, out, n);
    return launch_ok();
}

int32_t tezllm_rope(float* x, int32_t n_heads, int32_t head_dim,
                    int32_t pos, float theta) {
    dim3 grid((unsigned)n_heads), block((unsigned)(head_dim / 2));
    rope_kernel<<<grid, block>>>(x, n_heads, head_dim, pos, theta);
    return launch_ok();
}

int32_t tezllm_cache_write(float* cache, const float* src, int32_t pos,
                           int32_t n, int64_t row_stride) {
    dim3 grid((unsigned)((n + 255) / 256)), block(256);
    cache_write_kernel<<<grid, block>>>(cache, src, pos, n, row_stride);
    return launch_ok();
}

int32_t tezllm_attn(const float* q, const float* k_cache, const float* v_cache,
                    float* out, int32_t n_heads_q, int32_t n_heads_kv,
                    int32_t head_dim, int32_t pos, float scale,
                    int64_t kv_row_stride) {
    dim3 grid((unsigned)n_heads_q), block(256);
    attn_kernel<<<grid, block>>>(q, k_cache, v_cache, out, n_heads_q, n_heads_kv,
                                 head_dim, pos, scale, kv_row_stride);
    return launch_ok();
}

}  // extern "C"