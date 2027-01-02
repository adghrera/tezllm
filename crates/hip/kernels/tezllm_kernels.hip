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
#include <hip/hip_fp16.h>

#include <cstdint>
#include <cstddef>
#include <cstring>

#define TEZLLM_HOST __host__
#define TEZLLM_DEV __device__

TEZLLM_DEV __forceinline__ float dev_silu(float x) { return x / (1.f + __expf(-x)); }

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
#define MODE_IQ4_NL 7
#define MODE_Q5_K 8

// IQ4_NL dequant lattice (ggml `kvalues_iq4nl`, 16 non-linear 4-bit values).
// value = d * lattice[nib]; byte j holds the low nibble for value j and the
// high nibble for value j+16 (32-value block, 18 B = fp16 d + 16 packed bytes).
__device__ __constant__ int kIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

// ---------------------------------------------------------------------------
// half-precision conversions (bit-exact, no cuda_fp16.h dependency)
// ---------------------------------------------------------------------------
TEZLLM_DEV __forceinline__ float fp16_to_fp32(uint16_t h) {
    // Hardware conversion (one v_cvt_f32_f16), bit-exact incl. subnormals.
    return __half2float(__ushort_as_half(h));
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
    } else if constexpr (MODE == MODE_IQ4_NL) {
        // 32-value non-linear 4-bit block: fp16 d + 16 packed-nibble bytes.
        // Byte j holds the low nibble for value j, the high nibble for j+16.
        long long b = i >> 5, r = i & 31;          // i/32, i%32
        const uint8_t* blk = row + b * 18;
        float d = fp16_to_fp32((uint16_t)(blk[0] | (blk[1] << 8)));
        uint8_t byte = blk[2 + (r & 15)];          // r % 16
        int nib = (r < 16) ? (byte & 0xF) : (byte >> 4);
        return d * (float)kIQ4NL[nib];
    } else if constexpr (MODE == MODE_Q5_K) {
        // 256-value super-block: d, dmin, 12 B scales, qh[32] (5th bit),
        // qs[128] (low 4 bits). Same scale/min unpack as Q4_K; each 64-value
        // group reuses one qs[32] span (low nibbles -> even sub-block, high ->
        // odd); the 5th bit is qh[l] bit (2g + sb&1). Values unsigned 0..31.
        long long b = i / 256, r = i % 256;
        const uint8_t* blk = row + b * 176;
        float d = fp16_to_fp32((uint16_t)(blk[0] | (blk[1] << 8)));
        float dmin = fp16_to_fp32((uint16_t)(blk[2] | (blk[3] << 8)));
        const uint8_t* sc = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        int sb = (int)(r / 32);                    // sub-block 0..7
        uint8_t s, m;
        if (sb < 4) {
            s = sc[sb] & 63;
            m = sc[sb + 4] & 63;
        } else {
            s = (uint8_t)((sc[sb + 4] & 0xF) | ((sc[sb - 4] >> 6) << 4));
            m = (uint8_t)((sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4));
        }
        int l = (int)(r % 32);
        int g = sb / 2;                            // 64-value group 0..3
        uint8_t ql_byte = ql[g * 32 + l];
        int bit = (qh[l] >> (2 * g + (sb & 1))) & 1;
        int q = ((sb & 1) == 0 ? (ql_byte & 0xF) : (ql_byte >> 4)) + (bit ? 16 : 0);
        return d * (float)s * (float)q - dmin * (float)m;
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

// Wave-shuffle + shared-memory block reduction — wave-agnostic via
// __builtin_amdgcn_wavefrontsize() (driver may run wave32 or wave64), but
// ONE barrier instead of log2(BLOCK): the intra-wave butterfly shuffle needs
// no sync, and every thread then sums the <=8 per-wave partials itself
// (deterministic fixed order). Call once per kernel — the single barrier
// makes back-to-back calls racy (a fast wave could overwrite a partial
// before a slow thread reads it); use wave_block_sum2 for loops.
template <int BLOCK>
TEZLLM_DEV float wave_block_sum(float v, float* red) {
    int ws = __builtin_amdgcn_wavefrontsize();
    int wid = threadIdx.x / ws;
#pragma unroll
    for (int off = ws / 2; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, v, off);
    if ((threadIdx.x % ws) == 0) red[wid] = v;
    __syncthreads();
    int nwaves = (BLOCK + ws - 1) / ws;
    float s = 0.f;
    for (int w = 0; w < nwaves; ++w) s += red[w];
    return s;
}

// As wave_block_sum, but a second barrier after the read — safe for repeated
// calls within one kernel (attention's per-position loop).
template <int BLOCK>
TEZLLM_DEV float wave_block_sum2(float v, float* red) {
    float s = wave_block_sum<BLOCK>(v, red);
    __syncthreads();
    return s;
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
// Vectorized block-per-row Q6_K GEMV — same math and shared-memory scale
// cache as gemv_kernel, but each thread loads 2 bytes (uint16: ql + qh pair =
// 4 values) per step instead of 1: 4x the bytes in flight -> latency-bound
// rate becomes bandwidth-bound. Accumulation order differs from gemv_kernel
// (different thread -> value mapping), so results differ by ~1 ulp; well
// inside the 2e-3 tolerance gate. Requires cols % 256 == 0; 256 threads/block,
// 1 block/row. Used for large n_blocks (>16); small ones go to the
// warp-per-row gemv_q6k_warp_kernel below.
// ---------------------------------------------------------------------------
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
    // 256 threads cover 2 superblocks per slot-stream, 4 streams per iteration.
    // Inactive-stream pointers are clamped to superblock 0 (same row, in
    // bounds) so the loads are unconditional and branch-free.
    int t = threadIdx.x;
    int c = t & 127;          // chunk within the superblock (128 chunks)
    int s = t >> 7;           // superblock slot 0..1
    int n = c >> 6;           // half 0..1
    int g = (c >> 4) & 3;     // 32-value group within the half (0..3)
    int m = c & 15;           // 2-value chunk within the group
    int l = m << 1;           // offset within the group (0,2,..,30)
    int ql_off = n * 64 + l + ((g & 1) ? 32 : 0);
    int qh_off = 128 + n * 32 + l;
    int v_off  = n * 128 + (g << 5) + l;   // value offset within superblock
    int p_idx  = n * 8 + (m >> 3) + (g << 1);
    int sh = 2 * g;                        // qh 2-bit field offset
    bool low = g < 2;                      // ql low nibble for g=0,1

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int sb0 = 0; sb0 < n_blocks; sb0 += 8) {
        int s0 = sb0 + s;
        int s1 = sb0 + 2 + s;
        int s2 = sb0 + 4 + s;
        int s3 = sb0 + 6 + s;
        int c0 = s0 < n_blocks ? s0 : 0;
        int c1 = s1 < n_blocks ? s1 : 0;
        int c2 = s2 < n_blocks ? s2 : 0;
        int c3 = s3 < n_blocks ? s3 : 0;
        const uint8_t* b0 = wrow + (long long)c0 * 210;
        const uint8_t* b1 = wrow + (long long)c1 * 210;
        const uint8_t* b2 = wrow + (long long)c2 * 210;
        const uint8_t* b3 = wrow + (long long)c3 * 210;
        uint32_t ql0 = *reinterpret_cast<const uint16_t*>(b0 + ql_off);
        uint32_t qh0 = *reinterpret_cast<const uint16_t*>(b0 + qh_off);
        uint32_t ql1 = *reinterpret_cast<const uint16_t*>(b1 + ql_off);
        uint32_t qh1 = *reinterpret_cast<const uint16_t*>(b1 + qh_off);
        uint32_t ql2 = *reinterpret_cast<const uint16_t*>(b2 + ql_off);
        uint32_t qh2 = *reinterpret_cast<const uint16_t*>(b2 + qh_off);
        uint32_t ql3 = *reinterpret_cast<const uint16_t*>(b3 + ql_off);
        uint32_t qh3 = *reinterpret_cast<const uint16_t*>(b3 + qh_off);
        int r0 = c0 * 256 + v_off;
        int r1 = c1 * 256 + v_off;
        int r2 = c2 * 256 + v_off;
        int r3 = c3 * 256 + v_off;
        float2 xv0 = *reinterpret_cast<const float2*>(x + r0);
        float2 xv1 = *reinterpret_cast<const float2*>(x + r1);
        float2 xv2 = *reinterpret_cast<const float2*>(x + r2);
        float2 xv3 = *reinterpret_cast<const float2*>(x + r3);
        if (s0 < n_blocks) {
            float P = smem[s0 * 16 + p_idx];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t qb = (ql0 >> (8 * j)) & 0xFF;
                uint32_t hb = (qh0 >> (8 * j + sh)) & 3;
                int q6 = (int)((low ? (qb & 0xF) : (qb >> 4)) | (hb << 4)) - 32;
                acc0 = fmaf(P * (float)q6, j == 0 ? xv0.x : xv0.y, acc0);
            }
        }
        if (s1 < n_blocks) {
            float P = smem[s1 * 16 + p_idx];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t qb = (ql1 >> (8 * j)) & 0xFF;
                uint32_t hb = (qh1 >> (8 * j + sh)) & 3;
                int q6 = (int)((low ? (qb & 0xF) : (qb >> 4)) | (hb << 4)) - 32;
                acc1 = fmaf(P * (float)q6, j == 0 ? xv1.x : xv1.y, acc1);
            }
        }
        if (s2 < n_blocks) {
            float P = smem[s2 * 16 + p_idx];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t qb = (ql2 >> (8 * j)) & 0xFF;
                uint32_t hb = (qh2 >> (8 * j + sh)) & 3;
                int q6 = (int)((low ? (qb & 0xF) : (qb >> 4)) | (hb << 4)) - 32;
                acc2 = fmaf(P * (float)q6, j == 0 ? xv2.x : xv2.y, acc2);
            }
        }
        if (s3 < n_blocks) {
            float P = smem[s3 * 16 + p_idx];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t qb = (ql3 >> (8 * j)) & 0xFF;
                uint32_t hb = (qh3 >> (8 * j + sh)) & 3;
                int q6 = (int)((low ? (qb & 0xF) : (qb >> 4)) | (hb << 4)) - 32;
                acc3 = fmaf(P * (float)q6, j == 0 ? xv3.x : xv3.y, acc3);
            }
        }
    }
    float sum = wave_block_sum<256>(acc0 + acc1 + acc2 + acc3, red);
    if (t == 0) y[row] = sum;
}

// ---------------------------------------------------------------------------
// warp-per-row K-quant GEMV: one warp (32 lanes) per output row, 8 rows per
// 256-thread block. No shared memory, no __syncthreads, no setup pass — the
// per-superblock scales are recomputed redundantly per lane from broadcast
// header loads (all lanes of a warp read the same scale bytes). The final
// reduction is a 32-lane butterfly shuffle (offsets 16..1 stay inside a
// 32-lane group under both wave32 and wave64 driver modes).
//
// This removes the per-row block overhead (scale-cache barrier + block
// reduction) that dominated the block-per-row kernels on small rows, and
// keeps 8x more rows in flight per launch. Measured on gfx1151: 1.7-2.3x
// over the (removed) block-per-row Q4_K kernel; lm_head (Q6_K) 1.4x.
// Requires cols % 256 == 0 and 16B-aligned x (hipMalloc buffers are 256B).
// ---------------------------------------------------------------------------
// Forward declarations: the warp-per-row GEMV kernels below reuse the
// dual-accumulator range helpers defined further down (also used by
// split-K), so all three warp kernels share one accumulation body.
TEZLLM_DEV __forceinline__ float q4k_warp_row_acc_range(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int sb0, int sb1, int lane);
TEZLLM_DEV __forceinline__ float q6k_warp_row_acc_range(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int sb0, int sb1, int lane);
TEZLLM_DEV __forceinline__ float q8_warp_row_acc_range(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int it0, int it1, int lane);

__global__ void gemv_q4k_warp_kernel(const uint8_t* __restrict__ W,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     int rows, long long row_bytes,
                                     int n_blocks) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    float acc = q4k_warp_row_acc_range(W + (long long)warp * row_bytes, x, 0, n_blocks, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc, off);
    if (lane == 0) y[warp] = acc;
}

__global__ void gemv_q6k_warp_kernel(const uint8_t* __restrict__ W,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     int rows, long long row_bytes,
                                     int n_blocks) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    float acc = q6k_warp_row_acc_range(W + (long long)warp * row_bytes, x, 0, n_blocks, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc, off);
    if (lane == 0) y[warp] = acc;
}

// ---------------------------------------------------------------------------
// warp-per-row Q8_0 GEMV: one warp (32 lanes) per output row, 8 rows per
// 256-thread block. A Q8_0 block is 34 bytes (fp16 scale d + 32 int8 values).
// The warp covers 128 values (4 blocks) per iteration; lane l's 4 values sit
// in block (it*4 + l/8) at offset 4*(l%8), all sharing that block's single
// scale. The scale is a redundant uint16 load per lane (8 lanes share a
// block; the duplicate hits the same cache line). T-036: the lane's 4 payload
// bytes are fetched as one (misaligned, RDNA-legal) uint32 inside
// q8_warp_row_acc_range, which is software-pipelined 2 chunk-pairs deep.
// x is loaded as aligned float4. Reduction is a 32-lane butterfly shuffle
// (offsets 16..1 stay inside a 32-lane group under wave32 and wave64).
// Requires cols % 128 == 0 and 16B-aligned x (hipMalloc buffers are 256B).
// ---------------------------------------------------------------------------
__global__ void gemv_q8_0_warp_kernel(const uint8_t* __restrict__ W,
                                      const float* __restrict__ x,
                                      float* __restrict__ y,
                                      int rows, long long row_bytes,
                                      int cols) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    float acc = q8_warp_row_acc_range(W + (long long)warp * row_bytes, x, 0, cols >> 7, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc, off);
    if (lane == 0) y[warp] = acc;
}

// ---------------------------------------------------------------------------
// MMVQ-style Q4_K GEMV (llama.cpp mul_mat_vec_q shape): one 256-thread block
// per output row, 8 warps split the row's superblocks between them, and the
// activation vector is pre-quantized to int8 (one scale per 32 values) so
// the dot runs on v_dot4_i32_i8 with 4× less x traffic through L1/L2.
// Warps reduce through shared memory in fixed warp order (deterministic).
// ---------------------------------------------------------------------------
TEZLLM_DEV __forceinline__ int mmvq_sudot4(int a, int b) {
    return __builtin_amdgcn_sudot4(true, a, true, b, 0, false);
}

// One warp per 32-value block: max-abs scale, then quantize.
__global__ void quantize_x8_mmvq_kernel(const float* __restrict__ x,
                                        int8_t* __restrict__ qx,
                                        float* __restrict__ xs, int cols) {
    int b = blockIdx.x;
    int lane = threadIdx.x & 31;
    int base = b * 32;
    if (base + lane >= cols) return;
    float v = x[base + lane];
    float m = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, m, off));
    float scale = (m > 0.f) ? m / 127.f : 1.f;
    int q = (int)lrintf(v / scale);
    q = max(-127, min(127, q));
    qx[base + lane] = (int8_t)q;
    if (lane == 0) xs[b] = scale;
}

TEZLLM_DEV __forceinline__ void mmvq_q4k_scales(const uint8_t* blk, int j0,
                                                float d, float dmin,
                                                float& A0, float& B0,
                                                float& A1, float& B1) {
    uint32_t s0 = *reinterpret_cast<const uint32_t*>(blk + 4);
    uint32_t s1 = *reinterpret_cast<const uint32_t*>(blk + 8);
    uint32_t s2 = *reinterpret_cast<const uint32_t*>(blk + 12);
    auto byteat = [&](int j) -> uint8_t {
        uint32_t w = j < 4 ? s0 : (j < 8 ? s1 : s2);
        return (uint8_t)(w >> (8 * (j & 3)));
    };
    uint8_t sj0 = byteat(j0), sj1 = byteat(j0 + 1);
    uint8_t sm0 = byteat(j0 + 4), sm1 = byteat(j0 + 5);
    if (j0 < 4) {
        A0 = d * (float)(sj0 & 63);  B0 = dmin * (float)(sm0 & 63);
        A1 = d * (float)(sj1 & 63);  B1 = dmin * (float)(sm1 & 63);
    } else {
        A0 = d * (float)((sm0 & 0xF) | ((byteat(j0 - 4) >> 6) << 4));
        B0 = dmin * (float)((sm0 >> 4) | ((sj0 >> 6) << 4));
        A1 = d * (float)((sm1 & 0xF) | ((byteat(j0 - 3) >> 6) << 4));
        B1 = dmin * (float)((sm1 >> 4) | ((sj1 >> 6) << 4));
    }
}

TEZLLM_DEV __forceinline__ void mmvq_q4k_scales_from(const uint32_t* s, int j0,
                                                     float d, float dmin,
                                                     float& A0, float& B0,
                                                     float& A1, float& B1) {
    auto byteat = [&](int j) -> uint8_t {
        return (uint8_t)(s[j >> 2] >> (8 * (j & 3)));
    };
    // Branchless: the j0<4 / j0>=4 cases differ only in how the 6-bit
    // scale is assembled from two bytes; select instead of branching so
    // all lanes in the warp execute the same instruction stream.
    uint8_t sj0 = byteat(j0), sj1 = byteat(j0 + 1);
    uint8_t sm0 = byteat(j0 + 4), sm1 = byteat(j0 + 5);
    int hi = (j0 >= 4) ? 1 : 0;
    int lo0 = sj0 & 63, lo1 = sj1 & 63;
    int hi0 = (sm0 & 0xF) | ((byteat(max(j0 - 4, 0)) >> 6) << 4);
    int hi1 = (sm1 & 0xF) | ((byteat(max(j0 - 3, 0)) >> 6) << 4);
    int blo0 = sm0 & 63, blo1 = sm1 & 63;
    int bhi0 = (sm0 >> 4) | ((sj0 >> 6) << 4);
    int bhi1 = (sm1 >> 4) | ((sj1 >> 6) << 4);
    A0 = d * (float)(hi ? hi0 : lo0);
    B0 = dmin * (float)(hi ? bhi0 : blo0);
    A1 = d * (float)(hi ? hi1 : lo1);
    B1 = dmin * (float)(hi ? bhi1 : blo1);
}

// Sum of the four signed bytes packed in a uint32 (bias-dot replacement:
// the -B term needs sum(x) over the same 4 activation values, computed
// once during staging instead of spending a v_dot4 per superblock).
TEZLLM_DEV __forceinline__ int mmvq_bytesum(uint32_t w) {
    return (int)(int8_t)w + (int)(int8_t)(w >> 8) + (int)(int8_t)(w >> 16) +
           (int)(int8_t)(w >> 24);
}

// T-037: the MMVQ row kernels' final cross-lane reduction — a butterfly
// over two accumulators (off=16,8,4,2,1). Two implementations of the same
// tree (same partner lanes, same add order => bit-identical results):
// the portable __shfl_xor_sync tree, and an AMD-native path where each
// shuffle becomes its hardware primitive. On RDNA every __shfl_xor_sync
// lowers to ds_bpermute_b32 plus ~15 instructions of convergence
// scaffolding (v_xor/v_cmp/v_cndmask/index shift/branch juggling); the DPP
// path is one v_mov_b32_dpp per step — off=8/4/2/1 as row_xmask (XOR within
// a 16-lane row, a subset of each 32-lane half) and off=16 as
// v_permlanex16 with identity selectors (keeps the swap inside each
// 32-lane half; never crosses the two logical warps). Verified
// bit-identical vs the shfl tree on gfx1151 (20k random trials x 512
// threads). use_dpp is a uniform kernel argument; all lanes of a warp are
// active at every butterfly (the row loops are uniform), so the permlane
// fetch-inactive bit is irrelevant and set per gufo's guidance.
TEZLLM_DEV __forceinline__ float mmvq_dpp_x16(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(
        0U, __builtin_bit_cast(unsigned, v), 0x76543210U, 0xFEDCBA98U, 1, 0));
}
TEZLLM_DEV __forceinline__ float mmvq_dpp_x8(float v) {
    return __builtin_bit_cast(float,
        __builtin_amdgcn_mov_dpp((int)__builtin_bit_cast(unsigned, v), 0x168, 0xF, 0xF, 0));
}
TEZLLM_DEV __forceinline__ float mmvq_dpp_x4(float v) {
    return __builtin_bit_cast(float,
        __builtin_amdgcn_mov_dpp((int)__builtin_bit_cast(unsigned, v), 0x164, 0xF, 0xF, 0));
}
TEZLLM_DEV __forceinline__ float mmvq_dpp_x2(float v) {
    return __builtin_bit_cast(float,
        __builtin_amdgcn_mov_dpp((int)__builtin_bit_cast(unsigned, v), 0x162, 0xF, 0xF, 0));
}
TEZLLM_DEV __forceinline__ float mmvq_dpp_x1(float v) {
    return __builtin_bit_cast(float,
        __builtin_amdgcn_mov_dpp((int)__builtin_bit_cast(unsigned, v), 0x161, 0xF, 0xF, 0));
}
TEZLLM_DEV __forceinline__ void mmvq_bfly2(float& a0, float& a1, int use_dpp) {
    if (use_dpp) {
        a0 += mmvq_dpp_x16(a0); a1 += mmvq_dpp_x16(a1);
        a0 += mmvq_dpp_x8(a0);  a1 += mmvq_dpp_x8(a1);
        a0 += mmvq_dpp_x4(a0);  a1 += mmvq_dpp_x4(a1);
        a0 += mmvq_dpp_x2(a0);  a1 += mmvq_dpp_x2(a1);
        a0 += mmvq_dpp_x1(a0);  a1 += mmvq_dpp_x1(a1);
    } else {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a0 += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, a0, off);
            a1 += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, a1, off);
        }
    }
}

// Per-row dot bodies shared by the single-tensor MMVQ kernels and the
// descriptor-based group kernel (T-026). The caller has staged qx/xs/sqsum
// in shared memory; these compute one output row's dot for one warp.
// T-037: the row bodies are force-inlined into their callers. Outlined, the
// Q4_K body compiled to VGPR 118 + a 16-byte spill on gfx1151 (the group
// kernel inherits that as max(own, callees) and lands over the occupancy
// cliff); the identical body inlined into the standalone kernel compiles to
// VGPR 73 with no spill. Inlining is bit-identical — same ops, same order.
TEZLLM_DEV __forceinline__ float mmvq_q4k_row_range(const uint8_t* wrow, const int8_t* sqx,
                              const float* sxs, const int32_t* sqsum, int lane,
                              int sb0, int n_blocks, int use_dpp) {
    int m = lane;
    int g = m >> 3;
    int b4 = (m & 7) << 2;
    int j0 = g << 1;
    float acc0 = 0.f, acc1 = 0.f;
    int sb = sb0;
    for (; sb + 1 < sb0 + n_blocks; sb += 2) {
        const uint8_t* blk0 = wrow + (long long)sb * 144;
        const uint8_t* blk1 = blk0 + 144;
        uint32_t u0 = *reinterpret_cast<const uint32_t*>(blk0 + 16 + (m << 2));
        uint32_t u1 = *reinterpret_cast<const uint32_t*>(blk1 + 16 + (m << 2));
        uint32_t hd0 = *reinterpret_cast<const uint32_t*>(blk0);
        uint32_t hd1 = *reinterpret_cast<const uint32_t*>(blk1);
        uint32_t s0[3], s1[3];
        s0[0] = *reinterpret_cast<const uint32_t*>(blk0 + 4);
        s0[1] = *reinterpret_cast<const uint32_t*>(blk0 + 8);
        s0[2] = *reinterpret_cast<const uint32_t*>(blk0 + 12);
        s1[0] = *reinterpret_cast<const uint32_t*>(blk1 + 4);
        s1[1] = *reinterpret_cast<const uint32_t*>(blk1 + 8);
        s1[2] = *reinterpret_cast<const uint32_t*>(blk1 + 12);
        int r0 = sb * 256 + (g << 6) + b4;
        int r1 = r0 + 256;
        uint32_t xq00 = *(const uint32_t*)(sqx + r0);
        uint32_t xq01 = *(const uint32_t*)(sqx + r0 + 32);
        uint32_t xq10 = *(const uint32_t*)(sqx + r1);
        uint32_t xq11 = *(const uint32_t*)(sqx + r1 + 32);
        float A00, B00, A01, B01, A10, B10, A11, B11;
        mmvq_q4k_scales_from(s0, j0, fp16_to_fp32((uint16_t)(hd0 & 0xFFFF)),
                             fp16_to_fp32((uint16_t)(hd0 >> 16)), A00, B00, A01, B01);
        mmvq_q4k_scales_from(s1, j0, fp16_to_fp32((uint16_t)(hd1 & 0xFFFF)),
                             fp16_to_fp32((uint16_t)(hd1 >> 16)), A10, B10, A11, B11);
        acc0 = fmaf((float)mmvq_sudot4((int)(u0 & 0x0F0F0F0Fu), (int)xq00), A00 * sxs[r0 >> 5], acc0);
        acc0 = fmaf((float)mmvq_sudot4((int)((u0 >> 4) & 0x0F0F0F0Fu), (int)xq01), A01 * sxs[(r0 + 32) >> 5], acc0);
        acc0 = fmaf((float)sqsum[r0 >> 2], -B00 * sxs[r0 >> 5], acc0);
        acc0 = fmaf((float)sqsum[(r0 + 32) >> 2], -B01 * sxs[(r0 + 32) >> 5], acc0);
        acc1 = fmaf((float)mmvq_sudot4((int)(u1 & 0x0F0F0F0Fu), (int)xq10), A10 * sxs[r1 >> 5], acc1);
        acc1 = fmaf((float)mmvq_sudot4((int)((u1 >> 4) & 0x0F0F0F0Fu), (int)xq11), A11 * sxs[(r1 + 32) >> 5], acc1);
        acc1 = fmaf((float)sqsum[r1 >> 2], -B10 * sxs[r1 >> 5], acc1);
        acc1 = fmaf((float)sqsum[(r1 + 32) >> 2], -B11 * sxs[(r1 + 32) >> 5], acc1);
    }
    for (; sb < sb0 + n_blocks; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 144;
        uint32_t u = *reinterpret_cast<const uint32_t*>(blk + 16 + (m << 2));
        uint32_t hd = *reinterpret_cast<const uint32_t*>(blk);
        uint32_t s[3];
        s[0] = *reinterpret_cast<const uint32_t*>(blk + 4);
        s[1] = *reinterpret_cast<const uint32_t*>(blk + 8);
        s[2] = *reinterpret_cast<const uint32_t*>(blk + 12);
        float A0, B0, A1, B1;
        mmvq_q4k_scales_from(s, j0, fp16_to_fp32((uint16_t)(hd & 0xFFFF)),
                             fp16_to_fp32((uint16_t)(hd >> 16)), A0, B0, A1, B1);
        int r = sb * 256 + (g << 6) + b4;
        uint32_t xq0 = *(const uint32_t*)(sqx + r);
        uint32_t xq1 = *(const uint32_t*)(sqx + r + 32);
        acc0 = fmaf((float)mmvq_sudot4((int)(u & 0x0F0F0F0Fu), (int)xq0), A0 * sxs[r >> 5], acc0);
        acc0 = fmaf((float)mmvq_sudot4((int)((u >> 4) & 0x0F0F0F0Fu), (int)xq1), A1 * sxs[(r + 32) >> 5], acc0);
        acc0 = fmaf((float)sqsum[r >> 2], -B0 * sxs[r >> 5], acc0);
        acc0 = fmaf((float)sqsum[(r + 32) >> 2], -B1 * sxs[(r + 32) >> 5], acc0);
    }
    mmvq_bfly2(acc0, acc1, use_dpp);
    return acc0 + acc1;
}

TEZLLM_DEV __forceinline__ float mmvq_q4k_row(const uint8_t* wrow, const int8_t* sqx,
                              const float* sxs, const int32_t* sqsum, int lane,
                              int n_blocks, int use_dpp) {
    return mmvq_q4k_row_range(wrow, sqx, sxs, sqsum, lane, 0, n_blocks, use_dpp);
}

TEZLLM_DEV __forceinline__ float mmvq_q6k_row(const uint8_t* wrow, const int8_t* sqx,
                              const float* sxs, const int32_t* sqsum, int lane,
                              int n_blocks, int use_dpp) {
    float acc0 = 0.f, acc1 = 0.f;
    int sb = 0;
    for (; sb + 1 < n_blocks; sb += 2) {
        const uint8_t* blk0 = wrow + (long long)sb * 210;
        const uint8_t* blk1 = blk0 + 210;
        float d0 = fp16_to_fp32(*(const uint16_t*)(blk0 + 208));
        float d1 = fp16_to_fp32(*(const uint16_t*)(blk1 + 208));
        uint32_t qlb0[2], qlb1[2];
        uint32_t qhb0[2], qhb1[2];
        uint8_t sc0[2], sc1[2];
        uint32_t xq0[2], xq1[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            int s = p * 8 + (lane >> 2);
            int v = s * 16 + (lane & 3) * 4;
            qlb0[p] = *(const uint32_t*)(blk0 + ((v >> 7) * 64 + (v & 31) + (((v >> 5) & 3) & 1) * 32));
            qhb0[p] = *(const uint32_t*)(blk0 + 128 + (v >> 7) * 32 + (v & 31));
            sc0[p] = *(const uint8_t*)(blk0 + 192 + s);
            xq0[p] = *(const uint32_t*)(sqx + sb * 256 + v);
            qlb1[p] = *(const uint32_t*)(blk1 + ((v >> 7) * 64 + (v & 31) + (((v >> 5) & 3) & 1) * 32));
            qhb1[p] = *(const uint32_t*)(blk1 + 128 + (v >> 7) * 32 + (v & 31));
            sc1[p] = *(const uint8_t*)(blk1 + 192 + s);
            xq1[p] = *(const uint32_t*)(sqx + (sb + 1) * 256 + v);
        }
        float& acc_lo = acc0;
        float& acc_hi = acc1;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            int s = p * 8 + (lane >> 2);
            int v = s * 16 + (lane & 3) * 4;
            uint32_t packed = 0;
            int sh = 2 * ((v >> 5) & 3);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t qlb = (qlb0[p] >> (8 * j)) & 0xFFu;
                uint32_t low = ((v >> 5) & 3) < 2 ? (qlb & 0xFu) : (qlb >> 4);
                uint32_t high = ((qhb0[p] >> (8 * j)) >> sh) & 3u;
                packed |= ((low | (high << 4)) & 0x3Fu) << (8 * j);
            }
            float P0 = d0 * (float)(int8_t)sc0[p] * sxs[(sb * 256 + v) >> 5];
            acc_lo = fmaf((float)mmvq_sudot4((int)packed, (int)xq0[p]), P0, acc_lo);
            acc_lo = fmaf((float)sqsum[(sb * 256 + v) >> 2], -32.f * P0, acc_lo);
            uint32_t packed1 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t qlb = (qlb1[p] >> (8 * j)) & 0xFFu;
                uint32_t low = ((v >> 5) & 3) < 2 ? (qlb & 0xFu) : (qlb >> 4);
                uint32_t high = ((qhb1[p] >> (8 * j)) >> sh) & 3u;
                packed1 |= ((low | (high << 4)) & 0x3Fu) << (8 * j);
            }
            float P1 = d1 * (float)(int8_t)sc1[p] * sxs[((sb + 1) * 256 + v) >> 5];
            acc_hi = fmaf((float)mmvq_sudot4((int)packed1, (int)xq1[p]), P1, acc_hi);
            acc_hi = fmaf((float)sqsum[((sb + 1) * 256 + v) >> 2], -32.f * P1, acc_hi);
        }
    }
    for (; sb < n_blocks; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 210;
        float d = fp16_to_fp32(*(const uint16_t*)(blk + 208));
        float acc = 0.f;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            int s = p * 8 + (lane >> 2);
            int v = s * 16 + (lane & 3) * 4;
            uint32_t qlb0 = *(const uint32_t*)(blk + ((v >> 7) * 64 + (v & 31) + (((v >> 5) & 3) & 1) * 32));
            uint32_t qhb = *(const uint32_t*)(blk + 128 + (v >> 7) * 32 + (v & 31));
            uint8_t sc = *(const uint8_t*)(blk + 192 + s);
            uint32_t xq = *(const uint32_t*)(sqx + sb * 256 + v);
            uint32_t packed = 0;
            int sh = 2 * ((v >> 5) & 3);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t qlb = (qlb0 >> (8 * j)) & 0xFFu;
                uint32_t low = ((v >> 5) & 3) < 2 ? (qlb & 0xFu) : (qlb >> 4);
                uint32_t high = ((qhb >> (8 * j)) >> sh) & 3u;
                packed |= ((low | (high << 4)) & 0x3Fu) << (8 * j);
            }
            float P = d * (float)(int8_t)sc * sxs[(sb * 256 + v) >> 5];
            acc = fmaf((float)mmvq_sudot4((int)packed, (int)xq), P, acc);
            acc = fmaf((float)sqsum[(sb * 256 + v) >> 2], -32.f * P, acc);
        }
        acc0 += acc;
    }
    mmvq_bfly2(acc0, acc1, use_dpp);
    return acc0 + acc1;
}
__global__ void gemv_q4k_mmvq_kernel(const uint8_t* __restrict__ W,
                                     const int8_t* __restrict__ qx,
                                     const float* __restrict__ xs,
                                     float* __restrict__ y,
                                     int rows, long long row_bytes,
                                     int n_blocks, int use_dpp) {
    extern __shared__ unsigned char mmvq_smem[];
    int8_t* sqx = (int8_t*)mmvq_smem;
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    // Stage the quantized activation in shared memory: every warp reads the
    // same x, so global x traffic happens once per block, not per warp.
    int cols = n_blocks * 256;
    float* sxs = (float*)(mmvq_smem + cols);
    int32_t* sqsum = (int32_t*)(mmvq_smem + cols + (size_t)(cols >> 5) * sizeof(float));
    for (int i = threadIdx.x; i < (cols >> 4); i += blockDim.x)
        reinterpret_cast<uint4*>(sqx)[i] = reinterpret_cast<const uint4*>(qx)[i];
    for (int i = threadIdx.x; i < (cols >> 5); i += blockDim.x)
        sxs[i] = xs[i];
    for (int i = threadIdx.x; i < (cols >> 2); i += blockDim.x)
        sqsum[i] = mmvq_bytesum(reinterpret_cast<const uint32_t*>(qx)[i]);
    __syncthreads();
    const uint8_t* wrow = W + (long long)warp * row_bytes;
    int m = lane;
    int g = m >> 3;
    int b4 = (m & 7) << 2;
    int j0 = g << 1;
    float acc0 = 0.f, acc1 = 0.f;
    int sb = 0;
    // Pipelined pair loop: load both superblocks' data first, then compute.
    for (; sb + 1 < n_blocks; sb += 2) {
        const uint8_t* blk0 = wrow + (long long)sb * 144;
        const uint8_t* blk1 = blk0 + 144;
        uint32_t u0 = *reinterpret_cast<const uint32_t*>(blk0 + 16 + (m << 2));
        uint32_t u1 = *reinterpret_cast<const uint32_t*>(blk1 + 16 + (m << 2));
        uint32_t hd0 = *reinterpret_cast<const uint32_t*>(blk0);
        uint32_t hd1 = *reinterpret_cast<const uint32_t*>(blk1);
        uint32_t s0[3], s1[3];
        s0[0] = *reinterpret_cast<const uint32_t*>(blk0 + 4);
        s0[1] = *reinterpret_cast<const uint32_t*>(blk0 + 8);
        s0[2] = *reinterpret_cast<const uint32_t*>(blk0 + 12);
        s1[0] = *reinterpret_cast<const uint32_t*>(blk1 + 4);
        s1[1] = *reinterpret_cast<const uint32_t*>(blk1 + 8);
        s1[2] = *reinterpret_cast<const uint32_t*>(blk1 + 12);
        int r0 = sb * 256 + (g << 6) + b4;
        int r1 = r0 + 256;
        uint32_t xq00 = *(const uint32_t*)(sqx + r0);
        uint32_t xq01 = *(const uint32_t*)(sqx + r0 + 32);
        uint32_t xq10 = *(const uint32_t*)(sqx + r1);
        uint32_t xq11 = *(const uint32_t*)(sqx + r1 + 32);
        float A00, B00, A01, B01, A10, B10, A11, B11;
        mmvq_q4k_scales_from(s0, j0, fp16_to_fp32((uint16_t)(hd0 & 0xFFFF)),
                             fp16_to_fp32((uint16_t)(hd0 >> 16)), A00, B00, A01, B01);
        mmvq_q4k_scales_from(s1, j0, fp16_to_fp32((uint16_t)(hd1 & 0xFFFF)),
                             fp16_to_fp32((uint16_t)(hd1 >> 16)), A10, B10, A11, B11);
        acc0 = fmaf((float)mmvq_sudot4((int)(u0 & 0x0F0F0F0Fu), (int)xq00), A00 * sxs[r0 >> 5], acc0);
        acc0 = fmaf((float)mmvq_sudot4((int)((u0 >> 4) & 0x0F0F0F0Fu), (int)xq01), A01 * sxs[(r0 + 32) >> 5], acc0);
        acc0 = fmaf((float)sqsum[r0 >> 2], -B00 * sxs[r0 >> 5], acc0);
        acc0 = fmaf((float)sqsum[(r0 + 32) >> 2], -B01 * sxs[(r0 + 32) >> 5], acc0);
        acc1 = fmaf((float)mmvq_sudot4((int)(u1 & 0x0F0F0F0Fu), (int)xq10), A10 * sxs[r1 >> 5], acc1);
        acc1 = fmaf((float)mmvq_sudot4((int)((u1 >> 4) & 0x0F0F0F0Fu), (int)xq11), A11 * sxs[(r1 + 32) >> 5], acc1);
        acc1 = fmaf((float)sqsum[r1 >> 2], -B10 * sxs[r1 >> 5], acc1);
        acc1 = fmaf((float)sqsum[(r1 + 32) >> 2], -B11 * sxs[(r1 + 32) >> 5], acc1);
    }
    for (; sb < n_blocks; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 144;
        uint32_t u = *reinterpret_cast<const uint32_t*>(blk + 16 + (m << 2));
        uint32_t hd = *reinterpret_cast<const uint32_t*>(blk);
        uint32_t s[3];
        s[0] = *reinterpret_cast<const uint32_t*>(blk + 4);
        s[1] = *reinterpret_cast<const uint32_t*>(blk + 8);
        s[2] = *reinterpret_cast<const uint32_t*>(blk + 12);
        float A0, B0, A1, B1;
        mmvq_q4k_scales_from(s, j0, fp16_to_fp32((uint16_t)(hd & 0xFFFF)),
                             fp16_to_fp32((uint16_t)(hd >> 16)), A0, B0, A1, B1);
        int r = sb * 256 + (g << 6) + b4;
        uint32_t xq0 = *(const uint32_t*)(sqx + r);
        uint32_t xq1 = *(const uint32_t*)(sqx + r + 32);
        acc0 = fmaf((float)mmvq_sudot4((int)(u & 0x0F0F0F0Fu), (int)xq0), A0 * sxs[r >> 5], acc0);
        acc0 = fmaf((float)mmvq_sudot4((int)((u >> 4) & 0x0F0F0F0Fu), (int)xq1), A1 * sxs[(r + 32) >> 5], acc0);
        acc0 = fmaf((float)sqsum[r >> 2], -B0 * sxs[r >> 5], acc0);
        acc0 = fmaf((float)sqsum[(r + 32) >> 2], -B1 * sxs[(r + 32) >> 5], acc0);
    }
    mmvq_bfly2(acc0, acc1, use_dpp);
    if (lane == 0) y[warp] = acc0 + acc1;
}

// ---------------------------------------------------------------------------
// MMVQ-style Q8_0 GEMV (T-019, third dtype): same warp-per-row layout and
// shared-memory x staging as the Q4_K/Q6_K MMVQ kernels. Q8_0 weights are
// signed int8 directly (no nibble packing, no bias term), one fp16 scale
// per 32 values, so each lane dots one uint32 of weights against one uint32
// of staged quantized x. 128-value chunks (4 sub-blocks of 34 bytes).
// ---------------------------------------------------------------------------
__global__ void gemv_q8_0_mmvq_kernel(const uint8_t* __restrict__ W,
                                      const int8_t* __restrict__ qx,
                                      const float* __restrict__ xs,
                                      float* __restrict__ y,
                                      int rows, long long row_bytes,
                                      int n_blocks, int use_dpp) {
    extern __shared__ unsigned char mmvq_q8_0_smem[];
    int8_t* sqx = (int8_t*)mmvq_q8_0_smem;
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    int cols = n_blocks * 128;
    float* sxs = (float*)(mmvq_q8_0_smem + cols);
    for (int i = threadIdx.x; i < (cols >> 4); i += blockDim.x)
        reinterpret_cast<uint4*>(sqx)[i] = reinterpret_cast<const uint4*>(qx)[i];
    for (int i = threadIdx.x; i < (cols >> 5); i += blockDim.x)
        sxs[i] = xs[i];
    __syncthreads();
    const uint8_t* wrow = W + (long long)warp * row_bytes;
    int v = lane << 2;
    int sub = v >> 5;   // sub-block (32 values) within the 128-value chunk
    int off = v & 31;   // byte offset of the lane's 4 values in the sub-block
    float acc0 = 0.f, acc1 = 0.f;
    // Pipelined pair loop: load both chunks' data first, then compute.
    int sb = 0;
    for (; sb + 1 < n_blocks; sb += 2) {
        const uint8_t* b0 = wrow + ((long long)sb * 4 + sub) * 34;
        const uint8_t* b1 = wrow + ((long long)(sb + 1) * 4 + sub) * 34;
        float d0 = fp16_to_fp32(*(const uint16_t*)b0);
        float d1 = fp16_to_fp32(*(const uint16_t*)b1);
        uint32_t q0 = (uint32_t)(*(const uint16_t*)(b0 + 2 + off)) |
                      ((uint32_t)(*(const uint16_t*)(b0 + 4 + off)) << 16);
        uint32_t q1 = (uint32_t)(*(const uint16_t*)(b1 + 2 + off)) |
                      ((uint32_t)(*(const uint16_t*)(b1 + 4 + off)) << 16);
        uint32_t xq0 = *(const uint32_t*)(sqx + sb * 128 + v);
        uint32_t xq1 = *(const uint32_t*)(sqx + (sb + 1) * 128 + v);
        acc0 = fmaf((float)mmvq_sudot4((int)q0, (int)xq0), d0 * sxs[(sb * 128 + v) >> 5], acc0);
        acc1 = fmaf((float)mmvq_sudot4((int)q1, (int)xq1), d1 * sxs[((sb + 1) * 128 + v) >> 5], acc1);
    }
    for (; sb < n_blocks; ++sb) {
        const uint8_t* b = wrow + ((long long)sb * 4 + sub) * 34;
        float d = fp16_to_fp32(*(const uint16_t*)b);
        uint32_t q = (uint32_t)(*(const uint16_t*)(b + 2 + off)) |
                     ((uint32_t)(*(const uint16_t*)(b + 4 + off)) << 16);
        uint32_t xq = *(const uint32_t*)(sqx + sb * 128 + v);
        acc0 = fmaf((float)mmvq_sudot4((int)q, (int)xq), d * sxs[(sb * 128 + v) >> 5], acc0);
    }
    mmvq_bfly2(acc0, acc1, use_dpp);
    if (lane == 0) y[warp] = acc0 + acc1;
}


// ---------------------------------------------------------------------------
// MMVQ-style Q6_K GEMV (T-019, second dtype): same 256-thread warp-per-row
// layout and shared-memory x staging as the Q4_K MMVQ kernel, but the 6-bit
// values are packed into bytes (low 4 bits from ql, high 2 bits from qh)
// and dotted with sudot4, with the -32 bias folded in via a second dot
// against 0xE0E0E0E0 (signed -32 per byte). One scale per 16 values.
// ---------------------------------------------------------------------------
__global__ void gemv_q6k_mmvq_kernel(const uint8_t* __restrict__ W,
                                     const int8_t* __restrict__ qx,
                                     const float* __restrict__ xs,
                                     float* __restrict__ y,
                                     int rows, long long row_bytes,
                                     int n_blocks, int use_dpp) {
    extern __shared__ unsigned char mmvq_q6k_smem[];
    int8_t* sqx = (int8_t*)mmvq_q6k_smem;
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    int cols = n_blocks * 256;
    float* sxs = (float*)(mmvq_q6k_smem + cols);
    int32_t* sqsum = (int32_t*)(mmvq_q6k_smem + cols + (size_t)(cols >> 5) * sizeof(float));
    for (int i = threadIdx.x; i < (cols >> 4); i += blockDim.x)
        reinterpret_cast<uint4*>(sqx)[i] = reinterpret_cast<const uint4*>(qx)[i];
    for (int i = threadIdx.x; i < (cols >> 5); i += blockDim.x)
        sxs[i] = xs[i];
    for (int i = threadIdx.x; i < (cols >> 2); i += blockDim.x)
        sqsum[i] = mmvq_bytesum(reinterpret_cast<const uint32_t*>(qx)[i]);
    __syncthreads();
    const uint8_t* wrow = W + (long long)warp * row_bytes;
    float acc0 = 0.f, acc1 = 0.f;
    int sb = 0;
    // Pipelined pair loop: load both superblocks' data first, then compute.
    for (; sb + 1 < n_blocks; sb += 2) {
        const uint8_t* blk0 = wrow + (long long)sb * 210;
        const uint8_t* blk1 = blk0 + 210;
        float d0 = fp16_to_fp32(*(const uint16_t*)(blk0 + 208));
        float d1 = fp16_to_fp32(*(const uint16_t*)(blk1 + 208));
        uint32_t qlb0[2], qlb1[2];
        uint32_t qhb0[2], qhb1[2];
        uint8_t sc0[2], sc1[2];
        uint32_t xq0[2], xq1[2];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            int s = p * 8 + (lane >> 2);
            int v = s * 16 + (lane & 3) * 4;
            qlb0[p] = *(const uint32_t*)(blk0 + ((v >> 7) * 64 + (v & 31) + (((v >> 5) & 3) & 1) * 32));
            qhb0[p] = *(const uint32_t*)(blk0 + 128 + (v >> 7) * 32 + (v & 31));
            sc0[p] = *(const uint8_t*)(blk0 + 192 + s);
            xq0[p] = *(const uint32_t*)(sqx + sb * 256 + v);
            qlb1[p] = *(const uint32_t*)(blk1 + ((v >> 7) * 64 + (v & 31) + (((v >> 5) & 3) & 1) * 32));
            qhb1[p] = *(const uint32_t*)(blk1 + 128 + (v >> 7) * 32 + (v & 31));
            sc1[p] = *(const uint8_t*)(blk1 + 192 + s);
            xq1[p] = *(const uint32_t*)(sqx + (sb + 1) * 256 + v);
        }
        float& acc_lo = acc0;
        float& acc_hi = acc1;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            int s = p * 8 + (lane >> 2);
            int v = s * 16 + (lane & 3) * 4;
            // Pack 4 values into a uint32 byte-wise.
            uint32_t packed = 0;
            int sh = 2 * ((v >> 5) & 3);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t qlb = (qlb0[p] >> (8 * j)) & 0xFFu;
                uint32_t low = ((v >> 5) & 3) < 2 ? (qlb & 0xFu) : (qlb >> 4);
                uint32_t high = ((qhb0[p] >> (8 * j)) >> sh) & 3u;
                packed |= ((low | (high << 4)) & 0x3Fu) << (8 * j);
            }
            float P0 = d0 * (float)(int8_t)sc0[p] * sxs[(sb * 256 + v) >> 5];
            acc_lo = fmaf((float)mmvq_sudot4((int)packed, (int)xq0[p]), P0, acc_lo);
            acc_lo = fmaf((float)sqsum[(sb * 256 + v) >> 2], -32.f * P0, acc_lo);
            uint32_t packed1 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t qlb = (qlb1[p] >> (8 * j)) & 0xFFu;
                uint32_t low = ((v >> 5) & 3) < 2 ? (qlb & 0xFu) : (qlb >> 4);
                uint32_t high = ((qhb1[p] >> (8 * j)) >> sh) & 3u;
                packed1 |= ((low | (high << 4)) & 0x3Fu) << (8 * j);
            }
            float P1 = d1 * (float)(int8_t)sc1[p] * sxs[((sb + 1) * 256 + v) >> 5];
            acc_hi = fmaf((float)mmvq_sudot4((int)packed1, (int)xq1[p]), P1, acc_hi);
            acc_hi = fmaf((float)sqsum[((sb + 1) * 256 + v) >> 2], -32.f * P1, acc_hi);
        }
    }
    for (; sb < n_blocks; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 210;
        float d = fp16_to_fp32(*(const uint16_t*)(blk + 208));
        float acc = 0.f;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            int s = p * 8 + (lane >> 2);
            int v = s * 16 + (lane & 3) * 4;
            uint32_t qlb0 = *(const uint32_t*)(blk + ((v >> 7) * 64 + (v & 31) + (((v >> 5) & 3) & 1) * 32));
            uint32_t qhb = *(const uint32_t*)(blk + 128 + (v >> 7) * 32 + (v & 31));
            uint8_t sc = *(const uint8_t*)(blk + 192 + s);
            uint32_t xq = *(const uint32_t*)(sqx + sb * 256 + v);
            uint32_t packed = 0;
            int sh = 2 * ((v >> 5) & 3);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t qlb = (qlb0 >> (8 * j)) & 0xFFu;
                uint32_t low = ((v >> 5) & 3) < 2 ? (qlb & 0xFu) : (qlb >> 4);
                uint32_t high = ((qhb >> (8 * j)) >> sh) & 3u;
                packed |= ((low | (high << 4)) & 0x3Fu) << (8 * j);
            }
            float P = d * (float)(int8_t)sc * sxs[(sb * 256 + v) >> 5];
            acc = fmaf((float)mmvq_sudot4((int)packed, (int)xq), P, acc);
            acc = fmaf((float)sqsum[(sb * 256 + v) >> 2], -32.f * P, acc);
        }
        acc0 += acc;
    }
    mmvq_bfly2(acc0, acc1, use_dpp);
    if (lane == 0) y[warp] = acc0 + acc1;
}

// Descriptor-based MMVQ group kernel (T-026): several GEMV jobs over one
// shared input in a single launch. Each warp computes one output row of
// one descriptor; the quantized activation is staged once per block.
// mode: 0 = Q4_K, 1 = Q6_K. row_cum is the prefix sum of descriptor rows.
//
// T-037: kFixedMode specializes the kernel to one dtype. The mixed variant
// carries both row bodies — on gfx1151 that lands at VGPR 118 + a 16-byte
// spill, over the occupancy cliff, while the same Q4_K body alone fits in
// ~73 VGPR with no spill. A group whose descriptors are all one dtype can
// use the specialized variant and drop the unused body; the engine splits
// mixed groups into per-dtype runs (TEZLLM_T037_GROUP_SPEC) so every launch
// reaches the kernel as single-dtype where possible.
struct MmvqGroupDesc {
    const uint8_t* w;
    float* y;
    long long row_bytes;
    int32_t rows;
    int32_t cols;
    int32_t mode;
    int32_t n_blocks;
};

template <int kFixedMode>  // -1 = per-descriptor mode; 0 = Q4_K only; 1 = Q6_K only
__global__ void gemv_mmvq_group_kernel_t(const MmvqGroupDesc* __restrict__ descs,
                                         const int32_t* __restrict__ row_cum,
                                         int32_t n_groups, int32_t total_rows,
                                         const int8_t* __restrict__ qx,
                                         const float* __restrict__ xs,
                                         int32_t cols, int use_dpp) {
    extern __shared__ unsigned char mmvq_group_smem[];
    int8_t* sqx = (int8_t*)mmvq_group_smem;
    float* sxs = (float*)(mmvq_group_smem + cols);
    int32_t* sqsum = (int32_t*)(mmvq_group_smem + cols + (size_t)(cols >> 5) * sizeof(float));
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < (cols >> 4); i += blockDim.x)
        reinterpret_cast<uint4*>(sqx)[i] = reinterpret_cast<const uint4*>(qx)[i];
    for (int i = threadIdx.x; i < (cols >> 5); i += blockDim.x)
        sxs[i] = xs[i];
    for (int i = threadIdx.x; i < (cols >> 2); i += blockDim.x)
        sqsum[i] = mmvq_bytesum(reinterpret_cast<const uint32_t*>(qx)[i]);
    __syncthreads();
    if (warp >= total_rows) return;
    int gi = 0;
    while (gi + 1 < n_groups && warp >= row_cum[gi + 1]) ++gi;
    const MmvqGroupDesc& d = descs[gi];
    int local_row = warp - row_cum[gi];
    const uint8_t* wrow = d.w + (long long)local_row * d.row_bytes;
    int mode = (kFixedMode >= 0) ? kFixedMode : d.mode;
    float acc = (mode == 0)
        ? mmvq_q4k_row(wrow, sqx, sxs, sqsum, lane, d.n_blocks, use_dpp)
        : mmvq_q6k_row(wrow, sqx, sxs, sqsum, lane, d.n_blocks, use_dpp);
    if (lane == 0) d.y[local_row] = acc;
}
// Q4_K MMVQ with 2 warps per row (T-027): a warp pair splits the row's
// superblocks in half, then reduces via shared memory. 8 rows per
// 256-thread block; x staged once per block as in the warp-per-row kernel.
__global__ void gemv_q4k_mmvq_2warp_kernel(const uint8_t* __restrict__ W,
                                           const int8_t* __restrict__ qx,
                                           const float* __restrict__ xs,
                                           float* __restrict__ y,
                                           int rows, long long row_bytes,
                                           int n_blocks, int use_dpp) {
    extern __shared__ unsigned char mmvq_2warp_smem[];
    int8_t* sqx = (int8_t*)mmvq_2warp_smem;
    int cols = n_blocks * 256;
    float* sxs = (float*)(mmvq_2warp_smem + cols);
    int32_t* sqsum = (int32_t*)(mmvq_2warp_smem + cols + (size_t)(cols >> 5) * sizeof(float));
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int row = warp >> 1;
    int half = warp & 1;
    for (int i = threadIdx.x; i < (cols >> 4); i += blockDim.x)
        reinterpret_cast<uint4*>(sqx)[i] = reinterpret_cast<const uint4*>(qx)[i];
    for (int i = threadIdx.x; i < (cols >> 5); i += blockDim.x)
        sxs[i] = xs[i];
    for (int i = threadIdx.x; i < (cols >> 2); i += blockDim.x)
        sqsum[i] = mmvq_bytesum(reinterpret_cast<const uint32_t*>(qx)[i]);
    __syncthreads();
    if (row >= rows) return;
    int half_blocks = (n_blocks + 1) >> 1;
    int sb0 = half * half_blocks;
    int cnt = min(half_blocks, n_blocks - sb0);
    float acc = mmvq_q4k_row_range(W + (long long)row * row_bytes, sqx, sxs, sqsum,
                                   lane, sb0, cnt, use_dpp);
    __shared__ float pair_acc[16];
    if (lane == 0) pair_acc[warp] = acc;
    __syncthreads();
    if (half == 0 && lane == 0) y[row] = pair_acc[warp] + pair_acc[warp + 1];
}

// Persistent Q4_K MMVQ (T-028 fallback): each block stages the quantized
// activation once, then loops over its rows (stride = warps per block),
// so the staging cost amortizes across many rows per block instead of
// one block per row-batch.
__global__ void gemv_q4k_mmvq_persistent_kernel(const uint8_t* __restrict__ W,
                                                const int8_t* __restrict__ qx,
                                                const float* __restrict__ xs,
                                                float* __restrict__ y,
                                                int rows, long long row_bytes,
                                                int n_blocks, int use_dpp) {
    extern __shared__ unsigned char mmvq_persist_smem[];
    int8_t* sqx = (int8_t*)mmvq_persist_smem;
    int cols = n_blocks * 256;
    float* sxs = (float*)(mmvq_persist_smem + cols);
    int32_t* sqsum = (int32_t*)(mmvq_persist_smem + cols + (size_t)(cols >> 5) * sizeof(float));
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int warps_per_block = blockDim.x >> 5;
    for (int i = threadIdx.x; i < (cols >> 4); i += blockDim.x)
        reinterpret_cast<uint4*>(sqx)[i] = reinterpret_cast<const uint4*>(qx)[i];
    for (int i = threadIdx.x; i < (cols >> 5); i += blockDim.x)
        sxs[i] = xs[i];
    for (int i = threadIdx.x; i < (cols >> 2); i += blockDim.x)
        sqsum[i] = mmvq_bytesum(reinterpret_cast<const uint32_t*>(qx)[i]);
    __syncthreads();
    for (int row = warp; row < rows; row += gridDim.x * warps_per_block) {
        float acc = mmvq_q4k_row(W + (long long)row * row_bytes, sqx, sxs, sqsum, lane, n_blocks,
                                 use_dpp);
        if (lane == 0) y[row] = acc;
    }
}


// ---------------------------------------------------------------------------
// Fast Qwen4 GEMM/GEMV (T-021): same warp-per-row layout as the GEMM kernels
// below, but the activations are pre-quantized to int8 (one scale per 32
// values, via quantize_x8_rows_kernel) and staged once per block in shared
// memory, so the dot runs on v_dot4_i32_i8 instead of fp32 FMA chains over
// fp32 activations re-read from global memory by every warp. The shared
// staging is tiled (<= 1024 cols per tile) so B=8 fits in dynamic shared
// memory for any cols. Bias terms (-min / -32) fold in via precomputed
// per-4-byte shared byte sums, as in the Qwen3 MMVQ kernels.
// ---------------------------------------------------------------------------

// Quantize `n_rows` activation rows [n_rows][cols] to int8 (per-32 max-abs
// scale, one warp per 32-value block), mirroring quantize_x8_mmvq_kernel.
__global__ void quantize_x8_rows_kernel(const float* __restrict__ x,
                                        int8_t* __restrict__ qx,
                                        float* __restrict__ xs,
                                        int n_rows, int cols) {
    int per_row = cols >> 5;
    int row = blockIdx.x / per_row;
    int b = blockIdx.x - row * per_row;
    int lane = threadIdx.x & 31;
    if (row >= n_rows) return;
    int base = row * cols + b * 32;
    float v = x[base + lane];
    float m = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, m, off));
    float scale = (m > 0.f) ? m / 127.f : 1.f;
    int q = (int)lrintf(v / scale);
    q = max(-127, min(127, q));
    qx[base + lane] = (int8_t)q;
    if (lane == 0) xs[row * per_row + b] = scale;
}

template <int B>
__global__ void gemm_q4k_fast_kernel(const uint8_t* __restrict__ W,
                                     const int8_t* __restrict__ QX,
                                     const float* __restrict__ XS,
                                     float* __restrict__ Y,
                                     int rows, long long row_bytes,
                                     int n_blocks, int cols) {
    // Direct global int8 loads (L2-resident for B <= 8: the quantized
    // inputs are B * cols bytes, <= 64 KB) instead of shared-memory
    // staging: staging + __syncthreads cost more than the L2 loads
    // they replace at B >= 2, where every warp reads the same inputs.
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    bool valid = warp < rows;
    const uint8_t* wrow = W + (long long)min(warp, rows - 1) * row_bytes;
    int m = lane, g = m >> 3, b4 = (m & 7) << 2, j0 = g << 1;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.f;
    for (int sb = 0; sb < n_blocks; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 144;
        uint32_t u = *reinterpret_cast<const uint32_t*>(blk + 16 + (m << 2));
        uint32_t hd = *reinterpret_cast<const uint32_t*>(blk);
        uint32_t s[3] = { *reinterpret_cast<const uint32_t*>(blk + 4),
                          *reinterpret_cast<const uint32_t*>(blk + 8),
                          *reinterpret_cast<const uint32_t*>(blk + 12) };
        float A0, B0, A1, B1;
        mmvq_q4k_scales_from(s, j0, fp16_to_fp32((uint16_t)(hd & 0xFFFF)),
                             fp16_to_fp32((uint16_t)(hd >> 16)), A0, B0, A1, B1);
        int r = (g << 6) + b4;
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const int8_t* qrow = QX + (long long)t * cols + sb * 256;
            uint32_t xq0 = *(const uint32_t*)(qrow + r);
            uint32_t xq1 = *(const uint32_t*)(qrow + r + 32);
            float sc0 = XS[(long long)t * (cols >> 5) + (sb << 3) + (r >> 5)];
            float sc1 = XS[(long long)t * (cols >> 5) + (sb << 3) + ((r + 32) >> 5)];
            acc[t] = fmaf((float)mmvq_sudot4((int)(u & 0x0F0F0F0Fu), (int)xq0), A0 * sc0, acc[t]);
            acc[t] = fmaf((float)mmvq_sudot4((int)((u >> 4) & 0x0F0F0F0Fu), (int)xq1), A1 * sc1, acc[t]);
            acc[t] = fmaf((float)mmvq_sudot4(0x01010101, (int)xq0), -B0 * sc0, acc[t]);
            acc[t] = fmaf((float)mmvq_sudot4(0x01010101, (int)xq1), -B1 * sc1, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
        float accv = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            accv += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, accv, off);
        if (valid && lane == 0) Y[(long long)t * rows + warp] = accv;
    }
}

template <int B>
__global__ void gemm_q6k_fast_kernel(const uint8_t* __restrict__ W,
                                     const int8_t* __restrict__ QX,
                                     const float* __restrict__ XS,
                                     float* __restrict__ Y,
                                     int rows, long long row_bytes,
                                     int n_blocks, int cols) {
    extern __shared__ unsigned char fast_gemm_smem[];
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    bool valid = warp < rows;
    const uint8_t* wrow = W + (long long)min(warp, rows - 1) * row_bytes;
    float acc0[B], acc1[B];
#pragma unroll
    for (int t = 0; t < B; ++t) { acc0[t] = 0.f; acc1[t] = 0.f; }
    for (int sb0 = 0; sb0 < n_blocks; sb0 += 8) {
        int nsb = min(8, n_blocks - sb0);
        int tcols = nsb * 256;
        int8_t* sqx = (int8_t*)fast_gemm_smem;
        float* sxs = (float*)(fast_gemm_smem + B * tcols);
        for (int i = threadIdx.x; i < B * (tcols >> 4); i += blockDim.x) {
            int t = i / (tcols >> 4);
            int j = i % (tcols >> 4);
            reinterpret_cast<uint4*>(sqx)[i] =
                reinterpret_cast<const uint4*>(QX + (long long)t * cols + sb0 * 256)[j];
        }
        for (int i = threadIdx.x; i < B * (tcols >> 5); i += blockDim.x) {
            int t = i / (tcols >> 5);
            int j = i % (tcols >> 5);
            sxs[i] = XS[(long long)t * (cols >> 5) + (sb0 << 3) + j];
        }
        __syncthreads();
        for (int tsb = 0; tsb < nsb; ++tsb) {
            const uint8_t* blk = wrow + (long long)(sb0 + tsb) * 210;
            float d = fp16_to_fp32(*(const uint16_t*)(blk + 208));
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                int s = p * 8 + (lane >> 2);
                int v = s * 16 + (lane & 3) * 4;
                uint32_t qlb = *(const uint32_t*)(blk + ((v >> 7) * 64 + (v & 31) + (((v >> 5) & 3) & 1) * 32));
                uint32_t qhb = *(const uint32_t*)(blk + 128 + (v >> 7) * 32 + (v & 31));
                uint8_t sc = *(const uint8_t*)(blk + 192 + s);
                int r = tsb * 256 + v;
                uint32_t packed = 0;
                int sh = 2 * ((v >> 5) & 3);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t qlbj = (qlb >> (8 * j)) & 0xFFu;
                    uint32_t low = ((v >> 5) & 3) < 2 ? (qlbj & 0xFu) : (qlbj >> 4);
                    uint32_t high = ((qhb >> (8 * j)) >> sh) & 3u;
                    packed |= ((low | (high << 4)) & 0x3Fu) << (8 * j);
                }
#pragma unroll
                for (int t = 0; t < B; ++t) {
                    uint32_t xq = *(const uint32_t*)(sqx + t * tcols + r);
                    float P = d * (float)(int8_t)sc * sxs[t * (tcols >> 5) + (r >> 5)];
                    float& acc = (tsb & 1) ? acc1[t] : acc0[t];
                    acc = fmaf((float)mmvq_sudot4((int)packed, (int)xq), P, acc);
                    acc = fmaf((float)mmvq_sudot4(0x01010101, (int)xq), -32.f * P, acc);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
        float acc = acc0[t] + acc1[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc, off);
        if (valid && lane == 0) Y[(long long)t * rows + warp] = acc;
    }
}

template <int B>
__global__ void gemm_q8_0_fast_kernel(const uint8_t* __restrict__ W,
                                      const int8_t* __restrict__ QX,
                                      const float* __restrict__ XS,
                                      float* __restrict__ Y,
                                      int rows, long long row_bytes,
                                      int cols) {
    extern __shared__ unsigned char fast_gemm_smem[];
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    bool valid = warp < rows;
    const uint8_t* wrow = W + (long long)min(warp, rows - 1) * row_bytes;
    float acc0[B], acc1[B];
#pragma unroll
    for (int t = 0; t < B; ++t) { acc0[t] = 0.f; acc1[t] = 0.f; }
    int n_chunks = cols >> 7;
    for (int c0 = 0; c0 < n_chunks; c0 += 16) {
        int nch = min(16, n_chunks - c0);
        int tcols = nch * 128;
        int8_t* sqx = (int8_t*)fast_gemm_smem;
        float* sxs = (float*)(fast_gemm_smem + B * tcols);
        for (int i = threadIdx.x; i < B * (tcols >> 4); i += blockDim.x) {
            int t = i / (tcols >> 4);
            int j = i % (tcols >> 4);
            reinterpret_cast<uint4*>(sqx)[i] =
                reinterpret_cast<const uint4*>(QX + (long long)t * cols + c0 * 128)[j];
        }
        for (int i = threadIdx.x; i < B * (tcols >> 5); i += blockDim.x) {
            int t = i / (tcols >> 5);
            int j = i % (tcols >> 5);
            sxs[i] = XS[(long long)t * (cols >> 5) + (c0 << 2) + j];
        }
        __syncthreads();
        for (int tc = 0; tc < nch; ++tc) {
            int v0 = (c0 + tc) * 128 + (lane << 2);
            int r0 = v0 & 31;
            const uint8_t* blk = wrow + (long long)(v0 >> 5) * 34;
            float d = fp16_to_fp32(*(const uint16_t*)blk);
            uint32_t q = (uint32_t)(*(const uint16_t*)(blk + 2 + r0)) |
                         ((uint32_t)(*(const uint16_t*)(blk + 4 + r0)) << 16);
            int r = tc * 128 + (lane << 2);
#pragma unroll
            for (int t = 0; t < B; ++t) {
                uint32_t xq = *(const uint32_t*)(sqx + t * tcols + r);
                float P = d * sxs[t * (tcols >> 5) + (r >> 5)];
                float& acc = (tc & 1) ? acc1[t] : acc0[t];
                acc = fmaf((float)mmvq_sudot4((int)q, (int)xq), P, acc);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
        float acc = acc0[t] + acc1[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc, off);
        if (valid && lane == 0) Y[(long long)t * rows + warp] = acc;
    }
}

template <int B>
__global__ void gemm_q4k_warp_kernel(const uint8_t* __restrict__ W,
                                     const float* __restrict__ X,
                                     float* __restrict__ Y,
                                     int rows, long long row_bytes,
                                     int n_blocks, int cols) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    const uint8_t* wrow = W + (long long)warp * row_bytes;
    int m = lane;
    int g = m >> 3;
    int b4 = (m & 7) << 2;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.f;
    for (int sb = 0; sb < n_blocks; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 144;
        uint32_t u  = *reinterpret_cast<const uint32_t*>(blk + 16 + (m << 2));
        uint32_t hd = *reinterpret_cast<const uint32_t*>(blk);
        uint32_t s0 = *reinterpret_cast<const uint32_t*>(blk + 4);
        uint32_t s1 = *reinterpret_cast<const uint32_t*>(blk + 8);
        uint32_t s2 = *reinterpret_cast<const uint32_t*>(blk + 12);
        float d = fp16_to_fp32((uint16_t)(hd & 0xFFFF));
        float dmin = fp16_to_fp32((uint16_t)(hd >> 16));
        int j0 = g << 1;
        auto byteat = [&](int j) -> uint8_t {
            uint32_t w = j < 4 ? s0 : (j < 8 ? s1 : s2);
            return (uint8_t)(w >> (8 * (j & 3)));
        };
        uint8_t sj0 = byteat(j0), sj1 = byteat(j0 + 1);
        uint8_t sm0 = byteat(j0 + 4), sm1 = byteat(j0 + 5);
        float A0, B0, A1, B1;
        if (j0 < 4) {
            A0 = d * (float)(sj0 & 63);  B0 = dmin * (float)(sm0 & 63);
            A1 = d * (float)(sj1 & 63);  B1 = dmin * (float)(sm1 & 63);
        } else {
            A0 = d * (float)((sm0 & 0xF) | ((byteat(j0 - 4) >> 6) << 4));
            B0 = dmin * (float)((sm0 >> 4) | ((sj0 >> 6) << 4));
            A1 = d * (float)((sm1 & 0xF) | ((byteat(j0 - 3) >> 6) << 4));
            B1 = dmin * (float)((sm1 >> 4) | ((sj1 >> 6) << 4));
        }
        int r = sb * 256 + (g << 6) + b4;
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xt = X + (long long)t * cols + r;
            float4 xl = *reinterpret_cast<const float4*>(xt);
            float4 xh = *reinterpret_cast<const float4*>(xt + 32);
            acc[t] = fmaf(fmaf(A0, (float)(u & 0xFu),         -B0), xl.x, acc[t]);
            acc[t] = fmaf(fmaf(A0, (float)((u >> 8)  & 0xFu), -B0), xl.y, acc[t]);
            acc[t] = fmaf(fmaf(A0, (float)((u >> 16) & 0xFu), -B0), xl.z, acc[t]);
            acc[t] = fmaf(fmaf(A0, (float)((u >> 24) & 0xFu), -B0), xl.w, acc[t]);
            acc[t] = fmaf(fmaf(A1, (float)((u >> 4)  & 0xFu), -B1), xh.x, acc[t]);
            acc[t] = fmaf(fmaf(A1, (float)((u >> 12) & 0xFu), -B1), xh.y, acc[t]);
            acc[t] = fmaf(fmaf(A1, (float)((u >> 20) & 0xFu), -B1), xh.z, acc[t]);
            acc[t] = fmaf(fmaf(A1, (float)(u >> 28),          -B1), xh.w, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[t] += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc[t], off);
        if (lane == 0) Y[(long long)t * rows + warp] = acc[t];
    }
}

template <int B>
__global__ void gemm_q6k_warp_kernel(const uint8_t* __restrict__ W,
                                     const float* __restrict__ X,
                                     float* __restrict__ Y,
                                     int rows, long long row_bytes,
                                     int n_blocks, int cols) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    const uint8_t* wrow = W + (long long)min(warp, rows - 1) * row_bytes;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.f;
    for (int sb = 0; sb < n_blocks; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 210;
        uint16_t sc[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) sc[i] = *(const uint16_t*)(blk + 192 + i);
        float d = fp16_to_fp32(*(const uint16_t*)(blk + 208));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int c = lane + 32 * k;
            int n = c >> 6, g = (c >> 4) & 3, m = c & 15, l = m << 1;
            uint16_t ql = *(const uint16_t*)(blk + n*64 + l + ((g & 1) ? 32 : 0));
            uint16_t qh = *(const uint16_t*)(blk + 128 + n*32 + l);
            int v_off = n*128 + (g << 5) + l;
            int p_idx = n*8 + (m >> 3) + (g << 1);
            float P = d * (float)(int8_t)(sc[p_idx] & 0xFF);
            int sh = 2 * g;
            bool low = g < 2;
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const float* xt = X + (long long)t * cols + sb * 256 + v_off;
                float2 xv = *reinterpret_cast<const float2*>(xt);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t qb = (ql >> (8*j)) & 0xFF;
                    uint32_t hb = (qh >> (8*j + sh)) & 3;
                    int q6 = (int)((low ? (qb & 0xF) : (qb >> 4)) | (hb << 4)) - 32;
                    acc[t] = fmaf(P * (float)q6, j == 0 ? xv.x : xv.y, acc[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[t] += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc[t], off);
        if (lane == 0) Y[(long long)t * rows + warp] = acc[t];
    }
}

template <int B>
__global__ void gemm_q8_0_warp_kernel(const uint8_t* __restrict__ W,
                                      const float* __restrict__ X,
                                      float* __restrict__ Y,
                                      int rows, long long row_bytes,
                                      int cols) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    const uint8_t* wrow = W + (long long)warp * row_bytes;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.f;
    int n_iter = cols >> 7;
    for (int it = 0; it < n_iter; ++it) {
        int v0 = (it << 7) + (lane << 2);
        int b = v0 >> 5;
        int r0 = v0 & 31;
        const uint8_t* blk = wrow + (long long)b * 34;
        float d = fp16_to_fp32(*(const uint16_t*)blk);
        uint16_t q01 = *(const uint16_t*)(blk + 2 + r0);
        uint16_t q23 = *(const uint16_t*)(blk + 4 + r0);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xt = X + (long long)t * cols + v0;
            float4 xv = *reinterpret_cast<const float4*>(xt);
            acc[t] = fmaf((float)(int8_t)(q01 & 0xFF) * d, xv.x, acc[t]);
            acc[t] = fmaf((float)(int8_t)(q01 >> 8) * d, xv.y, acc[t]);
            acc[t] = fmaf((float)(int8_t)(q23 & 0xFF) * d, xv.z, acc[t]);
            acc[t] = fmaf((float)(int8_t)(q23 >> 8) * d, xv.w, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[t] += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc[t], off);
        if (lane == 0) Y[(long long)t * rows + warp] = acc[t];
    }
}

// Generic batched GEMM for every other dtype (and misaligned shapes): one
// warp per row, lanes stride over cols, dequant_at once per element reused
// across all B rows. Slower than the fast paths but correct everywhere.
template <int MODE, int B>
__global__ void gemm_kernel(const uint8_t* __restrict__ W,
                            const float* __restrict__ X,
                            float* __restrict__ Y,
                            int rows, int cols, long long row_bytes) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    const uint8_t* wrow = W + (long long)warp * row_bytes;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.f;
    for (int i = lane; i < cols; i += 32) {
        float w = dequant_at<MODE>(wrow, i);
#pragma unroll
        for (int t = 0; t < B; ++t) acc[t] = fmaf(w, X[(long long)t * cols + i], acc[t]);
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[t] += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc[t], off);
        if (lane == 0) Y[(long long)t * rows + warp] = acc[t];
    }
}

// Token-tiled warp-per-row GEMM (T-038): one warp handles one weight row
// and BT consecutive token rows, so the chunk size can exceed the
// accumulator budget of the B-templated kernels above (BT=16 keeps VGPR
// bounded at any chunk). The grid is rows * ceil(n_tokens / BT) warps;
// callers pad X/Y to a multiple of BT. Bit-identical to the B-templated
// kernels: same dequant, same FMA order per token, same shuffle reduce.
template <int BT>
__global__ void gemm_q4k_warp_tile_kernel(const uint8_t* __restrict__ W,
                                     const float* __restrict__ X,
                                     float* __restrict__ Y,
                                     int rows, long long row_bytes,
                                     int n_blocks, int cols) {
    int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int tile = wid / rows;
    int warp = wid % rows;
    int t0 = tile * BT;
    const uint8_t* wrow = W + (long long)warp * row_bytes;
    int m = lane;
    int g = m >> 3;
    int b4 = (m & 7) << 2;
    float acc[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) acc[t] = 0.f;
    for (int sb = 0; sb < n_blocks; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 144;
        uint32_t u  = *reinterpret_cast<const uint32_t*>(blk + 16 + (m << 2));
        uint32_t hd = *reinterpret_cast<const uint32_t*>(blk);
        uint32_t s0 = *reinterpret_cast<const uint32_t*>(blk + 4);
        uint32_t s1 = *reinterpret_cast<const uint32_t*>(blk + 8);
        uint32_t s2 = *reinterpret_cast<const uint32_t*>(blk + 12);
        float d = fp16_to_fp32((uint16_t)(hd & 0xFFFF));
        float dmin = fp16_to_fp32((uint16_t)(hd >> 16));
        int j0 = g << 1;
        auto byteat = [&](int j) -> uint8_t {
            uint32_t w = j < 4 ? s0 : (j < 8 ? s1 : s2);
            return (uint8_t)(w >> (8 * (j & 3)));
        };
        uint8_t sj0 = byteat(j0), sj1 = byteat(j0 + 1);
        uint8_t sm0 = byteat(j0 + 4), sm1 = byteat(j0 + 5);
        float A0, B0, A1, B1;
        if (j0 < 4) {
            A0 = d * (float)(sj0 & 63);  B0 = dmin * (float)(sm0 & 63);
            A1 = d * (float)(sj1 & 63);  B1 = dmin * (float)(sm1 & 63);
        } else {
            A0 = d * (float)((sm0 & 0xF) | ((byteat(j0 - 4) >> 6) << 4));
            B0 = dmin * (float)((sm0 >> 4) | ((sj0 >> 6) << 4));
            A1 = d * (float)((sm1 & 0xF) | ((byteat(j0 - 3) >> 6) << 4));
            B1 = dmin * (float)((sm1 >> 4) | ((sj1 >> 6) << 4));
        }
        int r = sb * 256 + (g << 6) + b4;
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const float* xt = X + (long long)(t0 + t) * cols + r;
            float4 xl = *reinterpret_cast<const float4*>(xt);
            float4 xh = *reinterpret_cast<const float4*>(xt + 32);
            acc[t] = fmaf(fmaf(A0, (float)(u & 0xFu),         -B0), xl.x, acc[t]);
            acc[t] = fmaf(fmaf(A0, (float)((u >> 8)  & 0xFu), -B0), xl.y, acc[t]);
            acc[t] = fmaf(fmaf(A0, (float)((u >> 16) & 0xFu), -B0), xl.z, acc[t]);
            acc[t] = fmaf(fmaf(A0, (float)((u >> 24) & 0xFu), -B0), xl.w, acc[t]);
            acc[t] = fmaf(fmaf(A1, (float)((u >> 4)  & 0xFu), -B1), xh.x, acc[t]);
            acc[t] = fmaf(fmaf(A1, (float)((u >> 12) & 0xFu), -B1), xh.y, acc[t]);
            acc[t] = fmaf(fmaf(A1, (float)((u >> 20) & 0xFu), -B1), xh.z, acc[t]);
            acc[t] = fmaf(fmaf(A1, (float)(u >> 28),          -B1), xh.w, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < BT; ++t) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[t] += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc[t], off);
        if (lane == 0) Y[(long long)(t0 + t) * rows + warp] = acc[t];
    }
}


template <int BT>
__global__ void gemm_q6k_warp_tile_kernel(const uint8_t* __restrict__ W,
                                     const float* __restrict__ X,
                                     float* __restrict__ Y,
                                     int rows, long long row_bytes,
                                     int n_blocks, int cols) {
    int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int tile = wid / rows;
    int warp = wid % rows;
    int t0 = tile * BT;
    const uint8_t* wrow = W + (long long)min(warp, rows - 1) * row_bytes;
    float acc[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) acc[t] = 0.f;
    for (int sb = 0; sb < n_blocks; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 210;
        uint16_t sc[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) sc[i] = *(const uint16_t*)(blk + 192 + i);
        float d = fp16_to_fp32(*(const uint16_t*)(blk + 208));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int c = lane + 32 * k;
            int n = c >> 6, g = (c >> 4) & 3, m = c & 15, l = m << 1;
            uint16_t ql = *(const uint16_t*)(blk + n*64 + l + ((g & 1) ? 32 : 0));
            uint16_t qh = *(const uint16_t*)(blk + 128 + n*32 + l);
            int v_off = n*128 + (g << 5) + l;
            int p_idx = n*8 + (m >> 3) + (g << 1);
            float P = d * (float)(int8_t)(sc[p_idx] & 0xFF);
            int sh = 2 * g;
            bool low = g < 2;
#pragma unroll
            for (int t = 0; t < BT; ++t) {
                const float* xt = X + (long long)(t0 + t) * cols + sb * 256 + v_off;
                float2 xv = *reinterpret_cast<const float2*>(xt);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t qb = (ql >> (8*j)) & 0xFF;
                    uint32_t hb = (qh >> (8*j + sh)) & 3;
                    int q6 = (int)((low ? (qb & 0xF) : (qb >> 4)) | (hb << 4)) - 32;
                    acc[t] = fmaf(P * (float)q6, j == 0 ? xv.x : xv.y, acc[t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < BT; ++t) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[t] += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc[t], off);
        if (lane == 0) Y[(long long)(t0 + t) * rows + warp] = acc[t];
    }
}


template <int BT>
__global__ void gemm_q8_0_warp_tile_kernel(const uint8_t* __restrict__ W,
                                      const float* __restrict__ X,
                                      float* __restrict__ Y,
                                      int rows, long long row_bytes,
                                      int cols) {
    int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int tile = wid / rows;
    int warp = wid % rows;
    int t0 = tile * BT;
    const uint8_t* wrow = W + (long long)warp * row_bytes;
    float acc[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) acc[t] = 0.f;
    int n_iter = cols >> 7;
    for (int it = 0; it < n_iter; ++it) {
        int v0 = (it << 7) + (lane << 2);
        int b = v0 >> 5;
        int r0 = v0 & 31;
        const uint8_t* blk = wrow + (long long)b * 34;
        float d = fp16_to_fp32(*(const uint16_t*)blk);
        uint16_t q01 = *(const uint16_t*)(blk + 2 + r0);
        uint16_t q23 = *(const uint16_t*)(blk + 4 + r0);
#pragma unroll
        for (int t = 0; t < BT; ++t) {
            const float* xt = X + (long long)(t0 + t) * cols + v0;
            float4 xv = *reinterpret_cast<const float4*>(xt);
            acc[t] = fmaf((float)(int8_t)(q01 & 0xFF) * d, xv.x, acc[t]);
            acc[t] = fmaf((float)(int8_t)(q01 >> 8) * d, xv.y, acc[t]);
            acc[t] = fmaf((float)(int8_t)(q23 & 0xFF) * d, xv.z, acc[t]);
            acc[t] = fmaf((float)(int8_t)(q23 >> 8) * d, xv.w, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < BT; ++t) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[t] += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc[t], off);
        if (lane == 0) Y[(long long)(t0 + t) * rows + warp] = acc[t];
    }
}


template <int MODE, int BT>
__global__ void gemm_tile_kernel(const uint8_t* __restrict__ W,
                            const float* __restrict__ X,
                            float* __restrict__ Y,
                            int rows, int cols, long long row_bytes) {
    int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int tile = wid / rows;
    int warp = wid % rows;
    int t0 = tile * BT;
    const uint8_t* wrow = W + (long long)warp * row_bytes;
    float acc[BT];
#pragma unroll
    for (int t = 0; t < BT; ++t) acc[t] = 0.f;
    for (int i = lane; i < cols; i += 32) {
        float w = dequant_at<MODE>(wrow, i);
#pragma unroll
        for (int t = 0; t < BT; ++t) acc[t] = fmaf(w, X[(long long)(t0 + t) * cols + i], acc[t]);
    }
#pragma unroll
    for (int t = 0; t < BT; ++t) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[t] += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc[t], off);
        if (lane == 0) Y[(long long)(t0 + t) * rows + warp] = acc[t];
    }
}



// FP16 WMMA prefill GEMM (T-039): one wave32 per 16x16 output tile
// (16 tokens x 16 weight rows), K loop in 16-wide steps. Both operands
// are loaded as row-contiguous fp16 fragments (lane % 16 selects the
// row; lanes 16-31 replicate lanes 0-15, per the RDNA3 WMMA layout):
// A rows are activation tokens (fp32 -> fp16), B rows are dequantized
// weight rows with block scales folded into the fp16 values via
// dequant_at (the "scale-folded" form). Accumulation stays fp32.
// n_tokens and cols must be multiples of 16; rows are guarded.
using WmmaFrag = __attribute__((ext_vector_type(8))) unsigned;
using WmmaAcc = __attribute__((ext_vector_type(8))) float;

TEZLLM_DEV __forceinline__ uint16_t wmma_f16_bits(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

TEZLLM_DEV __forceinline__ WmmaFrag wmma_pack(const float v[16]) {
    WmmaFrag f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        uint32_t lo = wmma_f16_bits(v[2 * g]);
        uint32_t hi = wmma_f16_bits(v[2 * g + 1]);
        f[g] = lo | (hi << 16);
    }
    return f;
}


// B-fragment load for the WMMA GEMM: dequantize one 16-wide weight
// segment into fp32 vals[16] (the caller folds scales into fp16 via
// wmma_pack). Specialized for the block formats so a K tile costs one
// scale unpack and 2 vector loads instead of 16 dequant_at calls.
template <int MODE>
TEZLLM_DEV __forceinline__ void wmma_b_frag(const uint8_t* __restrict__ wrow, int k0, float vals[16]) {
    if constexpr (MODE == MODE_Q8_0) {
        const uint8_t* blk = wrow + (long long)(k0 >> 5) * 34;
        float d = fp16_to_fp32((uint16_t)(blk[0] | (blk[1] << 8)));
        const uint8_t* q = blk + 2 + (k0 & 31);
#pragma unroll
        for (int j = 0; j < 16; ++j) vals[j] = (float)(int8_t)q[j] * d;
    } else if constexpr (MODE == MODE_Q4_K) {
        int r = k0 & 255;
        const uint8_t* blk = wrow + (long long)(k0 >> 8) * 144;
        float d = fp16_to_fp32((uint16_t)(blk[0] | (blk[1] << 8)));
        float dmin = fp16_to_fp32((uint16_t)(blk[2] | (blk[3] << 8)));
        const uint8_t* sc = blk + 4;
        int j = r >> 5;  // sub-block 0..7
        uint8_t s, m;
        if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
        else { s = (uint8_t)((sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)); m = (uint8_t)((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)); }
        float A = d * (float)s, B = dmin * (float)m;
        int g = r >> 6, l0 = r & 63;
        const uint8_t* q = blk + 16 + g * 32 + (l0 & 31);
        bool high = l0 >= 32;
#pragma unroll
        for (int jj = 0; jj < 16; ++jj) {
            int nib = high ? (q[jj] >> 4) : (q[jj] & 0xF);
            vals[jj] = A * (float)nib - B;
        }
    } else if constexpr (MODE == MODE_Q6_K) {
        int r = k0 & 255;
        const uint8_t* blk = wrow + (long long)(k0 >> 8) * 210;
        float d = fp16_to_fp32((uint16_t)(blk[208] | (blk[209] << 8)));
        int n = r >> 7, li = r & 127, g = li >> 5, l0 = li & 31;
        int is = l0 >> 4;
        float P = d * (float)(int8_t)blk[192 + n * 8 + is + 2 * g];
        const uint8_t* ql = blk + n * 64 + l0 + ((g & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32 + l0;
        int sh = 2 * g;
#pragma unroll
        for (int jj = 0; jj < 16; ++jj) {
            int low = (g < 2) ? (ql[jj] & 0xF) : (ql[jj] >> 4);
            int q = (low | (((qh[jj] >> sh) & 3) << 4)) - 32;
            vals[jj] = P * (float)q;
        }
    } else if constexpr (MODE == MODE_Q5_K) {
        int r = k0 & 255;
        const uint8_t* blk = wrow + (long long)(k0 >> 8) * 176;
        float d = fp16_to_fp32((uint16_t)(blk[0] | (blk[1] << 8)));
        float dmin = fp16_to_fp32((uint16_t)(blk[2] | (blk[3] << 8)));
        const uint8_t* sc = blk + 4;
        int sb = r >> 5, l0 = r & 31;
        uint8_t s, m;
        if (sb < 4) { s = sc[sb] & 63; m = sc[sb + 4] & 63; }
        else { s = (uint8_t)((sc[sb + 4] & 0xF) | ((sc[sb - 4] >> 6) << 4)); m = (uint8_t)((sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4)); }
        float A = d * (float)s, B = dmin * (float)m;
        int g = sb >> 1;
        const uint8_t* ql = blk + 48 + g * 32 + l0;
        const uint8_t* qh = blk + 16 + l0;
        int sh = 2 * g + (sb & 1);
#pragma unroll
        for (int jj = 0; jj < 16; ++jj) {
            int nib = (sb & 1) ? (ql[jj] >> 4) : (ql[jj] & 0xF);
            int q = nib + (((qh[jj] >> sh) & 1) << 4);
            vals[jj] = A * (float)q - B;
        }
    } else {
#pragma unroll
        for (int jj = 0; jj < 16; ++jj) vals[jj] = dequant_at<MODE>(wrow, k0 + jj);
    }
}

template <int MODE>
__global__ void gemm_wmma_kernel(const uint8_t* __restrict__ W,
                                 const float* __restrict__ X,
                                 float* __restrict__ Y,
                                 int rows, int cols, long long row_bytes,
                                 int n_tokens) {
    using M16 = __attribute__((ext_vector_type(16))) short;
    int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int n_row_tiles = (rows + 15) / 16;
    int tile_m = wid / n_row_tiles;
    int tile_n = wid % n_row_tiles;
    int r = lane & 15;
    int m0 = tile_m * 16 + r;
    int n0 = tile_n * 16 + r;
    if (m0 >= n_tokens) m0 = 0;
    if (n0 >= rows) n0 = rows - 1;
    const float* xrow = X + (long long)m0 * cols;
    const uint8_t* wrow = W + (long long)n0 * row_bytes;
    WmmaAcc acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#if defined(__gfx1151__) || defined(__gfx1150__) || defined(__gfx1153__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    float vals[16];
    for (int k0 = 0; k0 < cols; k0 += 16) {
#pragma unroll
        for (int j = 0; j < 16; ++j) vals[j] = xrow[k0 + j];
        WmmaFrag a = wmma_pack(vals);
        wmma_b_frag<MODE>(wrow, k0, vals);
        WmmaFrag b = wmma_pack(vals);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((M16)a, (M16)b, acc);
    }
#else
    // RDNA4 (gfx1201) has no wave32 WMMA builtin: scalar fallback, same
    // guarded store below. Correct, not fast; the flag is off by default.
    const float* xrow_full = X + (long long)(tile_m * 16) * cols;
    for (int g = 0; g < 8; ++g) {
        int i = 2 * g + (lane >> 4);
        int j = lane & 15;
        int tm = tile_m * 16 + i;
        int tn = tile_n * 16 + j;
        if (tm >= n_tokens || tn >= rows) { acc[g] = 0.f; continue; }
        const uint8_t* wrow_full = W + (long long)tn * row_bytes;
        float s = 0.f;
        for (int k = 0; k < cols; ++k) s = fmaf(dequant_at<MODE>(wrow_full, k), xrow_full[i * cols + k], s);
        acc[g] = s;
    }
#endif
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        int i = 2 * g + (lane >> 4);
        int j = lane & 15;
        int tm = tile_m * 16 + i;
        int tn = tile_n * 16 + j;
        if (tm < n_tokens && tn < rows) {
            Y[(long long)tm * rows + tn] = acc[g];
        }
    }
}


// Tiled WMMA GEMM (T-047): one wave32 per TM*16 x TN*16 output tile
// (TM/TN in 16-wide units, 1 or 2). A/B fragments are loaded once per
// k-step and shared across the subtile grid, halving redundant loads
// vs the 16x16 kernel for TM=2 or TN=2.
template <int MODE, int TM, int TN>
__global__ void gemm_wmma_tile_kernel(const uint8_t* __restrict__ W,
                                      const float* __restrict__ X,
                                      float* __restrict__ Y,
                                      int rows, int cols, long long row_bytes,
                                      int n_tokens) {
    using M16 = __attribute__((ext_vector_type(16))) short;
    int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int r = lane & 15;
    int n_m_tiles = (n_tokens + TM * 16 - 1) / (TM * 16);
    int n_n_tiles = (rows + TN * 16 - 1) / (TN * 16);
    int tile_m = wid / n_n_tiles;
    int tile_n = wid % n_n_tiles;
    WmmaAcc acc[TM][TN];
#pragma unroll
    for (int mi = 0; mi < TM; ++mi)
#pragma unroll
        for (int ni = 0; ni < TN; ++ni) acc[mi][ni] = WmmaAcc{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
#if defined(__gfx1151__) || defined(__gfx1150__) || defined(__gfx1153__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
    float vals[16];
    for (int k0 = 0; k0 < cols; k0 += 16) {
        WmmaFrag a[TM], b[TN];
#pragma unroll
        for (int mi = 0; mi < TM; ++mi) {
            int m0 = tile_m * TM * 16 + mi * 16 + r;
            if (m0 >= n_tokens) m0 = 0;
            const float* xrow = X + (long long)m0 * cols;
#pragma unroll
            for (int j = 0; j < 16; ++j) vals[j] = xrow[k0 + j];
            a[mi] = wmma_pack(vals);
        }
#pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
            int n0 = tile_n * TN * 16 + ni * 16 + r;
            if (n0 >= rows) n0 = rows - 1;
            wmma_b_frag<MODE>(W + (long long)n0 * row_bytes, k0, vals);
            b[ni] = wmma_pack(vals);
        }
#pragma unroll
        for (int mi = 0; mi < TM; ++mi)
#pragma unroll
            for (int ni = 0; ni < TN; ++ni)
                acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((M16)a[mi], (M16)b[ni], acc[mi][ni]);
    }
#else
    // Scalar fallback (RDNA4): same guarded store, per-subtile dot products.
#pragma unroll
    for (int mi = 0; mi < TM; ++mi)
#pragma unroll
        for (int ni = 0; ni < TN; ++ni) {
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                int i = 2 * g + (lane >> 4);
                int j = lane & 15;
                int tm = tile_m * TM * 16 + mi * 16 + i;
                int tn = tile_n * TN * 16 + ni * 16 + j;
                if (tm >= n_tokens || tn >= rows) { acc[mi][ni][g] = 0.f; continue; }
                const uint8_t* wrow = W + (long long)tn * row_bytes;
                const float* xrow = X + (long long)tm * cols;
                float s = 0.f;
                for (int k = 0; k < cols; ++k) s = fmaf(dequant_at<MODE>(wrow, k), xrow[k], s);
                acc[mi][ni][g] = s;
            }
        }
#endif
#pragma unroll
    for (int mi = 0; mi < TM; ++mi)
#pragma unroll
        for (int ni = 0; ni < TN; ++ni)
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                int i = 2 * g + (lane >> 4);
                int j = lane & 15;
                int tm = tile_m * TM * 16 + mi * 16 + i;
                int tn = tile_n * TN * 16 + ni * 16 + j;
                if (tm < n_tokens && tn < rows) Y[(long long)tm * rows + tn] = acc[mi][ni][g];
            }
}

__global__ void copy_kernel(const float* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// ---------------------------------------------------------------------------
// Multi-GEMV: many independent row-blocks that SHARE one input vector x, in a
// single launch. Each warp still owns one output row; a small device array of
// per-group descriptors (weight base, per-group x, output base, rows/cols/
// mode/row_bytes) plus a row prefix-sum tells each warp which group — and thus
// which weight row, input, and dtype — it belongs to. This collapses the many
// same-input GEMVs of one forward level (SSM qkvz+beta_alpha, full-attn
// q+k+v, MoE 16 expert gate/up + 2 shared, the 9 expert+shared downs with
// per-group activations) from ~24 launches to 1, which is the dominant win on
// this APU where per-launch host<->device round trips, not bandwidth, bound
// decode. The fast per-dtype row loops below are exact mirrors of the
// single-matrix warp kernels above (kept separate so those stay untouched);
// every other dtype falls back to a lane-strided dequant_at loop.
// Requires: x 16B-aligned for the fast paths (hipMalloc buffers are 256B);
// cols%128 (Q8_0) / cols%256 (Q4_K/Q5_K/Q6_K) for the fast paths, else generic.
// ---------------------------------------------------------------------------
struct GemvMultiDesc {
    const uint8_t* w;   // device: row-major quantized weights for this group
    const float*   x;   // device: this group's input (cols floats)
    float*         y;   // device: this group's output (rows floats)
    long long row_bytes;
    int rows;
    int cols;
    int mode;      // MODE_* (internal dtype code)
    int n_blocks;  // cols/256 for K-quants, else 0
};

// Q8_0 warp row dot over the 128-value iteration range [it0, it1). Two
// independent accumulators break the serial fmaf chain (ILP); the split-K
// kernel calls this with a K-chunk range and reduces partials deterministically.
// T-036: the two adjacent uint16 payloads of a lane's 4 values (bytes
// 2+r0 and 4+r0 of the 34-byte block) are fetched as ONE uint32 — identical
// bytes, one load instruction instead of two. The address is 2-mod-4 for
// half the blocks (34-byte stride); unaligned global dwords are legal on
// RDNA and the single sector-crossing window per wavefront dedups in L1, so
// DRAM traffic is unchanged.
TEZLLM_DEV __forceinline__ uint32_t q8_load_payload4(
    const uint8_t* __restrict__ blk, int r4) {
    return *(const uint32_t*)(blk + 2 + r4);
}

// T-036: software-pipelined Q8_0 warp row dot over the chunk range
// [it0, it1). One chunk = 128 values = 4 Q8_0 blocks; lane `l` owns the 4
// values at v0 = (it<<7) + (l<<2), i.e. byte offset (l&7)*4 + 2 of its
// 32-value block, sharing that block's fp16 scale. The pair loop keeps the
// NEXT chunk pair's loads in flight while the current pair's FMAs run (gufo:
// 2-4 iterations in flight is the win range for HC-sized M=1 tiles; the
// unpipelined loop at ~29 VGPRs was latency-bound at ~half the DRAM roof).
// FMA order is pinned to the unpipelined version — acc0 accumulates the
// even chunks, acc1 the odd ones, result acc0 + acc1 — so the result is
// bit-identical (the build uses no fast-math, so nothing reassociates).
TEZLLM_DEV __forceinline__ float q8_warp_row_acc_range(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int it0, int it1, int lane) {
    float acc0 = 0.f, acc1 = 0.f;
    const int r4 = (lane & 7) << 2;
    int it = it0;
    if (it + 1 < it1) {
        // Prologue: load the first chunk pair.
        uint16_t sc0 = 0, sc1 = 0;
        uint32_t q0 = 0, q1 = 0;
        float4 xv0, xv1;
        {
            int v0 = (it << 7) + (lane << 2);
            const uint8_t* blk = wrow + (long long)(v0 >> 5) * 34;
            sc0 = *(const uint16_t*)blk;
            q0 = q8_load_payload4(blk, r4);
            xv0 = *reinterpret_cast<const float4*>(x + v0);
        }
        {
            int v0 = ((it + 1) << 7) + (lane << 2);
            const uint8_t* blk = wrow + (long long)(v0 >> 5) * 34;
            sc1 = *(const uint16_t*)blk;
            q1 = q8_load_payload4(blk, r4);
            xv1 = *reinterpret_cast<const float4*>(x + v0);
        }
        for (; it + 3 < it1; it += 2) {
            // Issue the next pair's loads before consuming the current pair.
            uint16_t nsc0, nsc1;
            uint32_t nq0, nq1;
            float4 nxv0, nxv1;
            {
                int v0 = ((it + 2) << 7) + (lane << 2);
                const uint8_t* blk = wrow + (long long)(v0 >> 5) * 34;
                nsc0 = *(const uint16_t*)blk;
                nq0 = q8_load_payload4(blk, r4);
                nxv0 = *reinterpret_cast<const float4*>(x + v0);
            }
            {
                int v0 = ((it + 3) << 7) + (lane << 2);
                const uint8_t* blk = wrow + (long long)(v0 >> 5) * 34;
                nsc1 = *(const uint16_t*)blk;
                nq1 = q8_load_payload4(blk, r4);
                nxv1 = *reinterpret_cast<const float4*>(x + v0);
            }
            float d0 = fp16_to_fp32(sc0);
            float d1 = fp16_to_fp32(sc1);
            acc0 = fmaf((float)(int8_t)(q0 & 0xFF) * d0, xv0.x, acc0);
            acc0 = fmaf((float)(int8_t)(q0 >> 8) * d0, xv0.y, acc0);
            acc0 = fmaf((float)(int8_t)(q0 >> 16) * d0, xv0.z, acc0);
            acc0 = fmaf((float)(int8_t)(q0 >> 24) * d0, xv0.w, acc0);
            acc1 = fmaf((float)(int8_t)(q1 & 0xFF) * d1, xv1.x, acc1);
            acc1 = fmaf((float)(int8_t)(q1 >> 8) * d1, xv1.y, acc1);
            acc1 = fmaf((float)(int8_t)(q1 >> 16) * d1, xv1.z, acc1);
            acc1 = fmaf((float)(int8_t)(q1 >> 24) * d1, xv1.w, acc1);
            sc0 = nsc0; q0 = nq0; xv0 = nxv0;
            sc1 = nsc1; q1 = nq1; xv1 = nxv1;
        }
        // Consume the last full pair.
        float d0 = fp16_to_fp32(sc0);
        float d1 = fp16_to_fp32(sc1);
        acc0 = fmaf((float)(int8_t)(q0 & 0xFF) * d0, xv0.x, acc0);
        acc0 = fmaf((float)(int8_t)(q0 >> 8) * d0, xv0.y, acc0);
        acc0 = fmaf((float)(int8_t)(q0 >> 16) * d0, xv0.z, acc0);
        acc0 = fmaf((float)(int8_t)(q0 >> 24) * d0, xv0.w, acc0);
        acc1 = fmaf((float)(int8_t)(q1 & 0xFF) * d1, xv1.x, acc1);
        acc1 = fmaf((float)(int8_t)(q1 >> 8) * d1, xv1.y, acc1);
        acc1 = fmaf((float)(int8_t)(q1 >> 16) * d1, xv1.z, acc1);
        acc1 = fmaf((float)(int8_t)(q1 >> 24) * d1, xv1.w, acc1);
        it += 2;
    }
    // Tail: the pair loop leaves at most one chunk.
    for (; it < it1; ++it) {
        int v0 = (it << 7) + (lane << 2);
        const uint8_t* blk = wrow + (long long)(v0 >> 5) * 34;
        float d = fp16_to_fp32(*(const uint16_t*)blk);
        uint32_t q = q8_load_payload4(blk, r4);
        float4 xv = *reinterpret_cast<const float4*>(x + v0);
        acc0 = fmaf((float)(int8_t)(q & 0xFF) * d, xv.x, acc0);
        acc0 = fmaf((float)(int8_t)(q >> 8) * d, xv.y, acc0);
        acc0 = fmaf((float)(int8_t)(q >> 16) * d, xv.z, acc0);
        acc0 = fmaf((float)(int8_t)(q >> 24) * d, xv.w, acc0);
    }
    return acc0 + acc1;
}

TEZLLM_DEV __forceinline__ float q8_warp_row_acc(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int cols, int lane) {
    return q8_warp_row_acc_range(wrow, x, 0, cols >> 7, lane);
}

// Q8_0 warp row dot with the input transformed on the fly:
// x'[i] = silu(x[i] * inv). Used by the hc up-projection, whose input is
// the down GEMV output still needing its silu/inv_hc activation. Same
// T-036 pipelined structure and pinned FMA order as q8_warp_row_acc_range;
// silu is applied at consume time exactly as the unpipelined version did.
TEZLLM_DEV __forceinline__ float q8_warp_row_acc_silu(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int cols, int lane, float inv) {
    float acc0 = 0.f, acc1 = 0.f;
    const int r4 = (lane & 7) << 2;
    int n_iter = cols >> 7;
    int it = 0;
    if (it + 1 < n_iter) {
        uint16_t sc0 = 0, sc1 = 0;
        uint32_t q0 = 0, q1 = 0;
        float4 xv0, xv1;
        {
            int v0 = (it << 7) + (lane << 2);
            const uint8_t* blk = wrow + (long long)(v0 >> 5) * 34;
            sc0 = *(const uint16_t*)blk;
            q0 = q8_load_payload4(blk, r4);
            xv0 = *reinterpret_cast<const float4*>(x + v0);
        }
        {
            int v0 = ((it + 1) << 7) + (lane << 2);
            const uint8_t* blk = wrow + (long long)(v0 >> 5) * 34;
            sc1 = *(const uint16_t*)blk;
            q1 = q8_load_payload4(blk, r4);
            xv1 = *reinterpret_cast<const float4*>(x + v0);
        }
        for (; it + 3 < n_iter; it += 2) {
            uint16_t nsc0, nsc1;
            uint32_t nq0, nq1;
            float4 nxv0, nxv1;
            {
                int v0 = ((it + 2) << 7) + (lane << 2);
                const uint8_t* blk = wrow + (long long)(v0 >> 5) * 34;
                nsc0 = *(const uint16_t*)blk;
                nq0 = q8_load_payload4(blk, r4);
                nxv0 = *reinterpret_cast<const float4*>(x + v0);
            }
            {
                int v0 = ((it + 3) << 7) + (lane << 2);
                const uint8_t* blk = wrow + (long long)(v0 >> 5) * 34;
                nsc1 = *(const uint16_t*)blk;
                nq1 = q8_load_payload4(blk, r4);
                nxv1 = *reinterpret_cast<const float4*>(x + v0);
            }
            float d0 = fp16_to_fp32(sc0);
            float d1 = fp16_to_fp32(sc1);
            acc0 = fmaf((float)(int8_t)(q0 & 0xFF) * d0, dev_silu(xv0.x * inv), acc0);
            acc0 = fmaf((float)(int8_t)(q0 >> 8) * d0, dev_silu(xv0.y * inv), acc0);
            acc0 = fmaf((float)(int8_t)(q0 >> 16) * d0, dev_silu(xv0.z * inv), acc0);
            acc0 = fmaf((float)(int8_t)(q0 >> 24) * d0, dev_silu(xv0.w * inv), acc0);
            acc1 = fmaf((float)(int8_t)(q1 & 0xFF) * d1, dev_silu(xv1.x * inv), acc1);
            acc1 = fmaf((float)(int8_t)(q1 >> 8) * d1, dev_silu(xv1.y * inv), acc1);
            acc1 = fmaf((float)(int8_t)(q1 >> 16) * d1, dev_silu(xv1.z * inv), acc1);
            acc1 = fmaf((float)(int8_t)(q1 >> 24) * d1, dev_silu(xv1.w * inv), acc1);
            sc0 = nsc0; q0 = nq0; xv0 = nxv0;
            sc1 = nsc1; q1 = nq1; xv1 = nxv1;
        }
        float d0 = fp16_to_fp32(sc0);
        float d1 = fp16_to_fp32(sc1);
        acc0 = fmaf((float)(int8_t)(q0 & 0xFF) * d0, dev_silu(xv0.x * inv), acc0);
        acc0 = fmaf((float)(int8_t)(q0 >> 8) * d0, dev_silu(xv0.y * inv), acc0);
        acc0 = fmaf((float)(int8_t)(q0 >> 16) * d0, dev_silu(xv0.z * inv), acc0);
        acc0 = fmaf((float)(int8_t)(q0 >> 24) * d0, dev_silu(xv0.w * inv), acc0);
        acc1 = fmaf((float)(int8_t)(q1 & 0xFF) * d1, dev_silu(xv1.x * inv), acc1);
        acc1 = fmaf((float)(int8_t)(q1 >> 8) * d1, dev_silu(xv1.y * inv), acc1);
        acc1 = fmaf((float)(int8_t)(q1 >> 16) * d1, dev_silu(xv1.z * inv), acc1);
        acc1 = fmaf((float)(int8_t)(q1 >> 24) * d1, dev_silu(xv1.w * inv), acc1);
        it += 2;
    }
    for (; it < n_iter; ++it) {
        int v0 = (it << 7) + (lane << 2);
        const uint8_t* blk = wrow + (long long)(v0 >> 5) * 34;
        float d = fp16_to_fp32(*(const uint16_t*)blk);
        uint32_t q = q8_load_payload4(blk, r4);
        float4 xv = *reinterpret_cast<const float4*>(x + v0);
        acc0 = fmaf((float)(int8_t)(q & 0xFF) * d, dev_silu(xv.x * inv), acc0);
        acc0 = fmaf((float)(int8_t)(q >> 8) * d, dev_silu(xv.y * inv), acc0);
        acc0 = fmaf((float)(int8_t)(q >> 16) * d, dev_silu(xv.z * inv), acc0);
        acc0 = fmaf((float)(int8_t)(q >> 24) * d, dev_silu(xv.w * inv), acc0);
    }
    return acc0 + acc1;
}

TEZLLM_DEV __forceinline__ float q4k_warp_row_acc_range(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int sb0, int sb1, int lane) {
    int m = lane;
    int g = m >> 3;
    int b4 = (m & 7) << 2;
    float acc0 = 0.f, acc1 = 0.f;
    int sb = sb0;
    for (; sb + 1 < sb1; sb += 2) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int s = sb + k;
            const uint8_t* blk = wrow + (long long)s * 144;
            uint32_t u  = *reinterpret_cast<const uint32_t*>(blk + 16 + (m << 2));
            uint32_t hd = *reinterpret_cast<const uint32_t*>(blk);
            uint32_t s0 = *reinterpret_cast<const uint32_t*>(blk + 4);
            uint32_t s1 = *reinterpret_cast<const uint32_t*>(blk + 8);
            uint32_t s2 = *reinterpret_cast<const uint32_t*>(blk + 12);
            float d = fp16_to_fp32((uint16_t)(hd & 0xFFFF));
            float dmin = fp16_to_fp32((uint16_t)(hd >> 16));
            int j0 = g << 1;
            auto byteat = [&](int j) -> uint8_t {
                uint32_t w = j < 4 ? s0 : (j < 8 ? s1 : s2);
                return (uint8_t)(w >> (8 * (j & 3)));
            };
            uint8_t sj0 = byteat(j0), sj1 = byteat(j0 + 1);
            uint8_t sm0 = byteat(j0 + 4), sm1 = byteat(j0 + 5);
            float A0, B0, A1, B1;
            if (j0 < 4) {
                A0 = d * (float)(sj0 & 63);  B0 = dmin * (float)(sm0 & 63);
                A1 = d * (float)(sj1 & 63);  B1 = dmin * (float)(sm1 & 63);
            } else {
                A0 = d * (float)((sm0 & 0xF) | ((byteat(j0 - 4) >> 6) << 4));
                B0 = dmin * (float)((sm0 >> 4) | ((sj0 >> 6) << 4));
                A1 = d * (float)((sm1 & 0xF) | ((byteat(j0 - 3) >> 6) << 4));
                B1 = dmin * (float)((sm1 >> 4) | ((sj1 >> 6) << 4));
            }
            int r = s * 256 + (g << 6) + b4;
            float4 xl = *reinterpret_cast<const float4*>(x + r);
            float4 xh = *reinterpret_cast<const float4*>(x + r + 32);
            float& acc = (k == 0) ? acc0 : acc1;
            acc = fmaf(fmaf(A0, (float)(u & 0xFu),         -B0), xl.x, acc);
            acc = fmaf(fmaf(A0, (float)((u >> 8)  & 0xFu), -B0), xl.y, acc);
            acc = fmaf(fmaf(A0, (float)((u >> 16) & 0xFu), -B0), xl.z, acc);
            acc = fmaf(fmaf(A0, (float)((u >> 24) & 0xFu), -B0), xl.w, acc);
            acc = fmaf(fmaf(A1, (float)((u >> 4)  & 0xFu), -B1), xh.x, acc);
            acc = fmaf(fmaf(A1, (float)((u >> 12) & 0xFu), -B1), xh.y, acc);
            acc = fmaf(fmaf(A1, (float)((u >> 20) & 0xFu), -B1), xh.z, acc);
            acc = fmaf(fmaf(A1, (float)(u >> 28),          -B1), xh.w, acc);
        }
    }
    for (; sb < sb1; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 144;
        uint32_t u  = *reinterpret_cast<const uint32_t*>(blk + 16 + (m << 2));
        uint32_t hd = *reinterpret_cast<const uint32_t*>(blk);
        uint32_t s0 = *reinterpret_cast<const uint32_t*>(blk + 4);
        uint32_t s1 = *reinterpret_cast<const uint32_t*>(blk + 8);
        uint32_t s2 = *reinterpret_cast<const uint32_t*>(blk + 12);
        float d = fp16_to_fp32((uint16_t)(hd & 0xFFFF));
        float dmin = fp16_to_fp32((uint16_t)(hd >> 16));
        int j0 = g << 1;
        auto byteat = [&](int j) -> uint8_t {
            uint32_t w = j < 4 ? s0 : (j < 8 ? s1 : s2);
            return (uint8_t)(w >> (8 * (j & 3)));
        };
        uint8_t sj0 = byteat(j0), sj1 = byteat(j0 + 1);
        uint8_t sm0 = byteat(j0 + 4), sm1 = byteat(j0 + 5);
        float A0, B0, A1, B1;
        if (j0 < 4) {
            A0 = d * (float)(sj0 & 63);  B0 = dmin * (float)(sm0 & 63);
            A1 = d * (float)(sj1 & 63);  B1 = dmin * (float)(sm1 & 63);
        } else {
            A0 = d * (float)((sm0 & 0xF) | ((byteat(j0 - 4) >> 6) << 4));
            B0 = dmin * (float)((sm0 >> 4) | ((sj0 >> 6) << 4));
            A1 = d * (float)((sm1 & 0xF) | ((byteat(j0 - 3) >> 6) << 4));
            B1 = dmin * (float)((sm1 >> 4) | ((sj1 >> 6) << 4));
        }
        int r = sb * 256 + (g << 6) + b4;
        float4 xl = *reinterpret_cast<const float4*>(x + r);
        float4 xh = *reinterpret_cast<const float4*>(x + r + 32);
        acc0 = fmaf(fmaf(A0, (float)(u & 0xFu),         -B0), xl.x, acc0);
        acc0 = fmaf(fmaf(A0, (float)((u >> 8)  & 0xFu), -B0), xl.y, acc0);
        acc0 = fmaf(fmaf(A0, (float)((u >> 16) & 0xFu), -B0), xl.z, acc0);
        acc0 = fmaf(fmaf(A0, (float)((u >> 24) & 0xFu), -B0), xl.w, acc0);
        acc0 = fmaf(fmaf(A1, (float)((u >> 4)  & 0xFu), -B1), xh.x, acc0);
        acc0 = fmaf(fmaf(A1, (float)((u >> 12) & 0xFu), -B1), xh.y, acc0);
        acc0 = fmaf(fmaf(A1, (float)((u >> 20) & 0xFu), -B1), xh.z, acc0);
        acc0 = fmaf(fmaf(A1, (float)(u >> 28),          -B1), xh.w, acc0);
    }
    return acc0 + acc1;
}

TEZLLM_DEV __forceinline__ float q4k_warp_row_acc(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int n_blocks, int lane) {
    return q4k_warp_row_acc_range(wrow, x, 0, n_blocks, lane);
}

// Q5_K fast path — same lane mapping and scale unpack as q4k_warp_row_acc
// (identical 12-byte scale block at blk+4). Differences: ql lives at blk+48
// (not blk+16), a 32-byte qh at blk+16 carries the 5th bit — value at group
// g, position l has bit (qh[l] >> (2g + sub-block parity)) & 1 — and the
// quant is UNSIGNED 0..31: q = nibble + 16*bit. Every product stays exact in
// fp32 (d*s: 17 bits, *q: 22 bits, dmin*m: 17 bits), so fmaf(A, q, -B) is the
// single rounding of the exact value — the same value dequant_at computes as
// ((d*s)*q) - (dmin*m). Only the accumulation ORDER differs from the generic
// lane-strided loop (same relaxation the Q4_K/Q6_K fast paths make).
TEZLLM_DEV __forceinline__ float q5k_warp_row_acc_range(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int sb0, int sb1, int lane) {
    int m = lane;
    int g = m >> 3;
    int b4 = (m & 7) << 2;
    float acc0 = 0.f, acc1 = 0.f;
    int sb = sb0;
    for (; sb + 1 < sb1; sb += 2) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int s = sb + k;
            const uint8_t* blk = wrow + (long long)s * 176;
            uint32_t u  = *reinterpret_cast<const uint32_t*>(blk + 48 + (m << 2));       // ql
            uint32_t uh = *reinterpret_cast<const uint32_t*>(blk + 16 + ((m & 7) << 2)); // qh
            uint32_t hd = *reinterpret_cast<const uint32_t*>(blk);
            uint32_t s0 = *reinterpret_cast<const uint32_t*>(blk + 4);
            uint32_t s1 = *reinterpret_cast<const uint32_t*>(blk + 8);
            uint32_t s2 = *reinterpret_cast<const uint32_t*>(blk + 12);
            float d = fp16_to_fp32((uint16_t)(hd & 0xFFFF));
            float dmin = fp16_to_fp32((uint16_t)(hd >> 16));
            int j0 = g << 1;
            auto byteat = [&](int j) -> uint8_t {
                uint32_t w = j < 4 ? s0 : (j < 8 ? s1 : s2);
                return (uint8_t)(w >> (8 * (j & 3)));
            };
            uint8_t sj0 = byteat(j0), sj1 = byteat(j0 + 1);
            uint8_t sm0 = byteat(j0 + 4), sm1 = byteat(j0 + 5);
            float A0, B0, A1, B1;
            if (j0 < 4) {
                A0 = d * (float)(sj0 & 63);  B0 = dmin * (float)(sm0 & 63);
                A1 = d * (float)(sj1 & 63);  B1 = dmin * (float)(sm1 & 63);
            } else {
                A0 = d * (float)((sm0 & 0xF) | ((byteat(j0 - 4) >> 6) << 4));
                B0 = dmin * (float)((sm0 >> 4) | ((sj0 >> 6) << 4));
                A1 = d * (float)((sm1 & 0xF) | ((byteat(j0 - 3) >> 6) << 4));
                B1 = dmin * (float)((sm1 >> 4) | ((sj1 >> 6) << 4));
            }
            int r = s * 256 + (g << 6) + b4;
            float4 xl = *reinterpret_cast<const float4*>(x + r);
            float4 xh = *reinterpret_cast<const float4*>(x + r + 32);
            int sh_e = 2 * g, sh_o = 2 * g + 1;
            float& acc = (k == 0) ? acc0 : acc1;
            acc = fmaf(fmaf(A0, (float)((u & 0xFu)          + (((uh >> sh_e      ) & 1u) << 4)), -B0), xl.x, acc);
            acc = fmaf(fmaf(A0, (float)(((u >>  8) & 0xFu)  + (((uh >> (sh_e +  8)) & 1u) << 4)), -B0), xl.y, acc);
            acc = fmaf(fmaf(A0, (float)(((u >> 16) & 0xFu)  + (((uh >> (sh_e + 16)) & 1u) << 4)), -B0), xl.z, acc);
            acc = fmaf(fmaf(A0, (float)(((u >> 24) & 0xFu)  + (((uh >> (sh_e + 24)) & 1u) << 4)), -B0), xl.w, acc);
            acc = fmaf(fmaf(A1, (float)(((u >>  4) & 0xFu)  + (((uh >> sh_o      ) & 1u) << 4)), -B1), xh.x, acc);
            acc = fmaf(fmaf(A1, (float)(((u >> 12) & 0xFu)  + (((uh >> (sh_o +  8)) & 1u) << 4)), -B1), xh.y, acc);
            acc = fmaf(fmaf(A1, (float)(((u >> 20) & 0xFu)  + (((uh >> (sh_o + 16)) & 1u) << 4)), -B1), xh.z, acc);
            acc = fmaf(fmaf(A1, (float)(((u >> 28) & 0xFu)  + (((uh >> (sh_o + 24)) & 1u) << 4)), -B1), xh.w, acc);
        }
    }
    for (; sb < sb1; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 176;
        uint32_t u  = *reinterpret_cast<const uint32_t*>(blk + 48 + (m << 2));
        uint32_t uh = *reinterpret_cast<const uint32_t*>(blk + 16 + ((m & 7) << 2));
        uint32_t hd = *reinterpret_cast<const uint32_t*>(blk);
        uint32_t s0 = *reinterpret_cast<const uint32_t*>(blk + 4);
        uint32_t s1 = *reinterpret_cast<const uint32_t*>(blk + 8);
        uint32_t s2 = *reinterpret_cast<const uint32_t*>(blk + 12);
        float d = fp16_to_fp32((uint16_t)(hd & 0xFFFF));
        float dmin = fp16_to_fp32((uint16_t)(hd >> 16));
        int j0 = g << 1;
        auto byteat = [&](int j) -> uint8_t {
            uint32_t w = j < 4 ? s0 : (j < 8 ? s1 : s2);
            return (uint8_t)(w >> (8 * (j & 3)));
        };
        uint8_t sj0 = byteat(j0), sj1 = byteat(j0 + 1);
        uint8_t sm0 = byteat(j0 + 4), sm1 = byteat(j0 + 5);
        float A0, B0, A1, B1;
        if (j0 < 4) {
            A0 = d * (float)(sj0 & 63);  B0 = dmin * (float)(sm0 & 63);
            A1 = d * (float)(sj1 & 63);  B1 = dmin * (float)(sm1 & 63);
        } else {
            A0 = d * (float)((sm0 & 0xF) | ((byteat(j0 - 4) >> 6) << 4));
            B0 = dmin * (float)((sm0 >> 4) | ((sj0 >> 6) << 4));
            A1 = d * (float)((sm1 & 0xF) | ((byteat(j0 - 3) >> 6) << 4));
            B1 = dmin * (float)((sm1 >> 4) | ((sj1 >> 6) << 4));
        }
        int r = sb * 256 + (g << 6) + b4;
        float4 xl = *reinterpret_cast<const float4*>(x + r);
        float4 xh = *reinterpret_cast<const float4*>(x + r + 32);
        int sh_e = 2 * g, sh_o = 2 * g + 1;
        acc0 = fmaf(fmaf(A0, (float)((u & 0xFu)          + (((uh >> sh_e      ) & 1u) << 4)), -B0), xl.x, acc0);
        acc0 = fmaf(fmaf(A0, (float)(((u >>  8) & 0xFu)  + (((uh >> (sh_e +  8)) & 1u) << 4)), -B0), xl.y, acc0);
        acc0 = fmaf(fmaf(A0, (float)(((u >> 16) & 0xFu)  + (((uh >> (sh_e + 16)) & 1u) << 4)), -B0), xl.z, acc0);
        acc0 = fmaf(fmaf(A0, (float)(((u >> 24) & 0xFu)  + (((uh >> (sh_e + 24)) & 1u) << 4)), -B0), xl.w, acc0);
        acc0 = fmaf(fmaf(A1, (float)(((u >>  4) & 0xFu)  + (((uh >> sh_o      ) & 1u) << 4)), -B1), xh.x, acc0);
        acc0 = fmaf(fmaf(A1, (float)(((u >> 12) & 0xFu)  + (((uh >> (sh_o +  8)) & 1u) << 4)), -B1), xh.y, acc0);
        acc0 = fmaf(fmaf(A1, (float)(((u >> 20) & 0xFu)  + (((uh >> (sh_o + 16)) & 1u) << 4)), -B1), xh.z, acc0);
        acc0 = fmaf(fmaf(A1, (float)(((u >> 28) & 0xFu)  + (((uh >> (sh_o + 24)) & 1u) << 4)), -B1), xh.w, acc0);
    }
    return acc0 + acc1;
}

TEZLLM_DEV __forceinline__ float q5k_warp_row_acc(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int n_blocks, int lane) {
    return q5k_warp_row_acc_range(wrow, x, 0, n_blocks, lane);
}

TEZLLM_DEV __forceinline__ float q6k_warp_row_acc_range(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int sb0, int sb1, int lane) {
    float acc0 = 0.f, acc1 = 0.f;
    for (int sb = sb0; sb < sb1; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 210;
        uint16_t sc[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) sc[i] = *(const uint16_t*)(blk + 192 + i);
        float d = fp16_to_fp32(*(const uint16_t*)(blk + 208));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int c = lane + 32 * k;
            int n = c >> 6, g = (c >> 4) & 3, m = c & 15, l = m << 1;
            uint16_t ql = *(const uint16_t*)(blk + n*64 + l + ((g & 1) ? 32 : 0));
            uint16_t qh = *(const uint16_t*)(blk + 128 + n*32 + l);
            int v_off = n*128 + (g << 5) + l;
            float2 xv = *reinterpret_cast<const float2*>(x + sb*256 + v_off);
            int p_idx = n*8 + (m >> 3) + (g << 1);
            float P = d * (float)(int8_t)(sc[p_idx] & 0xFF);
            int sh = 2 * g;
            bool low = g < 2;
            float& acc = (k & 1) ? acc1 : acc0;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t qb = (ql >> (8*j)) & 0xFF;
                uint32_t hb = (qh >> (8*j + sh)) & 3;
                int q6 = (int)((low ? (qb & 0xF) : (qb >> 4)) | (hb << 4)) - 32;
                acc = fmaf(P * (float)q6, j == 0 ? xv.x : xv.y, acc);
            }
        }
    }
    return acc0 + acc1;
}

TEZLLM_DEV __forceinline__ float q6k_warp_row_acc(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int n_blocks, int lane) {
    return q6k_warp_row_acc_range(wrow, x, 0, n_blocks, lane);
}

// Lane-strided generic row: each of the 32 lanes accumulates cols/32 values
// (i = lane, lane+32, …) with per-element dequant. Correct for every dtype and
// any cols/alignment; slower than the fast paths, so only used when a group's
// dtype has no warp fast path (BF16, …) or x is unaligned.
template <int MODE>
TEZLLM_DEV float generic_warp_row_acc(const uint8_t* __restrict__ wrow,
                                      const float* __restrict__ x, int cols,
                                      int lane) {
    float acc = 0.f;
    for (int i = lane; i < cols; i += 32)
        acc = fmaf(dequant_at<MODE>(wrow, i), x[i], acc);
    return acc;
}

__global__ void gemv_multi_warp_kernel(const GemvMultiDesc* __restrict__ descs,
                                       const int* __restrict__ row_cum,
                                       int n_groups, int total_rows) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    // Stage descriptors + prefix-sum in shared memory once per block: every
    // warp then scans smem instead of re-reading global descriptors.
    // Sized for MAX_BATCH_GROUPS (256) in the Rust host code: batched
    // verification at B=8 launches up to 144 groups (all positions'
    // gate/up experts). Stage with a strided loop: blockDim (256) may
    // be smaller than n_groups + 1.
    __shared__ GemvMultiDesc sdescs[256];
    __shared__ int scum[257];
    for (int i = threadIdx.x; i < n_groups; i += blockDim.x) sdescs[i] = descs[i];
    for (int i = threadIdx.x; i <= n_groups; i += blockDim.x) scum[i] = row_cum[i];
    __syncthreads();
    if (warp >= total_rows) return;
    // Locate this warp's group: row_cum is the prefix sum of per-group rows
    // and n_groups is small (<= ~20), so a linear scan is cheaper than a search.
    int g = 0;
    while (scum[g + 1] <= warp) ++g;
    GemvMultiDesc d = sdescs[g];
    int local = warp - scum[g];
    const uint8_t* wrow = d.w + (long long)local * d.row_bytes;
    const float* x = d.x;
    bool xal = (reinterpret_cast<uintptr_t>(x) & 15) == 0;  // 16B for float4/2
    float acc = 0.f;
    if (d.mode == MODE_Q8_0 && (d.cols & 127) == 0 && xal) {
        acc = q8_warp_row_acc(wrow, x, d.cols, lane);
    } else if (d.mode == MODE_Q4_K && (d.cols & 255) == 0 && d.n_blocks > 0 && xal) {
        acc = q4k_warp_row_acc(wrow, x, d.n_blocks, lane);
    } else if (d.mode == MODE_Q5_K && (d.cols & 255) == 0 && d.n_blocks > 0 && xal) {
        acc = q5k_warp_row_acc(wrow, x, d.n_blocks, lane);
    } else if (d.mode == MODE_Q6_K && (d.cols & 255) == 0 && d.n_blocks > 0 && xal) {
        acc = q6k_warp_row_acc(wrow, x, d.n_blocks, lane);
    } else {
        switch (d.mode) {
            case MODE_F32:    acc = generic_warp_row_acc<MODE_F32>(wrow, x, d.cols, lane); break;
            case MODE_F16:    acc = generic_warp_row_acc<MODE_F16>(wrow, x, d.cols, lane); break;
            case MODE_BF16:   acc = generic_warp_row_acc<MODE_BF16>(wrow, x, d.cols, lane); break;
            case MODE_Q4_0:   acc = generic_warp_row_acc<MODE_Q4_0>(wrow, x, d.cols, lane); break;
            case MODE_Q8_0:   acc = generic_warp_row_acc<MODE_Q8_0>(wrow, x, d.cols, lane); break;
            case MODE_Q4_K:   acc = generic_warp_row_acc<MODE_Q4_K>(wrow, x, d.cols, lane); break;
            case MODE_Q5_K:   acc = generic_warp_row_acc<MODE_Q5_K>(wrow, x, d.cols, lane); break;
            case MODE_Q6_K:   acc = generic_warp_row_acc<MODE_Q6_K>(wrow, x, d.cols, lane); break;
            case MODE_IQ4_NL: acc = generic_warp_row_acc<MODE_IQ4_NL>(wrow, x, d.cols, lane); break;
            default:          acc = 0.f; break;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc, off);
    if (lane == 0) d.y[local] = acc;
}

// Q8_0 warp-per-row GEMV with silu(inv*x) applied to the input on the fly
// (hc up-projection: input is the down GEMV output, not yet activated).
__global__ void gemv_q8_0_silu_warp_kernel(const uint8_t* __restrict__ W,
                                           const float* __restrict__ x,
                                           float* __restrict__ y,
                                           int rows, long long row_bytes,
                                           int cols, float inv) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    float acc = q8_warp_row_acc_silu(W + (long long)warp * row_bytes, x, cols, lane, inv);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc, off);
    if (lane == 0) y[warp] = acc;
}

// ---------------------------------------------------------------------------
// Split-K GEMV for occupancy-bound small-row shapes (hc down/inject 260x8192,
// head hc 256x8192, router 256x2048): one warp per output row leaves most of
// the 40 CUs idle. S warps per row each compute a K-chunk partial into
// partials[row*S + s]; a second kernel reduces the S partials in fixed
// split order (deterministic — no atomics, no nondeterministic ordering).
// Q8_0 chunks are 128-value iterations; K-quant chunks are 256-value
// superblocks; F32 chunks are 128-value iterations.
// ---------------------------------------------------------------------------
template <int MODE>
TEZLLM_DEV __forceinline__ float splitk_warp_acc(const uint8_t* __restrict__ wrow,
                                                 const float* __restrict__ x,
                                                 int chunk0, int chunk1, int lane) {
    if constexpr (MODE == MODE_Q8_0) {
        return q8_warp_row_acc_range(wrow, x, chunk0, chunk1, lane);
    } else if constexpr (MODE == MODE_Q4_K) {
        return q4k_warp_row_acc_range(wrow, x, chunk0, chunk1, lane);
    } else if constexpr (MODE == MODE_Q5_K) {
        return q5k_warp_row_acc_range(wrow, x, chunk0, chunk1, lane);
    } else if constexpr (MODE == MODE_Q6_K) {
        return q6k_warp_row_acc_range(wrow, x, chunk0, chunk1, lane);
    } else if constexpr (MODE == MODE_F32) {
        float acc0 = 0.f, acc1 = 0.f;
        int it = chunk0;
        for (; it + 1 < chunk1; it += 2) {
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                int v0 = ((it + k) << 7) + (lane << 2);
                float4 xv = *reinterpret_cast<const float4*>(x + v0);
                float& acc = (k == 0) ? acc0 : acc1;
                acc = fmaf(xv.x, reinterpret_cast<const float*>(wrow)[v0], acc);
                acc = fmaf(xv.y, reinterpret_cast<const float*>(wrow)[v0 + 1], acc);
                acc = fmaf(xv.z, reinterpret_cast<const float*>(wrow)[v0 + 2], acc);
                acc = fmaf(xv.w, reinterpret_cast<const float*>(wrow)[v0 + 3], acc);
            }
        }
        for (; it < chunk1; ++it) {
            int v0 = (it << 7) + (lane << 2);
            float4 xv = *reinterpret_cast<const float4*>(x + v0);
            acc0 = fmaf(xv.x, reinterpret_cast<const float*>(wrow)[v0], acc0);
            acc0 = fmaf(xv.y, reinterpret_cast<const float*>(wrow)[v0 + 1], acc0);
            acc0 = fmaf(xv.z, reinterpret_cast<const float*>(wrow)[v0 + 2], acc0);
            acc0 = fmaf(xv.w, reinterpret_cast<const float*>(wrow)[v0 + 3], acc0);
        }
        return acc0 + acc1;
    } else {
        return 0.f;
    }
}

template <int MODE>
__global__ void gemv_splitk_kernel(const uint8_t* __restrict__ W,
                                   const float* __restrict__ x,
                                   float* __restrict__ partials,
                                   int rows, long long row_bytes,
                                   int n_chunks, int splits) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int total = rows * splits;
    if (warp >= total) return;
    int row = warp / splits;
    int s = warp % splits;
    // Balanced chunk ranges: split s covers [s*n/S, (s+1)*n/S) in chunk units.
    int chunk0 = (int)((long long)s * n_chunks / splits);
    int chunk1 = (int)((long long)(s + 1) * n_chunks / splits);
    const uint8_t* wrow = W + (long long)row * row_bytes;
    float acc = splitk_warp_acc<MODE>(wrow, x, chunk0, chunk1, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc, off);
    if (lane == 0) partials[row * splits + s] = acc;
}

__global__ void gemv_splitk_reduce_kernel(const float* __restrict__ partials,
                                          float* __restrict__ y,
                                          int rows, int splits) {
    int row = blockIdx.x;
    if (row >= rows) return;
    // One thread per split, summed in fixed split order, then shuffle-reduced.
    int lane = threadIdx.x & 31;
    float acc = 0.f;
    if (lane < splits) acc = partials[row * splits + lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc, off);
    if (lane == 0) y[row] = acc;
}

// Host-side split-K launch. Returns 0 on success, -1 when the shape does not
// qualify (caller falls back to the regular warp kernel). Splits target
// ~320 resident warps (40 CUs x 8 warps), capped at 8.
static inline int launch_ok() {
    hipError_t e = hipGetLastError();
    return e == hipSuccess ? 0 : (int)e;
}

static float* splitk_partials_buf = nullptr;
static size_t splitk_cap = 0;

// Split-K launch with an explicit split count (the chunk ranges, partials
// layout and reduce are identical to launch_splitk's; only the split count
// is forced instead of derived). Returns 0 on success, -1 when the shape or
// split count does not qualify.
static int32_t launch_splitk_with(const uint8_t* w, int mode, int rows, int cols,
                                  const float* x, float* y, long long row_bytes,
                                  int splits, hipStream_t stream) {
    int n_chunks;
    if (mode == MODE_Q8_0 || mode == MODE_F32) {
        if ((cols & 127) != 0) return -1;
        n_chunks = cols >> 7;
    } else {
        if ((cols & 255) != 0) return -1;
        n_chunks = cols >> 8;
    }
    if (n_chunks < 2) return -1;
    if (splits < 2) return -1;
    if (splits > n_chunks) return -1;
    size_t need = (size_t)rows * (size_t)splits * sizeof(float);
    if (need > splitk_cap) {
        if (splitk_partials_buf) hipFree(splitk_partials_buf);
        splitk_partials_buf = nullptr;
        if (hipMalloc(&splitk_partials_buf, need) != 0) return -1;
        splitk_cap = need;
    }
    dim3 grid((unsigned)((rows * splits + 7) / 8)), block(256);
    switch (mode) {
        case MODE_Q8_0: gemv_splitk_kernel<MODE_Q8_0><<<grid, block, 0, stream>>>(w, x, splitk_partials_buf, rows, row_bytes, n_chunks, splits); break;
        case MODE_Q4_K: gemv_splitk_kernel<MODE_Q4_K><<<grid, block, 0, stream>>>(w, x, splitk_partials_buf, rows, row_bytes, n_chunks, splits); break;
        case MODE_Q5_K: gemv_splitk_kernel<MODE_Q5_K><<<grid, block, 0, stream>>>(w, x, splitk_partials_buf, rows, row_bytes, n_chunks, splits); break;
        case MODE_Q6_K: gemv_splitk_kernel<MODE_Q6_K><<<grid, block, 0, stream>>>(w, x, splitk_partials_buf, rows, row_bytes, n_chunks, splits); break;
        case MODE_F32:  gemv_splitk_kernel<MODE_F32><<<grid, block, 0, stream>>>(w, x, splitk_partials_buf, rows, row_bytes, n_chunks, splits); break;
        default: return -1;
    }
    gemv_splitk_reduce_kernel<<<dim3((unsigned)rows), dim3(32), 0, stream>>>(
        splitk_partials_buf, y, rows, splits);
    return launch_ok();
}

static int32_t launch_splitk(const uint8_t* w, int mode, int rows, int cols,
                             const float* x, float* y, long long row_bytes,
                             hipStream_t stream) {
    int n_chunks;
    if (mode == MODE_Q8_0 || mode == MODE_F32) {
        if ((cols & 127) != 0) return -1;
        n_chunks = cols >> 7;
    } else {
        if ((cols & 255) != 0) return -1;
        n_chunks = cols >> 8;
    }
    if (n_chunks < 2) return -1;
    // lm_head-scale rows (vocab) also split: halving the serial superblock
    // loop matters there too, and the reduce pass is amortized over the
    // huge row count. Other large rows keep the warp kernel.
    int splits;
    if (rows >= 65536) {
        splits = 2;
    } else if (rows > 2048) {
        return -1;
    } else {
        splits = (320 + rows - 1) / rows;
    }
    if (splits < 2) return -1;
    if (splits > 8) splits = 8;
    if (splits > n_chunks) splits = n_chunks;
    if (splits < 2) return -1;
    return launch_splitk_with(w, mode, rows, cols, x, y, row_bytes, splits, stream);
}

// ---------------------------------------------------------------------------
// embedding gather: out[0..cols) = dequant(table[token])
// ---------------------------------------------------------------------------
template <int MODE>
__global__ void embed_kernel(const uint8_t* __restrict__ table,
                             const uint32_t* token_ptr, int cols, long long row_bytes,
                             float* __restrict__ out) {

    int token = (int)*token_ptr;    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cols) {
        out[i] = dequant_at<MODE>(table + (long long)token * row_bytes, i);
    }
}

// ---------------------------------------------------------------------------
// RMSNorm over rows: y[r, 0..n) = x[r, 0..n) * rsqrt(mean(x^2)+eps) * w
// ---------------------------------------------------------------------------
__global__ void rmsnorm_kernel(float* __restrict__ x,
                               const float* __restrict__ addend,
                               const float* __restrict__ w,
                               float* __restrict__ y,
                               int n_cols, long long x_stride, long long y_stride,
                               float eps) {
    int row = blockIdx.x;
    float* xr = x + (long long)row * x_stride;
    const float* ar = addend ? addend + (long long)row * x_stride : nullptr;
    float* yr = y + (long long)row * y_stride;
    float acc = 0.f;
    for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
        float v = xr[i] + (ar ? ar[i] : 0.f);
        acc += v * v;
    }
    __shared__ float red[256];
    float ss = wave_block_sum<256>(acc, red);
    float scale = rsqrtf(ss / (float)n_cols + eps);
    for (int i = threadIdx.x; i < n_cols; i += blockDim.x) {
        float v = xr[i] + (ar ? ar[i] : 0.f);
        // Fold the residual into the stream in place, so the fused add
        // accumulates exactly like a separate `add` launch would.
        if (ar) xr[i] = v;
        yr[i] = v * scale * w[i];
    }
}

// Hyper-connection grouped RMSNorm: one block per stream, per-stream norm
// weight w[r*e + i] (unlike rmsnorm_kernel, whose w is shared across rows).
__global__ void hc_rmsnorm_kernel(const float* __restrict__ x,
                                  const float* __restrict__ w,
                                  float* __restrict__ y,
                                  int e, int hc, float eps) {
    int row = blockIdx.x;
    if (row >= hc) return;
    const float* xr = x + (long long)row * e;
    float* yr = y + (long long)row * e;
    float acc = 0.f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        float v = xr[i];
        acc += v * v;
    }
    __shared__ float red[256];
    float ss = wave_block_sum<256>(acc, red);
    float scale = rsqrtf(ss / (float)e + eps);
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        yr[i] = xr[i] * scale * w[(long long)row * e + i];
    }
}

// ---------------------------------------------------------------------------
// Gated-delta SSM step (one token, one layer), on device. The host version
// (SsmParJob) is the oracle; these kernels mirror it op-for-op (same f32
// order per element, except the L2-norm / RMS reductions which use a
// warp-shuffle tree instead of a serial sum — ~1 ulp, same relaxation as
// the warp GEMV paths).
// ---------------------------------------------------------------------------
TEZLLM_DEV __forceinline__ float dev_sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
TEZLLM_DEV __forceinline__ float dev_softplus(float x) { return x > 20.f ? x : log1pf(__expf(x)); }

// ---------------------------------------------------------------------------
// T-032: glibc-bit-exact transcendentals for the device-resident decode path.
//
// dev_expf_glibc is a direct port of glibc's expf (sysdeps/ieee754/flt-32/
// e_expf.c + e_exp2f_data.c). The host path (Rust f32::exp == glibc expf on
// this toolchain) is the oracle for the kernels that replace host arithmetic
// (hc_combine, the MoE router), so those kernels must agree bit-for-bit:
// every step uses the exact glibc operation order, with __fma_rn where glibc
// relies on FMA contraction and explicit __dmul_rn/__dadd_rn/__dsub_rn
// elsewhere. Verified bit-identical to host expf over a dense sweep of
// [-110, 92], 2M random values in [-120, 100] and all threshold/special
// neighborhoods (0 diffs). dev_sigmoid_glibc mirrors the host
// `1.0 / (1.0 + (-x).exp())` composition (single add + div, no contraction).
// ---------------------------------------------------------------------------
__constant__ uint64_t c_exp2f_tab[32] = {
    0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL,
    0x3fef9301d0125b51ULL, 0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL,
    0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL, 0x3fef06fe0a31b715ULL,
    0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
    0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL,
    0x3feea47eb03a5585ULL, 0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL,
    0x3feea11473eb0187ULL, 0x3feea589994cce13ULL, 0x3feeace5422aa0dbULL,
    0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
    0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL,
    0x3fef3720dcef9069ULL, 0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL,
    0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL,
};

TEZLLM_DEV __forceinline__ float dev_expf_glibc(float x) {
    uint32_t abstop = (__float_as_uint(x) >> 20) & 0x7ffu;
    if (abstop >= 0x42bu) { // top12(88.0f): |x| >= 88 or inf/nan
        if (__float_as_uint(x) == 0xff800000u) return 0.0f; // -inf
        if (abstop >= 0x7f8u) return x + x;                 // +inf / nan
        if (x > 0x1.62e42ep6) return __int_as_float(0x7f800000); // overflow -> +inf
        if (x < -0x1.9fe368p6) return 0.0f;                 // underflow -> +0
    }
    double xd = (double)x;
    const double invln2_scaled = 0x1.71547652b82fep+5; // log2(e) * 32
    const double shift = 0x1.8p+52;                    // 1.5 * 2^52
    double z = __dmul_rn(invln2_scaled, xd);
    // Magic-number rounding: ties-to-even round of z (glibc math_narrow_eval).
    double kd = __dadd_rn(z, shift);
    uint64_t ki = (uint64_t)__double_as_longlong(kd);
    kd = __dsub_rn(kd, shift);
    double r = __dsub_rn(z, kd);
    uint64_t t = c_exp2f_tab[ki & 31];
    t += ki << 47; // 52 - EXP2F_TABLE_BITS
    double s = __longlong_as_double((int64_t)t);
    const double c0 = 0x1.c6af84b912394p-20; // poly_scaled[0]
    const double c1 = 0x1.ebfce50fac4f3p-13; // poly_scaled[1] (p-3/N/N, N=32)
    const double c2 = 0x1.62e42ff0c52d6p-6;  // poly_scaled[2]
    // glibc compiles these three as FMA (default -ffp-contract=fast).
    double zp = __fma_rn(c0, r, c1);
    double r2 = __dmul_rn(r, r);
    double y = __fma_rn(c2, r, 1.0);
    y = __fma_rn(zp, r2, y);
    y = __dmul_rn(y, s);
    return (float)y;
}

TEZLLM_DEV __forceinline__ float dev_sigmoid_glibc(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, dev_expf_glibc(-x)));
}

// Depthwise causal conv1d + state shift, one thread per channel. Reads the
// (k-1) history slots and the current input, writes silu(sum) to `out`, then
// shifts this channel's history slots left and appends the current input.
// All accesses are per-channel, so the read-then-write order is safe.
__global__ void ssm_conv_kernel(const float* __restrict__ input,
                                float* __restrict__ conv_state,
                                const float* __restrict__ conv_w,
                                float* __restrict__ out,
                                int channels, int k) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= channels) return;
    float sum = 0.f;
    for (int i0 = 0; i0 < k - 1; ++i0)
        sum += conv_state[i0 * channels + ch] * conv_w[ch * k + i0];
    sum += input[ch] * conv_w[ch * k + (k - 1)];
    out[ch] = dev_silu(sum);
    for (int i0 = 0; i0 < k - 2; ++i0)
        conv_state[i0 * channels + ch] = conv_state[(i0 + 1) * channels + ch];
    conv_state[(k - 2) * channels + ch] = input[ch];
}

// L2-normalize q and k heads in place: x / sqrt(sum(x^2) + eps). One block
// (128 threads) per head; q heads occupy [0, n_k_heads*d_state), k heads the
// next block of the same size.
__global__ void ssm_l2norm_kernel(float* __restrict__ qk,
                                  int n_k_heads, int d_state, float eps) {
    int head = blockIdx.x;              // 0..2*n_k_heads-1
    int i = threadIdx.x;                // 0..d_state-1 (blockDim == d_state)
    float* blk = qk + (long long)head * d_state;
    float v = blk[i];
    float ss = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, ss, off);
    // The shuffle tree covers 32 lanes; reduce the 4 lane-groups via shared mem.
    __shared__ float red[4];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 4) {
        float s = red[threadIdx.x];
        if (threadIdx.x == 0) {
            float tot = s + red[1] + red[2] + red[3];
            red[0] = 1.f / sqrtf(tot + eps);
        }
    }
    __syncthreads();
    blk[i] = v * red[0];
}

// Gated-delta recurrence for one token: one warp per state row `j` (32
// lanes x float4 = one 128-wide row, coalesced). Mirrors
// SsmParJob::rec_head: state *= exp(gate);
// delta[j] = (v[j] - state[j,:]·k) * beta; state[j,:] += delta[j] * k;
// out[j] = state[j,:]·q * scale. Reductions are fixed warp-shuffle trees
// (deterministic, ~1 ulp from the serial order, same relaxation as the
// norm kernels).
// `ba` is the [2*n_v_heads] beta/alpha GEMV output; `dt` packs
// [dt_bias (n_v_heads) | a (n_v_heads)].
__global__ void ssm_rec_kernel(const float* __restrict__ q,
                               const float* __restrict__ k,
                               const float* __restrict__ v,
                               float* __restrict__ state,
                               const float* __restrict__ ba,
                               const float* __restrict__ dt,
                               float* __restrict__ out,
                               int d_state, int n_k_heads, int n_v_heads, float scale) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int hv = warp / d_state;
    int j = warp % d_state;
    if (hv >= n_v_heads || j >= d_state) return;
    int qk_head = hv % n_k_heads;
    const float* q_h = q + (long long)qk_head * d_state;
    const float* k_h = k + (long long)qk_head * d_state;
    const float* v_h = v + (long long)hv * d_state;
    float* row = state + ((long long)hv * d_state + j) * d_state + (lane << 2);
    float g = __expf(dev_softplus(ba[n_v_heads + hv] + dt[hv]) * dt[n_v_heads + hv]);
    float beta = dev_sigmoid(ba[hv]);
    float4 kv = *reinterpret_cast<const float4*>(k_h + (lane << 2));
    float4 xv = *reinterpret_cast<const float4*>(row);
    float4 sv;
    sv.x = xv.x * g; sv.y = xv.y * g; sv.z = xv.z * g; sv.w = xv.w * g;
    *reinterpret_cast<float4*>(row) = sv;
    float part = sv.x * kv.x + sv.y * kv.y + sv.z * kv.z + sv.w * kv.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        part += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, part, off);
    float delta = __shfl_sync(0xFFFFFFFFFFFFFFFFULL, (lane == 0) ? (v_h[j] - part) * beta : 0.f, 0);
    float4 qv = *reinterpret_cast<const float4*>(q_h + (lane << 2));
    sv.x += delta * kv.x; sv.y += delta * kv.y; sv.z += delta * kv.z; sv.w += delta * kv.w;
    *reinterpret_cast<float4*>(row) = sv;
    float dot = sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        dot += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, dot, off);
    if (lane == 0) out[(long long)hv * d_state + j] = dot * scale;
}

// Gated RMSNorm for one token: normed[hv] = out[hv] * rsqrt(mean+eps) *
// norm_w * sigmoid(z[hv]). One block (d_state threads) per v-head.
__global__ void ssm_norm_kernel(const float* __restrict__ out,
                                const float* __restrict__ z,
                                const float* __restrict__ norm_w,
                                float* __restrict__ normed,
                                int d_state, int n_v_heads, float eps) {
    int hv = blockIdx.x;
    int i = threadIdx.x;
    const float* oh = out + (long long)hv * d_state;
    double v = (double)oh[i];
    double ss = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, ss, off);
    __shared__ double red[4];
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x < 4) {
        double s = red[threadIdx.x];
        if (threadIdx.x == 0) {
            double tot = s + red[1] + red[2] + red[3];
            red[0] = 1.0 / sqrt(tot / (double)d_state + (double)eps);
        }
    }
    __syncthreads();
    float scale = (float)red[0];
    normed[(long long)hv * d_state + i] =
        oh[i] * scale * norm_w[i] * dev_sigmoid(z[(long long)hv * d_state + i]);
}

// Hyper-connection low-rank gate: lo[i] = silu(lo_inject[i] * inv_hc) for
// i < n_lo, and inject[i] = lo_inject[n_lo + i] * inv_hc for i < hc.
// One launch covers both ranges (n = max(n_lo, hc)).
__global__ void hc_lo_kernel(const float* __restrict__ lo_inject,
                             float* __restrict__ lo, float* __restrict__ inject,
                             int n_lo, int hc, float inv_hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_lo) lo[i] = dev_silu(lo_inject[i] * inv_hc);
    if (i < hc) inject[i] = lo_inject[n_lo + i] * inv_hc;
}

// Hyper-connection inject only: inject[i] = lo_inject[n_lo + i] * inv_hc.
// Used when the up GEMV fuses the silu activation itself, so the lo half of
// hc_lo_kernel is not needed.
__global__ void hc_inject_kernel(const float* __restrict__ lo_inject,
                                 float* __restrict__ inject,
                                 int n_lo, int hc, float inv_hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hc) inject[i] = lo_inject[n_lo + i] * inv_hc;
}

// Gated stream mean: mixed[d] = mean_c(xn[c*e + d] * sigmoid(gate[c*e + d])).
__global__ void hc_gated_mean_kernel(const float* __restrict__ xn,
                                     const float* __restrict__ gate,
                                     float* __restrict__ mixed,
                                     int e, int hc, float inv_hc) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= e) return;
    float sum = 0.f;
    for (int c = 0; c < hc; ++c) {
        int idx = c * e + d;
        sum += xn[idx] * dev_sigmoid(gate[idx]);
    }
    mixed[d] = sum * inv_hc;
}

// ---------------------------------------------------------------------------
// T-035: the whole hyper-connection mixer in ONE launch — grouped RMSNorm,
// down split-K GEMV (+ deterministic reduce + inject split), up silu GEMV
// and gated mean — replacing the six-launch chain (hc_rmsnorm_kernel,
// gemv_splitk_kernel, gemv_splitk_reduce_kernel, hc_inject_kernel,
// gemv_q8_0_silu_warp_kernel, hc_gated_mean_kernel) that runs 81x per
// decode token (80 trunk mixers + the head mixer).
//
// Phase model (the fused-mixer idiom gufo validated on this hardware):
// every phase is a list of items the running blocks take from a counter;
// a phase starts once the previous phase's done count is complete. Only a
// running block ever holds an item, so the launch needs neither co-resident
// blocks nor can it deadlock behind other work, and the last block to exit
// zeroes every counter for the next launch.
//
// Bit-exact against the per-launch chain it replaces: each item repeats its
// kernel's lane mapping, FMA operands and reduction order verbatim —
// rmsnorm via wave_block_sum2 (same sums as wave_block_sum, one extra
// barrier so back-to-back calls are race-free), the down split-K keeps
// launch_splitk's chunk ranges and the reduce kernel's fixed split order
// (partials in shared memory instead of a global round trip), and the gated
// mean is an element-identical copy. The up GEMV's silu activation is
// hoisted into the down reduce (T-036): phase 1 stores silu(v * inv) into
// lo_inject[0..up_cols) and phase 2 runs the plain warp dot over it — the
// same dev_silu on the same values the silu kernel computes inline, so the
// results stay bit-identical (hc_lo_kernel's lo expression is the oracle).
// Q8_0 only; the host guards the shapes: down cols%128==0 with
// launch_splitk-qualifying rows
// (splits in {2,4,8}, 8-warp tiles of whole rows), up cols%128==0,
// up rows%8==0, e%256==0.
// ---------------------------------------------------------------------------
struct HcFusedCtl {
    unsigned taken[4]; ///< items taken per phase
    unsigned done[3];  ///< phase completions: rmsnorm streams, down rows, up tiles
    unsigned exited;   ///< blocks finished
};

// Waits for `count` done items, then reads their writes from L2.
TEZLLM_DEV __forceinline__ void hc_fused_wait(unsigned* counter, unsigned count) {
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(counter, __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_AGENT) < count) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

// Publishes this block's writes, then counts `n` of its items done.
TEZLLM_DEV __forceinline__ void hc_fused_done(unsigned* counter, unsigned n) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_fetch_add(counter, n, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
    }
}

__global__ void hc_mix_fused_kernel(const float* __restrict__ x,
                                    const float* __restrict__ norm_w,
                                    float* __restrict__ xn,
                                    const uint8_t* __restrict__ down_w,
                                    int down_rows, long long down_rb,
                                    int down_nchunks, int down_splits,
                                    float* __restrict__ lo_inject,
                                    float* __restrict__ inject,
                                    int n_lo, int want_inject,
                                    const uint8_t* __restrict__ up_w,
                                    int up_rows, long long up_rb,
                                    int up_cols, float inv,
                                    float* __restrict__ gate,
                                    float* __restrict__ mixed,
                                    int e, int hc, float eps, float inv_hc,
                                    HcFusedCtl* __restrict__ ctl) {
    __shared__ float s_red[256];
    __shared__ float s_part[64]; // 8 warps x up to 8 splits
    __shared__ unsigned s_item;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;

    const int rms_total = hc;
    const int down_tiles = (down_rows * down_splits) >> 3;
    const int rows_per_tile = 8 / down_splits;
    const int up_tiles = up_rows >> 3;
    const int mean_total = e >> 8;

    // --- Phase 0: grouped RMSNorm, one item per stream (hc_rmsnorm_kernel
    // verbatim, with the repeated-call-safe block sum). ---
    for (;;) {
        __syncthreads();
        if (tid == 0) s_item = atomicAdd(&ctl->taken[0], 1u);
        __syncthreads();
        if ((int)s_item >= rms_total) break;
        const float* xr = x + (long long)s_item * e;
        float* yr = xn + (long long)s_item * e;
        float acc = 0.f;
        for (int i = tid; i < e; i += 256) {
            float v = xr[i];
            acc += v * v;
        }
        float ss = wave_block_sum2<256>(acc, s_red);
        float scale = rsqrtf(ss / (float)e + eps);
        for (int i = tid; i < e; i += 256) {
            yr[i] = xr[i] * scale * norm_w[(long long)s_item * e + i];
        }
        hc_fused_done(&ctl->done[0], 1u);
    }

    // --- Phase 1: down split-K GEMV + reduce + inject split. One item is an
    // 8-warp tile = rows_per_tile rows x down_splits split-warps, the same
    // warp->(row, split) mapping as gemv_splitk_kernel; the reduce repeats
    // gemv_splitk_reduce_kernel's fixed split order from shared memory. ---
    hc_fused_wait(&ctl->done[0], (unsigned)rms_total);
    for (;;) {
        __syncthreads();
        if (tid == 0) s_item = atomicAdd(&ctl->taken[1], 1u);
        __syncthreads();
        if ((int)s_item >= down_tiles) break;
        // g = global warp item; 8*tile % down_splits == 0 (splits divide the
        // tile), so row/split reduce to the warp's own indices.
        const int g = (int)s_item * 8 + w;
        const int row = g / down_splits;
        const int s = g % down_splits;
        // Balanced chunk ranges, exactly as gemv_splitk_kernel computes them.
        const int chunk0 = (int)((long long)s * down_nchunks / down_splits);
        const int chunk1 = (int)((long long)(s + 1) * down_nchunks / down_splits);
        const uint8_t* wrow = down_w + (long long)row * down_rb;
        float acc = q8_warp_row_acc_range(wrow, xn, chunk0, chunk1, lane);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc, off);
        if (lane == 0) s_part[w] = acc;
        __syncthreads();
        if (w < rows_per_tile) {
            // Reduce one row: lane k holds split k's partial (zeros above),
            // fixed-order butterfly — bit-identical to the reduce kernel.
            const int rrow = (int)s_item * rows_per_tile + w;
            float v = (lane < down_splits) ? s_part[w * down_splits + lane] : 0.f;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, v, off);
            if (lane == 0) {
                // T-036: hoist the up GEMV's activation into the reduce. Rows
                // below up_cols are read ONLY by phase 2, so storing
                // silu(v * inv) here — once per row instead of once per
                // (row, value) in phase 2 — removes up_rows x up_cols
                // per-value silu evaluations from the hot loop. Bit-identical
                // to the chain: same dev_silu on the same v (hc_lo_kernel's
                // lo expression is dev_silu(lo_inject[i] * inv_hc), and
                // `inv` is that inv_hc). Rows >= up_cols keep the raw down
                // output, like the chain's lo.
                lo_inject[rrow] = (rrow < up_cols) ? dev_silu(v * inv) : v;
                if (want_inject && rrow >= n_lo) {
                    inject[rrow - n_lo] = v * inv_hc;
                }
            }
        }
        hc_fused_done(&ctl->done[1], (unsigned)rows_per_tile);
    }

    // --- Phase 2: up GEMV, one warp per row (gemv_q8_0_silu_warp_kernel's
    // dot with the silu activation hoisted: phase 1's reduce stored
    // silu(v * inv) into lo_inject[0..up_cols), so this is the plain warp
    // dot over the activated input read back through L2 — bit-identical to
    // the silu kernel, minus up_rows x up_cols per-value silu evaluations).
    // Completion is published once per block instead of once per tile: the
    // phase-3 barrier only consumes the running total, and its release is
    // set by the last tile either way, while the per-tile __threadfence is
    // this phase's dominant protocol cost. The flush runs before the
    // phase-3 wait, so done[2] still reaches up_tiles before any block
    // proceeds (and the last block out resets it for the next launch). ---
    hc_fused_wait(&ctl->done[1], (unsigned)down_rows);
    unsigned pending = 0;
    for (;;) {
        __syncthreads();
        if (tid == 0) s_item = atomicAdd(&ctl->taken[2], 1u);
        __syncthreads();
        if ((int)s_item >= up_tiles) break;
        const int urow = (int)s_item * 8 + w;
        float acc = q8_warp_row_acc(
            up_w + (long long)urow * up_rb, lo_inject, up_cols, lane);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc, off);
        if (lane == 0) gate[urow] = acc;
        pending++;
    }
    if (pending) hc_fused_done(&ctl->done[2], pending);

    // --- Phase 3: gated mean (hc_gated_mean_kernel verbatim, element-wise;
    // xn and gate are complete by the phase-2 wait). ---
    hc_fused_wait(&ctl->done[2], (unsigned)up_tiles);
    for (;;) {
        __syncthreads();
        if (tid == 0) s_item = atomicAdd(&ctl->taken[3], 1u);
        __syncthreads();
        if ((int)s_item >= mean_total) break;
        const int d = (int)s_item * 256 + tid;
        if (d < e) {
            float sum = 0.f;
            for (int c = 0; c < hc; ++c) {
                int idx = c * e + d;
                sum += xn[idx] * dev_sigmoid(gate[idx]);
            }
            mixed[d] = sum * inv_hc;
        }
    }

    // Last block out resets every counter for the next launch.
    __syncthreads();
    if (tid == 0) {
        unsigned old = atomicAdd(&ctl->exited, 1u);
        if (old == gridDim.x - 1) {
            ctl->taken[0] = ctl->taken[1] = ctl->taken[2] = ctl->taken[3] = 0;
            ctl->done[0] = ctl->done[1] = ctl->done[2] = 0;
            ctl->exited = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// T-032: hyper-connection residual combine, device-resident decode path.
// res[c*e + d] += block_out[d] * w  with  w = 2 * sigmoid(inject[c]).
// Bit-exact against the host loop it replaces (`2.0 * sigmoid(inject[c])`,
// then mul-then-add with no FMA): glibc expf sigmoid, explicit __fmul_rn /
// __fadd_rn so hipcc cannot contract the multiply into the add.
// Grid (hc, ceil(e/256)), block 256.
// ---------------------------------------------------------------------------
__global__ void hc_combine_kernel(float* __restrict__ res,
                                  const float* __restrict__ block_out,
                                  const float* __restrict__ inject,
                                  int e, int hc) {
    __shared__ float wsh;
    if (threadIdx.x == 0) {
        wsh = __fmul_rn(2.0f, dev_sigmoid_glibc(inject[blockIdx.x]));
    }
    __syncthreads();
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d < e) {
        int idx = blockIdx.x * e + d;
        res[idx] = __fadd_rn(res[idx], __fmul_rn(block_out[d], wsh));
    }
}

// MoE down weighted sum on device: out[d] = Σ_slot w[slot] * dn[slot*e + d].
// `dn` holds one [e] down-projection output per slot (experts, then shared
// expert); `w` holds the matching weights (expert weights, then shared gate).
__global__ void moe_reduce_kernel(const float* __restrict__ dn,
                                  const float* __restrict__ w,
                                  float* __restrict__ out,
                                  int n_slots, int e) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= e) return;
    float sum = 0.f;
    for (int s = 0; s < n_slots; ++s) {
        sum = fmaf(w[s], dn[(long long)s * e + d], sum);
    }
    out[d] = sum;
}

// ---------------------------------------------------------------------------
// T-032: device-side MoE router — softmax, top-k, gate scaling, the shared
// gate and the batched-GEMV descriptors for one MoE layer, in one launch
// (one block, 256 threads; n_expert <= 256).
//
// Bit-exact against the host path it replaces (the reference forward):
//   - softmax: max fold (exact, order-independent), glibc expf of (v - max),
//     left-fold sum in INDEX order from 0.0, per-element fdiv;
//   - top-k: k passes of an ascending-index scan with strict `>`, so ties go
//     to the lower index — identical to Rust's stable descending sort;
//   - weight sum: left fold over the k slots in SORT order (not index order),
//     clamped at 2^-14, per-element fdiv;
//   - shared gate: strictly sequential (no-FMA) dot of ffn_gate_inp_shexp
//     with x, then the glibc sigmoid;
//   - descriptors: the exact GemvMultiDesc / row_cum values the host-built
//     plain gemv_batch path produces (same weight base + r0*row_bytes, same
//     mode / n_blocks / rows / cols, y at the row_cum prefix offsets).
// The arithmetic-sensitive parts keep their exact serial order (sum, weight
// fold, shared-gate dot) on thread 0; the order-free parts (exp, max,
// top-k selection, products, descriptor build) use the whole block.
// ---------------------------------------------------------------------------
__global__ void moe_router_kernel(const float* __restrict__ logits,
                                  const float* __restrict__ x,
                                  const float* __restrict__ shexp_gate,
                                  const uint8_t* __restrict__ gate_w,
                                  const uint8_t* __restrict__ up_w,
                                  const uint8_t* __restrict__ down_w,
                                  const uint8_t* __restrict__ sh_gate_w,
                                  const uint8_t* __restrict__ sh_up_w,
                                  const uint8_t* __restrict__ sh_down_w,
                                  float* __restrict__ gu_y,
                                  float* __restrict__ dn_y,
                                  const float* __restrict__ act,
                                  int* __restrict__ ids,
                                  float* __restrict__ wgt,
                                  GemvMultiDesc* __restrict__ descs,
                                  int* __restrict__ gu_cum,
                                  int* __restrict__ dn_cum,
                                  int n_expert, int n_used, int ff, int e,
                                  long long rb_ge, long long rb_de,
                                  long long rb_shg, long long rb_shd,
                                  int mode_ge, int nb_ge,
                                  int mode_de, int nb_de,
                                  int mode_sh) {
    __shared__ __attribute__((aligned(16))) float sprob[256];  // exp(v - max), then probs
    __shared__ float smax[8];     // per-32-lane-group maxes
    __shared__ float ssum;
    __shared__ unsigned staken[8]; // selected-expert bits (n_expert <= 256)
    __shared__ float sv[8];        // per-warp top-k candidates (T-032 fast path)
    __shared__ int sidx[8];
    __shared__ __attribute__((aligned(16))) float sprod[2048];  // gate dot products (e <= 2048)
    int t = threadIdx.x;

    // 1) max over the logits (exact: max has no rounding). 32-lane groups
    //    reduce by shuffle; the 8 group maxes fold on thread 0.
    float m = (t < n_expert) ? logits[t] : -INFINITY;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, m, off);
        if (o > m) m = o;
    }
    if ((t & 31) == 0) smax[t >> 5] = m;
    __syncthreads();
    if (t == 0) {
        float bm = smax[0];
        for (int grp = 1; grp < 8; ++grp) {
            if (smax[grp] > bm) bm = smax[grp];
        }
        smax[0] = bm;
    }
    __syncthreads();
    const float maxv = smax[0];

    // 2) per-element exp(v - max), glibc-bit-exact.
    if (t < n_expert) sprob[t] = dev_expf_glibc(__fsub_rn(logits[t], maxv));
    __syncthreads();

    // 3) sum: left fold in index order (matches `out.iter().sum()`), then
    //    probs = exp / sum (fdiv). T-033: prefetch window hides LDS latency
    //    behind the dependent FADD chain (same order, same bits).
    if (t == 0) {
        float s = 0.0f;
        int i = 0;
        for (; i + 16 <= n_expert; i += 16) {
            float p[16];
#pragma unroll
            for (int k = 0; k < 16; ++k) p[k] = sprob[i + k];
#pragma unroll
            for (int k = 0; k < 16; ++k) s = __fadd_rn(s, p[k]);
        }
        for (; i < n_expert; ++i) s = __fadd_rn(s, sprob[i]);
        ssum = s;
    }
    __syncthreads();
    if (t < n_expert) sprob[t] = __fdiv_rn(sprob[t], ssum);
    __syncthreads();

    // 4) top-k + weights + shared gate. Bit-exact vs the serial original:
    //    - top-k picks the lexicographic max of (prob desc, index asc), a
    //      total order, so any reduction tree reproduces the serial
    //      "first strict max wins ties" scan exactly (no arithmetic).
    //    - the shared-gate dot keeps the exact serial left fold; only the
    //      elementwise products (independent __fmul_rn) move to parallel
    //      strided loads staged through shared memory.
    //
    // T-033: replaced the per-slot reduction loop (8 slots x 5 cross-lane
    // shuffles each — lowered to ds_bpermute + convergence scaffolding,
    // ~0.7 us/slot) with rank counting: every live thread counts how many
    // experts sort before it under the same total order,
    //     rank(t) = #{f : p_f > p_t || (p_f == p_t && f < t)}.
    // The total order makes ranks unique, and the experts with rank
    // 0..n_used-1 are exactly the selection-sort winners in order, so the
    // ids/wgt/wsum bits are unchanged. Pure LDS-broadcast + VALU: no
    // shuffles, no barriers, no per-slot loop. The weight normalization
    // runs on n_used parallel threads (same fdiv per element).
    // T-033: gate products first (they depend only on x / the shared-gate
    // row, not on the probs), then fork the two independent tails across
    // WAVES: the shared-gate fold (~7.5 us, one lane — the kernel's
    // critical path) runs alone on the last wave (thread 192), while the
    // rank scans run on the other waves. A divergent if/else serializes
    // inside one wave64, so the fold's wave-mates must carry no rank work:
    // experts 192..255 are scanned by threads 0..63 instead (two scans
    // each, ~5.2 us — still hidden under the fold). Rank is data, not
    // ownership; every arithmetic op is unchanged, so bits are identical.
    const int fold_t = (blockDim.x >= 256) ? 192 : 0;
    for (int i = t; i < e; i += blockDim.x) {
        sprod[i] = __fmul_rn(shexp_gate[i], x[i]);
    }
    __syncthreads();
    if (t == fold_t) {
        // T-033: depth-4 software pipeline — while group g's four dependent
        // adds run, groups g+1..g+4 are in flight, so LDS latency hides
        // behind the FADD chain and the loop becomes add-chain bound (same
        // strictly-sequential order, same bits). The scalar tail handles
        // e % 4; small e falls back to the plain loop.
        float acc = 0.0f;
        const int n4 = e >> 2;
        if (n4 >= 4) {
            float4 a = *reinterpret_cast<const float4*>(&sprod[0]);
            float4 b = *reinterpret_cast<const float4*>(&sprod[4]);
            float4 c = *reinterpret_cast<const float4*>(&sprod[8]);
            float4 d = *reinterpret_cast<const float4*>(&sprod[12]);
            for (int g = 0; g + 4 < n4; ++g) {
                float4 f = *reinterpret_cast<const float4*>(&sprod[(g + 4) << 2]);
                acc = __fadd_rn(acc, a.x);
                acc = __fadd_rn(acc, a.y);
                acc = __fadd_rn(acc, a.z);
                acc = __fadd_rn(acc, a.w);
                a = b;
                b = c;
                c = d;
                d = f;
            }
            // Drain the last four groups (a..d hold n4-4..n4-1).
            acc = __fadd_rn(acc, a.x);
            acc = __fadd_rn(acc, a.y);
            acc = __fadd_rn(acc, a.z);
            acc = __fadd_rn(acc, a.w);
            acc = __fadd_rn(acc, b.x);
            acc = __fadd_rn(acc, b.y);
            acc = __fadd_rn(acc, b.z);
            acc = __fadd_rn(acc, b.w);
            acc = __fadd_rn(acc, c.x);
            acc = __fadd_rn(acc, c.y);
            acc = __fadd_rn(acc, c.z);
            acc = __fadd_rn(acc, c.w);
            acc = __fadd_rn(acc, d.x);
            acc = __fadd_rn(acc, d.y);
            acc = __fadd_rn(acc, d.z);
            acc = __fadd_rn(acc, d.w);
        } else {
            for (int g = 0; g < n4; ++g) {
                float4 p = *reinterpret_cast<const float4*>(&sprod[g << 2]);
                acc = __fadd_rn(acc, p.x);
                acc = __fadd_rn(acc, p.y);
                acc = __fadd_rn(acc, p.z);
                acc = __fadd_rn(acc, p.w);
            }
        }
        for (int i = n4 << 2; i < e; ++i) acc = __fadd_rn(acc, sprod[i]);
        wgt[n_used] = dev_sigmoid_glibc(acc);
        if (blockDim.x < 256) {
            // Degenerate small launch (fold_t == 0): this thread also
            // produces expert 0's rank. "f < 0" is never true, so the tie
            // clause drops out — a plain count of strictly-greater probs.
            int r0 = 0;
            float v0 = sprob[0];
            for (int f = 0; f < n_expert; ++f) {
                float u = sprob[f];
                r0 += (u > v0) ? 1 : 0;
            }
            if (r0 < n_used) { ids[r0] = 0; wgt[r0] = v0; }
        }
    } else if (t < 192 || blockDim.x < 256) {
        // Rank scan for this thread's own expert (see the fork comment
        // above): rank(t) = #{f : p_f > p_t || (p_f == p_t && f < t)}.
        int rank = 0;
        if (t < n_expert) {
            float v = sprob[t];
            for (int f = 0; f < n_expert; ++f) {
                float u = sprob[f];
                rank += ((u > v) || (u == v && f < t)) ? 1 : 0;
            }
        }
        if (t < n_expert && rank < n_used) {
            ids[rank] = t;
            wgt[rank] = sprob[t];
        }
        // In the 256-thread layout the fold's wave (192..255) carries no
        // ranks: experts 192..255 are scanned here by threads 0..63 as a
        // second scan (same formula with e = t + 192).
        if (blockDim.x >= 256 && t < 64) {
            const int ex = t + 192;
            if (ex < n_expert) {
                int r = 0;
                float v = sprob[ex];
                for (int f = 0; f < n_expert; ++f) {
                    float u = sprob[f];
                    r += ((u > v) || (u == v && f < ex)) ? 1 : 0;
                }
                if (r < n_used) { ids[r] = ex; wgt[r] = v; }
            }
        }
    }
    __syncthreads();
    if (t == 0) {
        float wsum = 0.0f;
        for (int slot = 0; slot < n_used; ++slot) wsum = __fadd_rn(wsum, wgt[slot]);
        const float CLAMP = 6.103515625e-5f; // 2^-14
        ssum = wsum > CLAMP ? wsum : CLAMP;
    }
    __syncthreads();
    if (t < n_used) wgt[t] = __fdiv_rn(wgt[t], ssum);
    __syncthreads(); // ids[] visible to the descriptor build below
    // 5) row prefix-sums: every gu group has ff rows, every dn group e rows,
    //    so cum[g] = g * rows (monotonic, as gemv_multi_warp_kernel requires).
    int n_gu = 2 * n_used + 2;
    int n_dn = n_used + 1;
    for (int g = t; g <= n_gu; g += blockDim.x) gu_cum[g] = g * ff;
    for (int g = t; g <= n_dn; g += blockDim.x) dn_cum[g] = g * e;

    // 6) descriptors. Groups 0..n_gu-1 are the gate/up batch (all reading x);
    //    groups n_gu..n_gu+n_dn-1 are the down batch (reading the SwiGLU
    //    activations slot by slot). Expert row bases mirror the host's
    //    `w_base + r0 * row_bytes` with r0 = id * rows.
    for (int gi = t; gi < n_gu + n_dn; gi += blockDim.x) {
        GemvMultiDesc d;
        if (gi < n_gu) {
            int slot = gi >> 1;
            bool is_up = (gi & 1) != 0;
            d.rows = ff;
            d.cols = e;
            d.x = x;
            d.y = gu_y + (long long)gi * ff;
            if (slot < n_used) {
                long long r0 = (long long)ids[slot] * ff;
                d.w = (is_up ? up_w : gate_w) + r0 * rb_ge;
                d.mode = mode_ge;
                d.n_blocks = nb_ge;
                d.row_bytes = rb_ge;
            } else {
                d.w = is_up ? sh_up_w : sh_gate_w;
                d.mode = mode_sh;
                d.n_blocks = 0;
                d.row_bytes = rb_shg;
            }
        } else {
            int g = gi - n_gu;
            d.rows = e;
            d.cols = ff;
            d.x = act + (long long)g * ff;
            d.y = dn_y + (long long)g * e;
            if (g < n_used) {
                long long r0 = (long long)ids[g] * e;
                d.w = down_w + r0 * rb_de;
                d.mode = mode_de;
                d.n_blocks = nb_de;
                d.row_bytes = rb_de;
            } else {
                d.w = sh_down_w;
                d.mode = mode_sh;
                d.n_blocks = 0;
                d.row_bytes = rb_shd;
            }
        }
        descs[gi] = d;
    }
}

// T-032 test hook: dev_expf_glibc over `n` inputs (bit-exactness sweep vs
// host glibc expf; see the ignored GPU tests in lib.rs).
__global__ void dev_expf_kernel(const float* __restrict__ x, unsigned* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float_as_uint(dev_expf_glibc(x[i]));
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

// SwiGLU for `pairs` gate/up pairs laid out consecutively in `gu`
// (pair p: gate at gu[2p*n ..], up at gu[(2p+1)*n ..]) into `act`
// (pair p at act[p*n ..]). One launch for all pairs.
__global__ void swiglu_multi_kernel(const float* __restrict__ gu,
                                    float* __restrict__ act,
                                    int pairs, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pairs * n) return;
    int p = idx / n;
    int i = idx - p * n;
    float g = gu[2 * p * n + i];
    act[p * n + i] = g / (1.f + __expf(-g)) * gu[(2 * p + 1) * n + i];
}

// ---------------------------------------------------------------------------
// RoPE (NeoX style, full head_dim rotation), in place.
// x is [n_heads, head_dim]; rotates pairs (i, i + head_dim/2) at position pos.
// ---------------------------------------------------------------------------
__global__ void rope_kernel(float* __restrict__ x,
                            int n_heads, int head_dim, const int* pos_ptr, float theta) {

    int pos = *pos_ptr;    int head = blockIdx.x;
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
                                   const int* pos_ptr, int n, long long row_stride) {

    int pos = *pos_ptr;    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) cache[(long long)pos * row_stride + i] = src[i];
}

// fp32 -> fp16, round-to-nearest-even (bit-exact, no cuda_fp16.h).
TEZLLM_DEV __forceinline__ uint16_t fp32_to_fp16(float f) {
    uint32_t bits;
    __builtin_memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFF) - 112;
    uint32_t man = bits & 0x7FFFFFu;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);          // inf / overflow
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;                   // underflow to zero
        man |= 0x800000u;                                       // implicit leading 1
        int shift = 14 - exp;
        uint32_t half = 1u << (shift - 1);
        uint32_t r = (man + half - 1u + ((man >> shift) & 1u)) >> shift;
        return (uint16_t)(sign | r);
    }
    uint32_t r = (man + 0x1000u + ((man >> 13) & 1u)) >> 13;
    if (r & 0x400u) { r &= 0x3FFu; ++exp; if (exp >= 31) return (uint16_t)(sign | 0x7C00u); }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | r);
}

__global__ void cache_write_fp16_kernel(uint16_t* __restrict__ cache,
                                        const float* __restrict__ src,
                                        const int* pos_ptr, int n, long long row_stride) {

    int pos = *pos_ptr;    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) cache[(long long)pos * row_stride + i] = fp32_to_fp16(src[i]);
}

// Fused QK front-end (T-025): per q head, RMSNorm + RoPE in place; for the
// first q head of each GQA group, also RMSNorm + RoPE the k head and write
// k/v into the per-layer cache at pos. One block per q head replaces 6
// launches (2 rmsnorm + 2 rope + 2 cache_write). FP16 selects fp16 caches.
template <bool FP16>
__global__ void qk_norm_rope_cache_kernel(float* __restrict__ q,
                                          const float* __restrict__ wq,
                                          float* __restrict__ k,
                                          const float* __restrict__ wk,
                                          const float* __restrict__ v,
                                          float* __restrict__ k_cache_f32,
                                          uint16_t* __restrict__ k_cache_f16,
                                          float* __restrict__ v_cache_f32,
                                          uint16_t* __restrict__ v_cache_f16,
                                          const int* __restrict__ pos_ptr,
                                          int n_head, int n_kv, int head_dim,
                                          long long kv_stride, float eps, float theta) {
    int h = blockIdx.x;
    if (h >= n_head) return;
    int gqa = n_head / n_kv;
    int hkv = h / gqa;
    int pos = *pos_ptr;
    int half = head_dim >> 1;
    __shared__ float red[256];
    {
        float* row = q + (long long)h * head_dim;
        float acc = 0.f;
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            float val = row[i];
            acc += val * val;
        }
        float scale = rsqrtf(wave_block_sum2<256>(acc, red) / (float)head_dim + eps);
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
            row[i] = row[i] * scale * wq[i];
        __syncthreads();  // rope reads pairs written by other threads
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float freq = pos * __powf(theta, -2.0f * (float)i / (float)head_dim);
            float s, c;
            __sincosf(freq, &s, &c);
            float x0 = row[i], x1 = row[i + half];
            row[i] = x0 * c - x1 * s;
            row[i + half] = x0 * s + x1 * c;
        }
    }
    if (h % gqa != 0) return;
    {
        float* row = k + (long long)hkv * head_dim;
        float acc = 0.f;
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            float val = row[i];
            acc += val * val;
        }
        float scale = rsqrtf(wave_block_sum2<256>(acc, red) / (float)head_dim + eps);
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
            row[i] = row[i] * scale * wk[i];
        __syncthreads();  // rope reads pairs written by other threads
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float freq = pos * __powf(theta, -2.0f * (float)i / (float)head_dim);
            float s, c;
            __sincosf(freq, &s, &c);
            float x0 = row[i], x1 = row[i + half];
            row[i] = x0 * c - x1 * s;
            row[i + half] = x0 * s + x1 * c;
        }
        __syncthreads();  // cache write reads rotated rows written by other threads
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            if (FP16) {
                k_cache_f16[(long long)pos * kv_stride + (long long)hkv * head_dim + i] =
                    fp32_to_fp16(row[i]);
            } else {
                k_cache_f32[(long long)pos * kv_stride + (long long)hkv * head_dim + i] = row[i];
            }
        }
    }
    {
        const float* vrow = v + (long long)hkv * head_dim;
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            if (FP16) {
                v_cache_f16[(long long)pos * kv_stride + (long long)hkv * head_dim + i] =
                    fp32_to_fp16(vrow[i]);
            } else {
                v_cache_f32[(long long)pos * kv_stride + (long long)hkv * head_dim + i] = vrow[i];
            }
        }
    }
}

TEZLLM_DEV __forceinline__ float4 load4_fp16(const uint16_t* p) {
    // One 8-byte load for 4 fp16 values (alignment: 2-byte rows, but the
    // 4-dim groups start at even offsets — uint64 load requires 8B
    // alignment, so fall back to two uint32 loads when unaligned).
    float4 r;
    if (((uintptr_t)p & 7u) == 0) {
        uint64_t v = *reinterpret_cast<const uint64_t*>(p);
        r.x = fp16_to_fp32((uint16_t)(v & 0xFFFFu));
        r.y = fp16_to_fp32((uint16_t)((v >> 16) & 0xFFFFu));
        r.z = fp16_to_fp32((uint16_t)((v >> 32) & 0xFFFFu));
        r.w = fp16_to_fp32((uint16_t)(v >> 48));
    } else {
        uint32_t lo = *reinterpret_cast<const uint32_t*>(p);
        uint32_t hi = *reinterpret_cast<const uint32_t*>(p + 2);
        r.x = fp16_to_fp32((uint16_t)(lo & 0xFFFFu));
        r.y = fp16_to_fp32((uint16_t)(lo >> 16));
        r.z = fp16_to_fp32((uint16_t)(hi & 0xFFFFu));
        r.w = fp16_to_fp32((uint16_t)(hi >> 16));
    }
    return r;
}

// fp16-cache variants of attn_kernel / attn_partial_kernel: identical
// algorithm, but K/V are read as fp16 and converted to fp32 on load;
// scores and accumulation stay fp32.
__global__ void attn_kernel_fp16(const float* __restrict__ q,
                                 const uint16_t* __restrict__ k_cache,
                                 const uint16_t* __restrict__ v_cache,
                                 float* __restrict__ out,
                                 int n_heads_q, int n_heads_kv, int head_dim,
                                 const int* pos_ptr, float scale, long long kv_row_stride) {
    int pos = *pos_ptr;
    int h = blockIdx.x;
    if (h >= n_heads_q) return;
    int t = threadIdx.x;
    int gqa = n_heads_q / n_heads_kv;
    int hkv = h / gqa;
    const float* qrow = q + (long long)h * head_dim;
    float qv = (t < head_dim) ? qrow[t] : 0.f;
    float acc = 0.f;
    float m = -INFINITY;
    float l = 0.f;
    __shared__ float red[256];
    for (int j = 0; j <= pos; j++) {
        const uint16_t* krow = k_cache + (long long)j * kv_row_stride + (long long)hkv * head_dim;
        const uint16_t* vrow = v_cache + (long long)j * kv_row_stride + (long long)hkv * head_dim;
        float kv = (t < head_dim) ? fp16_to_fp32(krow[t]) : 0.f;
        float s = wave_block_sum2<256>(qv * kv, red) * scale;
        float m_new = fmaxf(m, s);
        float corr = __expf(m - m_new);
        float e = __expf(s - m_new);
        l = l * corr + e;
        float vv = (t < head_dim) ? fp16_to_fp32(vrow[t]) : 0.f;
        acc = acc * corr + e * vv;
        m = m_new;
    }
    if (t < head_dim) out[(long long)h * head_dim + t] = acc / l;
}

__global__ void attn_partial_kernel_fp16(const float* __restrict__ q,
                                         const uint16_t* __restrict__ k_cache,
                                         const uint16_t* __restrict__ v_cache,
                                         float* __restrict__ partial,
                                         float* __restrict__ ml,
                                         int n_heads_q, int n_heads_kv,
                                         int head_dim, const int* pos_ptr, float scale,
                                          long long kv_row_stride, int n_tiles) {
    // chunk derives from pos so any tile count covers the live span
    // (n_tiles*chunk >= pos+1); the host picks n_tiles for occupancy,
    // and a captured HIP graph stays correct at any position.
    int pos = *pos_ptr;
    int chunk = (pos + 1 + n_tiles - 1) / n_tiles;
    int lane = threadIdx.x;
    int tile = blockIdx.x % n_tiles;
    int h = blockIdx.x / n_tiles;
    if (h >= n_heads_q) return;
    int gqa = n_heads_q / n_heads_kv;
    int hkv = h / gqa;
    const float* qrow = q + (long long)h * head_dim;
    int j0 = tile * chunk;
    int j1 = min(j0 + chunk, pos + 1);
    int npos = j1 - j0;
    if (npos <= 0) {
        float* prow = partial + ((long long)tile * n_heads_q + h) * head_dim;
        for (int d = lane; d < head_dim; d += 32) prow[d] = 0.f;
        if (lane == 0) {
            ml[((long long)tile * n_heads_q + h) * 2] = -INFINITY;
            ml[((long long)tile * n_heads_q + h) * 2 + 1] = 0.f;
        }
        return;
    }
    __shared__ float scores[256];
    if ((head_dim & 127) == 0) {
        float4 qv = *reinterpret_cast<const float4*>(qrow + lane * 4);
        float m = -INFINITY;
        for (int i = 0; i + 1 < npos; i += 2) {
            const uint16_t* krow0 = k_cache + (long long)(j0 + i) * kv_row_stride + (long long)hkv * head_dim;
            const uint16_t* krow1 = k_cache + (long long)(j0 + i + 1) * kv_row_stride + (long long)hkv * head_dim;
            float4 kv0 = load4_fp16(krow0 + lane * 4);
            float4 kv1 = load4_fp16(krow1 + lane * 4);
            float d0 = fmaf(qv.x, kv0.x, fmaf(qv.y, kv0.y, fmaf(qv.z, kv0.z, qv.w * kv0.w)));
            float d1 = fmaf(qv.x, kv1.x, fmaf(qv.y, kv1.y, fmaf(qv.z, kv1.z, qv.w * kv1.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, d0, off);
                d1 += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, d1, off);
            }
            scores[i] = d0 * scale;
            scores[i + 1] = d1 * scale;
        }
        if ((npos & 1) != 0) {
            const uint16_t* krow = k_cache + (long long)(j0 + npos - 1) * kv_row_stride + (long long)hkv * head_dim;
            float4 kv = load4_fp16(krow + lane * 4);
            float dsum = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                dsum += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, dsum, off);
            scores[npos - 1] = dsum * scale;
        }
        for (int i = 0; i < npos; ++i) m = fmaxf(m, scores[i]);
        float4 acc = {0.f, 0.f, 0.f, 0.f};
        float l = 0.f;
        for (int i = 0; i + 1 < npos; i += 2) {
            const uint16_t* vrow0 = v_cache + (long long)(j0 + i) * kv_row_stride + (long long)hkv * head_dim;
            const uint16_t* vrow1 = v_cache + (long long)(j0 + i + 1) * kv_row_stride + (long long)hkv * head_dim;
            float4 vv0 = load4_fp16(vrow0 + lane * 4);
            float4 vv1 = load4_fp16(vrow1 + lane * 4);
            float e0 = __expf(scores[i] - m);
            float e1 = __expf(scores[i + 1] - m);
            if (lane == 0) l += e0 + e1;
            acc.x = fmaf(e0, vv0.x, fmaf(e1, vv1.x, acc.x));
            acc.y = fmaf(e0, vv0.y, fmaf(e1, vv1.y, acc.y));
            acc.z = fmaf(e0, vv0.z, fmaf(e1, vv1.z, acc.z));
            acc.w = fmaf(e0, vv0.w, fmaf(e1, vv1.w, acc.w));
        }
        if ((npos & 1) != 0) {
            float e = __expf(scores[npos - 1] - m);
            if (lane == 0) l += e;
            const uint16_t* vrow = v_cache + (long long)(j0 + npos - 1) * kv_row_stride + (long long)hkv * head_dim;
            float4 vv = load4_fp16(vrow + lane * 4);
            acc.x = fmaf(e, vv.x, acc.x);
            acc.y = fmaf(e, vv.y, acc.y);
            acc.z = fmaf(e, vv.z, acc.z);
            acc.w = fmaf(e, vv.w, acc.w);
        }
        float* prow = partial + ((long long)tile * n_heads_q + h) * head_dim;
        *reinterpret_cast<float4*>(prow + lane * 4) = acc;
        if (lane == 0) {
            ml[((long long)tile * n_heads_q + h) * 2] = m;
            ml[((long long)tile * n_heads_q + h) * 2 + 1] = l;
        }
        return;
    }
    float qv[8];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        int d = lane + 32 * n;
        qv[n] = (d < head_dim) ? qrow[d] : 0.f;
    }
    float m = -INFINITY;
    for (int i = 0; i < npos; ++i) {
        const uint16_t* krow = k_cache + (long long)(j0 + i) * kv_row_stride + (long long)hkv * head_dim;
        float dsum = 0.f;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int d = lane + 32 * n;
            if (d < head_dim) dsum += qv[n] * fp16_to_fp32(krow[d]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            dsum += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, dsum, off);
        scores[i] = dsum * scale;
    }
    for (int i = 0; i < npos; ++i) m = fmaxf(m, scores[i]);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float l = 0.f;
    for (int i = 0; i < npos; ++i) {
        float e = __expf(scores[i] - m);
        if (lane == 0) l += e;
        const uint16_t* vrow = v_cache + (long long)(j0 + i) * kv_row_stride + (long long)hkv * head_dim;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int d = lane + 32 * n;
            if (d < head_dim) acc[n] = fmaf(e, fp16_to_fp32(vrow[d]), acc[n]);
        }
    }
    float* prow = partial + ((long long)tile * n_heads_q + h) * head_dim;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        int d = lane + 32 * n;
        if (d < head_dim) prow[d] = acc[n];
    }
    if (lane == 0) {
        ml[((long long)tile * n_heads_q + h) * 2] = m;
        ml[((long long)tile * n_heads_q + h) * 2 + 1] = l;
    }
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
                            const int* pos_ptr, float scale, long long kv_row_stride) {
    int pos = *pos_ptr;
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
        float s = wave_block_sum2<256>(qv * kv, red) * scale;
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

// Split-K attention: one warp per (query head, position tile). Each warp
// owns the whole head_dim and works in two passes over its tile: pass 1
// scores every position (warp-shuffle dot products, scores kept in shared
// memory), pass 2 accumulates the weighted V sum with a single expf per
// position — no online rescaling and no __syncthreads. Up to 32 tiles run
// concurrently per head (chunk ~16 positions). A second warp-per-head
// kernel combines the partials deterministically in tile order. Partials
// are stored as (unnormalized weighted sum, m, l) per tile, so the combine
// is a plain online-softmax merge: out = Σ exp(m_i − M)·acc_i / Σ exp(m_i − M)·l_i.
//
// When head_dim is a multiple of 128, each lane owns 4 consecutive dims
// and loads K/V as float4 (one load instruction instead of four scalar
// ones); otherwise lanes stride over dims with scalar loads.
__global__ void attn_partial_kernel(const float* __restrict__ q,
                                    const float* __restrict__ k_cache,
                                    const float* __restrict__ v_cache,
                                    float* __restrict__ partial,
                                    float* __restrict__ ml,
                                    int n_heads_q, int n_heads_kv,
                                    int head_dim, const int* pos_ptr, float scale,
                                     long long kv_row_stride, int n_tiles) {
    // chunk derives from pos so any tile count covers the live span
    // (n_tiles*chunk >= pos+1); the host picks n_tiles for occupancy,
    // and a captured HIP graph stays correct at any position.
    int pos = *pos_ptr;
    int chunk = (pos + 1 + n_tiles - 1) / n_tiles;
    int lane = threadIdx.x;
    int tile = blockIdx.x % n_tiles;
    int h = blockIdx.x / n_tiles;
    if (h >= n_heads_q) return;
    int gqa = n_heads_q / n_heads_kv;
    int hkv = h / gqa;
    const float* qrow = q + (long long)h * head_dim;
    int j0 = tile * chunk;
    int j1 = min(j0 + chunk, pos + 1);
    int npos = j1 - j0;
    if (npos <= 0) {
        // Empty tile (only possible if the host's tile math overshoots):
        // publish a neutral partial so the combine ignores this tile.
        float* prow = partial + ((long long)tile * n_heads_q + h) * head_dim;
        for (int d = lane; d < head_dim; d += 32) prow[d] = 0.f;
        if (lane == 0) {
            ml[((long long)tile * n_heads_q + h) * 2] = -INFINITY;
            ml[((long long)tile * n_heads_q + h) * 2 + 1] = 0.f;
        }
        return;
    }
    __shared__ float scores[256];
    if ((head_dim & 127) == 0) {
        // float4 path: lane owns dims [lane*4, lane*4+4). Two positions
        // are processed per iteration so the second dot's loads overlap
        // the first dot's warp-shuffle reduction.
        float4 qv = *reinterpret_cast<const float4*>(qrow + lane * 4);
        float m = -INFINITY;
        for (int i = 0; i + 1 < npos; i += 2) {
            const float* krow0 = k_cache + (long long)(j0 + i) * kv_row_stride + (long long)hkv * head_dim;
            const float* krow1 = k_cache + (long long)(j0 + i + 1) * kv_row_stride + (long long)hkv * head_dim;
            float4 kv0 = *reinterpret_cast<const float4*>(krow0 + lane * 4);
            float4 kv1 = *reinterpret_cast<const float4*>(krow1 + lane * 4);
            float d0 = fmaf(qv.x, kv0.x, fmaf(qv.y, kv0.y, fmaf(qv.z, kv0.z, qv.w * kv0.w)));
            float d1 = fmaf(qv.x, kv1.x, fmaf(qv.y, kv1.y, fmaf(qv.z, kv1.z, qv.w * kv1.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, d0, off);
                d1 += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, d1, off);
            }
            scores[i] = d0 * scale;
            scores[i + 1] = d1 * scale;
        }
        if ((npos & 1) != 0) {
            const float* krow = k_cache + (long long)(j0 + npos - 1) * kv_row_stride + (long long)hkv * head_dim;
            float4 kv = *reinterpret_cast<const float4*>(krow + lane * 4);
            float dsum = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                dsum += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, dsum, off);
            scores[npos - 1] = dsum * scale;
        }
        // Every lane computes the tile max from the shared scores, so
        // pass 2 sees the same m without a shuffle.
        for (int i = 0; i < npos; ++i) m = fmaxf(m, scores[i]);
        float4 acc = {0.f, 0.f, 0.f, 0.f};
        float l = 0.f;
        for (int i = 0; i + 1 < npos; i += 2) {
            const float* vrow0 = v_cache + (long long)(j0 + i) * kv_row_stride + (long long)hkv * head_dim;
            const float* vrow1 = v_cache + (long long)(j0 + i + 1) * kv_row_stride + (long long)hkv * head_dim;
            float4 vv0 = *reinterpret_cast<const float4*>(vrow0 + lane * 4);
            float4 vv1 = *reinterpret_cast<const float4*>(vrow1 + lane * 4);
            float e0 = __expf(scores[i] - m);
            float e1 = __expf(scores[i + 1] - m);
            if (lane == 0) l += e0 + e1;
            acc.x = fmaf(e0, vv0.x, fmaf(e1, vv1.x, acc.x));
            acc.y = fmaf(e0, vv0.y, fmaf(e1, vv1.y, acc.y));
            acc.z = fmaf(e0, vv0.z, fmaf(e1, vv1.z, acc.z));
            acc.w = fmaf(e0, vv0.w, fmaf(e1, vv1.w, acc.w));
        }
        if ((npos & 1) != 0) {
            float e = __expf(scores[npos - 1] - m);
            if (lane == 0) l += e;
            const float* vrow = v_cache + (long long)(j0 + npos - 1) * kv_row_stride + (long long)hkv * head_dim;
            float4 vv = *reinterpret_cast<const float4*>(vrow + lane * 4);
            acc.x = fmaf(e, vv.x, acc.x);
            acc.y = fmaf(e, vv.y, acc.y);
            acc.z = fmaf(e, vv.z, acc.z);
            acc.w = fmaf(e, vv.w, acc.w);
        }
        float* prow = partial + ((long long)tile * n_heads_q + h) * head_dim;
        *reinterpret_cast<float4*>(prow + lane * 4) = acc;
        if (lane == 0) {
            ml[((long long)tile * n_heads_q + h) * 2] = m;
            ml[((long long)tile * n_heads_q + h) * 2 + 1] = l;
        }
        return;
    }
    // Generic path: lanes stride over dims (dims lane, lane+32, …).
    float qv[8];
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        int d = lane + 32 * n;
        qv[n] = (d < head_dim) ? qrow[d] : 0.f;
    }
    float m = -INFINITY;
    for (int i = 0; i < npos; ++i) {
        const float* krow = k_cache + (long long)(j0 + i) * kv_row_stride + (long long)hkv * head_dim;
        float dsum = 0.f;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int d = lane + 32 * n;
            if (d < head_dim) dsum += qv[n] * krow[d];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            dsum += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, dsum, off);
        float s = dsum * scale;
        scores[i] = s;
    }
    for (int i = 0; i < npos; ++i) m = fmaxf(m, scores[i]);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float l = 0.f;
    for (int i = 0; i < npos; ++i) {
        float e = __expf(scores[i] - m);
        if (lane == 0) l += e;
        const float* vrow = v_cache + (long long)(j0 + i) * kv_row_stride + (long long)hkv * head_dim;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int d = lane + 32 * n;
            if (d < head_dim) acc[n] = fmaf(e, vrow[d], acc[n]);
        }
    }
    float* prow = partial + ((long long)tile * n_heads_q + h) * head_dim;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        int d = lane + 32 * n;
        if (d < head_dim) prow[d] = acc[n];
    }
    if (lane == 0) {
        ml[((long long)tile * n_heads_q + h) * 2] = m;
        ml[((long long)tile * n_heads_q + h) * 2 + 1] = l;
    }
}

__global__ void attn_combine_kernel(const float* __restrict__ partial,
                                    const float* __restrict__ ml,
                                    float* __restrict__ out,
                                    int n_heads_q, int head_dim, int n_tiles) {
    int lane = threadIdx.x;
    int h = blockIdx.x;
    if (h >= n_heads_q) return;
    float M = -INFINITY;
    for (int t = 0; t < n_tiles; ++t)
        M = fmaxf(M, ml[((long long)t * n_heads_q + h) * 2]);
    float num[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float den = 0.f;
    for (int t = 0; t < n_tiles; ++t) {
        float mi = ml[((long long)t * n_heads_q + h) * 2];
        float li = ml[((long long)t * n_heads_q + h) * 2 + 1];
        float w = __expf(mi - M);
        den += w * li;
        const float* prow = partial + ((long long)t * n_heads_q + h) * head_dim;
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            int d = lane + 32 * n;
            if (d < head_dim) num[n] += w * prow[d];
        }
    }
    float* orow = out + (long long)h * head_dim;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        int d = lane + 32 * n;
        if (d < head_dim) orow[d] = num[n] / den;
    }
}

// ---------------------------------------------------------------------------
// host API
// ---------------------------------------------------------------------------
static int mode_of(int32_t dtype, int* mode) {
    switch (dtype) {
        case 0:  *mode = MODE_F32;  return 0;
        case 1:  *mode = MODE_F16;  return 0;
        case 30: *mode = MODE_BF16; return 0;
        case 2:  *mode = MODE_Q4_0; return 0;
        case 8:  *mode = MODE_Q8_0; return 0;
        case 12: *mode = MODE_Q4_K; return 0;
        case 13: *mode = MODE_Q5_K; return 0;
        case 14: *mode = MODE_Q6_K; return 0;
        case 20: *mode = MODE_IQ4_NL; return 0;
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
        case 13: return cols / 256 * 176;
        case 14: return cols / 256 * 210;
        case 20: return cols / 32 * 18;
        default: return -1;
    }
}

extern "C" {

int32_t tezllm_gemv_q8_0_silu(const void* w, int32_t rows, int32_t cols,
                              const float* x, float* y, float inv) {
    long long rb = row_bytes_of(8, cols);
    if (rb < 0 || (cols % 128) != 0) return -1;
    dim3 wgrid((unsigned)((rows + 7) / 8)), wblock(256);
    gemv_q8_0_silu_warp_kernel<<<wgrid, wblock>>>(
        (const uint8_t*)w, x, y, rows, rb, cols, inv);
    return launch_ok();
}

// MMVQ-style Q4_K GEMV (T-019): quantize x to int8 once, then run the
// 8-warp-per-row sudot4 kernel. Returns -1 for any unsupported shape so
// the Rust wrapper can fall back to tezllm_gemv.
static int8_t* mmvq_qx_buf = nullptr;
static float* mmvq_xs_buf = nullptr;
static int mmvq_cap = 0;

// Allocate the lazily-grown scratch buffers (MMVQ activation buffers and
// split-K partials) up front, so HIP graph capture never hits a hipMalloc
// (illegal during capture). Sizes cover the widest GEMV in the model.
int32_t tezllm_prealloc(int32_t max_cols, int32_t max_rows) {
    if (max_cols > mmvq_cap) {
        if (mmvq_qx_buf) hipFree(mmvq_qx_buf);
        if (mmvq_xs_buf) hipFree(mmvq_xs_buf);
        if (hipMalloc(&mmvq_qx_buf, (size_t)max_cols) != 0) return -1;
        if (hipMalloc(&mmvq_xs_buf, (size_t)(max_cols >> 5) * sizeof(float)) != 0) return -1;
        mmvq_cap = max_cols;
    }
    size_t need = (size_t)(max_rows > 8192 ? max_rows * 2 : max_rows * 8) * sizeof(float);
    if (need > splitk_cap) {
        if (splitk_partials_buf) hipFree(splitk_partials_buf);
        splitk_partials_buf = nullptr;
        if (hipMalloc(&splitk_partials_buf, need) != 0) return -1;
        splitk_cap = need;
    }
    return 0;
}

// Quantize x to int8 (per-32 max-abs scale) into caller-provided buffers.
// Used by the shared-quantization path: one quantization serves several
// GEMVs over the same input (q/k/v, gate/up).
int32_t tezllm_quantize_x8(const float* x, int8_t* qx, float* xs, int32_t cols,
                           hipStream_t stream) {
    if ((cols & 31) != 0 || cols <= 0) return -1;
    quantize_x8_mmvq_kernel<<<dim3((unsigned)(cols >> 5)), dim3(32), 0, stream>>>(
        x, qx, xs, cols);
    return launch_ok();
}

// MMVQ GEMV over an already-quantized x (see tezllm_quantize_x8).
// use_dpp: T-037 butterfly path (0 = __shfl_xor_sync tree, 1 = DPP/permlane;
// bit-identical results either way).
int32_t tezllm_gemv_mmvq_preq(const void* w, int32_t dtype, int32_t rows, int32_t cols,
                              const int8_t* qx, const float* xs, float* y,
                              hipStream_t stream, int32_t use_dpp) {
    int mode;
    if (mode_of(dtype, &mode) < 0 ||
        (mode != MODE_Q4_K && mode != MODE_Q6_K && mode != MODE_Q8_0)) return -1;
    // Q4_K/Q6_K work in 256-value superblocks; Q8_0 in 128-value chunks.
    if ((mode == MODE_Q8_0 ? (cols & 127) : (cols & 255)) != 0 || rows <= 0) return -1;
    long long rb = row_bytes_of(dtype, cols);
    if (rb < 0) return -1;
    // Q8_0 has no bias term, so it needs no shared byte-sum staging.
    size_t smem_bytes = (size_t)cols + (size_t)(cols >> 5) * sizeof(float) +
                        (mode == MODE_Q8_0 ? 0 : (size_t)(cols >> 2) * sizeof(int32_t));
    // Block size is a tuning knob (TEZLLM_MMVQ_BLOCK, default 512):
    // one warp per row, so grid = ceil(rows / warps_per_block).
    static int threads = 0;
    if (threads == 0) {
        const char* e = getenv("TEZLLM_MMVQ_BLOCK");
        int t = e ? atoi(e) : 512;
        threads = (t == 128 || t == 256 || t == 512 || t == 1024) ? t : 512;
    }
    dim3 grid((unsigned)((rows + (threads >> 5) - 1) / (threads >> 5)));
    dim3 block((unsigned)threads);
    if (mode == MODE_Q6_K) {
        gemv_q6k_mmvq_kernel<<<grid, block, smem_bytes, stream>>>(
            (const uint8_t*)w, qx, xs, y, rows, rb, cols >> 8, use_dpp);
    } else if (mode == MODE_Q8_0) {
        gemv_q8_0_mmvq_kernel<<<grid, block, smem_bytes, stream>>>(
            (const uint8_t*)w, qx, xs, y, rows, rb, cols >> 7, use_dpp);
    } else {
        gemv_q4k_mmvq_kernel<<<grid, block, smem_bytes, stream>>>(
            (const uint8_t*)w, qx, xs, y, rows, rb, cols >> 8, use_dpp);
    }
    return launch_ok();
}

int32_t tezllm_gemv_mmvq(const void* w, int32_t dtype, int32_t rows, int32_t cols,
                         const float* x, float* y, hipStream_t stream, int32_t use_dpp) {
    int mode;
    if (mode_of(dtype, &mode) < 0 ||
        (mode != MODE_Q4_K && mode != MODE_Q6_K && mode != MODE_Q8_0)) return -1;
    if ((mode == MODE_Q8_0 ? (cols & 127) : (cols & 255)) != 0 || rows <= 0) return -1;
    long long rb = row_bytes_of(dtype, cols);
    if (rb < 0) return -1;
    if (cols > mmvq_cap) {
        if (mmvq_qx_buf) hipFree(mmvq_qx_buf);
        if (mmvq_xs_buf) hipFree(mmvq_xs_buf);
        if (hipMalloc(&mmvq_qx_buf, (size_t)cols) != 0) return -1;
        if (hipMalloc(&mmvq_xs_buf, (size_t)(cols >> 5) * sizeof(float)) != 0) return -1;
        mmvq_cap = cols;
    }
    int32_t rc = tezllm_quantize_x8(x, mmvq_qx_buf, mmvq_xs_buf, cols, stream);
    if (rc != 0) return rc;
    return tezllm_gemv_mmvq_preq(w, dtype, rows, cols, mmvq_qx_buf, mmvq_xs_buf, y, stream,
                                 use_dpp);
}


// MMVQ group launch (T-026): one launch for several GEMV jobs over one
// shared quantized input. Descriptors are uploaded by the caller.
// use_dpp: T-037 butterfly path (see tezllm_gemv_mmvq_preq).
// fixed_mode: T-037 mode specialization — -1 = mixed (per-descriptor mode,
// both row bodies in the kernel), 0 = all descriptors Q4_K, 1 = all Q6_K.
// The caller (engine) guarantees single-dtype groups when fixed_mode >= 0;
// descs live on the device, so the mode cannot be checked here.
int32_t tezllm_gemv_mmvq_group(const MmvqGroupDesc* descs, const int32_t* row_cum,
                                int32_t n_groups, int32_t total_rows,
                                const int8_t* qx, const float* xs, int32_t cols,
                                hipStream_t stream, int32_t use_dpp, int32_t fixed_mode) {
    if (n_groups <= 0 || total_rows <= 0 || (cols & 255) != 0) return -1;
    size_t smem_bytes = (size_t)cols + (size_t)(cols >> 5) * sizeof(float) +
                        (size_t)(cols >> 2) * sizeof(int32_t);
    dim3 grid((unsigned)((total_rows + 15) / 16)), block(512);
    if (fixed_mode == 0) {
        gemv_mmvq_group_kernel_t<0><<<grid, block, smem_bytes, stream>>>(
            descs, row_cum, n_groups, total_rows, qx, xs, cols, use_dpp);
    } else if (fixed_mode == 1) {
        gemv_mmvq_group_kernel_t<1><<<grid, block, smem_bytes, stream>>>(
            descs, row_cum, n_groups, total_rows, qx, xs, cols, use_dpp);
    } else {
        gemv_mmvq_group_kernel_t<-1><<<grid, block, smem_bytes, stream>>>(
            descs, row_cum, n_groups, total_rows, qx, xs, cols, use_dpp);
    }
    return launch_ok();
}
// ---------------------------------------------------------------------------
// Screened greedy output head (T-029, gufo-inspired): a 2-bit dithered
// sketch of the Q6_K lm_head bounds every logit row; greedy top-1 computes
// exact logits only for rows that can still win.
//
// Sketch layout, per row: cols/4 bytes of 2-bit codes + cols/32 bytes of
// log-scale codes (steps of 2^18 float bits = 32 per octave, base uploaded
// by the host = global peak - 255 steps). Value j of a 32-value block b:
//   c_j = floor(1.5*(w/s + 1) + u_j), u_j a fixed hash of column j in [0,1);
//   w' = s*((c_j + 0.5 - u_j)/1.5 - 1) so |w - w'| is uniform in +-s/3 over
//   the dither draw, independent between values.
// A row's sketch error is then sub-Gaussian with variance
//   sum_b s_b^2 (xs_b xq_j)^2 / 27
// (x quantized once per token by the existing MMVQ quantizer), so with
// kSlack = z/sqrt(27) + a rounding envelope, |exact - sketch| <= kSlack *
// sqrt(A) fails with probability <= exp(-z^2/2) per row (z = 8.3256 ->
// 2^-50; gufo's head_sketch.hpp bound).
// ---------------------------------------------------------------------------
TEZLLM_DEV __forceinline__ uint32_t hs_dither_bits(int column) {
    uint32_t h = (uint32_t)(column + 1) * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h >> 16;
}

// Order-preserving unsigned image of a float (larger float -> larger word).
TEZLLM_DEV __forceinline__ uint32_t hs_order(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// One-time: global peak |w| in float bits, for the log-scale base.
__global__ void hs_range_q6k_kernel(const uint8_t* __restrict__ w,
                                    int rows, int cols, long long row_bytes,
                                    uint32_t* __restrict__ peak) {
    __shared__ uint32_t bmax[16];
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    long long n32 = (long long)rows * (cols >> 5);
    int wc = (int)min((long long)warp, n32 - 1);
    const uint8_t* wrow = w + (long long)(wc / (cols >> 5)) * row_bytes;
    float v = dequant_at<MODE_Q6_K>(wrow, (long long)(wc % (cols >> 5)) * 32 + lane);
    uint32_t bits = __float_as_uint(v) & 0x7FFFFFFFu;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        bits = max(bits, __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, bits, off));
    if (lane == 0) bmax[warp & 15] = bits;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t m = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) m = max(m, bmax[i]);
        atomicMax(peak, m);
    }
}

// One-time: encode the sketch from the dequantized Q6_K weights.
__global__ void hs_encode_q6k_kernel(const uint8_t* __restrict__ w,
                                     int rows, int cols, long long row_bytes,
                                     uint32_t base,
                                     uint8_t* __restrict__ sketch) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    long long n32 = (long long)rows * (cols >> 5);
    int wc = (int)min((long long)warp, n32 - 1);
    int row = (int)(wc / (cols >> 5));
    int b = (int)(wc % (cols >> 5));
    const uint8_t* wrow = w + (long long)row * row_bytes;
    float v = dequant_at<MODE_Q6_K>(wrow, (long long)b * 32 + lane);
    uint32_t bits = __float_as_uint(v) & 0x7FFFFFFFu;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        bits = max(bits, __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, bits, off));
    uint32_t code = bits <= base ? 0u : (bits - base + 0x3FFFFu) >> 18;
    if (code > 255u) code = 255u;
    float s = __uint_as_float(base + (code << 18));
    float u = ((float)hs_dither_bits(b * 32 + lane) + 0.5f) * 0x1p-16f;
    int ci = (int)floorf(1.5f * (v / s + 1.0f) + u);
    ci = min(max(ci, 0), 3);
    // Transposed layout (gufo): value j's 2-bit code lives at word
    // j/16, bits 8*(j%4) + 2*((j%16)/4), so the scan extracts one
    // bit-plane per (shift & 0x03030303) and dots it with four xq
    // bytes via sudot4. The shuffle needs the whole warp, so every
    // lane builds the same words and only lane 0 stores (encode is
    // one-time, so 32 shuffles per warp are fine).
    uint32_t words[2] = {0u, 0u};
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        int cj = __shfl_sync(0xFFFFFFFFFFFFFFFFULL, ci, j);
        int w = j >> 4;
        int pos = 8 * (j & 3) + 2 * ((j & 15) >> 2);
        words[w] |= ((unsigned)(cj & 3)) << pos;
    }
    if (lane == 0) {
        uint64_t cw = (uint64_t)words[0] | ((uint64_t)words[1] << 32);
        uint8_t* srow = sketch + (long long)row * ((cols >> 2) + (cols >> 5));
        reinterpret_cast<uint64_t*>(srow)[b] = cw;
        srow[(cols >> 2) + b] = (uint8_t)code;
    }
}

// Per token, per 32-value block of the quantized x: the dot coefficients
// kd = xs/1.5, wpre2 = xs * sum_j (1 + u_j) xq_j / 1.5 and the slack
// ingredient qsum = xs^2 * sum_j xq_j^2. prep = [kd | wpre2 | qsum].
__global__ void hs_prep_kernel(const int8_t* __restrict__ xq,
                               const float* __restrict__ xs,
                               float* __restrict__ prep,
                               int cols) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int nb = cols >> 5;
    if (warp >= nb) return;
    int b = warp;
    float xsv = xs[b];
    const int8_t* xb = xq + b * 32;
    int q = (int)xb[lane];
    float u = ((float)hs_dither_bits(b * 32 + lane) + 0.5f) * 0x1p-16f;
    float w = (u + 1.0f) * (float)q;
    float qq = (float)q * (float)q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        w += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, w, off);
        qq += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, qq, off);
    }
    if (lane == 0) {
        prep[b] = xsv / 1.5f;
        prep[nb + b] = xsv * w / 1.5f;
        prep[2 * nb + b] = xsv * xsv * qq;
    }
}

// unsigned-a / signed-b sudot4 for the sketch code planes.
TEZLLM_DEV __forceinline__ int hs_udot4(unsigned a, int b, int c) {
    return __builtin_amdgcn_sudot4(false, (int)a, true, b, c, false);
}

// Per token: warp per row. S_r = sum_b s_b*(kd_b*D_b - wpre2_b) with
// D_b = sum_j c_j xq_j computed as 8 sudot4 bit-planes over the
// transposed codes; slack_r = kSlack*sqrt(sum_b s_b^2 qsum_b) + margin.
// The quantized x and the prep coefficients are staged in shared memory
// once per block. Writes the upper bound U_r and the block's best
// nomination word (order image of S, then the lowest row).
__global__ void hs_scan_kernel(const uint8_t* __restrict__ sketch,
                               uint32_t base,
                               const int8_t* __restrict__ xq,
                               const float* __restrict__ prep,
                               float* __restrict__ U,
                               unsigned long long* __restrict__ best,
                               int rows, int cols) {
    extern __shared__ unsigned char hs_scan_smem[];
    int8_t* sxq = (int8_t*)hs_scan_smem;
    float* skd = (float*)(hs_scan_smem + cols);
    float* swp = skd + (cols >> 5);
    float* sqs = swp + (cols >> 5);
    int nb = cols >> 5;
    for (int i = threadIdx.x; i < (cols >> 4); i += blockDim.x)
        reinterpret_cast<uint4*>(sxq)[i] = reinterpret_cast<const uint4*>(xq)[i];
    for (int i = threadIdx.x; i < nb; i += blockDim.x) {
        skd[i] = prep[i];
        swp[i] = prep[nb + i];
        sqs[i] = prep[2 * nb + i];
    }
    __shared__ unsigned long long bbest[16];
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int row = warp;
    int rowc = min(row, rows - 1);
    const uint8_t* srow = sketch + (long long)rowc * ((cols >> 2) + nb);
    __syncthreads();
    float accS = 0.f, accA = 0.f;
    for (int b = lane; b < nb; b += 32) {
        const uint64_t cw = reinterpret_cast<const uint64_t*>(srow)[b];
        float s = __uint_as_float(base + ((uint32_t)srow[(cols >> 2) + b] << 18));
        const int8_t* xb = sxq + b * 32;
        int d = 0;
#pragma unroll
        for (int w2 = 0; w2 < 2; ++w2) {
            uint32_t word = (uint32_t)(cw >> (32 * w2));
            const int* xw = reinterpret_cast<const int*>(xb) + 4 * w2;
#pragma unroll
            for (int p = 0; p < 4; ++p)
                d = hs_udot4((word >> (2 * p)) & 0x03030303u, xw[p], d);
        }
        accS = fmaf(s, skd[b] * (float)d, accS);
        accS = fmaf(-s, swp[b], accS);
        accA = fmaf(s * s, sqs[b], accA);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        accS += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, accS, off);
        accA += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, accA, off);
    }
    float slack = 1.63f * sqrtf(accA) + 1e-5f * (1.f + fabsf(accS));
    if (lane == 0) {
        if (row < rows) U[row] = accS + slack;
        bbest[warp & 15] = row < rows
            ? ((unsigned long long)hs_order(accS) << 32) |
              (0xFFFFFFFFull - (unsigned long long)(uint32_t)row)
            : 0ull;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long m = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) m = max(m, bbest[i]);
        best[blockIdx.x] = m;
    }
}

// Per token: one block. Stages the quantized x, finds the best nominated
// row n0, computes its exact MMVQ logit (bit-identical to the exact pass)
// and writes it as the candidate threshold. scalars (int* view):
// [0]=threshold (float bits), [1]=n0, [2]=count, [3]=overflow.
__global__ void hs_threshold_kernel(const unsigned long long* __restrict__ best,
                                     int n_best,
                                     const uint8_t* __restrict__ w,
                                     const int8_t* __restrict__ qx,
                                     const float* __restrict__ xs,
                                     int cols, long long row_bytes,
                                     float* __restrict__ scalars) {
    extern __shared__ unsigned char hs_thr_smem[];
    int8_t* sqx = (int8_t*)hs_thr_smem;
    float* sxs = (float*)(hs_thr_smem + cols);
    int32_t* sqsum = (int32_t*)(hs_thr_smem + cols + (size_t)(cols >> 5) * sizeof(float));
    for (int i = threadIdx.x; i < (cols >> 4); i += blockDim.x)
        reinterpret_cast<uint4*>(sqx)[i] = reinterpret_cast<const uint4*>(qx)[i];
    for (int i = threadIdx.x; i < (cols >> 5); i += blockDim.x)
        sxs[i] = xs[i];
    for (int i = threadIdx.x; i < (cols >> 2); i += blockDim.x)
        sqsum[i] = mmvq_bytesum(reinterpret_cast<const uint32_t*>(qx)[i]);
    __syncthreads();
    __shared__ unsigned long long red[256];
    __shared__ int s_n0;
    unsigned long long m = 0;
    for (int i = threadIdx.x; i < n_best; i += blockDim.x)
        m = max(m, best[i]);
    red[threadIdx.x] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long bm = 0;
        for (int i = 0; i < 256; ++i) bm = max(bm, red[i]);
        s_n0 = (int)(0xFFFFFFFFu - (uint32_t)bm);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        int lane = threadIdx.x;
        // T-037: head-screen kernels keep the shfl butterfly (use_dpp=0);
        // the DPP path is wired only into the default MMVQ GEMV launches.
        float acc = mmvq_q6k_row(w + (long long)s_n0 * row_bytes, sqx, sxs,
                                  sqsum, lane, cols >> 8, 0);
        if (lane == 0) {
            scalars[0] = acc;
            reinterpret_cast<int*>(scalars)[1] = s_n0;
        }
    }
}

// Per token: thread per row; rows whose upper bound reaches the threshold
// append their index to the candidate list.
__global__ void hs_candidates_kernel(const float* __restrict__ U,
                                     const float* __restrict__ scalars,
                                     int rows,
                                     int* __restrict__ list,
                                     int cap) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    if (U[r] >= scalars[0]) {
        int* sc = reinterpret_cast<int*>(const_cast<float*>(scalars));
        int idx = atomicAdd(sc + 2, 1);
        if (idx < cap) {
            list[idx] = r;
        } else {
            sc[3] = 1;  // overflow: the host falls back to the full head
        }
    }
}

// Per token: warp per candidate row (plus n0 as the last entry). The dot is
// the same MMVQ row function the full lm_head GEMV uses, so the screened
// argmax is the full-head argmax whenever the dither bound holds.
__global__ void hs_exact_kernel(const uint8_t* __restrict__ w,
                                const int* __restrict__ list,
                                const float* __restrict__ scalars,
                                const int8_t* __restrict__ qx,
                                const float* __restrict__ xs,
                                int cols, long long row_bytes,
                                int* __restrict__ out_rows,
                                float* __restrict__ out_vals) {
    extern __shared__ unsigned char hs_ex_smem[];
    int8_t* sqx = (int8_t*)hs_ex_smem;
    float* sxs = (float*)(hs_ex_smem + cols);
    int32_t* sqsum = (int32_t*)(hs_ex_smem + cols + (size_t)(cols >> 5) * sizeof(float));
    for (int i = threadIdx.x; i < (cols >> 4); i += blockDim.x)
        reinterpret_cast<uint4*>(sqx)[i] = reinterpret_cast<const uint4*>(qx)[i];
    for (int i = threadIdx.x; i < (cols >> 5); i += blockDim.x)
        sxs[i] = xs[i];
    for (int i = threadIdx.x; i < (cols >> 2); i += blockDim.x)
        sqsum[i] = mmvq_bytesum(reinterpret_cast<const uint32_t*>(qx)[i]);
    __syncthreads();
    int cnt = reinterpret_cast<const int*>(scalars)[2];
    int n0 = reinterpret_cast<const int*>(scalars)[1];
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int entry = warp;
    // Fixed grid: entries past the candidate list (plus n0) write a
    // sentinel so the host reads everything in ONE round trip.
    int row = entry < cnt ? list[entry] : (entry == cnt ? n0 : -1);
    if (row < 0) {
        if (lane == 0) out_rows[entry] = -1;
        return;
    }
    float acc = mmvq_q6k_row(w + (long long)row * row_bytes, sqx, sxs,
                             sqsum, lane, cols >> 8, 0);
    if (lane == 0) {
        out_rows[entry] = row;
        out_vals[entry] = acc;
    }
}

// Clears the candidate count/overflow words between tokens (T-029).
__global__ void hs_clear_kernel(float* __restrict__ scalars) {
    if (threadIdx.x == 0) {
        int* sc = reinterpret_cast<int*>(scalars);
        sc[2] = 0;
        sc[3] = 0;
    }
}

int32_t tezllm_hs_clear(float* scalars, hipStream_t stream) {
    hs_clear_kernel<<<dim3(1), dim3(32), 0, stream>>>(scalars);
    return launch_ok();
}

// --- T-029 head-screen launchers -------------------------------------------
int32_t tezllm_hs_range_q6k(const void* w, int32_t rows, int32_t cols,
                            int64_t row_bytes, uint32_t* peak,
                            hipStream_t stream) {
    if (rows <= 0 || (cols & 31) != 0) return -1;
    long long warps = (long long)rows * (cols >> 5);
    dim3 grid((unsigned)((warps + 15) / 16)), block(512);
    hs_range_q6k_kernel<<<grid, block, 0, stream>>>(
        (const uint8_t*)w, rows, cols, row_bytes, peak);
    return launch_ok();
}

int32_t tezllm_hs_encode_q6k(const void* w, int32_t rows, int32_t cols,
                             int64_t row_bytes, uint32_t base, void* sketch,
                             hipStream_t stream) {
    if (rows <= 0 || (cols & 31) != 0) return -1;
    long long warps = (long long)rows * (cols >> 5);
    dim3 grid((unsigned)((warps + 15) / 16)), block(512);
    hs_encode_q6k_kernel<<<grid, block, 0, stream>>>(
        (const uint8_t*)w, rows, cols, row_bytes, base, (uint8_t*)sketch);
    return launch_ok();
}

int32_t tezllm_hs_prep(const int8_t* xq, const float* xs, float* prep,
                       int32_t cols, hipStream_t stream) {
    int nb = cols >> 5;
    if ((cols & 31) != 0 || nb <= 0) return -1;
    dim3 grid((unsigned)((nb + 7) / 8)), block(256);
    hs_prep_kernel<<<grid, block, 0, stream>>>(xq, xs, prep, cols);
    return launch_ok();
}

int32_t tezllm_hs_scan(const void* sketch, uint32_t base, const int8_t* xq,
                       const float* prep, float* U,
                       unsigned long long* best, int32_t rows, int32_t cols,
                       hipStream_t stream) {
    if (rows <= 0 || (cols & 31) != 0) return -1;
    size_t smem = (size_t)cols + (size_t)3 * (cols >> 5) * sizeof(float);
    dim3 grid((unsigned)((rows + 15) / 16)), block(512);
    hs_scan_kernel<<<grid, block, smem, stream>>>(
        (const uint8_t*)sketch, base, xq, prep, U, best, rows, cols);
    return launch_ok();
}

int32_t tezllm_hs_threshold(const unsigned long long* best, int32_t n_best,
                            const void* w, const int8_t* qx, const float* xs,
                            int32_t cols, int64_t row_bytes, float* scalars,
                            hipStream_t stream) {
    if ((cols & 255) != 0 || n_best <= 0) return -1;
    size_t smem = (size_t)cols + (size_t)(cols >> 5) * sizeof(float) +
                  (size_t)(cols >> 2) * sizeof(int32_t);
    hs_threshold_kernel<<<dim3(1), dim3(256), smem, stream>>>(
        best, n_best, (const uint8_t*)w, qx, xs, cols, row_bytes, scalars);
    return launch_ok();
}

int32_t tezllm_hs_candidates(const float* U, const float* scalars, int32_t rows,
                             int32_t* list, int32_t cap, hipStream_t stream) {
    if (rows <= 0) return -1;
    dim3 grid((unsigned)((rows + 255) / 256)), block(256);
    hs_candidates_kernel<<<grid, block, 0, stream>>>(
        U, scalars, rows, list, cap);
    return launch_ok();
}

int32_t tezllm_hs_exact(const void* w, const int32_t* list, const float* scalars,
                        const int8_t* qx, const float* xs, int32_t cols,
                        int64_t row_bytes, int32_t n_entries,
                        int32_t* out_rows, float* out_vals, hipStream_t stream) {
    if ((cols & 255) != 0 || n_entries <= 0) return -1;
    size_t smem = (size_t)cols + (size_t)(cols >> 5) * sizeof(float) +
                  (size_t)(cols >> 2) * sizeof(int32_t);
    dim3 grid((unsigned)((n_entries + 15) / 16)), block(512);
    hs_exact_kernel<<<grid, block, smem, stream>>>(
        (const uint8_t*)w, list, scalars, qx, xs, cols, row_bytes,
        out_rows, out_vals);
    return launch_ok();
}

// 2-warp-per-row Q4_K MMVQ (T-027), over an already-quantized x.
// T-037: this fallback experiment keeps the shfl butterfly (use_dpp=0);
// the DPP path is only wired into the default MMVQ launch paths.
int32_t tezllm_gemv_q4k_mmvq_2warp(const void* w, int32_t rows, int32_t cols,
                                   const int8_t* qx, const float* xs, float* y,
                                   hipStream_t stream) {
    if (rows <= 0 || (cols & 255) != 0) return -1;
    long long rb = row_bytes_of(12, cols);
    if (rb < 0) return -1;
    size_t smem_bytes = (size_t)cols + (size_t)(cols >> 5) * sizeof(float) +
                        (size_t)(cols >> 2) * sizeof(int32_t);
    dim3 grid((unsigned)((rows + 7) / 8)), block(256);
    gemv_q4k_mmvq_2warp_kernel<<<grid, block, smem_bytes, stream>>>(
        (const uint8_t*)w, qx, xs, y, rows, rb, cols >> 8, 0);
    return launch_ok();
}
// Persistent Q4_K MMVQ (T-028 fallback), over an already-quantized x.
// One block per 16 rows (512 threads): stages x once, loops over rows.
// T-037: keeps the shfl butterfly (use_dpp=0), as for the 2-warp kernel.
int32_t tezllm_gemv_q4k_mmvq_persistent(const void* w, int32_t rows, int32_t cols,
                                        const int8_t* qx, const float* xs, float* y,
                                        hipStream_t stream) {
    if (rows <= 0 || (cols & 255) != 0) return -1;
    long long rb = row_bytes_of(12, cols);
    if (rb < 0) return -1;
    size_t smem_bytes = (size_t)cols + (size_t)(cols >> 5) * sizeof(float) +
                        (size_t)(cols >> 2) * sizeof(int32_t);
    dim3 grid((unsigned)((rows + 15) / 16)), block(512);
    gemv_q4k_mmvq_persistent_kernel<<<grid, block, smem_bytes, stream>>>(
        (const uint8_t*)w, qx, xs, y, rows, rb, cols >> 8, 0);
    return launch_ok();
}


// Shared GEMV dispatch: every kernel path addresses rows through `rb` (the
// row pitch in bytes), so callers may pass a padded pitch >= row_bytes(dtype,
// cols) — T-033 router anti-camping. Values and reduction order are identical
// to the native-pitch path; only addressing changes.
static int32_t gemv_dispatch(const uint8_t* __restrict__ w, int mode, int rows, int cols,
                             long long rb, const float* x, float* y, hipStream_t stream) {
    dim3 grid((unsigned)rows), block(128);
    // K-quants cache per-block scale products in shared memory (16 floats/block);
    // every mode also reserves the 128-float block-reduction buffer.
    int n_blocks = (mode == MODE_Q4_K || mode == MODE_Q6_K) ? (cols / 256) : 0;
    size_t smem = (size_t)n_blocks * 16 * sizeof(float) + 128 * sizeof(float);
    // Split-K for occupancy-bound small-row shapes (hc down/inject, router,
    // head hc): S warps per row + a deterministic reduce pass. Falls back to
    // the regular warp kernels when the shape does not qualify.
    if ((mode == MODE_Q8_0 || mode == MODE_F32 || mode == MODE_Q4_K ||
         mode == MODE_Q5_K || mode == MODE_Q6_K) && rows <= 2048) {
        int32_t sk = launch_splitk(w, mode, rows, cols, x, y, rb, stream);
        if (sk == 0) return 0;
        if (sk > 0) return sk;  // launch error: propagate
    }
    // Q8_0: the warp-per-row kernel is much faster than the block-per-row
    // scalar path (it keeps 8x more rows in flight and loads x as float4).
    // Needs cols % 128 == 0; otherwise fall through to the generic kernel.
    if (mode == MODE_Q8_0 && (cols % 128) == 0) {
        dim3 wgrid((unsigned)((rows + 7) / 8)), wblock(256);
        gemv_q8_0_warp_kernel<<<wgrid, wblock, 0, stream>>>(
            w, x, y, rows, rb, cols);
        return launch_ok();
    }
    // Vectorized K-quant path. Needs cols % 256 == 0 and 16B-aligned x
    // (hipMalloc buffers are 256B).
    //  - Q4_K: warp-per-row wins on every shape (1.7-2.3x on gfx1151).
    //  - Q6_K: warp-per-row wins when the per-row serial superblock count is
    //    small (lm_head: nb=10, 151936 rows -> 1.4x); for large nb (ffn_down:
    //    nb=38) the block-per-row kernel's 8-parallel-stream layout wins.
    bool vec = (mode == MODE_Q4_K || mode == MODE_Q6_K) && (cols % 256) == 0;
    if (vec) {
        bool warp = (mode == MODE_Q4_K) || (n_blocks <= 16);
        if (warp) {
            dim3 wgrid((unsigned)((rows + 7) / 8)), wblock(256);
            if (mode == MODE_Q4_K) {
                gemv_q4k_warp_kernel<<<wgrid, wblock, 0, stream>>>(
                    w, x, y, rows, rb, n_blocks);
            } else {
                gemv_q6k_warp_kernel<<<wgrid, wblock, 0, stream>>>(
                    w, x, y, rows, rb, n_blocks);
            }
        } else {
            size_t vsmem = (size_t)n_blocks * 16 * sizeof(float) + 256 * sizeof(float);
            gemv_q6k_kernel<<<dim3((unsigned)rows), dim3(256), vsmem, stream>>>(
                w, x, y, rows, cols, rb, n_blocks);
        }
        return launch_ok();
    }
    switch (mode) {
        case MODE_F32:  gemv_kernel<MODE_F32><<<grid, block, smem>>>( w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_F16:  gemv_kernel<MODE_F16><<<grid, block, smem>>>( w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_BF16: gemv_kernel<MODE_BF16><<<grid, block, smem>>>( w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_Q4_0: gemv_kernel<MODE_Q4_0><<<grid, block, smem>>>( w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_Q8_0: gemv_kernel<MODE_Q8_0><<<grid, block, smem>>>( w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_Q4_K: gemv_kernel<MODE_Q4_K><<<grid, block, smem>>>( w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_Q6_K: gemv_kernel<MODE_Q6_K><<<grid, block, smem>>>( w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_Q5_K: gemv_kernel<MODE_Q5_K><<<grid, block, smem>>>( w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_IQ4_NL: gemv_kernel<MODE_IQ4_NL><<<grid, block, smem>>>( w, x, y, rows, cols, rb, n_blocks); break;
    }
    return launch_ok();
}

int32_t tezllm_gemv(const void* w, int32_t dtype, int32_t rows, int32_t cols,
                    const float* x, float* y, hipStream_t stream) {
    long long rb = row_bytes_of(dtype, cols);
    if (rb < 0) return -(int32_t)dtype;  // unsupported dtype
    int mode;
    if (mode_of(dtype, &mode) < 0) return -(int32_t)dtype;
    return gemv_dispatch((const uint8_t*)w, mode, rows, cols, rb, x, y, stream);
}

// T-033: pitch-aware GEMV. `row_pitch` is the on-device row stride in bytes
// (>= row_bytes(dtype, cols)); row `r` is addressed at `w + r*row_pitch`.
// Bit-identical outputs to tezllm_gemv for the same weight values — used
// when weights were repacked with a padded pitch to dodge memory-partition
// camping (the F32 Qwen4 MoE router: native 8192 B rows camp on partition
// boundaries, cold-pool 81 GB/s vs ~160 with a +512 B pitch).
int32_t tezllm_gemv_pitch(const void* w, int32_t dtype, int32_t rows, int32_t cols,
                          const float* x, float* y, int64_t row_pitch, hipStream_t stream) {
    int mode;
    if (mode_of(dtype, &mode) < 0) return -(int32_t)dtype;
    return gemv_dispatch((const uint8_t*)w, mode, rows, cols, (long long)row_pitch, x, y, stream);
}

// Batched GEMM: Y[t][o] = sum_i W[o,i] * X[t,i] for t in [0, n_tokens).
// X is [n_tokens][cols] row-major, Y is [n_tokens][rows] row-major.
// n_tokens 1, 2, 4 or 8 use the warp-per-row B-templated kernels;
// multiples of 16 use the token-tiled BT=16 kernels (T-038, bounded
// VGPR at any chunk); any other count falls back to power-of-two
// sub-launches. The warp-per-row fast paths reuse each dequantized
// weight across all tokens; other dtypes/shapes take the generic
// kernel (still one dequant per element, reused across tokens).
static int32_t launch_gemm_pow2(const void* w, int mode, int rows, int cols,
                                long long rb, const float* x, float* y, int sz) {
    dim3 grid((unsigned)((rows + 7) / 8)), block(256);
    if (mode == MODE_Q4_K && (cols % 256) == 0) {
        int n_blocks = cols / 256;
        if (sz == 1) { gemm_q4k_warp_kernel<1><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, n_blocks, cols); }
        else if (sz == 2) { gemm_q4k_warp_kernel<2><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, n_blocks, cols); }
        else if (sz == 4) { gemm_q4k_warp_kernel<4><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, n_blocks, cols); }
        else { gemm_q4k_warp_kernel<8><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, n_blocks, cols); }
        return launch_ok();
    }
    if (mode == MODE_Q6_K && (cols % 256) == 0) {
        int n_blocks = cols / 256;
        if (sz == 1) { gemm_q6k_warp_kernel<1><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, n_blocks, cols); }
        else if (sz == 2) { gemm_q6k_warp_kernel<2><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, n_blocks, cols); }
        else if (sz == 4) { gemm_q6k_warp_kernel<4><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, n_blocks, cols); }
        else { gemm_q6k_warp_kernel<8><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, n_blocks, cols); }
        return launch_ok();
    }
    if (mode == MODE_Q8_0 && (cols % 128) == 0) {
        if (sz == 1) { gemm_q8_0_warp_kernel<1><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, cols); }
        else if (sz == 2) { gemm_q8_0_warp_kernel<2><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, cols); }
        else if (sz == 4) { gemm_q8_0_warp_kernel<4><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, cols); }
        else { gemm_q8_0_warp_kernel<8><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, cols); }
        return launch_ok();
    }
    switch (mode) {
        case MODE_F32:  if (sz == 1) { gemm_kernel<MODE_F32, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 2) { gemm_kernel<MODE_F32, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 4) { gemm_kernel<MODE_F32, 4><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else { gemm_kernel<MODE_F32, 8><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } break;
        case MODE_F16:  if (sz == 1) { gemm_kernel<MODE_F16, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 2) { gemm_kernel<MODE_F16, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 4) { gemm_kernel<MODE_F16, 4><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else { gemm_kernel<MODE_F16, 8><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } break;
        case MODE_BF16: if (sz == 1) { gemm_kernel<MODE_BF16, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 2) { gemm_kernel<MODE_BF16, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 4) { gemm_kernel<MODE_BF16, 4><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else { gemm_kernel<MODE_BF16, 8><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } break;
        case MODE_Q4_0: if (sz == 1) { gemm_kernel<MODE_Q4_0, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 2) { gemm_kernel<MODE_Q4_0, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 4) { gemm_kernel<MODE_Q4_0, 4><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else { gemm_kernel<MODE_Q4_0, 8><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } break;
        case MODE_Q8_0: if (sz == 1) { gemm_kernel<MODE_Q8_0, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 2) { gemm_kernel<MODE_Q8_0, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 4) { gemm_kernel<MODE_Q8_0, 4><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else { gemm_kernel<MODE_Q8_0, 8><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } break;
        case MODE_Q4_K: if (sz == 1) { gemm_kernel<MODE_Q4_K, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 2) { gemm_kernel<MODE_Q4_K, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 4) { gemm_kernel<MODE_Q4_K, 4><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else { gemm_kernel<MODE_Q4_K, 8><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } break;
        case MODE_Q5_K: if (sz == 1) { gemm_kernel<MODE_Q5_K, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 2) { gemm_kernel<MODE_Q5_K, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 4) { gemm_kernel<MODE_Q5_K, 4><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else { gemm_kernel<MODE_Q5_K, 8><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } break;
        case MODE_Q6_K: if (sz == 1) { gemm_kernel<MODE_Q6_K, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 2) { gemm_kernel<MODE_Q6_K, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 4) { gemm_kernel<MODE_Q6_K, 4><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else { gemm_kernel<MODE_Q6_K, 8><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } break;
        case MODE_IQ4_NL: if (sz == 1) { gemm_kernel<MODE_IQ4_NL, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 2) { gemm_kernel<MODE_IQ4_NL, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else if (sz == 4) { gemm_kernel<MODE_IQ4_NL, 4><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } else { gemm_kernel<MODE_IQ4_NL, 8><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); } break;
        default: return -1;
    }
    return launch_ok();
}

static int32_t launch_gemm_tile16(const void* w, int mode, int rows, int cols,
                                  long long rb, const float* x, float* y, int n_tokens) {
    // Grid: one warp per (weight row, 16-token tile).
    dim3 grid((unsigned)(((long long)rows * (n_tokens / 16) + 7) / 8)), block(256);
    if (mode == MODE_Q4_K && (cols % 256) == 0) {
        gemm_q4k_warp_tile_kernel<16><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, cols / 256, cols);
        return launch_ok();
    }
    if (mode == MODE_Q6_K && (cols % 256) == 0) {
        gemm_q6k_warp_tile_kernel<16><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, cols / 256, cols);
        return launch_ok();
    }
    if (mode == MODE_Q8_0 && (cols % 128) == 0) {
        gemm_q8_0_warp_tile_kernel<16><<<grid, block>>>((const uint8_t*)w, x, y, rows, rb, cols);
        return launch_ok();
    }
    switch (mode) {
        case MODE_F32:  gemm_tile_kernel<MODE_F32, 16><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); break;
        case MODE_F16:  gemm_tile_kernel<MODE_F16, 16><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); break;
        case MODE_BF16: gemm_tile_kernel<MODE_BF16, 16><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); break;
        case MODE_Q4_0: gemm_tile_kernel<MODE_Q4_0, 16><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); break;
        case MODE_Q8_0: gemm_tile_kernel<MODE_Q8_0, 16><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); break;
        case MODE_Q4_K: gemm_tile_kernel<MODE_Q4_K, 16><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); break;
        case MODE_Q5_K: gemm_tile_kernel<MODE_Q5_K, 16><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); break;
        case MODE_Q6_K: gemm_tile_kernel<MODE_Q6_K, 16><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); break;
        case MODE_IQ4_NL: gemm_tile_kernel<MODE_IQ4_NL, 16><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb); break;
        default: return -1;
    }
    return launch_ok();
}

int32_t tezllm_gemm(const void* w, int32_t dtype, int32_t rows, int32_t cols,
                    const float* x, float* y, int32_t n_tokens) {
    long long rb = row_bytes_of(dtype, cols);
    if (rb < 0) return -(int32_t)dtype;
    int mode;
    if (mode_of(dtype, &mode) < 0) return -(int32_t)dtype;
    if (n_tokens <= 0) return -1;
    if (n_tokens == 1 || n_tokens == 2 || n_tokens == 4 || n_tokens == 8) {
        return launch_gemm_pow2(w, mode, rows, cols, rb, x, y, n_tokens);
    }
    if ((n_tokens % 16) == 0) {
        return launch_gemm_tile16(w, mode, rows, cols, rb, x, y, n_tokens);
    }
    // Non-tile-multiple counts: power-of-two sub-launches (correct, slower).
    int off = 0;
    while (off < n_tokens) {
        int rem = n_tokens - off;
        int sz = 8;
        while (sz > rem) sz >>= 1;
        int32_t rc = launch_gemm_pow2(w, mode, rows, cols, rb,
                                      x + (long long)off * cols,
                                      y + (long long)off * rows, sz);
        if (rc != 0) return rc;
        off += sz;
    }
    return 0;
}

int32_t tezllm_gemm_wmma(const void* w, int32_t dtype, int32_t rows, int32_t cols,
                         const float* x, float* y, int32_t n_tokens) {
    if (n_tokens <= 0 || (n_tokens % 16) != 0 || (cols % 16) != 0) return -1;
    long long rb = row_bytes_of(dtype, cols);
    if (rb < 0) return -(int32_t)dtype;
    int mode;
    if (mode_of(dtype, &mode) < 0) return -(int32_t)dtype;
    int n_tiles = ((n_tokens / 16) * ((rows + 15) / 16) + 7) / 8;
    dim3 grid((unsigned)n_tiles), block(256);
    switch (mode) {
        case MODE_F32:   gemm_wmma_kernel<MODE_F32><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); break;
        case MODE_F16:   gemm_wmma_kernel<MODE_F16><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); break;
        case MODE_BF16:  gemm_wmma_kernel<MODE_BF16><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); break;
        case MODE_Q4_0:  gemm_wmma_kernel<MODE_Q4_0><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); break;
        case MODE_Q8_0:  gemm_wmma_kernel<MODE_Q8_0><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); break;
        case MODE_Q4_K:  gemm_wmma_kernel<MODE_Q4_K><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); break;
        case MODE_Q6_K:  gemm_wmma_kernel<MODE_Q6_K><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); break;
        case MODE_Q5_K:  gemm_wmma_kernel<MODE_Q5_K><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); break;
        case MODE_IQ4_NL: gemm_wmma_kernel<MODE_IQ4_NL><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); break;
        default: return -1;
    }
    return launch_ok();
}


int32_t tezllm_gemm_wmma_tile(const void* w, int32_t dtype, int32_t rows, int32_t cols,
                              const float* x, float* y, int32_t n_tokens,
                              int32_t tm_units, int32_t tn_units) {
    if (n_tokens <= 0 || (n_tokens % 16) != 0 || (cols % 16) != 0) return -1;
    if ((tm_units != 1 && tm_units != 2) || (tn_units != 1 && tn_units != 2)) return -1;
    long long rb = row_bytes_of(dtype, cols);
    if (rb < 0) return -(int32_t)dtype;
    int mode;
    if (mode_of(dtype, &mode) < 0) return -(int32_t)dtype;
    int n_tiles = (((n_tokens + tm_units * 16 - 1) / (tm_units * 16)) *
                   ((rows + tn_units * 16 - 1) / (tn_units * 16)) + 7) / 8;
    dim3 grid((unsigned)n_tiles), block(256);
    if (tm_units == 1 && tn_units == 1) {
        switch (mode) {
            case MODE_F32: gemm_wmma_tile_kernel<MODE_F32, 1, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_F16: gemm_wmma_tile_kernel<MODE_F16, 1, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_BF16: gemm_wmma_tile_kernel<MODE_BF16, 1, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q4_0: gemm_wmma_tile_kernel<MODE_Q4_0, 1, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q8_0: gemm_wmma_tile_kernel<MODE_Q8_0, 1, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q4_K: gemm_wmma_tile_kernel<MODE_Q4_K, 1, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q6_K: gemm_wmma_tile_kernel<MODE_Q6_K, 1, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q5_K: gemm_wmma_tile_kernel<MODE_Q5_K, 1, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_IQ4_NL: gemm_wmma_tile_kernel<MODE_IQ4_NL, 1, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            default: return -1;
        }
    }
    if (tm_units == 2 && tn_units == 1) {
        switch (mode) {
            case MODE_F32: gemm_wmma_tile_kernel<MODE_F32, 2, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_F16: gemm_wmma_tile_kernel<MODE_F16, 2, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_BF16: gemm_wmma_tile_kernel<MODE_BF16, 2, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q4_0: gemm_wmma_tile_kernel<MODE_Q4_0, 2, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q8_0: gemm_wmma_tile_kernel<MODE_Q8_0, 2, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q4_K: gemm_wmma_tile_kernel<MODE_Q4_K, 2, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q6_K: gemm_wmma_tile_kernel<MODE_Q6_K, 2, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q5_K: gemm_wmma_tile_kernel<MODE_Q5_K, 2, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_IQ4_NL: gemm_wmma_tile_kernel<MODE_IQ4_NL, 2, 1><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            default: return -1;
        }
    }
    if (tm_units == 1 && tn_units == 2) {
        switch (mode) {
            case MODE_F32: gemm_wmma_tile_kernel<MODE_F32, 1, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_F16: gemm_wmma_tile_kernel<MODE_F16, 1, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_BF16: gemm_wmma_tile_kernel<MODE_BF16, 1, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q4_0: gemm_wmma_tile_kernel<MODE_Q4_0, 1, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q8_0: gemm_wmma_tile_kernel<MODE_Q8_0, 1, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q4_K: gemm_wmma_tile_kernel<MODE_Q4_K, 1, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q6_K: gemm_wmma_tile_kernel<MODE_Q6_K, 1, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q5_K: gemm_wmma_tile_kernel<MODE_Q5_K, 1, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_IQ4_NL: gemm_wmma_tile_kernel<MODE_IQ4_NL, 1, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            default: return -1;
        }
    }
    if (tm_units == 2 && tn_units == 2) {
        switch (mode) {
            case MODE_F32: gemm_wmma_tile_kernel<MODE_F32, 2, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_F16: gemm_wmma_tile_kernel<MODE_F16, 2, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_BF16: gemm_wmma_tile_kernel<MODE_BF16, 2, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q4_0: gemm_wmma_tile_kernel<MODE_Q4_0, 2, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q8_0: gemm_wmma_tile_kernel<MODE_Q8_0, 2, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q4_K: gemm_wmma_tile_kernel<MODE_Q4_K, 2, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q6_K: gemm_wmma_tile_kernel<MODE_Q6_K, 2, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_Q5_K: gemm_wmma_tile_kernel<MODE_Q5_K, 2, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            case MODE_IQ4_NL: gemm_wmma_tile_kernel<MODE_IQ4_NL, 2, 2><<<grid, block>>>((const uint8_t*)w, x, y, rows, cols, rb, n_tokens); return launch_ok();
            default: return -1;
        }
    }
    return -1;
}


// Fast GEMM (T-021): quantize `n_rows` fp32 activation rows to int8, then
// run the shared-staged sudot4 GEMM over the pre-quantized rows. Q4_K/Q6_K/
// Q8_0 only; other dtypes/shapes return an error so callers fall back.
int32_t tezllm_quantize_x8_rows(const float* x, int8_t* qx, float* xs,
                                int32_t n_rows, int32_t cols, hipStream_t stream) {
    if ((cols & 31) != 0) return -1;
    dim3 grid((unsigned)(n_rows * (cols >> 5))), block(32);
    quantize_x8_rows_kernel<<<grid, block, 0, stream>>>(x, qx, xs, n_rows, cols);
    return launch_ok();
}

int32_t tezllm_gemm_fast(const void* w, int32_t dtype, int32_t rows, int32_t cols,
                         const int8_t* qx, const float* xs, float* y, int32_t n_tokens) {
    long long rb = row_bytes_of(dtype, cols);
    if (rb < 0) return -(int32_t)dtype;
    int mode;
    if (mode_of(dtype, &mode) < 0) return -(int32_t)dtype;
    if (n_tokens != 1 && n_tokens != 2 && n_tokens != 4 && n_tokens != 8) return -1;
    dim3 grid((unsigned)((rows + 7) / 8)), block(256);
    // Shared-memory budget for the largest tile (2048 cols): B * (2048
    // int8 + 256 fp32 scales); bias terms use constant-vector dots.
    size_t smem = (size_t)n_tokens * (2048 + 1024);
    if (mode == MODE_Q4_K && (cols % 256) == 0) {
        int n_blocks = cols / 256;
        if (n_tokens == 1) { gemm_q4k_fast_kernel<1><<<grid, block, smem, 0>>>((const uint8_t*)w, qx, xs, y, rows, rb, n_blocks, cols); }
        else if (n_tokens == 2) { gemm_q4k_fast_kernel<2><<<grid, block, smem, 0>>>((const uint8_t*)w, qx, xs, y, rows, rb, n_blocks, cols); }
        else if (n_tokens == 4) { gemm_q4k_fast_kernel<4><<<grid, block, smem, 0>>>((const uint8_t*)w, qx, xs, y, rows, rb, n_blocks, cols); }
        else { gemm_q4k_fast_kernel<8><<<grid, block, smem, 0>>>((const uint8_t*)w, qx, xs, y, rows, rb, n_blocks, cols); }
        return launch_ok();
    }
    if (mode == MODE_Q6_K && (cols % 256) == 0) {
        int n_blocks = cols / 256;
        if (n_tokens == 1) { gemm_q6k_fast_kernel<1><<<grid, block, smem, 0>>>((const uint8_t*)w, qx, xs, y, rows, rb, n_blocks, cols); }
        else if (n_tokens == 2) { gemm_q6k_fast_kernel<2><<<grid, block, smem, 0>>>((const uint8_t*)w, qx, xs, y, rows, rb, n_blocks, cols); }
        else if (n_tokens == 4) { gemm_q6k_fast_kernel<4><<<grid, block, smem, 0>>>((const uint8_t*)w, qx, xs, y, rows, rb, n_blocks, cols); }
        else { gemm_q6k_fast_kernel<8><<<grid, block, smem, 0>>>((const uint8_t*)w, qx, xs, y, rows, rb, n_blocks, cols); }
        return launch_ok();
    }
    if (mode == MODE_Q8_0 && (cols % 128) == 0) {
        if (n_tokens == 1) { gemm_q8_0_fast_kernel<1><<<grid, block, smem, 0>>>((const uint8_t*)w, qx, xs, y, rows, rb, cols); }
        else if (n_tokens == 2) { gemm_q8_0_fast_kernel<2><<<grid, block, smem, 0>>>((const uint8_t*)w, qx, xs, y, rows, rb, cols); }
        else if (n_tokens == 4) { gemm_q8_0_fast_kernel<4><<<grid, block, smem, 0>>>((const uint8_t*)w, qx, xs, y, rows, rb, cols); }
        else { gemm_q8_0_fast_kernel<8><<<grid, block, smem, 0>>>((const uint8_t*)w, qx, xs, y, rows, rb, cols); }
        return launch_ok();
    }
    return -(int32_t)dtype;
}

int32_t tezllm_copy(const float* src, float* dst, int32_t n) {
    dim3 grid((unsigned)((n + 255) / 256)), block(256);
    copy_kernel<<<grid, block>>>(src, dst, n);
    return launch_ok();
}

// Batched GEMV: `total_rows` output rows spread over `n_groups` descriptor
// entries (row_cum is the prefix sum, row_cum[n_groups] == total_rows). All
// groups share nothing but the launch; each carries its own x/y/weight. One
// kernel launch replaces up to ~20 same-input GEMVs.
int32_t tezllm_gemv_multi(const GemvMultiDesc* descs, const int* row_cum,
                          int32_t n_groups, int32_t total_rows) {
    if (total_rows <= 0) return 0;
    dim3 grid((unsigned)((total_rows + 7) / 8)), block(256);
    gemv_multi_warp_kernel<<<grid, block>>>(descs, row_cum, n_groups, total_rows);
    return launch_ok();
}

// Fast batched GEMV (T-021): same descriptor/row_cum scheme as gemv_multi,
// but each group's input arrives pre-quantized to int8 (qx/xs pointers), and
// each warp stages its group's tile (<= 1024 cols) in warp-local shared
// memory before running sudot4 dots. Q4_K/Q6_K/Q8_0 only; the host falls
// back to gemv_multi for anything else.
struct GemvMultiDescQ {
    const uint8_t* w;
    const int8_t* qx;
    const float* xs;
    float* y;
    long long row_bytes;
    int rows;
    int cols;
    int mode;
    int n_blocks;
};

// Per-tile dot for the fast batched GEMV: one warp over one staged tile
// of the (pre-quantized) input. Bias terms fold in with a constant-
// vector sudot4 (0x01010101) instead of precomputed byte sums.
TEZLLM_DEV __forceinline__ float gemv_multi_fast_tile(
        const uint8_t* wrow, const int8_t* sqx, const float* sxs,
        int mode, int c0, int tcols, int lane, int m, int gg, int b4,
        int j0, float acc) {
    float acc0 = acc, acc1 = 0.f;
    if (mode == MODE_Q4_K) {
        int nsb = tcols >> 8;
        for (int tsb = 0; tsb < nsb; ++tsb) {
            float& accr = (tsb & 1) ? acc1 : acc0;
            const uint8_t* blk = wrow + (long long)((c0 >> 8) + tsb) * 144;
            uint32_t u = *reinterpret_cast<const uint32_t*>(blk + 16 + (m << 2));
            uint32_t hd = *reinterpret_cast<const uint32_t*>(blk);
            uint32_t s[3] = { *reinterpret_cast<const uint32_t*>(blk + 4),
                              *reinterpret_cast<const uint32_t*>(blk + 8),
                              *reinterpret_cast<const uint32_t*>(blk + 12) };
            float A0, B0, A1, B1;
            mmvq_q4k_scales_from(s, j0, fp16_to_fp32((uint16_t)(hd & 0xFFFF)),
                                 fp16_to_fp32((uint16_t)(hd >> 16)), A0, B0, A1, B1);
            int r = tsb * 256 + (gg << 6) + b4;
            uint32_t xq0 = *(const uint32_t*)(sqx + r);
            uint32_t xq1 = *(const uint32_t*)(sqx + r + 32);
            float sc0 = sxs[r >> 5];
            float sc1 = sxs[(r + 32) >> 5];
            accr = fmaf((float)mmvq_sudot4((int)(u & 0x0F0F0F0Fu), (int)xq0), A0 * sc0, accr);
            accr = fmaf((float)mmvq_sudot4((int)((u >> 4) & 0x0F0F0F0Fu), (int)xq1), A1 * sc1, accr);
            accr = fmaf((float)mmvq_sudot4(0x01010101, (int)xq0), -B0 * sc0, accr);
            accr = fmaf((float)mmvq_sudot4(0x01010101, (int)xq1), -B1 * sc1, accr);
        }
    } else if (mode == MODE_Q6_K) {
        int nsb = tcols >> 8;
        for (int tsb = 0; tsb < nsb; ++tsb) {
            float& accr = (tsb & 1) ? acc1 : acc0;
            const uint8_t* blk = wrow + (long long)((c0 >> 8) + tsb) * 210;
            float d6 = fp16_to_fp32(*(const uint16_t*)(blk + 208));
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                int s = p * 8 + (lane >> 2);
                int v = s * 16 + (lane & 3) * 4;
                uint32_t qlb = *(const uint32_t*)(blk + ((v >> 7) * 64 + (v & 31) + (((v >> 5) & 3) & 1) * 32));
                uint32_t qhb = *(const uint32_t*)(blk + 128 + (v >> 7) * 32 + (v & 31));
                uint8_t sc = *(const uint8_t*)(blk + 192 + s);
                int r = tsb * 256 + v;
                uint32_t packed = 0;
                int sh = 2 * ((v >> 5) & 3);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t qlbj = (qlb >> (8 * j)) & 0xFFu;
                    uint32_t low = ((v >> 5) & 3) < 2 ? (qlbj & 0xFu) : (qlbj >> 4);
                    uint32_t high = ((qhb >> (8 * j)) >> sh) & 3u;
                    packed |= ((low | (high << 4)) & 0x3Fu) << (8 * j);
                }
                uint32_t xq = *(const uint32_t*)(sqx + r);
                float P = d6 * (float)(int8_t)sc * sxs[r >> 5];
                accr = fmaf((float)mmvq_sudot4((int)packed, (int)xq), P, accr);
                accr = fmaf((float)mmvq_sudot4(0x01010101, (int)xq), -32.f * P, accr);
            }
        }
    } else { // MODE_Q8_0
        int nch = tcols >> 7;
        for (int tc = 0; tc < nch; ++tc) {
            float& accr = (tc & 1) ? acc1 : acc0;
            int v0 = c0 + tc * 128 + (lane << 2);
            int r0 = v0 & 31;
            const uint8_t* blk = wrow + (long long)(v0 >> 5) * 34;
            float d8 = fp16_to_fp32(*(const uint16_t*)blk);
            uint32_t q = (uint32_t)(*(const uint16_t*)(blk + 2 + r0)) |
                         ((uint32_t)(*(const uint16_t*)(blk + 4 + r0)) << 16);
            int r = tc * 128 + (lane << 2);
            uint32_t xq = *(const uint32_t*)(sqx + r);
            accr = fmaf((float)mmvq_sudot4((int)q, (int)xq), d8 * sxs[r >> 5], accr);
        }
    }
    return acc0 + acc1;
}

__global__ void gemv_multi_fast_kernel(const GemvMultiDescQ* __restrict__ descs,
                                       const int* __restrict__ row_cum,
                                       int n_groups, int total_rows) {
    extern __shared__ unsigned char fast_gemv_smem[];
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    __shared__ GemvMultiDescQ sdescs[256];
    __shared__ int scum[257];
    for (int i = threadIdx.x; i < n_groups; i += blockDim.x) sdescs[i] = descs[i];
    for (int i = threadIdx.x; i <= n_groups; i += blockDim.x) scum[i] = row_cum[i];
    __syncthreads();
    bool active = warp < total_rows;
    int g = 0;
    if (active) {
        while (scum[g + 1] <= warp) ++g;
    }
    GemvMultiDescQ d = active ? sdescs[g] : sdescs[0];
    int local = active ? (warp - scum[g]) : 0;
    // When every warp in the block reads the same quantized input, stage
    // the tile once per block (all 256 threads) instead of once per
    // warp; the common MoE/qkv batches all share one input.
    __shared__ const int8_t* sqx_ptrs[8];
    __shared__ const float* xs_ptrs[8];
    __shared__ int scols[8];
    __shared__ int smode[8];
    if (lane == 0) {
        sqx_ptrs[wid] = active ? d.qx : nullptr;
        xs_ptrs[wid] = active ? d.xs : nullptr;
        scols[wid] = d.cols;
        smode[wid] = d.mode;
    }
    __syncthreads();
    // Block-uniform decision: every warp (active or not) compares all
    // warps' inputs against warp 0's (always active), so the whole
    // block takes the same staging branch. Inactive warps must stage
    // too, or part of the shared tile stays uninitialized.
    bool shared_input = true;
    for (int w2 = 0; w2 < 8; ++w2) {
        if (sqx_ptrs[w2] == nullptr) continue;
        if (sqx_ptrs[w2] != sqx_ptrs[0] || xs_ptrs[w2] != xs_ptrs[0] ||
            scols[w2] != scols[0] || smode[w2] != smode[0]) {
            shared_input = false;
            break;
        }
    }
    // Inactive warps still stage (the block-shared staging loop is
    // indexed by threadIdx.x over the whole block) but skip the dot.
    const uint8_t* wrow = d.w + (long long)local * d.row_bytes;
    int m = lane, gg = m >> 3, b4 = (m & 7) << 2, j0 = gg << 1;
    float acc = 0.f;
    // One tile when the input is staged once per block (the staging cost
    // is amortized over 8 warps); 1024-col tiles for per-warp staging,
    // which keeps each warp's slice inside the shared-memory budget.
    int tile_max = shared_input ? d.cols : min(d.cols, 1024);
    if (d.mode == MODE_Q4_K || d.mode == MODE_Q6_K) tile_max &= ~255;
    else tile_max &= ~127;
    if (tile_max <= 0) tile_max = d.cols;
    for (int c0 = 0; c0 < d.cols; c0 += tile_max) {
        int tcols = min(tile_max, d.cols - c0);
        int8_t* sqx;
        float* sxs;
        if (shared_input) {
            // Stage from warp 0's input: when shared_input is true every
            // active warp reads the same input, and inactive warps may
            // belong to no group at all.
            sqx = (int8_t*)fast_gemv_smem;
            sxs = (float*)(fast_gemv_smem + tcols);
            for (int i = threadIdx.x; i < (tcols >> 4); i += blockDim.x)
                reinterpret_cast<uint4*>(sqx)[i] = reinterpret_cast<const uint4*>(sqx_ptrs[0] + c0)[i];
            for (int i = threadIdx.x; i < (tcols >> 5); i += blockDim.x)
                sxs[i] = xs_ptrs[0][(c0 >> 5) + i];
        } else {
            sqx = (int8_t*)(fast_gemv_smem + wid * tcols);
            sxs = (float*)(fast_gemv_smem + 8 * tcols + wid * (tcols >> 5) * sizeof(float));
            for (int i = lane; i < (tcols >> 4); i += 32)
                reinterpret_cast<uint4*>(sqx)[i] = reinterpret_cast<const uint4*>(d.qx + c0)[i];
            for (int i = lane; i < (tcols >> 5); i += 32)
                sxs[i] = d.xs[(c0 >> 5) + i];
        }
        __syncthreads();
        if (active) {
            acc = gemv_multi_fast_tile(wrow, sqx, sxs, d.mode, c0, tcols, lane,
                                       m, gg, b4, j0, acc);
        }
        __syncthreads();
    }
    if (!active) return;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc, off);
    if (lane == 0) d.y[local] = acc;
}

int32_t tezllm_gemv_multi_fast(const GemvMultiDescQ* descs, const int* row_cum,
                               int32_t n_groups, int32_t total_rows) {
    if (total_rows <= 0) return 0;
    dim3 grid((unsigned)((total_rows + 7) / 8)), block(256);
    // Largest tile (1024 cols) for 8 warps: sqx + sxs slices.
    size_t smem = 8 * (1024 + 128);
    gemv_multi_fast_kernel<<<grid, block, smem>>>(descs, row_cum, n_groups, total_rows);
    return launch_ok();
}

int32_t tezllm_embed(const void* table, int32_t dtype, const uint32_t* token_ptr,
                     int32_t cols, float* out, hipStream_t stream) {
    long long rb = row_bytes_of(dtype, cols);
    if (rb < 0) return -(int32_t)dtype;
    int mode;
    if (mode_of(dtype, &mode) < 0) return -(int32_t)dtype;
    dim3 grid((unsigned)((cols + 255) / 256)), block(256);
    switch (mode) {
        case MODE_F32:  embed_kernel<MODE_F32><<<grid, block, 0, stream>>>((const uint8_t*)table, token_ptr, cols, rb, out); break;
        case MODE_F16:  embed_kernel<MODE_F16><<<grid, block, 0, stream>>>((const uint8_t*)table, token_ptr, cols, rb, out); break;
        case MODE_BF16: embed_kernel<MODE_BF16><<<grid, block, 0, stream>>>((const uint8_t*)table, token_ptr, cols, rb, out); break;
        case MODE_Q4_0: embed_kernel<MODE_Q4_0><<<grid, block, 0, stream>>>((const uint8_t*)table, token_ptr, cols, rb, out); break;
        case MODE_Q8_0: embed_kernel<MODE_Q8_0><<<grid, block, 0, stream>>>((const uint8_t*)table, token_ptr, cols, rb, out); break;
        case MODE_Q4_K: embed_kernel<MODE_Q4_K><<<grid, block, 0, stream>>>((const uint8_t*)table, token_ptr, cols, rb, out); break;
        case MODE_Q6_K: embed_kernel<MODE_Q6_K><<<grid, block, 0, stream>>>((const uint8_t*)table, token_ptr, cols, rb, out); break;
        case MODE_Q5_K: embed_kernel<MODE_Q5_K><<<grid, block, 0, stream>>>((const uint8_t*)table, token_ptr, cols, rb, out); break;
        case MODE_IQ4_NL: embed_kernel<MODE_IQ4_NL><<<grid, block, 0, stream>>>((const uint8_t*)table, token_ptr, cols, rb, out); break;
    }
    return launch_ok();
}

int32_t tezllm_rmsnorm(float* x, const float* addend, const float* w, float* y,
                       int32_t n_rows, int32_t n_cols,
                       int64_t x_stride, int64_t y_stride, float eps,
                       hipStream_t stream) {
    dim3 grid((unsigned)n_rows), block(256);
    rmsnorm_kernel<<<grid, block, 0, stream>>>(x, addend, w, y, n_cols, x_stride, y_stride, eps);
    return launch_ok();
}

int32_t tezllm_moe_reduce(const float* dn, const float* w, float* out,
                          int32_t n_slots, int32_t e) {
    dim3 grid((unsigned)((e + 255) / 256)), block(256);
    moe_reduce_kernel<<<grid, block>>>(dn, w, out, n_slots, e);
    return launch_ok();
}

int32_t tezllm_add(const float* a, const float* b, float* c, int32_t n,
                   hipStream_t stream) {
    dim3 grid((unsigned)((n + 255) / 256)), block(256);
    add_kernel<<<grid, block, 0, stream>>>(a, b, c, n);
    return launch_ok();
}

int32_t tezllm_swiglu(const float* gate, const float* up, float* out, int32_t n,
                      hipStream_t stream) {
    dim3 grid((unsigned)((n + 255) / 256)), block(256);
    swiglu_kernel<<<grid, block, 0, stream>>>(gate, up, out, n);
    return launch_ok();
}

int32_t tezllm_swiglu_multi(const float* gu, float* act, int32_t pairs, int32_t n) {
    dim3 grid((unsigned)(((long long)pairs * n + 255) / 256)), block(256);
    swiglu_multi_kernel<<<grid, block>>>(gu, act, pairs, n);
    return launch_ok();
}

int32_t tezllm_hc_rmsnorm(const float* x, const float* w, float* y,
                          int32_t e, int32_t hc, float eps) {
    dim3 grid((unsigned)hc), block(256);
    hc_rmsnorm_kernel<<<grid, block>>>(x, w, y, e, hc, eps);
    return launch_ok();
}

int32_t tezllm_hc_lo(const float* lo_inject, float* lo, float* inject,
                     int32_t n_lo, int32_t hc, float inv_hc) {
    int n = n_lo > hc ? n_lo : hc;
    dim3 grid((unsigned)((n + 255) / 256)), block(256);
    hc_lo_kernel<<<grid, block>>>(lo_inject, lo, inject, n_lo, hc, inv_hc);
    return launch_ok();
}

int32_t tezllm_hc_inject(const float* lo_inject, float* inject,
                         int32_t n_lo, int32_t hc, float inv_hc) {
    dim3 grid((unsigned)((hc + 255) / 256)), block(256);
    hc_inject_kernel<<<grid, block>>>(lo_inject, inject, n_lo, hc, inv_hc);
    return launch_ok();
}

int32_t tezllm_hc_gated_mean(const float* xn, const float* gate, float* mixed,
                             int32_t e, int32_t hc, float inv_hc) {
    dim3 grid((unsigned)((e + 255) / 256)), block(256);
    hc_gated_mean_kernel<<<grid, block>>>(xn, gate, mixed, e, hc, inv_hc);
    return launch_ok();
}

// T-035: the whole hyper-connection mixer in one launch
// (hc_mix_fused_kernel); `ctl` is a zeroed HcFusedCtl device buffer,
// `grid` the block count. Bit-exact against the six-launch chain.
int32_t tezllm_hc_mix_fused(const float* x, const float* norm_w, float* xn,
                            const void* down_w, int32_t down_rows,
                            int32_t down_cols, int32_t down_splits,
                            float* lo_inject, float* inject,
                            int32_t n_lo, int32_t want_inject,
                            const void* up_w, int32_t up_rows,
                            int32_t up_cols, float inv,
                            float* gate, float* mixed,
                            int32_t e, int32_t hc, float eps, float inv_hc,
                            void* ctl, int32_t grid) {
    long long d_rb = row_bytes_of(8, down_cols);
    long long u_rb = row_bytes_of(8, up_cols);
    if (d_rb < 0 || u_rb < 0) return -1;
    int down_nchunks = down_cols >> 7;
    dim3 g((unsigned)grid), block(256);
    hc_mix_fused_kernel<<<g, block>>>(
        x, norm_w, xn,
        (const uint8_t*)down_w, down_rows, d_rb, down_nchunks, down_splits,
        lo_inject, inject, n_lo, want_inject,
        (const uint8_t*)up_w, up_rows, u_rb, up_cols, inv,
        gate, mixed, e, hc, eps, inv_hc,
        (HcFusedCtl*)ctl);
    return launch_ok();
}

// T-032: device-resident decode path kernels.
int32_t tezllm_hc_combine(float* res, const float* block_out, const float* inject,
                          int32_t e, int32_t hc) {
    dim3 grid((unsigned)hc, (unsigned)((e + 255) / 256)), block(256);
    hc_combine_kernel<<<grid, block>>>(res, block_out, inject, e, hc);
    return launch_ok();
}

int32_t tezllm_moe_router(const float* logits, const float* x, const float* shexp_gate,
                          const uint8_t* gate_w, const uint8_t* up_w, const uint8_t* down_w,
                          const uint8_t* sh_gate_w, const uint8_t* sh_up_w, const uint8_t* sh_down_w,
                          float* gu_y, float* dn_y, const float* act,
                          int32_t* ids, float* wgt, GemvMultiDesc* descs,
                          int32_t* gu_cum, int32_t* dn_cum,
                          int32_t n_expert, int32_t n_used, int32_t ff, int32_t e,
                          int64_t rb_ge, int64_t rb_de, int64_t rb_shg, int64_t rb_shd,
                          int32_t mode_ge, int32_t nb_ge, int32_t mode_de, int32_t nb_de,
                          int32_t mode_sh) {
    dim3 grid(1), block(256);
    moe_router_kernel<<<grid, block>>>(
        logits, x, shexp_gate, gate_w, up_w, down_w, sh_gate_w, sh_up_w, sh_down_w,
        gu_y, dn_y, act, ids, wgt, descs, gu_cum, dn_cum,
        n_expert, n_used, ff, e, rb_ge, rb_de, rb_shg, rb_shd,
        mode_ge, nb_ge, mode_de, nb_de, mode_sh);
    return launch_ok();
}

int32_t tezllm_dev_expf(const float* x, unsigned* out, int32_t n) {
    dim3 grid((unsigned)((n + 255) / 256)), block(256);
    dev_expf_kernel<<<grid, block>>>(x, out, n);
    return launch_ok();
}

int32_t tezllm_rope(float* x, int32_t n_heads, int32_t head_dim,
                    const int* pos_ptr, float theta, hipStream_t stream) {
    dim3 grid((unsigned)n_heads), block((unsigned)(head_dim / 2));
    rope_kernel<<<grid, block, 0, stream>>>(x, n_heads, head_dim, pos_ptr, theta);
    return launch_ok();
}

int32_t tezllm_cache_write(float* cache, const float* src, const int* pos_ptr,
                           int32_t n, int64_t row_stride, hipStream_t stream) {
    dim3 grid((unsigned)((n + 255) / 256)), block(256);
    cache_write_kernel<<<grid, block, 0, stream>>>(cache, src, pos_ptr, n, row_stride);
    return launch_ok();
}

int32_t tezllm_cache_write_fp16(uint16_t* cache, const float* src, const int* pos_ptr,
                                int32_t n, int64_t row_stride, hipStream_t stream) {
    dim3 grid((unsigned)((n + 255) / 256)), block(256);
    cache_write_fp16_kernel<<<grid, block, 0, stream>>>(cache, src, pos_ptr, n, row_stride);
    return launch_ok();
}

// Weight read-ahead (T-030, gufo-inspired): touch one word per 64-byte
// cache line, one load in flight per thread, so DRAM starts streaming a
// weight into L2 while latency-bound kernels run on the main stream.
// The result word is written to a dummy scratch so the loads are not
// eliminated; the scratch is never read.
__global__ void readahead_kernel(const uint8_t* __restrict__ w,
                                 float* __restrict__ dummy,
                                 long long bytes) {
    long long lines = bytes >> 6;
    long long stride = (long long)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (long long line = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         line < lines; line += stride) {
        acc ^= *reinterpret_cast<const uint32_t*>(w + (line << 6));
    }
    if (acc == 0xDEADBEEFu) dummy[0] = 1.f;  // never true; defeats DCE
}

// Read-ahead of `bytes` of `w` on an explicit stream (T-030).
int32_t tezllm_readahead(const void* w, long long bytes, float* dummy,
                         hipStream_t stream) {
    if (bytes <= 0) return -1;
    // ~6 blocks of 256 threads (gufo's retained shape): enough requests in
    // flight to keep DRAM busy without starving the concurrent GEMV.
    int threads = 256;
    long long lines = bytes >> 6;
    int blocks = (int)((lines + threads - 1) / threads);
    if (blocks > 6) blocks = 6;
    if (blocks < 1) blocks = 1;
    readahead_kernel<<<dim3((unsigned)blocks), dim3((unsigned)threads), 0, stream>>>(
        (const uint8_t*)w, dummy, bytes);
    return launch_ok();
}

int32_t tezllm_qk_norm_rope_cache(float* q, const float* wq, float* k, const float* wk,
                                   const float* v, float* k_cache, float* v_cache,
                                   const int* pos_ptr, int32_t n_head, int32_t n_kv,
                                   int32_t head_dim, int64_t kv_stride, float eps, float theta,
                                   hipStream_t stream) {
    dim3 grid((unsigned)n_head), block(256);
    qk_norm_rope_cache_kernel<false><<<grid, block, 0, stream>>>(
        q, wq, k, wk, v, k_cache, nullptr, v_cache, nullptr,
        pos_ptr, n_head, n_kv, head_dim, kv_stride, eps, theta);
    return launch_ok();
}

int32_t tezllm_qk_norm_rope_cache_fp16(float* q, const float* wq, float* k, const float* wk,
                                        const float* v, uint16_t* k_cache, uint16_t* v_cache,
                                        const int* pos_ptr, int32_t n_head, int32_t n_kv,
                                        int32_t head_dim, int64_t kv_stride, float eps, float theta,
                                        hipStream_t stream) {
    dim3 grid((unsigned)n_head), block(256);
    qk_norm_rope_cache_kernel<true><<<grid, block, 0, stream>>>(
        q, wq, k, wk, v, nullptr, k_cache, nullptr, v_cache,
        pos_ptr, n_head, n_kv, head_dim, kv_stride, eps, theta);
    return launch_ok();
}

int32_t tezllm_attn(const float* q, const float* k_cache, const float* v_cache,
                    float* out, float* partial, float* ml,
                    int32_t n_heads_q, int32_t n_heads_kv,
                    int32_t head_dim, const int* pos_ptr, float scale,
                    int64_t kv_row_stride, int32_t n_tiles, hipStream_t stream) {
    if (head_dim > 256) {
        dim3 grid((unsigned)n_heads_q), block(256);
        attn_kernel<<<grid, block, 0, stream>>>(q, k_cache, v_cache, out, n_heads_q, n_heads_kv,
                                                 head_dim, pos_ptr, scale, kv_row_stride);
        return launch_ok();
    }
    int32_t nt = n_tiles < 1 ? 1 : (n_tiles > 32 ? 32 : n_tiles);
    attn_partial_kernel<<<dim3((unsigned)n_heads_q * (unsigned)nt), dim3(32), 0, stream>>>(
        q, k_cache, v_cache, partial, ml, n_heads_q, n_heads_kv, head_dim, pos_ptr,
        scale, kv_row_stride, nt);
    int32_t rc = launch_ok();
    if (rc != 0) return rc;
    attn_combine_kernel<<<dim3((unsigned)n_heads_q), dim3(32), 0, stream>>>(
        partial, ml, out, n_heads_q, head_dim, nt);
    return launch_ok();
}

int32_t tezllm_attn_fp16(const float* q, const uint16_t* k_cache,
                         const uint16_t* v_cache, float* out, float* partial,
                         float* ml, int32_t n_heads_q, int32_t n_heads_kv,
                         int32_t head_dim, const int* pos_ptr, float scale,
                         int64_t kv_row_stride, int32_t n_tiles, hipStream_t stream) {
    if (head_dim > 256) {
        dim3 grid((unsigned)n_heads_q), block(256);
        attn_kernel_fp16<<<grid, block, 0, stream>>>(q, k_cache, v_cache, out, n_heads_q,
                                                     n_heads_kv, head_dim, pos_ptr, scale,
                                                     kv_row_stride);
        return launch_ok();
    }
    int32_t nt = n_tiles < 1 ? 1 : (n_tiles > 32 ? 32 : n_tiles);
    attn_partial_kernel_fp16<<<dim3((unsigned)n_heads_q * (unsigned)nt), dim3(32), 0, stream>>>(
        q, k_cache, v_cache, partial, ml, n_heads_q, n_heads_kv, head_dim, pos_ptr,
        scale, kv_row_stride, nt);
    int32_t rc = launch_ok();
    if (rc != 0) return rc;
    attn_combine_kernel<<<dim3((unsigned)n_heads_q), dim3(32), 0, stream>>>(
        partial, ml, out, n_heads_q, head_dim, nt);
    return launch_ok();
}

// One gated-delta SSM step (one token, one layer) on device. `qkv_mixed` is
// the [conv_channels] qkv GEMV output, `z` its [d_inner] gate companion and
// `ba` the [2*n_v_heads] beta/alpha output — all device buffers. Writes the
// gated-norm output to `normed`. The conv/recurrent state is device-resident
// and updated in place.
int32_t tezllm_ssm_step(const float* qkv_mixed, const float* z, const float* ba,
                        float* conv_state, float* state,
                        const float* conv_w, const float* norm_w,
                        const float* dt, float* conv_out, float* normed,
                        int32_t channels, int32_t d_inner, int32_t d_state,
                        int32_t n_k_heads, int32_t n_v_heads, int32_t k,
                        float eps, float scale) {
    ssm_conv_kernel<<<dim3((unsigned)((channels + 255) / 256)), dim3(256)>>>(
        qkv_mixed, conv_state, conv_w, conv_out, channels, k);
    ssm_l2norm_kernel<<<dim3((unsigned)(2 * n_k_heads)), dim3((unsigned)d_state)>>>(
        conv_out, n_k_heads, d_state, eps);
    // Recurrence writes the raw output into `normed`; the gated-norm kernel
    // then transforms it in place (per-head reduction completes before any
    // thread writes, so the in-place update is safe).
    ssm_rec_kernel<<<dim3((unsigned)(n_v_heads * ((d_state + 7) / 8))), dim3(256)>>>(
        conv_out, conv_out + (long long)n_k_heads * d_state,
        conv_out + (long long)2 * n_k_heads * d_state,
        state, ba, dt, normed, d_state, n_k_heads, n_v_heads, scale);
    ssm_norm_kernel<<<dim3((unsigned)n_v_heads), dim3((unsigned)d_state)>>>(
        normed, z, norm_w, normed, d_state, n_v_heads, eps);
    (void)d_inner;
    return launch_ok();
}

}  // extern "C"