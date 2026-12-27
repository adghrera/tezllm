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
__global__ void gemv_q4k_warp_kernel(const uint8_t* __restrict__ W,
                                     const float* __restrict__ x,
                                     float* __restrict__ y,
                                     int rows, long long row_bytes,
                                     int n_blocks) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= rows) return;
    const uint8_t* wrow = W + (long long)warp * row_bytes;
    int m = lane;            // uint32 slot in the superblock's 128B qs region
    int g = m >> 3;          // 64-value group within the superblock (0..3)
    int b4 = (m & 7) << 2;   // byte offset within the 32B group
    float acc = 0.f;
    for (int sb = 0; sb < n_blocks; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 144;
        uint32_t u  = *reinterpret_cast<const uint32_t*>(blk + 16 + (m << 2));
        // Broadcast header: d|dmin (bytes 0..3) and the 12 packed scale bytes.
        uint32_t hd = *reinterpret_cast<const uint32_t*>(blk);
        uint32_t s0 = *reinterpret_cast<const uint32_t*>(blk + 4);   // sc[0..3]
        uint32_t s1 = *reinterpret_cast<const uint32_t*>(blk + 8);   // sc[4..7]
        uint32_t s2 = *reinterpret_cast<const uint32_t*>(blk + 12);  // sc[8..11]
        float d = fp16_to_fp32((uint16_t)(hd & 0xFFFF));
        float dmin = fp16_to_fp32((uint16_t)(hd >> 16));
        // This lane's group uses scale pairs (2g, 2g+1); j0 even => both are
        // in the simple (<4) or the packed (>=4) regime together.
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
            // s=(sc[j+4]&0xF)|((sc[j-4]>>6)<<4), m=(sc[j+4]>>4)|((sc[j]>>6)<<4)
            A0 = d * (float)((sm0 & 0xF) | ((byteat(j0 - 4) >> 6) << 4));
            B0 = dmin * (float)((sm0 >> 4) | ((sj0 >> 6) << 4));
            A1 = d * (float)((sm1 & 0xF) | ((byteat(j0 - 3) >> 6) << 4));
            B1 = dmin * (float)((sm1 >> 4) | ((sj1 >> 6) << 4));
        }
        int r = sb * 256 + (g << 6) + b4;
        float4 xl = *reinterpret_cast<const float4*>(x + r);
        float4 xh = *reinterpret_cast<const float4*>(x + r + 32);
        // 4 low-nibble values (scale pair 2g), then 4 high-nibble (2g+1)
        acc = fmaf(fmaf(A0, (float)(u & 0xFu),         -B0), xl.x, acc);
        acc = fmaf(fmaf(A0, (float)((u >> 8)  & 0xFu), -B0), xl.y, acc);
        acc = fmaf(fmaf(A0, (float)((u >> 16) & 0xFu), -B0), xl.z, acc);
        acc = fmaf(fmaf(A0, (float)((u >> 24) & 0xFu), -B0), xl.w, acc);
        acc = fmaf(fmaf(A1, (float)((u >> 4)  & 0xFu), -B1), xh.x, acc);
        acc = fmaf(fmaf(A1, (float)((u >> 12) & 0xFu), -B1), xh.y, acc);
        acc = fmaf(fmaf(A1, (float)((u >> 20) & 0xFu), -B1), xh.z, acc);
        acc = fmaf(fmaf(A1, (float)(u >> 28),          -B1), xh.w, acc);
    }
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
    const uint8_t* wrow = W + (long long)warp * row_bytes;
    float acc = 0.f;
    for (int sb = 0; sb < n_blocks; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 210;
        // Broadcast: 16 int8 scales (bytes 192..207) + d fp16 (208..209).
        // 210-byte rows are only 2-byte aligned -> uint16 loads only.
        uint16_t sc[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) sc[i] = *(const uint16_t*)(blk + 192 + i);
        float d = fp16_to_fp32(*(const uint16_t*)(blk + 208));
        // 4 chunks of 2 values per lane (128 chunks cover the superblock)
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
            int sh = 2 * g;             // qh 2-bit field offset
            bool low = g < 2;           // ql low nibble for g=0,1
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t qb = (ql >> (8*j)) & 0xFF;
                uint32_t hb = (qh >> (8*j + sh)) & 3;
                int q6 = (int)((low ? (qb & 0xF) : (qb >> 4)) | (hb << 4)) - 32;
                acc = fmaf(P * (float)q6, j == 0 ? xv.x : xv.y, acc);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc, off);
    if (lane == 0) y[warp] = acc;
}

// ---------------------------------------------------------------------------
// warp-per-row Q8_0 GEMV: one warp (32 lanes) per output row, 8 rows per
// 256-thread block. A Q8_0 block is 34 bytes (fp16 scale d + 32 int8 values),
// so the quantized bytes are only 2-byte aligned (34 is even but not 4) ->
// each lane loads its 4 values as two uint16 (2 values each), like the Q6_K
// warp kernel's uint16 path. The warp covers 128 values (4 blocks) per
// iteration; lane l's 4 values sit in block (it*4 + l/8) at offset 4*(l%8),
// all sharing that block's single scale. The scale is a redundant uint16 load
// per lane (8 lanes share a block; the duplicate hits the same cache line).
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
    const uint8_t* wrow = W + (long long)warp * row_bytes;
    float acc = 0.f;
    int n_iter = cols >> 7;              // cols / 128 values per warp iteration
    for (int it = 0; it < n_iter; ++it) {
        int v0 = (it << 7) + (lane << 2);  // this lane's first global value
        int b = v0 >> 5;                   // 32-value block index
        int r0 = v0 & 31;                  // offset in block (multiple of 4)
        const uint8_t* blk = wrow + (long long)b * 34;
        float d = fp16_to_fp32(*(const uint16_t*)blk);
        uint16_t q01 = *(const uint16_t*)(blk + 2 + r0);   // values r0, r0+1
        uint16_t q23 = *(const uint16_t*)(blk + 4 + r0);   // values r0+2, r0+3
        float4 xv = *reinterpret_cast<const float4*>(x + v0);
        acc = fmaf((float)(int8_t)(q01 & 0xFF) * d, xv.x, acc);
        acc = fmaf((float)(int8_t)(q01 >> 8) * d, xv.y, acc);
        acc = fmaf((float)(int8_t)(q23 & 0xFF) * d, xv.z, acc);
        acc = fmaf((float)(int8_t)(q23 >> 8) * d, xv.w, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, acc, off);
    if (lane == 0) y[warp] = acc;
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

TEZLLM_DEV __forceinline__ float q8_warp_row_acc(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int cols, int lane) {
    float acc = 0.f;
    int n_iter = cols >> 7;
    for (int it = 0; it < n_iter; ++it) {
        int v0 = (it << 7) + (lane << 2);
        int b = v0 >> 5;
        int r0 = v0 & 31;
        const uint8_t* blk = wrow + (long long)b * 34;
        float d = fp16_to_fp32(*(const uint16_t*)blk);
        uint16_t q01 = *(const uint16_t*)(blk + 2 + r0);
        uint16_t q23 = *(const uint16_t*)(blk + 4 + r0);
        float4 xv = *reinterpret_cast<const float4*>(x + v0);
        acc = fmaf((float)(int8_t)(q01 & 0xFF) * d, xv.x, acc);
        acc = fmaf((float)(int8_t)(q01 >> 8) * d, xv.y, acc);
        acc = fmaf((float)(int8_t)(q23 & 0xFF) * d, xv.z, acc);
        acc = fmaf((float)(int8_t)(q23 >> 8) * d, xv.w, acc);
    }
    return acc;
}

TEZLLM_DEV __forceinline__ float q4k_warp_row_acc(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int n_blocks, int lane) {
    int m = lane;
    int g = m >> 3;
    int b4 = (m & 7) << 2;
    float acc = 0.f;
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
        float4 xl = *reinterpret_cast<const float4*>(x + r);
        float4 xh = *reinterpret_cast<const float4*>(x + r + 32);
        acc = fmaf(fmaf(A0, (float)(u & 0xFu),         -B0), xl.x, acc);
        acc = fmaf(fmaf(A0, (float)((u >> 8)  & 0xFu), -B0), xl.y, acc);
        acc = fmaf(fmaf(A0, (float)((u >> 16) & 0xFu), -B0), xl.z, acc);
        acc = fmaf(fmaf(A0, (float)((u >> 24) & 0xFu), -B0), xl.w, acc);
        acc = fmaf(fmaf(A1, (float)((u >> 4)  & 0xFu), -B1), xh.x, acc);
        acc = fmaf(fmaf(A1, (float)((u >> 12) & 0xFu), -B1), xh.y, acc);
        acc = fmaf(fmaf(A1, (float)((u >> 20) & 0xFu), -B1), xh.z, acc);
        acc = fmaf(fmaf(A1, (float)(u >> 28),          -B1), xh.w, acc);
    }
    return acc;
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
TEZLLM_DEV __forceinline__ float q5k_warp_row_acc(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int n_blocks, int lane) {
    int m = lane;
    int g = m >> 3;
    int b4 = (m & 7) << 2;
    float acc = 0.f;
    for (int sb = 0; sb < n_blocks; ++sb) {
        const uint8_t* blk = wrow + (long long)sb * 176;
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
        int r = sb * 256 + (g << 6) + b4;
        float4 xl = *reinterpret_cast<const float4*>(x + r);
        float4 xh = *reinterpret_cast<const float4*>(x + r + 32);
        // 5th bit for the 4 even-sub-block values (xl) and 4 odd ones (xh):
        // byte j of uh is qh[b4 + j]; bit = (qh[l] >> (2g + parity)) & 1.
        int sh_e = 2 * g, sh_o = 2 * g + 1;
        acc = fmaf(fmaf(A0, (float)((u & 0xFu)          + (((uh >> sh_e      ) & 1u) << 4)), -B0), xl.x, acc);
        acc = fmaf(fmaf(A0, (float)(((u >>  8) & 0xFu)  + (((uh >> (sh_e +  8)) & 1u) << 4)), -B0), xl.y, acc);
        acc = fmaf(fmaf(A0, (float)(((u >> 16) & 0xFu)  + (((uh >> (sh_e + 16)) & 1u) << 4)), -B0), xl.z, acc);
        acc = fmaf(fmaf(A0, (float)(((u >> 24) & 0xFu)  + (((uh >> (sh_e + 24)) & 1u) << 4)), -B0), xl.w, acc);
        acc = fmaf(fmaf(A1, (float)(((u >>  4) & 0xFu)  + (((uh >> sh_o      ) & 1u) << 4)), -B1), xh.x, acc);
        acc = fmaf(fmaf(A1, (float)(((u >> 12) & 0xFu)  + (((uh >> (sh_o +  8)) & 1u) << 4)), -B1), xh.y, acc);
        acc = fmaf(fmaf(A1, (float)(((u >> 20) & 0xFu)  + (((uh >> (sh_o + 16)) & 1u) << 4)), -B1), xh.z, acc);
        acc = fmaf(fmaf(A1, (float)(((u >> 28) & 0xFu)  + (((uh >> (sh_o + 24)) & 1u) << 4)), -B1), xh.w, acc);
    }
    return acc;
}

TEZLLM_DEV __forceinline__ float q6k_warp_row_acc(
    const uint8_t* __restrict__ wrow, const float* __restrict__ x,
    int n_blocks, int lane) {
    float acc = 0.f;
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
            float2 xv = *reinterpret_cast<const float2*>(x + sb*256 + v_off);
            int p_idx = n*8 + (m >> 3) + (g << 1);
            float P = d * (float)(int8_t)(sc[p_idx] & 0xFF);
            int sh = 2 * g;
            bool low = g < 2;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t qb = (ql >> (8*j)) & 0xFF;
                uint32_t hb = (qh >> (8*j + sh)) & 3;
                int q6 = (int)((low ? (qb & 0xF) : (qb >> 4)) | (hb << 4)) - 32;
                acc = fmaf(P * (float)q6, j == 0 ? xv.x : xv.y, acc);
            }
        }
    }
    return acc;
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
                                       int total_rows) {
    int warp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp >= total_rows) return;
    // Locate this warp's group: row_cum is the prefix sum of per-group rows and
    // n_groups is small (<= ~20), so a linear scan is cheaper than a search.
    int g = 0;
    while (row_cum[g + 1] <= warp) ++g;
    GemvMultiDesc d = descs[g];
    int local = warp - row_cum[g];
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
    float ss = wave_block_sum<256>(acc, red);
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
    // Q8_0: the warp-per-row kernel is much faster than the block-per-row
    // scalar path (it keeps 8x more rows in flight and loads x as float4).
    // Needs cols % 128 == 0; otherwise fall through to the generic kernel.
    if (mode == MODE_Q8_0 && (cols % 128) == 0) {
        dim3 wgrid((unsigned)((rows + 7) / 8)), wblock(256);
        gemv_q8_0_warp_kernel<<<wgrid, wblock>>>(
            (const uint8_t*)w, x, y, rows, rb, cols);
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
                gemv_q4k_warp_kernel<<<wgrid, wblock>>>(
                    (const uint8_t*)w, x, y, rows, rb, n_blocks);
            } else {
                gemv_q6k_warp_kernel<<<wgrid, wblock>>>(
                    (const uint8_t*)w, x, y, rows, rb, n_blocks);
            }
        } else {
            size_t vsmem = (size_t)n_blocks * 16 * sizeof(float) + 256 * sizeof(float);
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
        case MODE_Q5_K: gemv_kernel<MODE_Q5_K><<<grid, block, smem>>>( (const uint8_t*)w, x, y, rows, cols, rb, n_blocks); break;
        case MODE_IQ4_NL: gemv_kernel<MODE_IQ4_NL><<<grid, block, smem>>>( (const uint8_t*)w, x, y, rows, cols, rb, n_blocks); break;
    }
    return launch_ok();
}

// Batched GEMV: `total_rows` output rows spread over `n_groups` descriptor
// entries (row_cum is the prefix sum, row_cum[n_groups] == total_rows). All
// groups share nothing but the launch; each carries its own x/y/weight. One
// kernel launch replaces up to ~20 same-input GEMVs.
int32_t tezllm_gemv_multi(const GemvMultiDesc* descs, const int* row_cum,
                          int32_t n_groups, int32_t total_rows) {
    (void)n_groups;  // the kernel scans row_cum; n_groups is implicit
    if (total_rows <= 0) return 0;
    dim3 grid((unsigned)((total_rows + 7) / 8)), block(256);
    gemv_multi_warp_kernel<<<grid, block>>>(descs, row_cum, total_rows);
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
        case MODE_Q5_K: embed_kernel<MODE_Q5_K><<<grid, block>>>((const uint8_t*)table, token, cols, rb, out); break;
        case MODE_IQ4_NL: embed_kernel<MODE_IQ4_NL><<<grid, block>>>((const uint8_t*)table, token, cols, rb, out); break;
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