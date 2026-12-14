// Row-major FP32 dense operands, canonical zero-based int32 sparse indices.
// No cross-block write conflicts. Use 64-bit offsets for dense arrays.
using I = long long;
__device__ __forceinline__ I tid() { return I(blockIdx.x) * blockDim.x + threadIdx.x; }

template <int R>
__device__ __forceinline__ void row_tile(const int* ptr, const int* idx, const float* val,
                                        const float* b, float* c, int m, int k) {
    // R=4 amortizes one CSR index/value over four independent accumulators.
    const I span = (I(k) + R - 1) / R;
    const I row = tid() / span, start = tid() % span;
    if (row >= m) return;
    float acc[R] = {};
    for (int p = ptr[row]; p < ptr[row+1]; ++p) {
        const float a = val[p];
        const float* x = b + I(idx[p])*k;
        #pragma unroll
        for (int d = 0; d < R; ++d) {
            const I col = start + d*span;
            if (col < k) acc[d] += a*x[col];
        }
    }
    #pragma unroll
    for (int d = 0; d < R; ++d) {
        const I col = start + d*span;
        if (col < k) c[row*k + col] = acc[d];
    }
}

extern "C" __global__ void csr(const int* ptr, const int* idx, const float* val,
                              const float* b, float* c, int m, int k) {
    row_tile<1>(ptr, idx, val, b, c, m, k);
}
extern "C" __global__ void csr4(const int* ptr, const int* idx, const float* val,
                               const float* b, float* c, int m, int k) {
    row_tile<4>(ptr, idx, val, b, c, m, k);
}

// Each segment owns at most 128 entries. Short and empty rows write directly.
// Negative destinations encode -(temporary row + 1) for long rows only.
extern "C" __global__ void split_part(const int* starts, const int* dest, const int* idx,
                                     const float* val, const float* b, float* c,
                                     float* partial, int count, int k) {
    const I s = tid()/k, col = tid()%k;
    if (s >= count) return;
    float sum = 0;
    for (int p = starts[s]; p < starts[s+1]; ++p)
        sum += val[p]*b[I(idx[p])*k + col];
    const I d = dest[s];
    if (d < 0) partial[(-d-1)*k + col] = sum;
    else c[d*k + col] = sum;
}

extern "C" __global__ void split_finish(const int* ptr, const int* rows, const float* partial,
                                       float* c, int count, int k) {
    const I r = tid()/k, col = tid()%k;
    if (r >= count) return;
    float sum = 0;
    for (int p = ptr[r]; p < ptr[r+1]; ++p)
        sum += partial[I(p)*k + col];
    c[I(rows[r])*k + col] = sum;
}

// One output column and four adjacent rows share each fetched B entry.
extern "C" __global__ void bsr(const int* ptr, const int* idx, const float* val,
                              const float* b, float* c, int m, int n, int k) {
    const I br = tid()/k, row = 4*br, col = tid()%k;
    if (row >= m) return;
    float acc[4] = {};
    for (int p = ptr[br]; p < ptr[br+1]; ++p) {
        const I first = I(idx[p])*4;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (first + q < n) {
                const float x = b[(first+q)*k + col];
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    acc[r] += val[I(p)*16 + 4*r + q]*x;
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        if (row+r < m) c[(row+r)*k+col] = acc[r];
}

// SELL-C with C=32. Consecutive lanes read adjacent rows of the same slice.
// A final incomplete slice has padded storage and no writes to fictitious rows.
extern "C" __global__ void sell(const int* ptr, const int* idx, const float* val,
                               const float* b, float* c, int m, int k) {
    const I row = tid()%m, col = tid()/m;
    if (col >= k) return;
    const I s = row/32;
    float sum = 0;
    for (I p = ptr[s] + row%32; p < ptr[s+1]; p += 32)
        sum += val[p]*b[I(idx[p])*k + col];
    c[row*k+col] = sum;
}

// Research baseline: independent implementation of Coalesced Row Caching
// (Huang et al., GE-SpMM, SC20, Algorithm 2, https://arxiv.org/abs/2007.03179).
// 8 warps per block, one output row x 32 columns per warp. This reproduces
// CRC only, without the paper's warp merging or official code.
extern "C" __global__ void ge_crc(const int* ptr, const int* idx, const float* val,
                                 const float* b, float* c, int m, int k) {
    __shared__ int cache_idx[256];
    __shared__ float cache_val[256];
    const int slot = threadIdx.x;
    const int lane = slot & 31, base = slot - lane;
    const I warp = tid()/32, tiles = (I(k)+31)/32;
    const I row = warp/tiles, col = (warp%tiles)*32 + lane;
    if (row >= m) return;  // the entire warp has no work
    const I end = ptr[row+1];
    float sum = 0;
    for (I p = ptr[row]; p < end; p += 32) {
        const int count = (end-p < 32) ? int(end-p) : 32;
        // All lanes participate even for narrow B. A lane outside the valid
        // column range can still be needed to fetch a sparse element.
        if (lane < count) {
            cache_idx[slot] = idx[p+lane];
            cache_val[slot] = val[p+lane];
        }
        __syncwarp();
        if (col < k) {
            for (int q = base; q < base+count; ++q)
                sum += cache_val[q]*b[I(cache_idx[q])*k + col];
        }
        __syncwarp();  // the next tile must not overwrite in-flight reads
    }
    if (col < k) c[row*k + col] = sum;
}
