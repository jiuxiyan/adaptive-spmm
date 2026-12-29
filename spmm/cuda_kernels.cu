// Row-major FP32 dense operands, canonical zero-based int32 sparse indices.
// No cross-block write conflicts. Use 64-bit offsets for dense arrays.
using I = long long;
__device__ __forceinline__ I tid() { return I(blockIdx.x) * blockDim.x + threadIdx.x; }

template <int R, bool SORTED = false>
__device__ __forceinline__ void row_tile(const int* ptr, const int* idx, const float* val,
                                        const float* b, float* c, int m, int k,
                                        const int* order = nullptr) {
    // R=4 amortizes one CSR index/value over four independent accumulators.
    const I span = (I(k) + R - 1) / R;
    const I pos = tid() / span, start = tid() % span;
    if (pos >= m) return;
    // SORTED: the CSR arrays are already in first-column order; the thread of
    // sorted row pos writes the original row order[pos].
    const I row = SORTED ? I(order[pos]) : pos;
    float acc[R] = {};
    for (int p = ptr[pos]; p < ptr[pos+1]; ++p) {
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

// R5b. First column of every row, or INT_MAX for an empty row. Sorting rows by
// this key restores the locality of a shuffled mesh order at decision time.
extern "C" __global__ void first_column(const int* ptr, const int* idx, int* first, int m) {
    const I i = tid();
    if (i >= m) return;
    const int b = ptr[i], e = ptr[i+1];
    first[i] = b < e ? idx[b] : 2147483647;
}

// R5b. Copy every row to its place in first-column order. sptr holds the new
// offsets and sstart the old start of each sorted row. All threads of a warp
// walk the same binary search, so its indirection stays coalesced.
extern "C" __global__ void permute_rows(const int* ptr, const int* idx, const float* val,
                                        const int* sptr, const int* sstart,
                                        int* sidx, float* sval, int m, int nnz) {
    const I p = tid();
    if (p >= nnz) return;
    int lo = 0, hi = m;  // first sorted row t with sptr[t+1] > p
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (I(sptr[mid+1]) <= p) lo = mid + 1; else hi = mid;
    }
    const I src = I(sstart[lo]) + (p - I(sptr[lo]));
    sidx[p] = idx[src];
    sval[p] = val[src];
}

extern "C" __global__ void csr(const int* ptr, const int* idx, const float* val,
                              const float* b, float* c, int m, int k) {
    row_tile<1>(ptr, idx, val, b, c, m, k);
}
extern "C" __global__ void csr4(const int* ptr, const int* idx, const float* val,
                               const float* b, float* c, int m, int k) {
    row_tile<4>(ptr, idx, val, b, c, m, k);
}

// One warp owns a row and up to 32 output columns. Lanes with the same
// lane % W cooperate on an output by striding through disjoint CSR entries.
// R independent registers reuse the index and value for adjacent W-wide
// column groups. No task list, partial workspace, atomics or second launch.
template <int W, int R>
__device__ __forceinline__ void warp_dot(const int* idx, const float* val,
                                        const float* b, float* out, int k,
                                        I first, I end, I tile) {
    static_assert(W*R <= 32 && (W & (W-1)) == 0, "invalid warp tile");
    const int lane = threadIdx.x & 31;
    const I start_col = tile + lane%W;
    float acc[R] = {};
    for (I p = first + lane/W; p < end; p += 32/W) {
        const float a = val[p];
        const float* x = b + I(idx[p])*k;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const I col = start_col + r*W;
            if (col < k) acc[r] += a*x[col];
        }
    }
    // Even lanes with no entries or no valid column participate. Each
    // shuffle distance is a multiple of W, so it never mixes columns.
    #pragma unroll
    for (int delta = 16; delta >= W; delta >>= 1) {
        #pragma unroll
        for (int r = 0; r < R; ++r)
            acc[r] += __shfl_down_sync(0xffffffffu, acc[r], delta);
    }
    if (lane < W) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const I col = start_col + r*W;
            if (col < k) out[col] = acc[r];
        }
    }
}

extern "C" __global__ void warp_row(const int* ptr, const int* idx, const float* val,
                                   const float* b, float* c, int m, int k) {
    const I warp = tid() >> 5;
    const I tiles = (I(k)+31) >> 5;
    const I row = k <= 32 ? warp : warp/tiles;
    if (row >= m) return;  // uniform for the full warp
    const I first = ptr[row], end = ptr[row+1];
    float* out = c + row*k;
    if      (k == 1) warp_dot<1,1>(idx,val,b,out,k,first,end,0);
    else if (k == 2) warp_dot<2,1>(idx,val,b,out,k,first,end,0);
    else if (k <= 4) warp_dot<4,1>(idx,val,b,out,k,first,end,0);
    else if (k <= 8) warp_dot<8,1>(idx,val,b,out,k,first,end,0);
    else if (k <=16) warp_dot<8,2>(idx,val,b,out,k,first,end,0);
    else {
        const I tile = (warp - row*tiles)*32;
        // Wide, short rows already have enough column parallelism. Reuse
        // the existing split path's 128-entry boundary for collaboration.
        if (end-first <= 128) warp_dot<32,1>(idx,val,b,out,k,first,end,tile);
        else                  warp_dot<8,4>(idx,val,b,out,k,first,end,tile);
    }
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

// Round 3. Keep the legacy host emulator independent of the new CTA barrier.
// The dedicated V3 emulator supplies the vector type and block primitives.
#if defined(__CUDACC__) || defined(__CUDACC_RTC__) || defined(SPMM_V3_EMULATOR)

// Adjacent 16-byte dense loads, with two independent chains of FMAs. The
// input alignment test in tile() is essential for contiguous, offset views.
template<int V, bool SORTED = false>
__device__ __forceinline__ void vector_row(const int* __restrict__ ptr,
                                         const int* __restrict__ idx,
                                         const float* __restrict__ val,
                                         const float4* __restrict__ b,
                                         float4* __restrict__ c, int m, int vectors,
                                         const int* __restrict__ order = nullptr) {
    const I t = tid();
    const int width = V ? V : vectors;
    const I pos = t / width;
    if (pos >= m) return;
    // SORTED: the CSR arrays are in first-column order, so neighbouring threads
    // need neighbouring dense rows. Each output row keeps its original index.
    const I row = SORTED ? I(order[pos]) : pos;
    const int col = int(t - pos*width);
    float4 s = {}, u = {};
    int p = ptr[pos];
    const int end = ptr[pos+1];
    #pragma unroll 2
    for (; p <= end-2; p += 2) {
        const float a0 = val[p], a1 = val[p+1];
        const float4 x = b[I(idx[p])*width + col];
        const float4 y = b[I(idx[p+1])*width + col];
        s.x += a0*x.x; s.y += a0*x.y; s.z += a0*x.z; s.w += a0*x.w;
        u.x += a1*y.x; u.y += a1*y.y; u.z += a1*y.z; u.w += a1*y.w;
    }
    if (p < end) {
        const float a = val[p];
        const float4 x = b[I(idx[p])*width + col];
        s.x += a*x.x; s.y += a*x.y; s.z += a*x.z; s.w += a*x.w;
    }
    s.x += u.x; s.y += u.y; s.z += u.z; s.w += u.w;
    c[row*width + col] = s;
}

// Shared body of tile() and tile_sorted(). order is used only when SORTED.
template<bool SORTED>
__device__ __forceinline__ void tile_body(const int* ptr, const int* idx, const float* val,
                                          const float* b, float* c, int m, int k,
                                          const int* order) {
    if (k == 1) {
        const I pos = tid();
        if (pos >= m) return;
        const I row = SORTED ? I(order[pos]) : pos;
        float sum = 0;
        #pragma unroll 4
        for (I p = ptr[pos]; p < ptr[pos+1]; ++p)
            sum += val[p]*b[idx[p]];
        c[row] = sum;
        return;
    }
    if ((k & 3) != 0 || ((reinterpret_cast<unsigned long long>(b) |
                          reinterpret_cast<unsigned long long>(c)) & 15ull) != 0) {
        // The grid has ceil(k/4) threads per row for both mappings.
        row_tile<4, SORTED>(ptr, idx, val, b, c, m, k, order);
        return;
    }
    const float4* x = reinterpret_cast<const float4*>(b);
    float4* y = reinterpret_cast<float4*>(c);
    // Strength-reduce row and vector offsets for common power-of-two widths.
    switch (k) {
        case 4:  vector_row<1, SORTED>(ptr,idx,val,x,y,m,1,order); break;
        case 16: vector_row<4, SORTED>(ptr,idx,val,x,y,m,4,order); break;
        case 32: vector_row<8, SORTED>(ptr,idx,val,x,y,m,8,order); break;
        case 64: vector_row<16, SORTED>(ptr,idx,val,x,y,m,16,order); break;
        default: vector_row<0, SORTED>(ptr,idx,val,x,y,m,k/4,order);
    }
}

extern "C" __global__ void tile(const int* ptr, const int* idx, const float* val,
                                const float* b, float* c, int m, int k) {
    tile_body<false>(ptr, idx, val, b, c, m, k, nullptr);
}

// R5b. Tile over the rows in first-column order; C rows keep their indices.
extern "C" __global__ void tile_sorted(const int* ptr, const int* idx, const float* val,
                                       const float* b, float* c, int m, int k,
                                       const int* order) {
    tile_body<true>(ptr, idx, val, b, c, m, k, order);
}

// Each block processes up to four rows and T columns. Short rows stay
// warp-local. Long rows are striped over all four warps, then reduced in a
// fixed order within this block. No segment list, second launch or atomics.
template<int T>
__device__ __forceinline__ void stripe_rows(const int* __restrict__ ptr,
                                           const int* __restrict__ idx,
                                           const float* __restrict__ val,
                                           const float* __restrict__ b,
                                           float* __restrict__ c, int m, int k,
                                           I base, I col0, float* partial) {
    constexpr int LIMIT = 128;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const I last = (base+4 < m) ? base+4 : m;
    const I r = base + warp;
    if (r < last) {
        const I first = ptr[r], end = ptr[r+1];
        if (end-first <= LIMIT) {
            const I col = col0 + (lane % T);
            float s = 0;
            if (col < k) {
                #pragma unroll 4
                for (I p = first + lane/T; p < end; p += 32/T)
                    s += val[p]*b[I(idx[p])*k + col];
            }
            #pragma unroll
            for (int delta = 16; delta >= T; delta /= 2)
                s += __shfl_down_sync(0xffffffffu, s, delta);
            if (lane < T && col < k) c[r*k+col] = s;
        }
    }

    // All paths from here on are block-uniform, including the last CTA.
    if (ptr[last] - ptr[base] <= LIMIT) return;
    constexpr int W = T < 8 ? T : 8;
    constexpr int R = T/W;
    for (I row = base; row < last; ++row) {
        const I first = ptr[row], end = ptr[row+1];
        if (end-first <= LIMIT) continue;
        float sums[R] = {};
        #pragma unroll 4
        for (I p = first + t/W; p < end; p += 128/W) {
            const float a = val[p];
            const I offset = I(idx[p])*k;
            #pragma unroll
            for (int j=0; j<R; ++j) {
                const I col = col0 + (lane%W) + j*W;
                if (col < k) sums[j] += a*b[offset+col];
            }
        }
        #pragma unroll
        for (int delta=16; delta>=W; delta/=2) {
            #pragma unroll
            for (int j=0; j<R; ++j)
                sums[j] += __shfl_down_sync(0xffffffffu, sums[j], delta);
        }
        if (lane < W) {
            #pragma unroll
            for (int j=0; j<R; ++j)
                partial[warp*T + lane + j*W] = sums[j];
        }
        __syncthreads();
        if (t < T && col0+t < k)
            c[row*k+col0+t] = (partial[t] + partial[T+t]) +
                              (partial[2*T+t] + partial[3*T+t]);
        __syncthreads();
    }
}

extern "C" __global__ void stripe(const int* ptr, const int* idx, const float* val,
                                  const float* b, float* c, int m, int k) {
    // Launch contract: exactly 128 threads and ceil(m/4)*ceil(k/16) blocks.
    __shared__ float partial[4*16];
    const unsigned tiles = (unsigned(k)+15u) >> 4;
    const unsigned group = blockIdx.x / tiles;
    const I base = I(group)*4, col = I(blockIdx.x - group*tiles)*16;
    if (base >= m) return;
    if      (k == 1) stripe_rows<1>(ptr,idx,val,b,c,m,k,base,col,partial);
    else if (k == 2) stripe_rows<2>(ptr,idx,val,b,c,m,k,base,col,partial);
    else if (k <= 4) stripe_rows<4>(ptr,idx,val,b,c,m,k,base,col,partial);
    else if (k <= 8) stripe_rows<8>(ptr,idx,val,b,c,m,k,base,col,partial);
    else             stripe_rows<16>(ptr,idx,val,b,c,m,k,base,col,partial);
}

#endif

// R4. Compact never changes the CSR order. Balance splits only the long
// rows. It needs at most two kernels per multiply, with no atomic updates.
#if defined(__CUDACC__) || defined(__CUDACC_RTC__) || defined(SPMM_V4_EMULATOR)

// One group of W threads owns a short row, U columns per thread.
// A warp therefore covers 32/W rows when k <= 32. For wider common
// widths, each of its U load instructions covers contiguous columns.
template<int W, int U>
__device__ __forceinline__ void short_row(const int* ptr, const int* idx,
                                          const float* val, const float* b, float* c,
                                          int m, int k, I task) {
    const int width = W ? W : k;
    const I row = task/width;
    if (row >= m) return;
    const I start = task-row*width;
    const I first = ptr[row], end = ptr[row+1];
    if (end-first > 128) return;  // produced by balance_merge
    float acc[U] = {};
    #pragma unroll 4
    for (I p = first; p < end; ++p) {
        const I offset = I(idx[p])*k + start;
        const float a = val[p];
        #pragma unroll
        for (int i=0; i<U; ++i)
            acc[i] += a * b[offset+i*width];
    }
    #pragma unroll
    for (int i=0; i<U; ++i)
        c[row*k+start+i*width] = acc[i];
}

// Segment table has two integers per segment [first, end). The long-row
// table has two integers per row [output row, first segment]. Each warp
// owns one segment (pass 1) or one long row (pass 2) and up to 32 columns.
// All 32 lanes participate in every shuffle, even for an incomplete tile.
template<int W, int U, bool Merge>
__device__ __forceinline__ void balance_warp(const int* table, const int* idx,
                                           const float* val, const float* b, float* c,
                                           int tasks, int segments, int k, I warp) {
    const I tiles = (I(k)+31)>>5;
    const I t = k<=32 ? warp : warp/tiles;
    if (t >= tasks) return;
    const int lane = threadIdx.x & 31;
    const I col = (warp-t*tiles)*32 + lane%W;
    const I row = Merge ? table[2*t] : t;
    const I begin = table[2*t+(Merge ? 1 : 0)];
    const I end = Merge ? (t+1 < tasks ? table[2*t+3] : segments) : table[2*t+1];
    float acc[U] = {};
    #pragma unroll 2
    for (I p=begin+lane/W; p<end; p+=32/W) {
        const I source = Merge ? p : idx[p];
        const float a = Merge ? 1.f : val[p];
        #pragma unroll
        for (int i=0; i<U; ++i)
            if (col+i*W < k) acc[i] += a*b[source*k+col+i*W];
    }
    #pragma unroll
    for (int delta=16; delta>=W; delta/=2) {
        #pragma unroll
        for (int i=0; i<U; ++i)
            acc[i] += __shfl_down_sync(0xffffffffu,acc[i],delta);
    }
    if (lane<W) {
        #pragma unroll
        for (int i=0; i<U; ++i)
            if (col+i*W < k) c[row*k+col+i*W] = acc[i];
    }
}

template<bool Merge>
__device__ __forceinline__ void long_row(const int* table, const int* idx, const float* val,
                                         const float* b, float* c, int tasks, int segments, int k) {
    const I warp = tid() >> 5;
    if      (k==1)  balance_warp<1,1,Merge>(table,idx,val,b,c,tasks,segments,k,warp);
    else if (k<=4)  balance_warp<4,1,Merge>(table,idx,val,b,c,tasks,segments,k,warp);
    else if (k<=8)  balance_warp<8,1,Merge>(table,idx,val,b,c,tasks,segments,k,warp);
    else if (k<=16) balance_warp<8,2,Merge>(table,idx,val,b,c,tasks,segments,k,warp);
    else            balance_warp<8,4,Merge>(table,idx,val,b,c,tasks,segments,k,warp);
}

extern "C" __global__ void balance(const int* ptr, const int* idx, const float* val,
                                   const float* b, float* c, int m, int k,
                                   const int* table, float* parts, int segments, int seg_blocks) {
    // Dedicated grids within a single launch. Early blocks expose the long
    // segments at once, so a few hubs need not delay every short row.
    if (I(blockIdx.x)<seg_blocks) {
        long_row<false>(table,idx,val,b,parts,segments,segments,k);
        return;
    }
    const I t = tid()-I(seg_blocks)*blockDim.x;
    switch (k) {
        case 1:   short_row<1,1>(ptr,idx,val,b,c,m,k,t); break;
        case 4:   short_row<4,1>(ptr,idx,val,b,c,m,k,t); break;
        case 16:  short_row<16,1>(ptr,idx,val,b,c,m,k,t); break;
        case 32:  short_row<32,1>(ptr,idx,val,b,c,m,k,t); break;
        case 64:  short_row<32,2>(ptr,idx,val,b,c,m,k,t); break;
        case 128: short_row<32,4>(ptr,idx,val,b,c,m,k,t); break;
        default:  short_row<0,1>(ptr,idx,val,b,c,m,k,t);
    }
}

extern "C" __global__ void balance_merge(const int* rows, const float* parts,
                                         float* c, int count, int segments, int k) {
    long_row<true>(rows,nullptr,nullptr,parts,c,count,segments,k);
}

// Pack adjacent rows into one register tile. When two rows have aligned
// sparsity patterns, the second result reuses the first dense load. The
// equality check is per tap; no structural assumptions are made on values.
// Different row lengths finish independently. The last row may be unpaired.
// LIMIT > 0 (R6 tail_cta): a member longer than LIMIT is written by its own
// CTA and is skipped here; a short member keeps its own accumulation order.
template<int V, bool SORTED = false, int LIMIT = 0>
__device__ __forceinline__ void pair_vector(const int* ptr, const int* idx,
                                           const float* val, const float4* b, float4* c,
                                           int m, int vectors, const int* order = nullptr,
                                           I base = 0) {
    const I t = tid() - base;
    const int width = V ? V : vectors;
    const I pair = t/width, pos = 2*pair;
    if (pos >= m) return;
    const I h = t-pair*width;
    // SORTED: the pair is two neighbouring rows of the first-column order;
    // the loads stay contiguous and each output row keeps its original index.
    const bool two = pos+1 < m;
    const I r = SORTED ? I(order[pos]) : pos;
    const I r1 = SORTED ? (two ? I(order[pos+1]) : r) : pos+1;
    I p = ptr[pos], q = ptr[pos+1];
    const I end0 = q, end1 = two ? ptr[pos+2] : q;
    if (LIMIT > 0 && (end0-p > LIMIT || end1-q > LIMIT)) {
        if (end0-p <= LIMIT) {
            float4 s = {};
            for (I i=p; i<end0; ++i) {
                const float4 x = b[I(idx[i])*width+h];
                const float a = val[i];
                s.x += a*x.x; s.y += a*x.y; s.z += a*x.z; s.w += a*x.w;
            }
            c[r*width+h] = s;
        }
        if (two && end1-q <= LIMIT) {
            float4 u = {};
            for (I i=q; i<end1; ++i) {
                const float4 y = b[I(idx[i])*width+h];
                const float d = val[i];
                u.x += d*y.x; u.y += d*y.y; u.z += d*y.z; u.w += d*y.w;
            }
            c[r1*width+h] = u;
        }
        return;
    }
    const I common = (end0-p < end1-q) ? end0-p : end1-q;
    float4 s = {}, u = {};
    #pragma unroll 4
    for (I i=0; i<common; ++i) {
        const int j = idx[p+i], l = idx[q+i];
        const float4 x = b[I(j)*width+h];
        const float4 y = (j == l) ? x : b[I(l)*width+h];
        const float a = val[p+i], d = val[q+i];
        s.x += a*x.x; s.y += a*x.y; s.z += a*x.z; s.w += a*x.w;
        u.x += d*y.x; u.y += d*y.y; u.z += d*y.z; u.w += d*y.w;
    }
    p += common;
    q += common;
    // At most one row has a remaining suffix. This loop is empty for
    // equal lengths. A separate path keeps the common prefix branch-free.
    const bool longer = p<end0;
    float4 extra = longer ? s : u;
    for (I i=longer?p:q; i<(longer?end0:end1); ++i) {
        const float a = val[i];
        const float4 x = b[I(idx[i])*width+h];
        extra.x += a*x.x; extra.y += a*x.y; extra.z += a*x.z; extra.w += a*x.w;
    }
    c[r*width+h] = longer ? extra : s;
    if (two) c[r1*width+h] = longer ? u : extra;
}

// Shared body of compact() and compact_sorted(). order is used only when SORTED.
template<bool SORTED, int LIMIT = 0>
__device__ __forceinline__ void compact_body(const int* ptr, const int* idx, const float* val,
                                             const float* b, float* c, int m, int k,
                                             const int* order, I base = 0) {
    if ((k&3) != 0 || ((reinterpret_cast<unsigned long long>(b) |
                        reinterpret_cast<unsigned long long>(c)) & 15ull) != 0) {
        // Scalar width or unaligned views. Keep the same pair ownership.
        const I span=(I(k)+3)/4;
        const I t=tid()-base, pair=t/span, pos=2*pair, first=4*(t-pair*span);
        if (pos>=m) return;
        #pragma unroll
        for (int i=0; i<2; ++i) {
            if (pos+i>=m) return;
            if (LIMIT > 0 && ptr[pos+i+1]-ptr[pos+i] > LIMIT) continue;
            const I r = SORTED ? I(order[pos+i]) : pos+i;
            float acc[4]={};
            for (I p=ptr[pos+i]; p<ptr[pos+i+1]; ++p) {
                #pragma unroll
                for (int h=0; h<4; ++h)
                    if (first+h<k) acc[h]+=val[p]*b[I(idx[p])*k+first+h];
            }
            #pragma unroll
            for (int h=0; h<4; ++h)
                if (first+h<k) c[r*k+first+h]=acc[h];
        }
        return;
    }
    const float4* x = reinterpret_cast<const float4*>(b);
    float4* y = reinterpret_cast<float4*>(c);
    switch (k) {
        case 4:   pair_vector<1, SORTED, LIMIT>(ptr,idx,val,x,y,m,1,order,base); break;
        case 16:  pair_vector<4, SORTED, LIMIT>(ptr,idx,val,x,y,m,4,order,base); break;
        case 32:  pair_vector<8, SORTED, LIMIT>(ptr,idx,val,x,y,m,8,order,base); break;
        case 64:  pair_vector<16, SORTED, LIMIT>(ptr,idx,val,x,y,m,16,order,base); break;
        case 128: pair_vector<32, SORTED, LIMIT>(ptr,idx,val,x,y,m,32,order,base); break;
        default:  pair_vector<0, SORTED, LIMIT>(ptr,idx,val,x,y,m,k/4,order,base);
    }
}

extern "C" __global__ void compact(const int* ptr, const int* idx, const float* val,
                                   const float* b, float* c, int m, int k) {
    compact_body<false>(ptr, idx, val, b, c, m, k, nullptr);
}

// R5b. Compact over row pairs of the first-column order; C rows keep their indices.
extern "C" __global__ void compact_sorted(const int* ptr, const int* idx, const float* val,
                                          const float* b, float* c, int m, int k,
                                          const int* order) {
    compact_body<true>(ptr, idx, val, b, c, m, k, order);
}
#endif

// R5. Wide-column kernels and the row-group union layout. Wide kernels are
// launched only for 64 and 128 columns; the host wrapper rejects other widths.
#if defined(__CUDACC__) || defined(__CUDACC_RTC__) || defined(SPMM_R5_EMULATOR)

#if defined(SPMM_R5_EMULATOR)
struct alignas(8) float2 { float x, y; };
#endif

// V floats per lane: a float2 at 64 columns, a float4 at 128 columns.
template<int V> struct Vec;
template<> struct Vec<2> {
    using T = float2;
    __device__ __forceinline__ static T zero() { return T{0.f, 0.f}; }
    __device__ __forceinline__ static T load(const float* p, bool aligned) {
        return aligned ? *reinterpret_cast<const T*>(p) : T{p[0], p[1]};
    }
    __device__ __forceinline__ static T fma(T a, float w, T x) {
        return T{a.x + w*x.x, a.y + w*x.y};
    }
    __device__ __forceinline__ static T add(T a, T b) { return T{a.x + b.x, a.y + b.y}; }
    __device__ __forceinline__ static void store(float* p, T v, bool aligned) {
        if (aligned) *reinterpret_cast<T*>(p) = v; else { p[0] = v.x; p[1] = v.y; }
    }
};
template<> struct Vec<4> {
    using T = float4;
    __device__ __forceinline__ static T zero() { return T{0.f, 0.f, 0.f, 0.f}; }
    __device__ __forceinline__ static T load(const float* p, bool aligned) {
        return aligned ? *reinterpret_cast<const T*>(p) : T{p[0], p[1], p[2], p[3]};
    }
    __device__ __forceinline__ static T fma(T a, float w, T x) {
        return T{a.x + w*x.x, a.y + w*x.y, a.z + w*x.z, a.w + w*x.w};
    }
    __device__ __forceinline__ static T add(T a, T b) {
        return T{a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
    }
    __device__ __forceinline__ static void store(float* p, T v, bool aligned) {
        if (aligned) *reinterpret_cast<T*>(p) = v;
        else { p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w; }
    }
};

// One warp owns one row and all its columns. COOP: SEG consecutive lanes read
// one CSR segment, then every lane receives all SEG (index, value) pairs by
// shuffle and applies them to its own column vector. !COOP: each lane reads
// every index and value itself (vectorization and mapping only). Even and odd
// entries use two accumulator chains. CSR order is kept within each chain and
// across the whole row. No block barrier, partial sum or second launch.
template<int K, int SEG, int WPB, bool COOP, bool SORTED = false>
__global__ void wide_rows(const int* __restrict__ ptr, const int* __restrict__ idx,
                          const float* __restrict__ val, const float* __restrict__ b,
                          float* __restrict__ c, int m, const int* __restrict__ order = nullptr) {
    constexpr int V = K/32;
    using F = Vec<V>;
    using T = typename F::T;
    const int lane = threadIdx.x & 31;
    const I pos = I(blockIdx.x)*WPB + (threadIdx.x >> 5);
    if (pos >= m) return;  // uniform for the whole warp
    // SORTED: the CSR arrays are in first-column order; the warp of sorted row
    // pos writes the original row order[pos].
    const I row = SORTED ? I(order[pos]) : pos;
    const bool aligned = ((reinterpret_cast<unsigned long long>(b) |
                          reinterpret_cast<unsigned long long>(c)) & 15ull) == 0;
    const I first = ptr[pos], end = ptr[pos+1];
    T acc = F::zero(), other = F::zero();
    I p = first;
    if (COOP) {
        for (; p < end; p += SEG) {
            // A short tail: lanes beyond it carry an inactive entry. All 32
            // lanes take every shuffle in the same order with the full mask.
            const int count = (end - p < SEG) ? int(end - p) : SEG;
            int col = 0;
            float a = 0.f;
            if (lane < count) { col = idx[p+lane]; a = val[p+lane]; }
            #pragma unroll
            for (int s = 0; s < SEG; ++s) {
                const int j = __shfl_sync(0xffffffffu, col, s);
                const float w = __shfl_sync(0xffffffffu, a, s);
                if (s < count) {
                    const T x = F::load(b + I(j)*K + lane*V, aligned);
                    if (s & 1) other = F::fma(other, w, x); else acc = F::fma(acc, w, x);
                }
            }
        }
    } else {
        for (; p + 2 <= end; p += 2) {
            const T x = F::load(b + I(idx[p])*K + lane*V, aligned);
            const T y = F::load(b + I(idx[p+1])*K + lane*V, aligned);
            acc = F::fma(acc, val[p], x);
            other = F::fma(other, val[p+1], y);
        }
        if (p < end)
            acc = F::fma(acc, val[p], F::load(b + I(idx[p])*K + lane*V, aligned));
    }
    F::store(c + row*K + lane*V, F::add(acc, other), aligned);
}

// R adjacent rows share one sorted union of columns. Record u is five words:
// [column, w_0 .. w_{R-1}] with zeros for absent entries; uptr indexes records.
// One warp owns one group. Each union column loads one B row, used for up to R
// output rows. A row's own weights appear in increasing column order, which is
// its CSR order. The last group masks rows beyond m; empty rows still write 0.
template<int R, int K, int WPB>
__global__ void union_rows(const int* __restrict__ uptr, const int* __restrict__ cols,
                           const float* __restrict__ weights, const float* __restrict__ b,
                           float* __restrict__ c, int groups, int m) {
    constexpr int V = K/32;
    using F = Vec<V>;
    using T = typename F::T;
    const int lane = threadIdx.x & 31;
    const I g = I(blockIdx.x)*WPB + (threadIdx.x >> 5);
    if (g >= groups) return;  // uniform for the whole warp
    const int base = R*int(g), rows = (base + R <= m) ? R : int(m - base);
    const bool aligned = ((reinterpret_cast<unsigned long long>(b) |
                          reinterpret_cast<unsigned long long>(c)) & 15ull) == 0;
    T acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = F::zero();
    const I end = uptr[g+1];
    for (I u = uptr[g]; u < end; ++u) {
        const int col = cols[5*u];  // warp-uniform
        const T x = F::load(b + I(col)*K + lane*V, aligned);
        #pragma unroll
        for (int r = 0; r < R; ++r)
            acc[r] = F::fma(acc[r], weights[5*u + r], x);
    }
    #pragma unroll
    for (int r = 0; r < R; ++r)
        if (r < rows) F::store(c + I(base+r)*K + lane*V, acc[r], aligned);
}

#define SPMM_WIDE(K, SEG, WPB) extern "C" __global__ void wide_##K##_##SEG##_##WPB(const int* ptr, const int* idx, const float* val,         const float* b, float* c, int m) { wide_rows<K, SEG, WPB, true>(ptr, idx, val, b, c, m); }
#define SPMM_VEC(K, WPB) extern "C" __global__ void vec_##K##_##WPB(const int* ptr, const int* idx, const float* val,         const float* b, float* c, int m) { wide_rows<K, 1, WPB, false>(ptr, idx, val, b, c, m); }
#define SPMM_WIDE_SORTED(K, SEG, WPB) extern "C" __global__ void wide_sorted_##K##_##SEG##_##WPB(const int* ptr, const int* idx, const float* val,         const float* b, float* c, int m, const int* order) { wide_rows<K, SEG, WPB, true, true>(ptr, idx, val, b, c, m, order); }
#define SPMM_UNION(R, K, WPB) extern "C" __global__ void union##R##_##K##_##WPB(const int* uptr, const int* cols, const float* weights,         const float* b, float* c, int groups, int m) { union_rows<R, K, WPB>(uptr, cols, weights, b, c, groups, m); }
SPMM_WIDE(64, 8, 4)  SPMM_WIDE(64, 8, 8)   SPMM_WIDE(64, 16, 4)  SPMM_WIDE(64, 16, 8)
SPMM_WIDE(64, 32, 4) SPMM_WIDE(64, 32, 8)  SPMM_WIDE(128, 8, 4)  SPMM_WIDE(128, 8, 8)
SPMM_WIDE(128, 16, 4) SPMM_WIDE(128, 16, 8) SPMM_WIDE(128, 32, 4) SPMM_WIDE(128, 32, 8)
SPMM_VEC(64, 4)  SPMM_VEC(64, 8)  SPMM_VEC(128, 4)  SPMM_VEC(128, 8)
// R5b. Locked wide configuration only (segment 16, four warps per block).
SPMM_WIDE_SORTED(64, 16, 4)  SPMM_WIDE_SORTED(128, 16, 4)
SPMM_UNION(4, 64, 4)  SPMM_UNION(4, 64, 8)  SPMM_UNION(4, 128, 4)  SPMM_UNION(4, 128, 8)
SPMM_UNION(2, 64, 4)  SPMM_UNION(2, 64, 8)  SPMM_UNION(2, 128, 4)  SPMM_UNION(2, 128, 8)
#undef SPMM_WIDE
#undef SPMM_VEC
#undef SPMM_WIDE_SORTED
#undef SPMM_UNION
#endif

// R6. Three complementary paths over a directly uploaded CSR.
//   tail_cta    the device compacts the rows longer than LIMIT into a queue;
//               short rows take the Compact pair mapping and skip long rows,
//               every long row gets one CTA per 32-column tile
//   merge4      one sub-warp merges the columns of four adjacent rows with
//               cursors and loads each needed B row segment once
//   sorted_vec  the vectorized wide kernel over rows in first-column order
#if defined(__CUDACC__) || defined(__CUDACC_RTC__) || defined(SPMM_R6_EMULATOR)

template<> struct Vec<1> {
    using T = float;
    __device__ __forceinline__ static T zero() { return 0.f; }
    __device__ __forceinline__ static T load(const float* p, bool aligned) { return *p; }
    __device__ __forceinline__ static T fma(T a, float w, T x) { return a + w*x; }
    __device__ __forceinline__ static T add(T a, T b) { return a + b; }
    __device__ __forceinline__ static void store(float* p, T v, bool aligned) { *p = v; }
};

// Rows longer than limit, in an arbitrary order: every long row is produced by
// exactly one CTA, so the order never enters a result. count starts at zero.
extern "C" __global__ void tail_queue(const int* ptr, int* queue, int* count, int m, int limit) {
    for (I r = tid(); r < m; r += I(gridDim.x)*blockDim.x) {
        if (ptr[r+1] - ptr[r] > limit) queue[atomicAdd(count, 1)] = int(r);
    }
}

// The first long_blocks blocks loop over (long row, column tile) items: the
// threads that own one column stride over disjoint entries, the lanes of a
// warp that share a column reduce by a fixed shuffle tree, and the CTA sums
// the warp partials pairwise in shared memory. The loop is block-uniform,
// every output is written once, nothing is atomic. The other blocks run the
// short rows with the unchanged Compact mapping.
template<int LIMIT, int WPB>
__global__ void tail_cta_rows(const int* __restrict__ ptr, const int* __restrict__ idx,
                              const float* __restrict__ val, const float* __restrict__ b,
                              float* __restrict__ c, const int* __restrict__ queue,
                              const int* __restrict__ count, int m, int k,
                              int short_blocks, int long_blocks) {
    __shared__ float part[WPB][32];
    if (I(blockIdx.x) < I(long_blocks)) {
        const I tiles = (I(k)+31)>>5;
        const int W = k < 32 ? k : 32;
        const int t = threadIdx.x, lane = t & 31;
        const I items = I(count[0])*tiles;
        const I first_block = I(blockIdx.x);
        for (I item = first_block; item < items; item += long_blocks) {
            const I row = I(queue[item/tiles]);
            const I tile = item - (item/tiles)*tiles;
            const I col = tile*32 + lane%W;
            const I first = ptr[row], end = ptr[row+1];
            // Every entry is applied to every column. The threads that own one
            // column split the row: a warp holds 32/W of them, the CTA WPB warps.
            // When W does not divide 32 the last lanes repeat a column and
            // hold no entries; they only join the shuffles.
            const int groups = 32/W;
            const int stride = groups*WPB;
            const int u = lane/W + groups*(t>>5);
            const bool live = lane < groups*W && col < k;
            float a = 0.f, d = 0.f, e = 0.f, f = 0.f;
            if (live) {
                I p = first + u;
                for (; p + 3*stride < end; p += 4*stride) {
                    const float x0 = b[I(idx[p])*k+col], x1 = b[I(idx[p+stride])*k+col];
                    const float x2 = b[I(idx[p+2*stride])*k+col], x3 = b[I(idx[p+3*stride])*k+col];
                    a += val[p]*x0; d += val[p+stride]*x1; e += val[p+2*stride]*x2; f += val[p+3*stride]*x3;
                }
                for (; p < end; p += stride) a += val[p]*b[I(idx[p])*k+col];
            }
            float acc = (a+d)+(e+f);
            // Every shuffle distance is a multiple of W, so lanes that own
            // different columns never mix. Every lane joins every shuffle.
            for (int delta = W; delta < 32; delta <<= 1) {
                const float other = __shfl_down_sync(0xffffffffu, acc, delta);
                if (lane + delta < 32) acc += other;
            }
            if (lane < W) part[t>>5][lane] = acc;
            __syncthreads();
            if (t < W) {
                float s = 0.f;
                #pragma unroll
                for (int w = 0; w < WPB; w += 2) s += part[w][t] + part[w+1][t];
                if (tile*32 + t < k) c[row*k + tile*32 + t] = s;
            }
            __syncthreads();
        }
        return;
    }
    // The long blocks lead the grid, so they start at once and overlap the
    // short rows instead of running after them.
    const I base = I(long_blocks)*I(blockDim.x);
    if (k == 1) {
        const I row = tid() - base;
        if (row >= m || ptr[row+1]-ptr[row] > LIMIT) return;
        float s = 0.f;
        #pragma unroll 4
        for (I p = ptr[row]; p < ptr[row+1]; ++p) s += val[p]*b[idx[p]];
        c[row] = s;
        return;
    }
    compact_body<false, LIMIT>(ptr, idx, val, b, c, m, k, nullptr, base);
}

// K columns, S lanes per four-row group, V consecutive floats per lane. The
// remaining columns are slices handled by other warps of the same group.
// All four cursors are held by every lane of the sub-warp, so the control
// flow of the merge loop is uniform inside a sub-warp and no shuffle is
// needed. Finished and tail rows keep a sentinel column and are never read.
template<int K, int S, int V, int WPB>
__global__ void merge4_rows(const int* __restrict__ ptr, const int* __restrict__ idx,
                            const float* __restrict__ val, const float* __restrict__ b,
                            float* __restrict__ c, int m) {
    static_assert(S*V <= K && K % (S*V) == 0 && (S & (S-1)) == 0 && (V & (V-1)) == 0,
                  "invalid merge4 tile");
    constexpr int G = 32/S;
    constexpr int SLICES = K/(S*V);
    using F = Vec<V>;
    using T = typename F::T;
    const int lane = threadIdx.x & 31;
    const I warp = I(blockIdx.x)*WPB + (threadIdx.x >> 5);
    const I unit = warp/SLICES;
    const int slice = int(warp - unit*SLICES);
    const I g = unit*G + lane/S;
    if (I(4)*g >= m) return;
    const int base = 4*int(g), rows = (base + 4 <= m) ? 4 : int(m - base);
    const bool aligned = ((reinterpret_cast<unsigned long long>(b) |
                          reinterpret_cast<unsigned long long>(c)) & 15ull) == 0;
    const I colbase = I(slice)*S*V + (lane % S)*V;
    I pos[4], end[4];
    int col[4];
    float a[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool live = i < rows;
        pos[i] = live ? ptr[base+i] : 0;
        end[i] = live ? ptr[base+i+1] : 0;
        const bool has = live && pos[i] < end[i];
        col[i] = has ? idx[pos[i]] : 2147483647;
        a[i] = has ? val[pos[i]] : 0.f;
    }
    T acc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = F::zero();
    for (;;) {
        const int cc = min(min(col[0], col[1]), min(col[2], col[3]));
        if (cc == 2147483647) break;
        const T x = F::load(b + I(cc)*K + colbase, aligned);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (col[i] == cc) {
                acc[i] = F::fma(acc[i], a[i], x);
                ++pos[i];
                if (pos[i] < end[i]) { col[i] = idx[pos[i]]; a[i] = val[pos[i]]; }
                else col[i] = 2147483647;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        if (i < rows) F::store(c + I(base+i)*K + colbase, acc[i], aligned);
}

#define SPMM_VEC_SORTED(K, WPB) extern "C" __global__ void vec_sorted_##K##_##WPB(const int* ptr, const int* idx, const float* val, const float* b, float* c, int m, const int* order) { wide_rows<K, 1, WPB, false, true>(ptr, idx, val, b, c, m, order); }
#define SPMM_TAIL(L, W) extern "C" __global__ void tail_cta_##L##_##W(const int* ptr, const int* idx, const float* val, const float* b, float* c, const int* queue, const int* count, int m, int k, int short_blocks, int long_blocks) { tail_cta_rows<L, W>(ptr, idx, val, b, c, queue, count, m, k, short_blocks, long_blocks); }
#define SPMM_MERGE4(K, S, V, W) extern "C" __global__ void merge4_##K##_##S##_##V##_##W(const int* ptr, const int* idx, const float* val, const float* b, float* c, int m) { merge4_rows<K, S, V, W>(ptr, idx, val, b, c, m); }
SPMM_VEC_SORTED(64, 4)  SPMM_VEC_SORTED(128, 4)
// R6 development sweep: long-row limit 128/256/512 by four or eight warps.
SPMM_TAIL(128, 4)  SPMM_TAIL(128, 8)  SPMM_TAIL(256, 4)  SPMM_TAIL(256, 8)
SPMM_TAIL(512, 4)  SPMM_TAIL(512, 8)
SPMM_MERGE4(1, 1, 1, 4)  SPMM_MERGE4(4, 4, 1, 4)  SPMM_MERGE4(16, 16, 1, 4)
SPMM_MERGE4(32, 32, 1, 4)  SPMM_MERGE4(64, 32, 2, 4)  SPMM_MERGE4(128, 32, 4, 4)
// R6 development comparison for the wide widths: one warp per 32-column
// slice of a group instead of two or four consecutive floats per lane.
SPMM_MERGE4(64, 32, 1, 4)  SPMM_MERGE4(128, 32, 1, 4)
#undef SPMM_VEC_SORTED
#undef SPMM_TAIL
#undef SPMM_MERGE4
#endif

// R7. Four paths over a directly uploaded CSR (docs/round7/protocol.md, 3).
//   stream7     K/V adjacent lanes own one row and V columns each; no queue,
//               no reordering, the CSR reads of a subgroup are broadcasts
//   split_tail7 rows of at most 256 entries keep the Compact mapping, rows of
//               257..LIMIT entries get one CTA, longer rows are cut into SEG
//               segments with private partials and a fixed-order reduction
//   wide7       64/128 columns, natural row order, one team of warps per row,
//               each warp on a disjoint block of 32V columns
//   bucket7     the wide7 arithmetic over a row-number map that sorts the rows
//               of every W-row window into five length classes
#if defined(__CUDACC__) || defined(__CUDACC_RTC__) || defined(SPMM_R7_EMULATOR)

template<int K, int V, int WPB>
__device__ __forceinline__ void stream_body(const int* __restrict__ ptr,
                                            const int* __restrict__ idx,
                                            const float* __restrict__ val,
                                            const float* __restrict__ b,
                                            float* __restrict__ c, int m) {
    static_assert(K % V == 0 && K/V <= WPB*32 && (V & (V - 1)) == 0 && (WPB*32) % (K/V) == 0,
                  "invalid stream7 tile");
    constexpr int L = K/V;
    using F = Vec<V>;
    using T = typename F::T;
    const int t = threadIdx.x;
    const I pos = (I(blockIdx.x)*WPB*32 + t)/L;
    if (pos >= m) return;  // L divides the block: uniform for every lane of the row
    const int lane = t - (t/L)*L;
    const I first = ptr[pos], end = ptr[pos+1];
    // The same kernel takes a scalar branch for contiguous but unaligned views.
    const bool aligned = ((reinterpret_cast<unsigned long long>(b) |
                          reinterpret_cast<unsigned long long>(c)) & 15ull) == 0;
    T acc = F::zero(), other = F::zero();
    I p = first;
    for (; p + 2 <= end; p += 2) {
        const T x = F::load(b + I(idx[p])*K + lane*V, aligned);
        const T y = F::load(b + I(idx[p+1])*K + lane*V, aligned);
        acc = F::fma(acc, val[p], x);
        other = F::fma(other, val[p+1], y);
    }
    if (p < end)
        acc = F::fma(acc, val[p], F::load(b + I(idx[p])*K + lane*V, aligned));
    F::store(c + pos*K + lane*V, F::add(acc, other), aligned);
}

#define SPMM_STREAM7(K, V, WPB) extern "C" __global__ void stream7_##K##_##V##_##WPB(const int* ptr, const int* idx, const float* val, const float* b, float* c, int m) { stream_body<K, V, WPB>(ptr, idx, val, b, c, m); }
// Locked columns per lane (R7_STREAM_V) and the development comparison of one,
// two and four columns per lane at four warps, plus the block-size comparison.
SPMM_STREAM7(1, 1, 4)
SPMM_STREAM7(4, 1, 4)   SPMM_STREAM7(4, 2, 4)
SPMM_STREAM7(16, 1, 4)  SPMM_STREAM7(16, 2, 4)  SPMM_STREAM7(16, 4, 4)
SPMM_STREAM7(32, 1, 4)  SPMM_STREAM7(32, 2, 4)  SPMM_STREAM7(32, 4, 4)
SPMM_STREAM7(64, 1, 4)  SPMM_STREAM7(64, 2, 4)  SPMM_STREAM7(64, 4, 4)
SPMM_STREAM7(128, 1, 4) SPMM_STREAM7(128, 2, 4) SPMM_STREAM7(128, 4, 4)
SPMM_STREAM7(16, 1, 8)  SPMM_STREAM7(32, 1, 8)  SPMM_STREAM7(64, 2, 8)  SPMM_STREAM7(128, 2, 8)
SPMM_STREAM7(128, 4, 8)
#undef SPMM_STREAM7

// A team of T = K/(32V) warps owns one row of 64 or 128 columns. Each warp
// covers a disjoint block of 32V consecutive columns and walks every entry of
// the row in slices of 32: the index and value reads are warp-uniform
// broadcasts and each row pointer is read once per warp, never per column.
// ORDERED: pos is a position of the bucket map and order[pos] the original row.
template<int K, int V, int WPB, bool ORDERED = false>
__device__ __forceinline__ void wide7_body(const int* __restrict__ ptr,
                                           const int* __restrict__ idx,
                                           const float* __restrict__ val,
                                           const float* __restrict__ b,
                                           float* __restrict__ c, int m,
                                           const int* __restrict__ order) {
    static_assert(K % (32*V) == 0 && WPB % (K/(32*V)) == 0, "invalid wide7 tile");
    constexpr int T = K/(32*V);
    using F = Vec<V>;
    using Tt = typename F::T;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const I pos = (I(blockIdx.x)*WPB + warp)/T;
    if (pos >= m) return;  // uniform for the whole team
    const I row = ORDERED ? I(order[pos]) : pos;
    const bool aligned = ((reinterpret_cast<unsigned long long>(b) |
                          reinterpret_cast<unsigned long long>(c)) & 15ull) == 0;
    const I colbase = I(warp - (warp/T)*T)*32*V + lane*V;
    const I first = ptr[row], end = ptr[row+1];
    Tt acc = F::zero(), other = F::zero();
    I p = first;
    for (; p + 32 <= end; p += 32) {
        #pragma unroll
        for (int i = 0; i < 32; i += 2) {
            const Tt x = F::load(b + I(idx[p+i])*K + colbase, aligned);
            const Tt y = F::load(b + I(idx[p+i+1])*K + colbase, aligned);
            acc = F::fma(acc, val[p+i], x);
            other = F::fma(other, val[p+i+1], y);
        }
    }
    for (; p < end; ++p)
        acc = F::fma(acc, val[p], F::load(b + I(idx[p])*K + colbase, aligned));
    F::store(c + row*K + colbase, F::add(acc, other), aligned);
}

#define SPMM_WIDE7(K, V, WPB) extern "C" __global__ void wide7_##K##_##V##_##WPB(const int* ptr, const int* idx, const float* val, const float* b, float* c, int m) { wide7_body<K, V, WPB>(ptr, idx, val, b, c, m, nullptr); }
#define SPMM_BUCKET7(K, V, WPB) extern "C" __global__ void bucket7_##K##_##V##_##WPB(const int* ptr, const int* idx, const float* val, const float* b, float* c, int m, const int* order) { wide7_body<K, V, WPB, true>(ptr, idx, val, b, c, m, order); }
// The calibration sweep locked two columns per lane at both widths (R7_WIDE_V:
// one warp per row at 64, two at 128). One and four columns per lane, and
// eight warps per block, are the development comparisons.
SPMM_WIDE7(64, 1, 4)   SPMM_WIDE7(64, 2, 4)   SPMM_WIDE7(128, 1, 4)
SPMM_WIDE7(128, 2, 4)  SPMM_WIDE7(128, 4, 4)
SPMM_BUCKET7(64, 1, 4) SPMM_BUCKET7(64, 2, 4) SPMM_BUCKET7(128, 1, 4)
SPMM_BUCKET7(128, 2, 4) SPMM_BUCKET7(128, 4, 4)
SPMM_WIDE7(64, 1, 8)   SPMM_WIDE7(64, 2, 8)   SPMM_WIDE7(128, 2, 8)
SPMM_BUCKET7(64, 1, 8) SPMM_BUCKET7(64, 2, 8) SPMM_BUCKET7(128, 2, 8)
#undef SPMM_WIDE7
#undef SPMM_BUCKET7

// Stable counting sort of the rows of one W-row window into five length
// classes: empty, 1-8, 9-32, 33-256, more than 256 entries. Only the row-number
// map is written: the CSR arrays stay in place and every output row keeps its
// index. Rows of the last window beyond m take no place. One CTA per window.
template<int W>
__device__ __forceinline__ void bucket_map_body(const int* __restrict__ ptr,
                                                int* __restrict__ order, int m) {
    constexpr int NW = W/32, C = 5;
    __shared__ int count[C][NW], base[C][NW];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const I row = I(blockIdx.x)*W + t;
    const int len = row < m ? ptr[row+1] - ptr[row] : 0;
    const int cls = len == 0 ? 0 : len <= 8 ? 1 : len <= 32 ? 2 : len <= 256 ? 3 : 4;
    #pragma unroll
    for (int i = t; i < C*NW; i += blockDim.x) count[i/NW][i%NW] = 0;
    __syncthreads();
    if (row < m) atomicAdd(&count[cls][warp], 1);
    __syncthreads();
    if (t == 0) {
        int running = 0;
        for (int c = 0; c < C; ++c)
            for (int w = 0; w < NW; ++w) { base[c][w] = running; running += count[c][w]; }
    }
    __syncthreads();
    // The stable rank inside the warp: same class (31 for a row beyond m,
    // which matches nothing) and a smaller lane index.
    const unsigned same = __match_any_sync(0xffffffffu, row < m ? cls : 31);
    if (row < m)
        order[I(blockIdx.x)*W + base[cls][warp] + __popc(same & ((1u << lane) - 1u))] = int(row);
}

#define SPMM_MAP7(W) extern "C" __global__ void bucket7_map_##W(const int* ptr, int* order, int m) { bucket_map_body<W>(ptr, order, m); }
SPMM_MAP7(128)  SPMM_MAP7(512)
#undef SPMM_MAP7

// Rows per block of the scan. Every kernel of the task build is launched
// with exactly this many threads.
#define SPMM_RPB 256

// Per-row task counts and their block-local inclusive prefix. A row of more
// than LIMIT entries yields ceil(len/SEG) segment tasks, or one whole-row task
// when split is zero (the single-CTA control). A row of 257..LIMIT entries
// yields one medium task. useg and mseg hold the block-local inclusive sums,
// bu and bm the block totals.
extern "C" __global__ void split7_count(const int* __restrict__ ptr, int* __restrict__ ucnt,
                                        int* __restrict__ mcnt, int* __restrict__ useg,
                                        int* __restrict__ mseg, int* __restrict__ bu,
                                        int* __restrict__ bm, int m, int limit, int seg,
                                        int split) {
    __shared__ int su[SPMM_RPB], sm[SPMM_RPB];
    const int t = threadIdx.x;
    const I r = I(blockIdx.x)*SPMM_RPB + t;
    int u = 0, med = 0;
    if (r < m) {
        const int len = ptr[r+1] - ptr[r];
        if (len > limit) u = split ? (len + seg - 1)/seg : 1;
        else if (len > 256) med = 1;
        ucnt[r] = u; mcnt[r] = med;
    }
    su[t] = u; sm[t] = med;
    __syncthreads();
    for (int d = 1; d < SPMM_RPB; d <<= 1) {
        int x = 0, y = 0;
        if (t >= d) { x = su[t-d]; y = sm[t-d]; }
        __syncthreads();
        su[t] += x; sm[t] += y;
        __syncthreads();
    }
    if (r < m) { useg[r] = su[t]; mseg[r] = sm[t]; }
    if (t == SPMM_RPB - 1) { bu[blockIdx.x] = su[t]; bm[blockIdx.x] = sm[t]; }
}

// Exclusive prefix of the block totals, in place, one CTA.
extern "C" __global__ void split7_offsets(int* __restrict__ bu, int* __restrict__ bm, int nb) {
    __shared__ int su[SPMM_RPB], sm[SPMM_RPB];
    const int t = threadIdx.x;
    int cu = 0, cm = 0;
    for (int b = 0; b < nb; b += SPMM_RPB) {
        const int i = b + t;
        const int u = i < nb ? bu[i] : 0, med = i < nb ? bm[i] : 0;
        su[t] = u; sm[t] = med;
        __syncthreads();
        for (int d = 1; d < SPMM_RPB; d <<= 1) {
            int x = 0, y = 0;
            if (t >= d) { x = su[t-d]; y = sm[t-d]; }
            __syncthreads();
            su[t] += x; sm[t] += y;
            __syncthreads();
        }
        if (i < nb) { bu[i] = su[t] - u + cu; bm[i] = sm[t] - med + cm; }
        const int last = (nb - b < SPMM_RPB ? nb - b : SPMM_RPB) - 1;
        cu += su[last]; cm += sm[last];
        __syncthreads();
    }
}

// Descriptors after the two prefix sums: task t < U is ultra segment t, task
// U + i is the i-th medium row and U the number of segments. Record [row,
// first, end, first segment of the row, or -1 for an unsplit task]. total is
// [U + M, U]. Offsets and bounds are computed in 64 bits.
extern "C" __global__ void split7_build(const int* __restrict__ ptr, const int* __restrict__ ucnt,
                                        const int* __restrict__ mcnt, const int* __restrict__ useg,
                                        const int* __restrict__ mseg, const int* __restrict__ bu,
                                        const int* __restrict__ bm, int* __restrict__ desc,
                                        int* __restrict__ total, int m, int limit, int seg,
                                        int split) {
    const I last = m - 1, lb = last/SPMM_RPB;
    const int U = useg[last] + bu[lb], M = mseg[last] + bm[lb];
    for (I r = tid(); r < m; r += I(gridDim.x)*blockDim.x) {
        const int len = ptr[r+1] - ptr[r];
        if (len > limit) {
            const int first = useg[r] + bu[r/SPMM_RPB] - ucnt[r];
            for (int j = 0; j < ucnt[r]; ++j) {
                const I start = I(ptr[r]) + (split ? I(j)*seg : 0);
                const I stop = I(ptr[r+1]);
                const I end = split ? (start + seg < stop ? start + seg : stop) : stop;
                int* d = desc + 4*I(first + j);
                d[0] = int(r); d[1] = int(start); d[2] = int(end);
                d[3] = split ? first : -1;
            }
        } else if (len > 256) {
            int* d = desc + 4*I(U + mseg[r] + bm[r/SPMM_RPB] - 1);
            d[0] = int(r); d[1] = ptr[r]; d[2] = ptr[r+1]; d[3] = -1;
        }
    }
    if (tid() == 0) { total[0] = U + M; total[1] = U; }
}

// The first task_blocks blocks loop over (task, column tile) items with the
// tail_cta arithmetic over the task range: a medium row writes its output, an
// ultra segment writes its private partial sums at [segment][tile][column].
// The other blocks run the rows of at most 256 entries with the unchanged
// Compact pair mapping. Every output is written once; nothing is atomic.
template<int LIMIT, int SEG, int WPB>
__device__ __forceinline__ void split7_body(const int* __restrict__ ptr,
                                            const int* __restrict__ idx,
                                            const float* __restrict__ val,
                                            const float* __restrict__ b,
                                            float* __restrict__ c,
                                            const int* __restrict__ desc,
                                            const int* __restrict__ total,
                                            float* __restrict__ partial, int m, int k,
                                            int short_blocks, int task_blocks) {
    __shared__ float part[WPB][32];
    if (I(blockIdx.x) < I(task_blocks)) {
        const I tiles = (I(k)+31)>>5;
        const int W = k < 32 ? k : 32;
        const int t = threadIdx.x, lane = t & 31;
        const int groups = 32/W, stride = groups*WPB, u = lane/W + groups*(t>>5);
        const I items = I(total[0])*tiles;
        for (I item = I(blockIdx.x); item < items; item += task_blocks) {
            const int* d = desc + 4*(item/tiles);
            const I row = d[0], first = d[1], end = d[2];
            const I tile = item - (item/tiles)*tiles;
            const I col = tile*32 + lane%W;
            const bool live = lane < groups*W && col < k;
            float a = 0.f, dd = 0.f, e = 0.f, f = 0.f;
            if (live) {
                I p = first + u;
                for (; p + 3*stride < end; p += 4*stride) {
                    const float x0 = b[I(idx[p])*k+col], x1 = b[I(idx[p+stride])*k+col];
                    const float x2 = b[I(idx[p+2*stride])*k+col], x3 = b[I(idx[p+3*stride])*k+col];
                    a += val[p]*x0; dd += val[p+stride]*x1; e += val[p+2*stride]*x2; f += val[p+3*stride]*x3;
                }
                for (; p < end; p += stride) a += val[p]*b[I(idx[p])*k+col];
            }
            float acc = (a+dd)+(e+f);
            for (int delta = W; delta < 32; delta <<= 1) {
                const float other = __shfl_down_sync(0xffffffffu, acc, delta);
                if (lane + delta < 32) acc += other;
            }
            if (lane < W) part[t>>5][lane] = acc;
            __syncthreads();
            if (t < W) {
                float s = 0.f;
                #pragma unroll
                for (int w = 0; w < WPB; w += 2) s += part[w][t] + part[w+1][t];
                if (d[3] >= 0) partial[item*32 + t] = s;
                else if (tile*32 + t < k) c[row*k + tile*32 + t] = s;
            }
            __syncthreads();
        }
        return;
    }
    const I base = I(task_blocks)*I(blockDim.x);
    if (k == 1) {
        const I row = tid() - base;
        if (row >= m || ptr[row+1]-ptr[row] > 256) return;
        float s = 0.f;
        #pragma unroll 4
        for (I p = ptr[row]; p < ptr[row+1]; ++p) s += val[p]*b[idx[p]];
        c[row] = s;
        return;
    }
    compact_body<false, 256>(ptr, idx, val, b, c, m, k, nullptr, base);
}

// One warp per (segment, column tile) item up to total[1]. The first segment
// of an ultra row sums the private partials of all its segments in segment
// order and writes the row tile. The single-CTA control has no partials.
template<int SEG>
__device__ __forceinline__ void split7_reduce_body(const int* __restrict__ ptr,
                                                   const int* __restrict__ desc,
                                                   const int* __restrict__ total,
                                                   const float* __restrict__ partial,
                                                   float* __restrict__ c, int k) {
    const int lane = threadIdx.x & 31;
    const I warp = tid() >> 5, warps = I(gridDim.x)*(blockDim.x >> 5);
    const I tiles = (I(k)+31)>>5;
    const I items = I(total[1])*tiles;
    for (I item = warp; item < items; item += warps) {
        const int* d = desc + 4*(item/tiles);
        if (d[3] < 0) continue;
        const I row = d[0];
        const I tile = item - (item/tiles)*tiles;
        const int n = (ptr[row+1] - ptr[row] + SEG - 1)/SEG;
        if (tile*32 + lane < k) {
            float s = 0.f;
            for (int j = 0; j < n; ++j)
                s += partial[(I(d[3] + j)*tiles + tile)*32 + lane];
            c[row*k + tile*32 + lane] = s;
        }
    }
}

#define SPMM_MAIN7(L, S, W) extern "C" __global__ void split7_main_##L##_##S##_##W(const int* ptr, const int* idx, const float* val, const float* b, float* c, const int* desc, const int* total, float* partial, int m, int k, int short_blocks, int task_blocks) { split7_body<L, S, W>(ptr, idx, val, b, c, desc, total, partial, m, k, short_blocks, task_blocks); }
#define SPMM_REDUCE7(S) extern "C" __global__ void split7_reduce_##S(const int* ptr, const int* desc, const int* total, const float* partial, float* c, int k) { split7_reduce_body<S>(ptr, desc, total, partial, c, k); }
// Development sweep: limit 1024/4096 by segment 256/512, eight warps per CTA.
SPMM_MAIN7(1024, 256, 8)  SPMM_MAIN7(1024, 512, 8)  SPMM_MAIN7(4096, 256, 8)  SPMM_MAIN7(4096, 512, 8)
SPMM_REDUCE7(256)  SPMM_REDUCE7(512)
#undef SPMM_MAIN7
#undef SPMM_REDUCE7
#undef SPMM_RPB
#endif
