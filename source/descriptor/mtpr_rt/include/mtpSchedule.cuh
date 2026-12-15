/*
    Copyright 2026 Hanyu Liu

    SPDX-License-Identifier: LGPL-3.0-only

    This file is part of AI2Pot.

    AI2Pot is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as
    published by the Free Software Foundation, version 3 of the License.

    AI2Pot is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
    GNU Lesser General Public License for more details.

    You should have received a copy of the GNU Lesser General Public
    License along with AI2Pot. If not, see <https://www.gnu.org/licenses/>.
*/

#pragma once
#include "mtpPolynomial.cuh"

namespace ai2pot::mtp_schedule {

constexpr int RT_SCHEDULE_EXTRA = 2;
constexpr int RT_SCHEDULE_PASSES = 8;
constexpr int COMPACT = 1;
constexpr int ORDERED = 2;

// Shared MTP/NNMTP product schedule
//    layout (int32):
//      [0] max_degree, [1] flags (compact edges and canonical basis),
//      deg (M)  forward offsets (M+1)  [align16] forward packed entries (4T)
//      forward cursors (M)  backward offsets (M+1)  [align16] backward packed
//      entries (8T)  backward cursors (M)
//    Compact mode uses the first 2T words of forward entries for int2
//    records in both directions. CSR fallback uses the full workspace.
//    Forward entry: (a, b, c, 0)  => mom[d] += c * mom[a] * mom[b]
//    Backward entry: (d, c, other, 0) => dmom[target] += dmom[d] * c * mom[other]
static __device__
void rt_scan_offsets_rt(int* off,
                        int num,
                        int* s_chunk)
{
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int chunk = (num + bdim - 1) / bdim;
    const int start = tid * chunk;
    const int end = min(start + chunk, num);

    int run = 0;
    for (int i=start; i<end; i++) {
        int tmp = off[i];
        off[i] = run;
        run += tmp;
    }
    s_chunk[tid] = run;
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        for (int i=0; i<bdim; i++) {
            int tmp = s_chunk[i];
            s_chunk[i] = acc;
            acc += tmp;
        }
        s_chunk[bdim] = acc;
    }
    __syncthreads();

    int base = s_chunk[tid];
    for (int i=start; i<end; i++)
        off[i] += base;

    if (tid == 0)
        off[num] = s_chunk[bdim];
    __syncthreads();
}


// Three ten-bit indices fit in one word. The coefficient retains all 32
// bits. Keep the original gather schedule for small models and doubles.
static __device__ __forceinline__
int2 rt_edge(int lhs, int rhs, int dst, int coeff)
{
    return make_int2(lhs | (rhs << 10) | (dst << 20), coeff);
}

template<int MaxDegree>
__global__
void build_schedule_rt_kernel(
    bool compact,
    int alpha_moments_count,
    int alpha_index_basic_count,
    int alpha_index_times_count,
    const int (*alpha_index_basic)[4],
    const int (*alpha_index_times)[4],
    int* schedule)
{
    extern __shared__ int smem_prep[];
    int* s_deg = smem_prep;
    int* s_chunk = s_deg + alpha_moments_count;

    int p = RT_SCHEDULE_EXTRA;
    int* deg = schedule + p;
    p += alpha_moments_count;
    int* fwd_off = schedule + p;
    p += alpha_moments_count + 1;
    p = (p + 3) & ~3;
    int4* fwd_packed = (int4*)(schedule + p);
    p += 4 * alpha_index_times_count;
    int* fwd_cur = schedule + p;
    p += alpha_moments_count;
    int* bwd_off = schedule + p;
    p += alpha_moments_count + 1;
    p = (p + 3) & ~3;
    int4* bwd_packed = (int4*)(schedule + p);
    p += 8 * alpha_index_times_count;
    int* bwd_cur = schedule + p;
    p += alpha_moments_count;

    const int tid = threadIdx.x;
    const int bdim = blockDim.x;

    for (int i=tid; i<alpha_moments_count; i+=bdim) {
        s_deg[i] = (i < alpha_index_basic_count) ? 1 : 0;
        fwd_off[i] = 0;
        bwd_off[i] = 0;
    }
    if (tid == 0) {
        fwd_off[alpha_moments_count] = 0;
        bwd_off[alpha_moments_count] = 0;
    }
    __syncthreads();

    for (int pass=0; pass<RT_SCHEDULE_PASSES; pass++) {
        for (int t=tid; t<alpha_index_times_count; t+=bdim) {
            int a = alpha_index_times[t][0];
            int b = alpha_index_times[t][1];
            int d = alpha_index_times[t][3];
            // Several product terms can establish the same degree.
            // Other warps may already consume it within this pass.
            const int da = atomicAdd(s_deg+a, 0);
            const int db = atomicAdd(s_deg+b, 0);
            if (da && db)
                atomicCAS(s_deg+d, 0, da+db);
        }
        __syncthreads();
    }

    __shared__ int s_max_deg;
    if (tid == 0) {
        s_max_deg = 1;
    }
    __syncthreads();

    for (int i=tid; i<alpha_moments_count; i+=bdim) {
        int tmp_deg = s_deg[i] > 0 ? s_deg[i] : 1;
        atomicMax(&s_max_deg, tmp_deg);
        deg[i] = tmp_deg;
    }
    __syncthreads();

    if (compact) {
        // Group by result degree. Read these same edges backwards for
        // both contributions to the reverse chain.
        for (int t=tid; t<alpha_index_times_count; t+=bdim) {
            atomicAdd(fwd_off + deg[alpha_index_times[t][3]]-1, 1);
        }
        __syncthreads();
        rt_scan_offsets_rt(fwd_off, s_max_deg, s_chunk);
        for (int i=tid; i<s_max_deg; i+=bdim) {
            fwd_cur[i] = fwd_off[i];
        }
        __syncthreads();
        // Interleave distant portions of the model's edge list so
        // adjacent lanes are less likely to update the same moment.
        const int chunk = (alpha_index_times_count + bdim - 1) / bdim;
        for (int t=tid*chunk; t<min((tid+1)*chunk, alpha_index_times_count); ++t) {
            const int* row = alpha_index_times[t];
            const int4 e = make_int4(row[0], row[1], row[2], row[3]);
            ((int2*)fwd_packed)[atomicAdd(fwd_cur + deg[e.w]-1, 1)] = rt_edge(e.x, e.y, e.w, e.z);
        }
        __syncthreads();
    } else {
        // CSR counts
        for (int t=tid; t<alpha_index_times_count; t+=bdim) {
            int a = alpha_index_times[t][0];
            int b = alpha_index_times[t][1];
            int d = alpha_index_times[t][3];
            atomicAdd(&fwd_off[d], 1);
            atomicAdd(&bwd_off[a], 1);
            atomicAdd(&bwd_off[b], 1);
        }
        __syncthreads();

        rt_scan_offsets_rt(fwd_off, alpha_moments_count, s_chunk);
        rt_scan_offsets_rt(bwd_off, alpha_moments_count, s_chunk);

        // Forward scatter: packed (a, b, c)
        for (int i=tid; i<alpha_moments_count; i+=bdim)
            fwd_cur[i] = fwd_off[i];
        __syncthreads();
        for (int t=tid; t<alpha_index_times_count; t+=bdim) {
            int a = alpha_index_times[t][0];
            int b = alpha_index_times[t][1];
            int c = alpha_index_times[t][2];
            int d = alpha_index_times[t][3];
            int pos = atomicAdd(&fwd_cur[d], 1);
            fwd_packed[pos] = make_int4(a, b, c, 0);
        }
        __syncthreads();

        // Backward scatter: packed (d, c, other)
        for (int i=tid; i<alpha_moments_count; i+=bdim)
            bwd_cur[i] = bwd_off[i];
        __syncthreads();
        for (int t=tid; t<alpha_index_times_count; t+=bdim) {
            int a = alpha_index_times[t][0];
            int b = alpha_index_times[t][1];
            int c = alpha_index_times[t][2];
            int d = alpha_index_times[t][3];
            int pos_a = atomicAdd(&bwd_cur[a], 1);
            bwd_packed[pos_a] = make_int4(d, c, b, 0);
            int pos_b = atomicAdd(&bwd_cur[b], 1);
            bwd_packed[pos_b] = make_int4(d, c, a, 0);
        }
        __syncthreads();
    }
    const bool ordered = mtp_polynomial::canonical<MaxDegree>(alpha_index_basic_count, alpha_index_basic);
    if (tid == 0) {
        schedule[0] = s_max_deg;
        schedule[1] = (compact ? COMPACT : 0) | (ordered ? ORDERED : 0);
    }
}


// Forward and reverse visit the same levels in opposite order. Each
// barrier publishes a whole degree before its dependents can read it.
template<bool Reverse, typename CoordType>
__device__ __forceinline__ void apply(const int* schedule, int alpha_moments_count,
                                      int alpha_index_times_count, CoordType* s_mom,
                                      CoordType* s_dmom)
{
    const int tid = threadIdx.x, bdim = blockDim.x;
    const bool compact = schedule[1] & COMPACT;
    const int max_deg = schedule[0];
    const int* d_deg = schedule + RT_SCHEDULE_EXTRA;
    const int* fwd_off = d_deg + alpha_moments_count;
    int fwd_packed_pos = RT_SCHEDULE_EXTRA + alpha_moments_count
                         + alpha_moments_count + 1;
    fwd_packed_pos = (fwd_packed_pos + 3) & ~3;
    const int4* fwd_packed = (const int4*)(schedule + fwd_packed_pos);
    const int* fwd_cur = schedule + fwd_packed_pos + 4 * alpha_index_times_count;
    const int* bwd_off = fwd_cur + alpha_moments_count;
    int bwd_packed_pos = (int)(bwd_off - schedule) + alpha_moments_count + 1;
    bwd_packed_pos = (bwd_packed_pos + 3) & ~3;
    const int4* bwd_packed = (const int4*)(schedule + bwd_packed_pos);
    if (compact) {
        for (int step=2; step<=max_deg; ++step) {
            const int level = Reverse ? max_deg + 2 - step : step;
            const int stop = fwd_off[level];
            for (int j=fwd_off[level-1]+tid; j<stop; j+=bdim) {
                const int2 v = __ldg(((const int2*)fwd_packed)+j);
                const int a = v.x & 1023, b = (v.x >> 10) & 1023, d = v.x >> 20;
                if constexpr (Reverse) {
                    // Both operands have lower degree than d. Include both
                    // contributions even for a square (a == b).
                    const CoordType seed = s_dmom[d] * (CoordType)v.y;
                    atomicAdd(&s_dmom[a], seed * s_mom[b]);
                    atomicAdd(&s_dmom[b], seed * s_mom[a]);
                } else {
                    atomicAdd(&s_mom[d], s_mom[a] * (CoordType)v.y * s_mom[b]);
                }
            }
            __syncthreads();
        }
    } else if constexpr (Reverse) {
        for (int level=max_deg; level>=1; level--) {
            for (int m=tid; m<alpha_moments_count; m+=bdim) {
                if (d_deg[m] != level)
                    continue;
                CoordType val = s_dmom[m];
                const int jstart = bwd_off[m];
                const int jend = bwd_off[m+1];
                int j = jstart;
                for (; j+1<jend; j+=2) {
                    const int4 e0 = __ldg(&bwd_packed[j]);
                    const int4 e1 = __ldg(&bwd_packed[j+1]);
                    val += s_dmom[e0.x] * (CoordType)e0.y * s_mom[e0.z]
                           + s_dmom[e1.x] * (CoordType)e1.y * s_mom[e1.z];
                }
                if (j < jend) {
                    const int4 e0 = __ldg(&bwd_packed[j]);
                    val += s_dmom[e0.x] * (CoordType)e0.y * s_mom[e0.z];
                }
                s_dmom[m] = val;
            }
            __syncthreads();
        }
    } else {
        for (int level=2; level<=max_deg; level++) {
            for (int m=tid; m<alpha_moments_count; m+=bdim) {
                if (d_deg[m] != level)
                    continue;
                CoordType val = (CoordType)0.0;
                const int jstart = fwd_off[m];
                const int jend = fwd_off[m+1];
                int j = jstart;
                for (; j+1<jend; j+=2) {
                    const int4 e0 = __ldg(&fwd_packed[j]);
                    const int4 e1 = __ldg(&fwd_packed[j+1]);
                    val += (CoordType)e0.z * s_mom[e0.x] * s_mom[e0.y]
                           + (CoordType)e1.z * s_mom[e1.x] * s_mom[e1.y];
                }
                if (j < jend) {
                    const int4 e0 = __ldg(&fwd_packed[j]);
                    val += (CoordType)e0.z * s_mom[e0.x] * s_mom[e0.y];
                }
                s_mom[m] = val;
            }
            __syncthreads();
        }
    }
}

} // namespace ai2pot::mtp_schedule
