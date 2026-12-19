#pragma once

#include "cluster.h"
#include "dataflow_comm.h"

namespace tl {

// One ITER per CTA, then each CTA owns a disjoint set of output rows.
// The cross-cluster mailbox has one release flag per row, allowing different
// group sizes. Side 0 is local, 1 publishes one summary, and N >= 2
// consumes N - 1 consecutive summaries in logical cluster order.
struct SoftmaxRowShard {
  uint16_t first_cta, rank, count, row_begin, rows, side, mailbox, task;
};
static_assert(sizeof(SoftmaxRowShard) == 16);

struct alignas(16) SoftmaxMailbox {
  float maximum[32], sum[32];
  half values[32][512];
};
static_assert(sizeof(SoftmaxMailbox) == 33024);

// The disjoint inbox can receive data before its owner has finished ITER.
// Publish the receive barrier at entry and overlap cluster startup with ITER.
TL_DEVICE void softmax_scatter_init(SoftmaxRowShard self, uint64_t &ready) {
  if (threadIdx.x == 0) {
    mbarrier_init(ready, 1);
    mbarrier_arrive_expect_tx(ready, (self.count - 1) * (256 + 1024 * self.rows));
    fence_barrier_init();
  }
  // Only the receive barriers need publishing here. The init fence above
  // provides that ordering before any peer can return from cluster_wait().
  asm volatile("" ::: "memory");
  cluster_arrive_relaxed();
  asm volatile("" ::: "memory");
}

template <bool Async>
TL_DEVICE void softmax_store_peer(uint4 *dst, int rank, uint4 value,
                                  uint64_t *ready) {
  const auto addr = set_block_rank(smem_ptr_to_uint(dst), rank);
  if constexpr (Async) {
    const auto bar = set_block_rank(smem_ptr_to_uint(ready), rank);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
                 "[%0], {%1,%2,%3,%4}, [%5];"
                 :
                 : "r"(addr), "r"(value.x), "r"(value.y), "r"(value.z),
                   "r"(value.w), "r"(bar)
                 : "memory");
  } else {
    asm volatile("st.shared::cluster.v4.b32 [%0], {%1,%2,%3,%4};"
                 :
                 : "r"(addr), "r"(value.x), "r"(value.y), "r"(value.z),
                   "r"(value.w)
                 : "memory");
  }
}

// A request wholly owned by one CTA already has all of its rows locally.
template <bool RowSwizzle>
TL_DEVICE void softmax_store_local(const uint8_t *partial, half *output) {
  const int tid = threadIdx.x;
  const auto *sum = reinterpret_cast<const float *>(partial + 128);
  const auto *values = reinterpret_cast<const half *>(partial + 256);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int row = (i % 4) * 8 + (tid >> 5);
    int column = (i / 4) * 256 + (tid & 31) * 8;
    const int src = (tid * 8) ^ (RowSwizzle ? (row & 7) * 8 : 0);
    uint4 data = *reinterpret_cast<const uint4 *>(values + i * 2048 + src);
    float inv = __fdividef(1.f, sum[row]);
    auto *v = reinterpret_cast<half *>(&data);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = __float2half(__half2float(v[j]) * inv);
    *reinterpret_cast<uint4 *>(output + row * 512 + column) = data;
  }
}

template <int ClusterSize, bool RowSwizzle, bool Async = false>
TL_DEVICE void softmax_reduce_scatter(
    const SoftmaxRowShard *shards, unsigned cta, const uint8_t *partial,
    uint8_t *inbox, void *global_base, uint32_t *flags,
    half *output, uint64_t *ready = nullptr) {
  const auto self = shards[cta];
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int stride = 256 + 1024 * self.rows;

  if constexpr (Async) {
    cluster_wait();
    asm volatile("" ::: "memory");
  } else {
    // Reuse the retired ITER scratch only after all peers have finished.
    cluster_sync();
  }
  const bool local = self.count == 1 && self.side == 0;
  if (Async ? self.count > 1 : !local) {
    const auto *src = reinterpret_cast<const uint4 *>(partial);
    auto *dst = reinterpret_cast<uint4 *>(inbox);
    // Each peer receives 16 vectors of statistics, then two sets of
    // 32 vectors per row. Preserve the producer's in-row swizzle.
    // In the async path each receiver omits itself from the sender list.
    if (tid < self.count * 16 && (!Async || tid / 16 != self.rank)) {
      const int peer = self.first_cta + tid / 16;
      const int slot = self.rank - int(Async && peer < cta);
      const int base = slot * (16 + 64 * shards[peer].rows);
      softmax_store_peer<Async>(dst + base + tid % 16, peer % ClusterSize,
                                src[tid % 16], ready);
    }
#pragma unroll
    for (int i = 0; i < (Async ? 4 : 8); ++i) {
      const int line = Async ? warp + i * 8 : warp * 8 + i;
      const int row = line % 32;
      // Invert floor(32 * rank / count) even for uneven groups.
      const int peer = self.first_cta + ((row + 1) * self.count - 1) / 32;
      if (Async && peer == cta)
        continue;
      const auto owner = shards[peer];
      const int slot = self.rank - int(Async && peer < cta);
      const int base = slot * (16 + 64 * owner.rows);
      const int pos = (line / 32) * owner.rows + row - owner.row_begin;
      auto *target = dst + base + 16 + pos * 32 + lane;
      const auto *source = src + 16 + line * 32 + lane;
      if constexpr (Async) {
        // The two halves of a row have the same owner. Load both before
        // issuing either transfer and reuse the peer and slot calculation.
        const uint4 left = source[0], right = source[32 * 32];
        softmax_store_peer<true>(target, peer % ClusterSize, left, ready);
        softmax_store_peer<true>(target + owner.rows * 32, peer % ClusterSize,
                                 right, ready);
      } else {
        softmax_store_peer<false>(target, peer % ClusterSize, *source, ready);
      }
    }
    if constexpr (Async) {
      // Every reader acquires the completed transfers directly. No other
      // request in this cluster participates in the wait.
      mbarrier_wait(*ready, 0);
      asm volatile("" ::: "memory");
    }
  }
  if constexpr (!Async)
    cluster_sync();
  if (local) {
    softmax_store_local<RowSwizzle>(partial, output);
    return;
  }

  auto *mailbox = static_cast<SoftmaxMailbox *>(global_base) + self.mailbox;
  uint32_t *row_ready = flags + self.mailbox * 32;
  for (int item = warp; item < self.rows * 2; item += 8) {
    const int row = self.row_begin + item / 2;
    const int column = (item % 2) * 256 + lane * 8;
    const int src = (lane * 8) ^ (RowSwizzle ? (row & 7) * 8 : 0);
    const int offset = ((item % 2) * self.rows + item / 2) * 256 + src;

    // All lanes process the same row. Shared loads of its statistics are
    // broadcasts. Gather the vectors while finding the maximum, then apply
    // the weights without any lane-to-lane reduction on the critical path.
    float maxima[ClusterSize], sums[ClusterSize];
    uint4 values[ClusterSize];
    float high = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < ClusterSize; ++i) {
      if (i < self.count) {
        const bool own = Async && i == self.rank;
        const int slot = i - int(Async && i > self.rank);
        const uint8_t *entry = own ? partial : inbox + slot * stride;
        const auto *meta = reinterpret_cast<const float *>(entry);
        maxima[i] = meta[row];
        sums[i] = meta[row + 32];
        const auto *data = reinterpret_cast<const half *>(entry + 256);
        const int index = own ? ((item % 2) * 32 + row) * 256 + src : offset;
        values[i] = *reinterpret_cast<const uint4 *>(data + index);
        high = fmaxf(high, maxima[i]);
      }
    }
    float sum = 0.f, acc[8] = {};
#pragma unroll
    for (int i = 0; i < ClusterSize; ++i) {
      if (i < self.count) {
        float w = exp2f(maxima[i] - high);
        sum += w * sums[i];
        const auto *v = reinterpret_cast<const half *>(&values[i]);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          acc[j] += w * __half2float(v[j]);
      }
    }

    // Each publisher runs independently. Merge in a deterministic order
    // and carry the new maximum into the next pairwise combination.
    for (int i = 0; i + 1 < self.side; ++i) {
      if (lane == 0)
        while (!dataflow_load_flag_acquire(row_ready + 32 * i, row)) {}
      __syncwarp();
      float other = mailbox[i].maximum[row];
      float merged = fmaxf(high, other);
      float a = exp2f(high - merged), b = exp2f(other - merged);
      high = merged;
      sum = a * sum + b * mailbox[i].sum[row];
      uint4 v = *reinterpret_cast<uint4 *>(&mailbox[i].values[row][column]);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        acc[j] = a * acc[j] + b * __half2float(reinterpret_cast<half *>(&v)[j]);
    }

    if (self.side == 1 && lane == 0 && item % 2 == 0) {
      mailbox->maximum[row] = high;
      mailbox->sum[row] = sum;
    }
    const float scale = self.side == 1 ? 1.f : __fdividef(1.f, sum);
    uint4 result;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      reinterpret_cast<half *>(&result)[j] = __float2half(acc[j] * scale);
    half *dest = self.side == 1 ? mailbox->values[row] : output + row * 512;
    *reinterpret_cast<uint4 *>(dest + column) = result;
  }
  if (self.side == 1) {
    __syncthreads();
    if (tid < self.rows)
      dataflow_store_flag_release(row_ready, self.row_begin + tid, 1);
  }
}

} // namespace tl
