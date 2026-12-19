"""Place independent softmax tasks and lower their final splits to a cluster reduce-scatter."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import accumulate, groupby
from math import ceil
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .handler_abi import DataflowHandlerABI
    from .launch import DataflowLaunchPackage
    from .runtime import PackedRuntimePlan
    from .wrapper import DataflowWrapperSpec


@lru_cache(maxsize=64)
def partition_single_wave(tiles: tuple[int, ...], ctas: int, width: int) -> tuple[tuple[tuple[int, int, int], ...], ...] | None:
    """Minimize the maximum tile count, then balance both sides of each transfer.

    The result is indexed by task. Entries are (CTA, first tile, past last
    tile), in logical order. Restrict the packing search to one small wave.
    """
    if not tiles or ctas <= 0 or width <= 0 or len(tiles) > 32 or min(tiles) <= 0 or sum(tiles) < ctas or ctas % width:
        return None
    lo, hi = ceil(sum(tiles) / ctas), max(tiles)
    while lo < hi:
        mid = (lo + hi) // 2
        if sum(ceil(t / mid) for t in tiles) > ctas:
            lo = mid + 1
        else:
            hi = mid
    counts = [ceil(t / lo) for t in tiles]
    capacity = (4 if width == 8 else 2) * width
    if max(counts) > capacity:
        return None
    # Allow a tile of headroom per remote publication without creating
    # another cluster boundary just to spend a spare CTA.
    while sum(counts) < ctas:
        eligible = [i for i, n in enumerate(counts) if n < min(tiles[i], capacity) and n % width]
        if not eligible:
            return None
        task = max(eligible, key=lambda i: (tiles[i] / counts[i] + (counts[i] - 1) // width, counts[i]))
        counts[task] += 1

    # For long requests, reserve full clusters at the end and pack just
    # the remainders. This keeps every task contiguous within each cluster.
    many = max(counts) > 2 * width
    sizes = [(n - 1) % width + 1 for n in counts] if many else counts
    order = sorted(range(len(tiles)), key=lambda i: -sizes[i])
    pairs = [i for i in order if sizes[i] > width]
    singles = [i for i in order if sizes[i] <= width]
    clusters = sum(sizes) // width
    if 2 * len(pairs) > clusters:
        return None

    # The rest of a packing depends only on the multiset of free sizes.
    # Revisiting permutations makes infeasible layouts very expensive.
    visited = set()

    def fit(index, free):
        if index == len(order):
            return ()
        key = index, tuple(sorted(free))
        if key in visited or len(visited) >= 4096:
            return None
        visited.add(key)
        if index < len(pairs):
            task = pairs[index]
            # A full eight-CTA receiver owns exactly four rows per CTA.
            # One iteration of its eight warps can finish all four rows,
            # including the mailbox merge. Wider clusters balance both sides.
            first = counts[task] - width if width == 8 else ceil(counts[task] / 2)
            for left in range(first, width + 1):
                right = counts[task] - left
                rest = fit(index + 1, free + (width - left, width - right))
                if rest is not None:
                    return ((2 * index, task, left), (2 * index + 1, task, right)) + rest
        else:
            task = singles[index - len(pairs)]
            free += (width,) * (clusters - len(free))
            tried = set()
            for cluster in sorted(range(clusters), key=free.__getitem__):
                if free[cluster] < sizes[task] or free[cluster] in tried:
                    continue
                tried.add(free[cluster])
                remaining = list(free)
                remaining[cluster] -= sizes[task]
                rest = fit(index + 1, tuple(remaining))
                if rest is not None:
                    return ((cluster, task, sizes[task]),) + rest
        return None

    groups = fit(0, ())
    if groups is None:
        return None
    if many:
        extra = [t for t, n in enumerate(counts) for _ in range((n - 1) // width)]
        groups += tuple((clusters + i, t, width) for i, t in enumerate(extra))
    # The second group of a pair must remain the receiver. Space the two
    # groups half a grid apart instead of concentrating pairs at the front.
    next_cta = list(range(0, ctas, width))
    if width == 8 and pairs:
        cut = ceil(clusters / 2)
        next_cta[::2], next_cta[1::2] = next_cta[:cut], next_cta[cut:]
    placement = [[] for _ in tiles]
    receivers = {t: size for _, t, size in groups}
    for cluster, task, size in groups:
        parts = placement[task]
        total, recv = tiles[task], receivers[task]
        send = counts[task] - recv
        # The publishers share a single prefix. Let the receiver process
        # one more tile when the minimax bound permits it.
        split = ceil(total * send / counts[task])
        if width == 8:
            split = max(send, total - recv * lo, round((total - recv) * send / counts[task]))
        start, length, workers = (0, split, send) if len(parts) < send else (split, total - split, recv)
        offset = len(parts) if len(parts) < send else 0
        for i in range(size):
            begin = start + ceil((offset + i) * length / workers)
            end = start + ceil((offset + i + 1) * length / workers)
            placement[task].append((next_cta[cluster], begin, end))
            next_cta[cluster] += 1
    return tuple(tuple(parts) for parts in placement)


@lru_cache(maxsize=64)
def partition_reduce_scatter(tiles: tuple[int, ...], ctas: int, width: int) -> tuple[tuple[tuple[int, int, int], ...], ...] | None:
    """Run whole requests locally before the single split request on each CTA.

    A group reserves enough CTAs for its longest request. Shorter requests
    can use the spare capacity without introducing another exchange or any
    live partial across iterations. The result uses the single-wave ABI.
    """
    if len(tiles) <= 32:
        return partition_single_wave(tiles, ctas, width)
    if width not in (2, 8) or ctas <= 0 or ctas % width or len(tiles) > 128 or min(tiles) <= 0 or sum(tiles) < ctas:
        return None

    # Allow for Q startup and local normalization in units of KV tiles.
    # Pairs leave less slack before the cross-cluster publication.
    local_cost = 3 if width == 2 else 2
    order = sorted(range(len(tiles)), key=lambda t: -tiles[t])
    # Limit planning work even for very long or badly skewed inputs.
    lower = ceil(sum(tiles) / ctas)
    for capacity in range(lower, lower + 32):
        counts = {}
        free = {}
        local = {}
        for t in order:
            cost = tiles[t] + local_cost
            owner = min((i for i in free if free[i] >= cost), key=free.get, default=None)
            if owner is None:
                counts[t] = ceil(tiles[t] / capacity)
                free[t] = counts[t] * capacity - tiles[t]
                local[t] = []
            else:
                free[owner] -= cost
                local[owner].append(t)
        if sum(counts.values()) <= ctas:
            break
    else:
        return None

    loads = {t: tiles[t] + sum(tiles[i] + local_cost for i in local[t]) for t in counts}
    for _ in range(ctas - sum(counts.values())):
        eligible = (t for t in counts if counts[t] < min(tiles[t], 4 * width))
        task = max(eligible, key=lambda t: loads[t] / counts[t], default=None)
        if task is None:
            return None
        counts[task] += 1
    if max(counts.values()) > 4 * width or len(counts) == ctas:
        return None

    # Fit each group into the smallest available cluster. If it must span
    # clusters, take the largest available contiguous fragment first.
    clusters = [[] for _ in range(ctas // width)]
    for t in sorted(counts, key=lambda t: -counts[t]):
        left = counts[t]
        while left:
            space, cluster = min(
                ((width - len(c), i) for i, c in enumerate(clusters) if len(c) < width),
                key=lambda p: (p[0] < left, -p[0] if p[0] < left else p[0]),
            )
            size = min(left, space)
            clusters[cluster].extend([t] * size)
            left -= size
    tasks = [t for cluster in clusters for t in cluster]
    shards = assign_row_shards(tasks, width)
    if not shards:
        return None

    placement = [[] for _ in tiles]
    for t, count in counts.items():
        workers = [i for i, task in enumerate(tasks) if task == t]
        # Leave a tile of headroom for each cross-cluster publisher.
        reserved = [int(shards[i].side == 1) for i in workers]
        for short in local[t]:
            j = reserved.index(min(reserved))
            placement[short].append((workers[j], 0, tiles[short]))
            reserved[j] += tiles[short] + local_cost

        # Equalize total load, leaving at least one tile per split. Clamp
        # heavily loaded workers first, then share the remainder by rank.
        remaining = tiles[t] + sum(reserved)
        lengths = [0] * count
        for k, j in enumerate(sorted(range(count), key=lambda j: -reserved[j])):
            lengths[j] = max(1, remaining // (count - k) - reserved[j])
            remaining -= reserved[j] + lengths[j]
        begin = 0
        for cta, length in zip(workers, lengths):
            placement[t].append((cta, begin, begin + length))
            begin += length
    return tuple(tuple(parts) for parts in placement)


@dataclass(frozen=True)
class RowShard:
    first_cta: int
    rank: int
    count: int
    row_begin: int
    rows: int
    side: int
    mailbox: int
    task: int


@dataclass(frozen=True)
class SoftmaxReduceScatter:
    iter_handler: int
    output_index: int
    inbox_offset: int
    shards: tuple[RowShard, ...]
    row_swizzle: bool
    async_exchange: bool = False
    iter_pcs: tuple[tuple[int, ...], ...] = ()

    @property
    def constant_bytes(self) -> int:
        indices = len(self.iter_pcs) + 1 + sum(map(len, self.iter_pcs)) if self.iter_pcs else 0
        return 16 * (len(self.shards) + ceil(indices / 4))

    @property
    def mailbox_count(self) -> int:
        return sum(s.side == 1 and s.rank == 0 for s in self.shards)

    def to_dict(self):
        return asdict(self)

    def declaration(self) -> str:
        records = ",\n".join(
            f"  {{{s.first_cta}, {s.rank}, {s.count}, {s.row_begin}, {s.rows}, {s.side}, {s.mailbox}, {s.task}}}" for s in self.shards
        )
        source = f"""#include <tl_templates/cuda/softmax_reduce_scatter.h>
__device__ __constant__ tl::SoftmaxRowShard dataflow_shards[] = {{
{records}
}};"""
        if self.iter_pcs:
            # One contiguous index table, with a leading offset per queue.
            offsets = accumulate(map(len, self.iter_pcs), initial=len(self.iter_pcs) + 1)
            indices = [*offsets, *(pc for queue in self.iter_pcs for pc in queue)]
            source += "\n__device__ __constant__ uint32_t dataflow_iter_pcs[] = {" + ",".join(map(str, indices)) + "};"
        return source


def assign_row_shards(tasks: list[int], cluster_size: int) -> tuple[RowShard, ...] | None:
    """Each contiguous cluster-local group owns all rows of its task.

    The final group merges one summary per preceding cluster. Its row
    partition can differ from each publisher's.
    """
    groups = {}
    for (cluster, task), ranks in groupby(range(len(tasks)), key=lambda i: (i // cluster_size, tasks[i])):
        spans = groups.setdefault(task, [])
        if len(spans) == 4 or (spans and spans[-1][0] // cluster_size == cluster):
            return None
        spans.append(tuple(ranks))
    shards = {}
    mailbox = 0
    for task, spans in groups.items():
        for index, ranks in enumerate(spans):
            count = len(ranks)
            publisher = index + 1 < len(spans)
            side = 0 if len(spans) == 1 else 1 if publisher else len(spans)
            slot = mailbox + index if publisher else mailbox
            for rank, cta in enumerate(ranks):
                begin = 32 * rank // count
                end = 32 * (rank + 1) // count
                shards[cta] = RowShard(ranks[0], rank, count, begin, end - begin, side, slot if side else 0, task)
        mailbox += len(spans) - 1
    return tuple(shards[i] for i in range(len(tasks)))


def plan_softmax_reduce_scatter(
    spec: DataflowWrapperSpec,
    packed: PackedRuntimePlan,
    abi: DataflowHandlerABI,
    launch: DataflowLaunchPackage,
    layouts: dict[str, str],
) -> SoftmaxReduceScatter | None:
    """Check the declared online-softmax layout and the physical reuse proof."""
    if (
        spec.queue_indexing != "cta_rank"
        or spec.cluster_size not in (2, 8, 16)
        or spec.launch_bound_threads != 256
        or spec.barrier_count == 0
        or not spec.primfunc_all_slots_scratch_backed
        or not spec.has_cluster_send_comms
        or spec.primfunc_scratch_offset < 8
        or spec.handoff_plan_arenas
    ):
        return None
    iters = [h for h in spec.handlers if h.operator_kind == "iter"]
    if len(iters) != 1:
        return None
    producer = iters[0]
    fields = abi.layouts_for_identity(producer.handler_identity)
    if [(f.name, f.dtype, f.shape, f.offset) for f in fields] != [
        ("m", "float32", (32,), 0),
        ("l", "float32", (32,), 128),
        ("o_left", "float16", (32, 256), 256),
        ("o_right", "float16", (32, 256), 16640),
    ]:
        return None
    values_layout = layouts.get("o_left")
    if (
        layouts.get("m") != "linear"
        or layouts.get("l") != "linear"
        or values_layout not in ("linear", "row_swizzle_128b")
        or layouts.get("o_right") != values_layout
    ):
        return None
    outputs = {
        i for h in spec.handlers if h.operator_kind == "finalize" for i in abi.tensor_indices_for_identity(h.handler_identity).values()
    }
    if len(outputs) != 1:
        return None
    output = abi.tensor_arg_plan.specs[outputs.pop()]
    if output.dtype != "float16" or output.shape is None or output.shape[1:] != (32, 512):
        return None

    queues = []
    occurrences = Counter()
    for offset, length in zip(packed.queue_offsets, packed.queue_lengths):
        queue = []
        for pc, inst in enumerate(packed.instructions[offset : offset + length]):
            if inst.handler_id != producer.handler_id:
                continue
            args = packed.args[inst.arg_offset // packed.arg_record_size]
            coords = packed.task_coords[args.task_coord_offset : args.task_coord_offset + args.task_coord_count]
            if tuple(coords) != (inst.task_id, 0) or args.input_slot_count or args.handoff_stage_count or inst.slot_id >= len(packed.slots):
                return None
            slot = packed.slots[inst.slot_id]
            if slot.shared_offset or slot.bytes != 33024:
                return None
            occurrences[inst.task_id] += 1
            queue.append((pc, inst.task_id))
        if not queue:
            return None
        queues.append(queue)
    if len(queues) > 65536 or set(occurrences) != set(range(output.shape[0])):
        return None
    packed_batch = len(occurrences) > 32
    iter_pcs = ()
    if packed_batch:
        if len(occurrences) > 128 or spec.cluster_size not in (2, 8):
            return None
        # The tree scheduler can interleave independent tasks. Only whole
        # requests may precede the exchange, so no live partial is overwritten.
        for queue in queues:
            queue.sort(key=lambda item: occurrences[item[1]] > 1)
            if any(occurrences[t] != 1 for _, t in queue[:-1]):
                return None
        iter_pcs = tuple(tuple(pc for pc, _ in q) for q in queues)
    elif len(queues) < 3 * len(occurrences) or any(len(q) != 1 or q[0][0] != 0 for q in queues):
        return None
    tasks = [q[-1][1] for q in queues]
    shards = assign_row_shards(tasks, spec.cluster_size)
    if not shards:
        return None
    # A disjoint inbox lets every sender start as soon as its ITER finishes,
    # even when the other CTAs all belong to the same request. The owner's
    # contribution stays in its partial, outside the inbox.
    remote_bytes = max((s.count - 1) * (256 + s.rows * 1024) for s in shards)
    inbox = spec.primfunc_scratch_offset + spec.cluster_inbox_offset
    async_exchange = (
        spec.cluster_size in (2, 8)
        and spec.cluster_inbox_offset >= 33024
        and 0 < remote_bytes <= spec.cluster_inbox_bytes
        and inbox + remote_bytes <= launch.shared_memory_bytes
    )
    if not async_exchange:
        # After a cluster rendezvous only the local partial is still live.
        inbox = spec.primfunc_scratch_offset + 33024
        if inbox + max(s.count * (256 + s.rows * 1024) for s in shards) > launch.shared_memory_bytes:
            return None
    scatter = SoftmaxReduceScatter(
        producer.handler_id, output.index, inbox, shards, values_layout == "row_swizzle_128b", async_exchange, iter_pcs
    )
    if scatter.mailbox_count and (not spec.has_hbm_comms or len(launch.global_staging_bytes) < 33024 * scatter.mailbox_count):
        return None
    if scatter.constant_bytes > spec.constant_plan_max_bytes:
        return None
    return scatter
