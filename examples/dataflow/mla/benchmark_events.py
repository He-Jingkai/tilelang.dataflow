"""Serial GPU graph timing with per-call L2 eviction outside CUDA events."""

from contextlib import AbstractContextManager

from tilelang.dataflow import executor

DEFAULT_CACHE_FLUSH_BYTES = 256 * 1024 * 1024


def checked(driver, result, operation):
    executor.check_cuda(driver, result[0], operation)
    return result[1:]


def make_read_cache_flush(cache_flush_bytes):
    import torch

    if cache_flush_bytes < 0:
        raise ValueError("cache_flush_bytes must be nonnegative")
    if not cache_flush_bytes:
        return lambda: None
    # Same dtype for input and output avoids a full-array conversion/write.
    cache = torch.empty((cache_flush_bytes + 3) // 4, device="cuda", dtype=torch.float32).uniform_()
    sink = torch.empty((), device="cuda", dtype=torch.float32)

    def flush():
        torch.sum(cache, dim=0, out=sink)

    return flush


def dataflow_callbacks(executable, stream):
    from cuda.bindings import driver

    cuda_stream = driver.CUstream(stream.cuda_stream)

    def reset():
        if executor.launch_package_needs_flag_reset(executable.launch_package):
            checked(
                driver,
                driver.cuMemsetD8Async(executable._ptrs["flags"], 0, len(executable.launch_package.flags_bytes), cuda_stream),
                "reset flags outside events",
            )

    def launch():
        executor.launch_wrapper(
            driver,
            executable._function,
            executable.launch_package,
            executable._ptrs,
            executor.launch_block_dim(executable.options),
            executable.topology,
            cuda_stream,
            executable.tma_descriptor_specs,
            executable.tma_descriptor_handles,
            synchronize=False,
        )

    return launch, reset


def serialize_and_audit(graph, samples, compute_kernels, cold_cache):
    from cuda.bindings import driver

    handle = driver.CUgraph(graph.raw_cuda_graph())
    _, count = checked(driver, driver.cuGraphGetNodes(handle), "graph node count")
    nodes, _ = checked(driver, driver.cuGraphGetNodes(handle, count), "graph nodes")
    *_, count = checked(driver, driver.cuGraphGetEdges(handle), "graph edge count")
    sources, targets, edges, _ = checked(driver, driver.cuGraphGetEdges(handle, count), "graph edges")
    outgoing, incoming = {}, {}
    replaced = 0
    for source, target, edge in zip(sources, targets, edges):
        if int(edge.type) == 1:
            checked(driver, driver.cuGraphRemoveDependencies(handle, [source], [target], [edge], 1), "remove PDL edge")
            checked(driver, driver.cuGraphAddDependencies(handle, [source], [target], None, 1), "add full dependency")
            replaced += 1
        elif int(edge.type) != 0:
            raise RuntimeError(f"Unsupported graph edge type: {edge.type}")
        if int(source) in outgoing or int(target) in incoming:
            raise RuntimeError("Benchmark graph must be a serial chain")
        outgoing[int(source)] = int(target)
        incoming[int(target)] = int(source)
    kinds = {int(node): checked(driver, driver.cuGraphNodeGetType(node), "node type")[0].name for node in nodes}
    roots = kinds.keys() - incoming.keys()
    if len(roots) != 1 or count != len(nodes) - 1:
        raise RuntimeError("Benchmark graph is not one serial chain")
    ordered = []
    node = next(iter(roots))
    while True:
        ordered.append(kinds[node])
        if node not in outgoing:
            break
        node = outgoing[node]
    positions = [i for i, kind in enumerate(ordered) if kind == "CU_GRAPH_NODE_TYPE_EVENT_RECORD"]
    if len(ordered) != len(nodes) or len(positions) != 2 * samples:
        raise RuntimeError("Incomplete graph or unexpected event count")
    previous_end = -1
    for start, end in zip(positions[::2], positions[1::2]):
        if ordered[start + 1 : end] != ["CU_GRAPH_NODE_TYPE_KERNEL"] * compute_kernels:
            raise RuntimeError("Unexpected kernels inside timed event span")
        eviction_count = ordered[previous_end + 1 : start].count("CU_GRAPH_NODE_TYPE_KERNEL")
        if eviction_count != int(cold_cache):
            raise RuntimeError("Cache eviction must precede every timed invocation")
        previous_end = end
    return {
        "serial_full_dependencies": True,
        "pdl_edges_replaced": replaced,
        "samples": samples,
        "compute_kernels_per_sample": compute_kernels,
    }


class SerialEventGraph(AbstractContextManager):
    """Capture the entire sample block, including untimed resets and eviction."""

    def __init__(self, launch, *, samples, stream, compute_kernels=1, reset=lambda: None, cache_flush_bytes=DEFAULT_CACHE_FLUSH_BYTES):
        import torch

        if samples <= 0:
            raise ValueError("samples must be positive")
        self.stream = stream
        self.graph = torch.cuda.CUDAGraph(keep_graph=True)
        self.events = [
            (torch.cuda.Event(enable_timing=True, external=True), torch.cuda.Event(enable_timing=True, external=True))
            for _ in range(samples)
        ]
        with torch.cuda.stream(stream):
            self.flush = make_read_cache_flush(cache_flush_bytes)
            reset()
            self.flush()
            launch()
            stream.synchronize()
            with torch.cuda.graph(self.graph, stream=stream):
                for start, end in self.events:
                    reset()
                    self.flush()
                    start.record(stream)
                    self.output = launch()
                    end.record(stream)
        self.audit = serialize_and_audit(self.graph, samples, compute_kernels, cache_flush_bytes > 0)
        self.graph.instantiate()

    def replay(self):
        import torch

        with torch.cuda.stream(self.stream):
            self.graph.replay()
        self.events[-1][1].synchronize()
        return [start.elapsed_time(end) * 1000 for start, end in self.events]

    def __exit__(self, *exc):
        self.stream.synchronize()
        self.graph.reset()


def profile_dataflow(compiled, tensor_args, *, warmup=3, repeat=20, cache_flush_bytes=DEFAULT_CACHE_FLUSH_BYTES):
    import torch
    from tilelang.dataflow.profiler import DataflowProfileResult

    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    with compiled.persistent_executable(**tensor_args).open() as executable:
        launch, reset = dataflow_callbacks(executable, stream)
        with SerialEventGraph(launch, reset=reset, samples=repeat, stream=stream, cache_flush_bytes=cache_flush_bytes) as graph:
            for _ in range(warmup):
                graph.replay()
            samples = graph.replay()
    return DataflowProfileResult(
        metric="pure_kernel_event_ms",
        samples_ms=tuple(x / 1000 for x in samples),
        warmup_iterations=warmup * repeat,
        repeat_iterations=repeat,
        setup_timings_ms={},
        last_timings_ms={},
    )
