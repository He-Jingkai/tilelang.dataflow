"""Compare eager, enqueue-ahead, and CUDA-graph event spans on identical inputs.

Both implementations retain their complete kernel span. The enqueue-ahead
gate is outside the events; its query proves submission finished before the
GPU reached the start event. Graph timing events are nodes inside each graph.
This diagnostic retains eager submission modes; use benchmark_flashmla for the
serial cold-L2 comparison. Graph mode uses full dependencies (no PDL).
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

from examples.dataflow.mla import benchmark as bench
from examples.dataflow.mla.benchmark_flashmla import check_output, command_output, gpu_status, positive_int, reference_output
from tilelang.dataflow import DataflowSchedulerConfig, executor


def queued_event_span_us(driver, stream, launch, wait):
    """Return (span, submission_proven); retain an unproven sample, never drop it."""
    events = []
    try:
        for name in ("gate", "start", "end"):
            status, event = driver.cuEventCreate(driver.CUevent_flags.CU_EVENT_DEFAULT)
            executor.check_cuda(driver, status, f"cuEventCreate({name})")
            events.append(event)
        gate, start, end = events
        wait()
        for event in (gate, start):
            executor.check_cuda(driver, driver.cuEventRecord(event, stream)[0], "cuEventRecord")
        launch()
        executor.check_cuda(driver, driver.cuEventRecord(end, stream)[0], "cuEventRecord(end)")
        status = driver.cuEventQuery(gate)[0]
        if status not in (driver.CUresult.CUDA_SUCCESS, driver.CUresult.CUDA_ERROR_NOT_READY):
            executor.check_cuda(driver, status, "cuEventQuery(gate)")
        submitted_before_start = status == driver.CUresult.CUDA_ERROR_NOT_READY
        executor.check_cuda(driver, driver.cuEventSynchronize(end)[0], "cuEventSynchronize(end)")
        status, elapsed = driver.cuEventElapsedTime(start, end)
        executor.check_cuda(driver, status, "cuEventElapsedTime")
        return float(elapsed) * 1000, submitted_before_start
    finally:
        for event in reversed(events):
            driver.cuEventDestroy(event)


def graph_node_counts(driver, graph):
    handle = driver.CUgraph(graph.raw_cuda_graph())
    status, _, count = driver.cuGraphGetNodes(handle)
    executor.check_cuda(driver, status, "cuGraphGetNodes(count)")
    status, nodes, _ = driver.cuGraphGetNodes(handle, count)
    executor.check_cuda(driver, status, "cuGraphGetNodes")
    kinds = []
    for node in nodes:
        status, kind = driver.cuGraphNodeGetType(node)
        executor.check_cuda(driver, status, "cuGraphNodeGetType")
        kinds.append(kind.name)
    return dict(Counter(kinds))


def compile_schedule(trace_index, schedule_results_dir):
    seq_lens = bench.REAL_TRACE_NONPAGED_MLA_SEQ_LENS[trace_index]
    args = bench.parse_args_from_list(["--preset", "published-h100", "--trace-index", str(trace_index)])
    config = bench.make_config_from_args(args, seq_lens)
    selected = "published"
    expected = None
    record = None
    if schedule_results_dir is not None:
        path = schedule_results_dir / f"trace_{trace_index:02d}.json"
        record = json.loads(path.read_text())
        assert record["trace_index"] == trace_index and tuple(record["protocol"]["seq_lens"]) == tuple(seq_lens)
        selected = record["selected_schedule"]
        config = bench.mla_decode.NonPagedTiledMLAConfig(**record["protocol"]["config"])
        expected = record["dataflow_artifact"]["artifact_fingerprint"]
    options = {
        **bench.published_h100_compile_options(),
        "pic": False,
        "progress": False,
        "compile_flags": bench.default_dataflow_mla_compile_flags(config),
        "semantic_config": bench.default_dataflow_mla_semantic_config(config),
    }
    if selected != "published":
        scheduler = record["tuning"]["candidates"][selected]["scheduler_config"]
        options.update(
            scheduler_policy="cluster_local",
            reduce_strategy="streaming_tree",
            streaming_tree_consumer=scheduler["policy"]["streaming_tree_consumer"],
            scheduler_config=DataflowSchedulerConfig.from_dict(scheduler),
        )
    compiled = bench.mla_decode.nonpaged_tiled_split_mla(config, seq_lens=seq_lens, compile_options=options)
    return compiled, config, seq_lens, selected, expected


def measure_trace(args):
    import torch
    import tvm_ffi
    from cuda.bindings import driver

    from examples.dataflow.mla.benchmark_events import make_read_cache_flush, serialize_and_audit

    sys.path.insert(0, str(args.flashmla_dir.resolve()))
    import flash_mla

    assert Path(flash_mla.__file__).resolve().is_relative_to(args.flashmla_dir.resolve())
    assert torch.cuda.get_device_capability() == (9, 0)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    trace_index = args.trace_index[0]
    compiled, config, seq_lens, selected, expected = compile_schedule(trace_index, args.schedule_results_dir)
    fingerprint = compiled.artifact_fingerprint
    (args.output_dir / f"trace_{trace_index:02d}_wrapper.cu").write_text(compiled.wrapper_source)
    tensors = bench.make_random_nonpaged_tiled_tensors(config, torch_module=torch, seed=0)
    output = bench.allocate_nonpaged_tiled_output(config, torch_module=torch)
    tensor_args = dict(Q=tensors.q, QPe=tensors.q_pe, KV=tensors.kv, KPe=tensors.k_pe, Output=output)
    page_size = 64
    padded = (config.kv_ctx + page_size - 1) // page_size * page_size
    q = torch.cat((tensors.q, tensors.q_pe), dim=-1).unsqueeze(1)
    kv = torch.zeros((config.batch, padded, 1, config.dim + config.pe_dim), device="cuda", dtype=torch.float16)
    kv[:, : config.kv_ctx, :, : config.dim] = tensors.kv
    kv[:, : config.kv_ctx, :, config.dim :] = tensors.k_pe
    blocked = kv.view(-1, page_size, 1, config.dim + config.pe_dim)
    block_table = torch.arange(blocked.shape[0], device="cuda", dtype=torch.int32).view(config.batch, -1)
    lengths = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)
    metadata, splits = flash_mla.get_mla_metadata()
    last_flash = None

    def flash():
        nonlocal last_flash
        last_flash = flash_mla.flash_mla_with_kvcache(
            q,
            blocked,
            block_table,
            lengths,
            config.dim,
            metadata,
            splits,
            softmax_scale=(config.dim + config.pe_dim) ** -0.5,
            causal=False,
        )
        return last_flash

    reference = reference_output(config, seq_lens, tensors, torch)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    launch_stream = driver.CUstream(stream.cuda_stream)
    exe = compiled.persistent_executable(**tensor_args)
    graphs = {}
    graph_outputs = {}
    graph_events = {}
    counts = {}
    correctness = {}
    results = {}
    rounds = []

    def dataflow():
        executor.launch_wrapper(
            driver,
            exe._function,
            exe.launch_package,
            exe._ptrs,
            executor.launch_block_dim(exe.options),
            exe.topology,
            launch_stream,
            exe.tma_descriptor_specs,
            exe.tma_descriptor_handles,
            synchronize=False,
        )

    functions = {"dataflow": dataflow, "flashmla": flash}
    with exe.open(), torch.cuda.stream(stream):
        flush = make_read_cache_flush(args.cache_flush_bytes)
        try:
            for name, fn in functions.items():
                repeated = []
                for _ in range(2):
                    if name == "dataflow":
                        exe.reset_flags()
                    torch.cuda.synchronize()
                    fn()
                    stream.synchronize()
                    actual = output if name == "dataflow" else last_flash[0][:, 0]
                    correctness[name] = check_output(actual, reference, torch)
                    repeated.append(actual.clone())
                torch.cuda.synchronize()
                correctness[name]["two_launch_bitwise_equal"] = torch.equal(*repeated)
                assert correctness[name]["two_launch_bitwise_equal"], name
                if name == "dataflow":
                    exe.reset_flags()
                torch.cuda.synchronize()
                start = torch.cuda.Event(enable_timing=True, external=True)
                end = torch.cuda.Event(enable_timing=True, external=True)
                graph = torch.cuda.CUDAGraph(keep_graph=True)
                with torch.cuda.graph(graph, stream=stream):
                    start.record(stream)
                    captured = fn()
                    end.record(stream)
                counts[name] = graph_node_counts(driver, graph)
                assert counts[name].get("CU_GRAPH_NODE_TYPE_KERNEL", 0) == (1 if name == "dataflow" else 2), counts[name]
                assert counts[name].get("CU_GRAPH_NODE_TYPE_EVENT_RECORD", 0) == 2, counts[name]
                assert sum(counts[name].values()) == (3 if name == "dataflow" else 4), counts[name]
                serialize_and_audit(graph, 1, 1 if name == "dataflow" else 2, False)
                graph.instantiate()
                graphs[name], graph_events[name], graph_outputs[name] = graph, (start, end), captured

            conditions = [
                (cache, mode, name) for cache in ("no_l2_flush", "cold_l2") for mode in ("eager", "queued", "graph") for name in functions
            ]
            status_before = gpu_status()
            for round_index in range(args.rounds):
                order = conditions if round_index % 2 == 0 else list(reversed(conditions))
                trial = {"order": ["/".join(condition) for condition in order], "conditions": {}}
                for cache, mode, name in order:
                    key = "/".join((cache, mode, name))
                    values, proofs = [], []
                    for sample in range(args.warmup + args.repeat):
                        # Reset is a separate runtime prerequisite, as in the
                        # existing pure_kernel_event_ms comparison. Complete it
                        # before using the nondefault capture/measurement stream.
                        if name == "dataflow":
                            exe.reset_flags()
                        torch.cuda.synchronize()
                        if cache == "cold_l2":
                            flush()
                        if mode == "eager":
                            value = executor.profile_cuda_event_ms(driver, launch_stream, functions[name]) * 1000
                        elif mode == "queued":
                            value, proven = queued_event_span_us(
                                driver, launch_stream, functions[name], lambda: torch.cuda._sleep(args.wait_cycles)
                            )
                        else:
                            start, end = graph_events[name]
                            graphs[name].replay()
                            end.synchronize()
                            value = start.elapsed_time(end) * 1000
                        if sample >= args.warmup:
                            values.append(value)
                            if mode == "queued":
                                proofs.append(proven)
                    actual = output if name == "dataflow" else (graph_outputs[name][0][:, 0] if mode == "graph" else last_flash[0][:, 0])
                    record = {
                        "samples_us": values,
                        "p50_us": statistics.median(values),
                        "correctness": check_output(actual, reference, torch),
                    }
                    if mode == "queued":
                        record["submitted_before_gate_release"] = proofs
                    trial["conditions"][key] = record
                    results.setdefault(key, []).extend(values)
                rounds.append(trial)
                print(f"trace {trace_index}: round {round_index + 1}/{args.rounds} complete", flush=True)
            status_after = gpu_status()
        finally:
            for graph in graphs.values():
                graph.reset()
    assert fingerprint == compiled.artifact_fingerprint
    contract = {
        "joint_schedule": compiled.plan.joint_execution_plan is not None,
        "cluster_sends": sum(comm.kind.value == "cluster_send" for comm in compiled.plan.comms),
        "fused_finalizers": sum(inst.opcode.value == "finalize" and len(inst.input_slots) > 1 for inst in compiled.plan.instructions),
    }
    assert all(contract.values()), contract
    return {
        "trace_index": trace_index,
        "batch": config.batch,
        "selected_schedule": selected,
        "p50_us": {key: statistics.median(values) for key, values in results.items()},
        "rounds": rounds,
        "correctness": correctness,
        "graph_nodes": counts,
        "queued_submission_proven": all(
            all(record.get("submitted_before_gate_release", [True])) for trial in rounds for record in trial["conditions"].values()
        ),
        "dataflow_artifact": {
            "fingerprint": fingerprint,
            "previous_fingerprint": expected,
            "matches_previous": expected is None or expected == fingerprint,
            **contract,
        },
        "protocol": {
            "rounds": args.rounds,
            "warmup_per_condition": args.warmup,
            "samples_per_round": args.repeat,
            "cache_flush_bytes": args.cache_flush_bytes,
            "wait_cycles": args.wait_cycles,
            "wait_inside_events": False,
            "flush_inside_events": False,
            "graph_events_inside_graph": True,
            "kernel_count": {"dataflow": 1, "flashmla": 2},
            "schedule_retuned": False,
            "config": asdict(config),
            "seq_lens": seq_lens,
            "seed": 0,
        },
        "environment": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "torch": torch.__version__,
            "tvm_ffi": tvm_ffi.__version__,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "tilelang_revision": command_output("git", "rev-parse", "HEAD"),
            "flashmla_revision": command_output("git", "-C", str(args.flashmla_dir), "rev-parse", "HEAD"),
            "gpu_before": status_before,
            "gpu_after": status_after,
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flashmla-dir", type=Path, required=True)
    parser.add_argument("--schedule-results-dir", type=Path, help="Freeze schedules from a previous comparison; default: published preset.")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_results/mla_submission"))
    parser.add_argument("--trace-index", type=int, nargs="+", choices=range(16), default=list(range(16)))
    parser.add_argument("--warmup", type=positive_int, default=5)
    parser.add_argument("--repeat", type=positive_int, default=30)
    parser.add_argument("--rounds", type=positive_int, default=3)
    parser.add_argument("--cache-flush-bytes", type=positive_int, default=256 * 1024 * 1024)
    parser.add_argument("--wait-cycles", type=positive_int, default=5_000_000)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        assert len(args.trace_index) == 1
        result = measure_trace(args)
        (args.output_dir / f"trace_{args.trace_index[0]:02d}.json").write_text(json.dumps(result, indent=2) + "\n")
        assert result["queued_submission_proven"], "A gate expired before full submission; retain samples and increase --wait-cycles."
        print(json.dumps(result["p50_us"], indent=2), flush=True)
        return
    for trace in args.trace_index:
        command = [
            sys.executable,
            "-m",
            "examples.dataflow.mla.benchmark_submission",
            "--worker",
            "--flashmla-dir",
            str(args.flashmla_dir.resolve()),
            "--output-dir",
            str(args.output_dir.resolve()),
            "--trace-index",
            str(trace),
            "--warmup",
            str(args.warmup),
            "--repeat",
            str(args.repeat),
            "--rounds",
            str(args.rounds),
            "--wait-cycles",
            str(args.wait_cycles),
            "--cache-flush-bytes",
            str(args.cache_flush_bytes),
        ]
        if args.schedule_results_dir is not None:
            command += ["--schedule-results-dir", str(args.schedule_results_dir.resolve())]
        print(f"Running trace {trace}", flush=True)
        with (args.output_dir / f"trace_{trace:02d}.txt").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = json.loads((args.output_dir / f"trace_{trace:02d}.json").read_text())
        print({key: round(value, 3) for key, value in result["p50_us"].items()}, flush=True)
    rows = []
    for path in sorted(args.output_dir.glob("trace_*.json")):
        result = json.loads(path.read_text())
        rows.append({"trace": result["trace_index"], "schedule": result["selected_schedule"], **result["p50_us"]})
    with (args.output_dir / "summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
