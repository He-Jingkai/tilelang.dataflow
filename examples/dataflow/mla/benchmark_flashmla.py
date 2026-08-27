"""Compare the 16 real traces using complete CUDA-event spans on both sides.

Run from the repository root with an in-place-built, Hopper-compatible FlashMLA:
    python -m examples.dataflow.mla.benchmark_flashmla --flashmla-dir /path/to/FlashMLA

Each trace runs in a fresh subprocess. Compilation, scheduling metadata, input
packing, flag resets, and cache flushing are outside the measured kernel span.
Dataflow's internal %globaltimer instrumentation is deliberately not enabled.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path
import statistics
import subprocess
import sys

from examples.dataflow.mla import benchmark as mla_bench


TRACE_FAMILIES = ("Dolphin-R1", "ShareGPT90K", "OpenR1-Math-220k", "OpenThoughts-114k-Code")
METRIC = "cuda_event_kernel_span_us"


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def nonnegative_int(value: str) -> int:
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flashmla-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_results/mla_cuda_event"))
    parser.add_argument("--trace-index", type=int, nargs="+", choices=range(16), default=list(range(16)))
    parser.add_argument("--warmup", type=positive_int, default=3)
    parser.add_argument("--repeat", type=positive_int, default=20)
    parser.add_argument("--rounds", type=positive_int, default=4)
    parser.add_argument(
        "--tune-schedule",
        action="store_true",
        help="Choose a resident joint-cluster schedule with separate pilot samples; also remeasure the published baseline.",
    )
    parser.add_argument(
        "--cache-flush-bytes",
        type=nonnegative_int,
        default=256 * 1024 * 1024,
        help="Bytes evicted before each sample, outside events. Use 0 to preserve the legacy warm-cache policy.",
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def command_output(*command: str) -> str:
    return subprocess.check_output(command, text=True).strip()


def gpu_status() -> str:
    return command_output(
        "nvidia-smi",
        "--query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu",
        "--format=csv",
    )


def reference_output(config, seq_lens, tensors, torch):
    # FP32 matmuls (TF32 disabled below); do not use either candidate as oracle.
    output = torch.empty((config.batch, config.heads, config.dim), device="cuda", dtype=torch.float32)
    scale = (config.dim + config.pe_dim) ** -0.5
    for batch, length in enumerate(seq_lens):
        kv = tensors.kv[batch, :length, 0].float()
        k_pe = tensors.k_pe[batch, :length, 0].float()
        scores = tensors.q[batch].float() @ kv.T + tensors.q_pe[batch].float() @ k_pe.T
        output[batch] = torch.softmax(scores * scale, dim=-1) @ kv
    return output


def check_output(actual, expected, torch) -> dict:
    torch.testing.assert_close(actual.float(), expected, atol=2e-3, rtol=1e-2)
    error = actual.float() - expected
    return {
        "passed": True,
        "atol": 2e-3,
        "rtol": 1e-2,
        "max_abs_error": error.abs().max().item(),
        "rmse": error.square().mean().sqrt().item(),
    }


def measure_trace(args) -> dict:
    source_hashes = {Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if args.tune_schedule:
        tuner_source = Path(__file__).with_name("autotune_schedule.py")
        source_hashes[tuner_source.name] = hashlib.sha256(tuner_source.read_bytes()).hexdigest()
    import torch
    import tvm_ffi
    from examples.dataflow.mla.benchmark_events import SerialEventGraph, dataflow_callbacks

    sys.path.insert(0, str(args.flashmla_dir.resolve()))
    import flash_mla

    if not Path(flash_mla.__file__).resolve().is_relative_to(args.flashmla_dir.resolve()):
        raise RuntimeError(f"FlashMLA imported from unexpected path: {flash_mla.__file__}")
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("The published-h100 preset and dense FlashMLA baseline require Hopper")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    trace_index = args.trace_index[0]
    seq_lens = mla_bench.REAL_TRACE_NONPAGED_MLA_SEQ_LENS[trace_index]
    preset_args = mla_bench.parse_args_from_list(["--preset", "published-h100", "--trace-index", str(trace_index)])
    config = mla_bench.make_config_from_args(preset_args, seq_lens)
    compile_options = {
        **mla_bench.optimized_h100_compile_options(config),
        "pic": False,
        "progress": False,
        "compile_flags": mla_bench.default_dataflow_mla_compile_flags(config),
    }
    compiled = mla_bench.mla_decode.nonpaged_tiled_split_mla(config, seq_lens=seq_lens, compile_options=compile_options)
    tensors = mla_bench.make_random_nonpaged_tiled_tensors(config, torch_module=torch, seed=0)
    output = mla_bench.allocate_nonpaged_tiled_output(config, torch_module=torch)
    tensor_args = dict(Q=tensors.q, QPe=tensors.q_pe, KV=tensors.kv, KPe=tensors.k_pe, Output=output)

    # FlashMLA uses concatenated Q/K and page blocks. Packing is untimed and
    # preserves every valid element of Dataflow's non-paged FP16 inputs.
    page_size = 64
    padded_context = (config.kv_ctx + page_size - 1) // page_size * page_size
    q = torch.cat((tensors.q, tensors.q_pe), dim=-1).unsqueeze(1)
    kv = torch.zeros((config.batch, padded_context, 1, config.dim + config.pe_dim), device="cuda", dtype=torch.float16)
    kv[:, : config.kv_ctx, :, : config.dim] = tensors.kv
    kv[:, : config.kv_ctx, :, config.dim :] = tensors.k_pe
    blocked_kv = kv.view(-1, page_size, 1, config.dim + config.pe_dim)
    block_table = torch.arange(blocked_kv.shape[0], device="cuda", dtype=torch.int32).view(config.batch, -1)
    cache_seqlens = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)
    sched_meta, num_splits = flash_mla.get_mla_metadata()

    def run_flashmla():
        return flash_mla.flash_mla_with_kvcache(
            q,
            blocked_kv,
            block_table,
            cache_seqlens,
            config.dim,
            sched_meta,
            num_splits,
            softmax_scale=(config.dim + config.pe_dim) ** -0.5,
            causal=False,
        )

    reference = reference_output(config, seq_lens, tensors, torch)
    torch.cuda.synchronize()
    baseline = compiled
    tuning = None
    if args.tune_schedule:
        from examples.dataflow.mla.autotune_schedule import tune_schedule

        compiled, config, tuning = tune_schedule(
            config,
            seq_lens,
            compile_options,
            baseline,
            tensor_args,
            reference,
            cache_flush_bytes=args.cache_flush_bytes,
        )
    compiled(**tensor_args)
    torch.cuda.synchronize()
    dataflow_check = check_output(output, reference, torch)
    first_output = output.clone()
    compiled(**tensor_args)
    torch.cuda.synchronize()
    dataflow_check["two_launch_bitwise_equal"] = torch.equal(first_output, output)
    if not dataflow_check["two_launch_bitwise_equal"]:
        raise AssertionError("Dataflow is not bitwise deterministic across two launches")
    flash_output, _ = run_flashmla()  # Initialize scheduler metadata outside timing.
    flashmla_check = check_output(flash_output[:, 0], reference, torch)
    second_flash_output, _ = run_flashmla()
    flashmla_check["two_launch_bitwise_equal"] = torch.equal(flash_output, second_flash_output)
    if not flashmla_check["two_launch_bitwise_equal"]:
        raise AssertionError("FlashMLA is not bitwise deterministic across two launches")
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    samples_us = {"dataflow": [], "flashmla": []}
    if args.tune_schedule and compiled is not baseline:
        samples_us["baseline"] = []
    rounds = []
    status_before = gpu_status()
    with ExitStack() as resources:
        graphs = {}
        for name in samples_us:
            if name == "flashmla":
                launch, reset, kernels = run_flashmla, lambda: None, 2
            else:
                program = baseline if name == "baseline" else compiled
                executable = resources.enter_context(program.persistent_executable(**tensor_args).open())
                launch, reset = dataflow_callbacks(executable, stream)
                kernels = 1
            graphs[name] = resources.enter_context(
                SerialEventGraph(
                    launch,
                    reset=reset,
                    samples=args.repeat,
                    stream=stream,
                    compute_kernels=kernels,
                    cache_flush_bytes=args.cache_flush_bytes,
                )
            )
        graph_audits = {name: graph.audit for name, graph in graphs.items()}
        for round_index in range(args.rounds):
            order = list(samples_us)
            if round_index % 2:
                order.reverse()
            round_result = {"order": order}
            for name in order:
                for _ in range(args.warmup):
                    graphs[name].replay()
                timings_us = graphs[name].replay()
                samples_us[name].extend(timings_us)
                actual = graphs[name].output[0][:, 0] if name == "flashmla" else output
                round_result[name] = {
                    "p50_us": statistics.median(timings_us),
                    "samples_us": timings_us,
                    "correctness": check_output(actual, reference, torch),
                }
            rounds.append(round_result)
    status_after = gpu_status()
    # The measured repeated-launch path must also leave a correct final output.
    check_output(output, reference, torch)
    final_flash, _ = run_flashmla()
    check_output(final_flash[:, 0], reference, torch)
    p50 = {name: statistics.median(values) for name, values in samples_us.items()}
    return {
        "trace_index": trace_index,
        "trace_family": TRACE_FAMILIES[trace_index // 4],
        "batch": config.batch,
        "metric": METRIC,
        "dataflow_p50_us": p50["dataflow"],
        "flashmla_p50_us": p50["flashmla"],
        "speedup": p50["flashmla"] / p50["dataflow"],
        "speedup_percent": (p50["flashmla"] / p50["dataflow"] - 1) * 100,
        "baseline_dataflow_p50_us": p50.get("baseline", p50["dataflow"]),
        "selected_schedule": "optimized" if tuning is None else tuning["selected"],
        "tuning": tuning,
        "rounds": rounds,
        "correctness": {"dataflow": dataflow_check, "flashmla": flashmla_check},
        "dataflow_artifact": {
            "source_sha256": hashlib.sha256(compiled.wrapper_source.encode()).hexdigest(),
            "target_fingerprint": compiled.target_fingerprint,
            "artifact_fingerprint": compiled.artifact_fingerprint,
            "shared_memory_bytes": compiled.launch_package.shared_memory_bytes,
            "instructions": len(compiled.plan.instructions),
            "queues": len(compiled.plan.queues),
        },
        "protocol": {
            "warmup_per_round": args.warmup,
            "samples_per_round": args.repeat,
            "rounds": args.rounds,
            "cache_policy": "cold_l2" if args.cache_flush_bytes > 0 else "no_l2_flush",
            "cache_flush_bytes": args.cache_flush_bytes,
            "cache_flush_in_timed_region": False,
            "cuda_graph": True,
            "serial_full_dependencies": True,
            "pdl": False,
            "cache_flush_method": "read-only random float32 sum",
            "graph_audits": graph_audits,
            "seed": 0,
            "config": asdict(config),
            "seq_lens": seq_lens,
            "flashmla_page_size": page_size,
        },
        "environment": {
            "source_sha256": source_hashes,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "tilelang_revision": command_output("git", "rev-parse", "HEAD"),
            "flashmla_revision": command_output("git", "-C", str(args.flashmla_dir), "rev-parse", "HEAD"),
            "flashmla_module": flash_mla.__file__,
            "torch": torch.__version__,
            "tvm_ffi": tvm_ffi.__version__,
            "python": sys.version,
            "cuda": torch.version.cuda,
            "nvcc": command_output(
                shutil.which("nvcc") or str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc"), "--version"
            ),
            "gpu_before": status_before,
            "gpu_after": status_after,
        },
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        if len(args.trace_index) != 1:
            raise ValueError("A worker must receive exactly one trace")
        result = measure_trace(args)
        path = args.output_dir / f"trace_{args.trace_index[0]:02d}.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(
            f"trace={result['trace_index']} dataflow={result['dataflow_p50_us']:.3f} us "
            f"flashmla={result['flashmla_p50_us']:.3f} us speedup={result['speedup_percent']:+.3f}%",
            flush=True,
        )
        return

    fields = (
        "trace_index",
        "trace_family",
        "batch",
        "metric",
        "dataflow_p50_us",
        "flashmla_p50_us",
        "speedup",
        "speedup_percent",
        "baseline_dataflow_p50_us",
        "selected_schedule",
    )
    with (args.output_dir / "summary.csv").open("w", newline="") as summary:
        writer = csv.DictWriter(summary, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for trace_index in args.trace_index:
            command = [
                sys.executable,
                "-m",
                "examples.dataflow.mla.benchmark_flashmla",
                "--worker",
                "--flashmla-dir",
                str(args.flashmla_dir.resolve()),
                "--output-dir",
                str(args.output_dir.resolve()),
                "--trace-index",
                str(trace_index),
                "--warmup",
                str(args.warmup),
                "--repeat",
                str(args.repeat),
                "--rounds",
                str(args.rounds),
                "--cache-flush-bytes",
                str(args.cache_flush_bytes),
            ]
            if args.tune_schedule:
                command.append("--tune-schedule")
            log_path = args.output_dir / f"trace_{trace_index:02d}.log"
            print(f"Running trace {trace_index}; log: {log_path}", flush=True)
            with log_path.open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            result = json.loads((args.output_dir / f"trace_{trace_index:02d}.json").read_text())
            writer.writerow(result)
            summary.flush()
            print(log_path.read_text().splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()
