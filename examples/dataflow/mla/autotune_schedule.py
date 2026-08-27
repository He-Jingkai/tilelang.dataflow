"""Opt-in MLA schedule tuning with complete CUDA events and resident clusters.

The returned program keeps the ITER/partial-reduce/finalize kernel and cluster
transport. Tuning is setup work; benchmark validation must use fresh samples.
"""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
import statistics
import time

from tilelang.dataflow import executor

from examples.dataflow.mla import mla_decode_non_paged as mla


def select_candidate(samples, *, minimum_gain=0.02):
    """Keep the incumbent unless a separately measured candidate clears the margin."""
    medians = {name: statistics.median(values) for name, values in samples.items()}
    best = min(medians, key=lambda name: (medians[name], name != "published", name))
    return best if medians[best] < medians["published"] * (1.0 - minimum_gain) else "published"


def single_producer_grid(plan):
    producers = Counter(inst.sm_id for inst in plan.instructions if inst.opcode.value == "iter")
    return max(producers.values(), default=0) <= 1


def cluster_capacity(exe, cluster_size):
    """Query the loaded function, including shared memory and register requirements."""
    from cuda.bindings import driver

    status, physical_sms = driver.cuDeviceGetAttribute(driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, exe._device)
    executor.check_cuda(driver, status, "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)")
    config = driver.CUlaunchConfig()
    config.gridDimX = max(cluster_size, (physical_sms // cluster_size) * cluster_size)
    config.gridDimY = config.gridDimZ = 1
    config.blockDimX, config.blockDimY, config.blockDimZ = executor.launch_block_dim(exe.options)
    config.sharedMemBytes = exe.launch_package.shared_memory_bytes
    config.hStream = driver.CUstream(0)
    attributes = executor.launch_attrs(driver, cluster_size, exe.launch_package.cluster_scheduling_policy)
    config.numAttrs = len(attributes)
    config.attrs = attributes
    status, count = driver.cuOccupancyMaxActiveClusters(exe._function, config)
    executor.check_cuda(driver, status, "cuOccupancyMaxActiveClusters")
    return count * cluster_size


def tune_schedule(config, seq_lens, compile_options, incumbent, tensor_args, reference, *, cache_flush_bytes):
    """Compare the incumbent, opposite tree ownership, and a resident 2-CTA grid.

    There are no trace ids or stored per-trace winners in this policy. The
    opposite tree preserves the incumbent's partition family; the smaller
    clusters use the existing global co-packer to balance multiple tasks per
    CTA. Both candidates retain joint scheduling and partial-reduction fusion.
    """
    with ExitStack() as resources:
        return _tune_schedule(
            config,
            seq_lens,
            compile_options,
            incumbent,
            tensor_args,
            reference,
            cache_flush_bytes=cache_flush_bytes,
            resources=resources,
        )


def _tune_schedule(config, seq_lens, compile_options, incumbent, tensor_args, reference, *, cache_flush_bytes, resources):
    import torch

    from examples.dataflow.mla.benchmark_flashmla import check_output
    from examples.dataflow.mla.benchmark_events import SerialEventGraph, dataflow_callbacks

    started = time.monotonic()
    programs = {"published": incumbent}
    executables = {"published": resources.enter_context(incumbent.persistent_executable(**tensor_args).open())}
    configs = {"published": config}
    records = {}
    scheduler = incumbent.plan.scheduler_config
    side = "left" if scheduler.get("streaming_tree_consumer", "right") == "right" else "right"
    base_options = {**compile_options, "scheduler_policy": "cluster_local", "reduce_strategy": "streaming_tree"}
    specifications = [
        (
            "opposite_tree",
            config,
            {
                **base_options,
                "streaming_tree_consumer": side,
                "scheduler_config": scheduler.with_options(streaming_tree_consumer=side, ordered_tree_adaptive_consumer=False),
            },
        ),
        (
            "resident_c2",
            replace(config, sm_count=cluster_capacity(executables["published"], 2), cluster_size=2),
            {
                **base_options,
                "streaming_tree_consumer": "right",
                "scheduler_config": scheduler.with_options(
                    streaming_tree_consumer="right",
                    ordered_tree_adaptive_consumer=False,
                    global_capacity_chunks=True,
                    global_capacity_copacked_chunks=True,
                    global_capacity_replay_refine=True,
                    cross_cluster_root_global_candidates=True,
                    root_reduce_cluster_candidates=True,
                    ready_time_finalize=True,
                    fused_reduce_finalize_max_arity=3,
                ),
            },
        ),
    ]
    for name, candidate_config, options in specifications:
        if name == "opposite_tree" and not single_producer_grid(incumbent.plan):
            records[name] = {"rejected": "tree-owner probe requires at most one ITER producer per CTA"}
            continue
        try:
            program = mla.nonpaged_tiled_split_mla(candidate_config, seq_lens=seq_lens, compile_options=options)
        except (ValueError, RuntimeError) as error:
            # Planning can reject an alternate ownership graph because its
            # simultaneously live partials cannot fit the physical slots.
            # Numerical or execution failures below are deliberately fatal.
            records[name] = {"rejected": str(error), "stage": "compile", "config": asdict(candidate_config)}
            continue
        programs[name] = program
        configs[name] = candidate_config

    for name, program in list(programs.items()):
        if name not in executables:
            executables[name] = resources.enter_context(program.persistent_executable(**tensor_args).open())
        executable = executables[name]
        capacity = cluster_capacity(executable, configs[name].cluster_size)
        comm_counts = dict(Counter(comm.kind.value for comm in program.plan.comms))
        fused_finalizers = sum(inst.opcode.value == "finalize" and len(inst.input_slots) > 1 for inst in program.plan.instructions)
        records[name] = {
            "config": asdict(configs[name]),
            "artifact_fingerprint": program.artifact_fingerprint,
            "scheduler_config": program.plan.scheduler_config.to_dict(),
            "resident_cta_capacity": capacity,
            "comm_counts": comm_counts,
            "instruction_counts": dict(Counter(inst.opcode.value for inst in program.plan.instructions)),
            "fused_finalizers": fused_finalizers,
        }
        if configs[name].sm_count > capacity:
            records[name]["rejected"] = "grid exceeds concurrent cluster residency"
            del programs[name]
            continue
        if program.plan.joint_execution_plan is None or not comm_counts.get("cluster_send", 0) or not fused_finalizers:
            records[name]["rejected"] = "requires joint scheduling, SM-to-SM cluster communication, and fused partial reduction"
            del programs[name]
            continue
        executable.launch()
        try:
            records[name]["correctness"] = check_output(tensor_args["Output"], reference, torch)
        except AssertionError as error:
            raise AssertionError(
                f"Incorrect tuning candidate {name}, config={asdict(configs[name])}, artifact={program.artifact_fingerprint}"
            ) from error
        first = tensor_args["Output"].clone()
        executable.launch()
        torch.cuda.synchronize()
        if not torch.equal(first, tensor_args["Output"]):
            raise AssertionError(f"Nondeterministic tuning candidate: {name}")
        records[name]["correctness"]["two_launch_bitwise_equal"] = True
    if "published" not in programs:
        raise RuntimeError("Published baseline does not satisfy the resident joint-cluster contract")

    samples = {name: [] for name in programs}
    rounds = []
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    graphs = {}
    for name in programs:
        launch, reset = dataflow_callbacks(executables[name], stream)
        graphs[name] = resources.enter_context(
            SerialEventGraph(
                launch,
                reset=reset,
                stream=stream,
                samples=12,
                cache_flush_bytes=cache_flush_bytes,
            )
        )
    for round_index in range(2):
        order = list(programs)
        if round_index % 2:
            order.reverse()
        record = {"order": order}
        for name in order:
            for _ in range(3):
                graphs[name].replay()
            values = graphs[name].replay()
            samples[name].extend(values)
            record[name] = values
            check_output(tensor_args["Output"], reference, torch)
        rounds.append(record)
    selected = select_candidate(samples)
    report = {
        "selected": selected,
        "minimum_gain": 0.02,
        "candidates": records,
        "pilot_p50_us": {name: statistics.median(values) for name, values in samples.items()},
        "pilot_rounds": rounds,
        "pilot_samples_in_final_measurement": False,
        "setup_seconds": time.monotonic() - started,
    }
    print(f"schedule tuning: {report['pilot_p50_us']}; selected={selected}", flush=True)
    return programs[selected], configs[selected], report
