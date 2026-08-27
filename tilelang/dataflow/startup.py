"""Move an independent first-handler async prefix before dispatcher startup."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tvm import ir, tir

from .abi_schema import DATAFLOW_COMM_KIND_ABI_VALUES, DATAFLOW_OPCODE_ABI_VALUES
from .handler_codegen import DataflowHandlerParamRole as Role
from .handler_codegen import DataflowHandlerCodegenArtifact
from .runtime import PackedRuntimePlan

if TYPE_CHECKING:
    from .primfunc_lowering import DataflowPrimFuncHandler
    from .wrapper import DataflowWrapperSpec


def startup_handler_ids(
    plan: PackedRuntimePlan, handlers: tuple[DataflowPrimFuncHandler, ...], spec: DataflowWrapperSpec
) -> frozenset[int]:
    if not spec.has_cluster_send_comms or spec.queue_indexing != "cta_rank":
        return frozenset()
    candidates = {
        handler.handler_id
        for handler in handlers
        if handler.operator_kind == "iter"
        and handler.thread_count == spec.launch_bound_threads
        and handler.cross_handler_handoff_plan is None
    }
    recv_kinds = {value for name, value in DATAFLOW_COMM_KIND_ABI_VALUES.items() if "recv" in name}
    seen = set()
    for offset, length in zip(plan.queue_offsets, plan.queue_lengths):
        for pc, inst in enumerate(plan.instructions[offset : offset + length]):
            if inst.handler_id not in candidates:
                continue
            seen.add(inst.handler_id)
            arg = plan.args[inst.arg_offset // plan.arg_record_size]
            if (
                pc != 0
                or inst.opcode != DATAFLOW_OPCODE_ABI_VALUES["iter"]
                or arg.input_slot_count
                or any(comm.kind in recv_kinds for comm in plan.comms[inst.comm_offset : inst.comm_offset + inst.comm_count])
            ):
                candidates.discard(inst.handler_id)
    return frozenset(candidates & seen)


def split_startup_prefix(func: tir.PrimFunc, artifact: DataflowHandlerCodegenArtifact) -> tuple[tir.PrimFunc, tir.PrimFunc] | None:
    """Conservatively split lowered TIR at its first unconditional wait_group(0).

    Only readonly tensor-to-dynamic-shared cp.async, descriptor prefetch, and
    barrier initialization are movable. No local values written by the prefix
    may be carried into the handler. Shared barrier allocations must have an
    explicit physical address so the two functions refer to the same objects.
    """
    allowed_sources = {var for var, param in zip(func.params, artifact.params) if param.role is Role.TENSOR_ARG and param.is_const}
    shared_vars = set()
    barrier_vars = set()
    offsets = func.attrs.get("tl.dataflow_barrier_shared_offsets", {})

    def collect(node):
        if isinstance(node, tir.Allocate):
            scope = node.buffer_var.type_annotation.storage_scope
            if scope == "shared.dyn":
                shared_vars.add(node.buffer_var)
            elif scope in {"shared.barrier", "shared.cluster_barrier"}:
                barrier_vars.add(node.buffer_var)

    tir.stmt_functor.post_order_visit(func.body, collect)
    if any(var not in offsets for var in barrier_vars):
        return None

    copies = 0
    commits = 0
    valid = True
    noop = tir.Evaluate(0)

    def op_name(node):
        return node.op.name if isinstance(node, tir.Call) and isinstance(node.op, ir.Op) else ""

    def check(node):
        nonlocal valid, copies, commits
        if isinstance(node, tir.BufferStore) or isinstance(node, tir.BufferLoad) and node.buffer.data not in barrier_vars:
            valid = False
        elif isinstance(node, tir.Call):
            name = op_name(node)
            if name in {"tir.ptx_cp_async", "tl.ptx_cp_async"}:
                dst, src = node.args[:2]
                if (
                    op_name(dst) != "tir.tvm_access_ptr"
                    or op_name(src) != "tir.tvm_access_ptr"
                    or dst.args[1] not in shared_vars
                    or src.args[1] not in allowed_sources
                ):
                    valid = False
                copies += 1
            elif name == "tir.ptx_commit_group":
                commits += 1
            elif name == "tir.call_extern":
                if not isinstance(node.args[0], tir.StringImm) or node.args[0].value != "tl::prefetch_tma_descriptor":
                    valid = False
            elif name == "tir.tvm_storage_sync":
                if len(node.args) != 1 or not isinstance(node.args[0], tir.StringImm) or node.args[0].value != "shared":
                    valid = False
            elif name not in {
                "tir.tvm_access_ptr",
                "tir.type_annotation",
                "tl.tl_shuffle_elect",
                "tir.ptx_init_barrier_thread_count",
                "tl.ptx_fence_barrier_init",
            }:
                valid = False

    def remove_sync(node):
        if isinstance(node, tir.Evaluate) and op_name(node.value) == "tir.tvm_storage_sync":
            return noop
        return None

    def seq(items):
        return tir.SeqStmt(items) if len(items) > 1 else items[0] if items else noop

    # The split follows lexical scopes and straight-line sequences only. A
    # conditional or loop-contained wait is deliberately not a split point.
    def split(stmt):
        if (
            isinstance(stmt, tir.Evaluate)
            and op_name(stmt.value) == "tir.ptx_wait_group"
            and len(stmt.value.args) == 1
            and isinstance(stmt.value.args[0], tir.IntImm)
            and int(stmt.value.args[0]) == 0
        ):
            return noop, stmt, True
        if isinstance(stmt, tir.SeqStmt):
            before = []
            for index, item in enumerate(stmt.seq):
                prefix, rest, found = split(item)
                before.append(prefix)
                if found:
                    return seq(before), seq([rest, *stmt.seq[index + 1 :]]), True
            return stmt, noop, False
        if isinstance(stmt, (tir.AttrStmt, tir.Allocate, tir.DeclBuffer)):
            prefix, rest, found = split(stmt.body)
            if not found:
                return stmt, noop, False
            if isinstance(stmt, tir.AttrStmt):

                def wrap(body):
                    return tir.AttrStmt(stmt.node, stmt.attr_key, stmt.value, body)
            elif isinstance(stmt, tir.Allocate):

                def wrap(body):
                    return tir.Allocate(stmt.buffer_var, stmt.dtype, stmt.extents, stmt.condition, body, stmt.annotations)
            else:

                def wrap(body):
                    return tir.DeclBuffer(stmt.buffer, body)

            return wrap(prefix), wrap(rest), True
        return stmt, noop, False

    prefix, rest, found = split(func.body)
    if not found:
        return None
    tir.stmt_functor.post_order_visit(prefix, check)
    if not valid or not copies or not commits:
        return None
    prefix = tir.stmt_functor.ir_transform(prefix, None, remove_sync, ["tir.Evaluate"])
    startup = func.with_body(prefix).with_attr("global_symbol", str(func.attrs["global_symbol"]) + "_startup")
    # Both functions retain the same physical shared allocation attributes.
    return func.with_body(rest), startup
