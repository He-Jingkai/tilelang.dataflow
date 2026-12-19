"""Compile immutable handler arguments to direct physical slot addresses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .handler_abi import DataflowFieldLayout
from .handler_codegen import DataflowHandlerCodegenArtifact
from .handler_codegen import DataflowHandlerParamRole as Role
from .runtime import PackedRuntimePlan, UINT32_SENTINEL

if TYPE_CHECKING:
    from .wrapper import DataflowWrapperSpec


@dataclass(frozen=True)
class ResolvedHandlerArgs:
    plan: PackedRuntimePlan
    max_inputs: int
    max_coords: int
    stride: int
    words: tuple[int, ...]
    cta_indexed: bool = False

    @classmethod
    def build(cls, plan: PackedRuntimePlan, spec: DataflowWrapperSpec) -> ResolvedHandlerArgs | None:
        # Global slots and cross-handler transfers retain their runtime ABI.
        if spec.primfunc_use_global_slot_fields or not spec.primfunc_all_slots_scratch_backed or not plan.args:
            return None
        if any(arg.handoff_stage_count for arg in plan.args):
            return None
        max_inputs = max(arg.input_slot_count for arg in plan.args)
        max_coords = max(arg.task_coord_count for arg in plan.args)
        stride = (1 + max_inputs + max_coords + 3 + 3) // 4 * 4
        # Bound generated-source growth; large plans keep the indirect adapter.
        if stride * len(plan.args) * 4 > 1024 * 1024:
            return None
        words = []
        # A single ITER can index directly by CTA. Packed queues must
        # follow each original instruction's argument offset.
        cta_indexed = spec.softmax_reduce_scatter is not None and not spec.softmax_reduce_scatter.iter_pcs
        records = (
            tuple(plan.args[plan.instructions[i].arg_offset // plan.arg_record_size] for i in plan.queue_offsets)
            if cta_indexed
            else plan.args
        )
        for arg in records:
            inputs = plan.input_slots[arg.input_slot_offset : arg.input_slot_offset + arg.input_slot_count]
            coords = plan.task_coords[arg.task_coord_offset : arg.task_coord_offset + arg.task_coord_count]
            row = [0 if arg.output_slot == UINT32_SENTINEL else plan.slots[arg.output_slot].shared_offset]
            row += [plan.slots[slot].shared_offset for slot in inputs] + [0] * (max_inputs - len(inputs))
            row += list(coords) + [0] * (max_coords - len(coords))
            row += [arg.range_begin, arg.range_end, arg.task_id]
            words.extend(row + [0] * (stride - len(row)))
        return cls(plan, max_inputs, max_coords, stride, tuple(words), cta_indexed)

    def declaration(self, spec: DataflowWrapperSpec) -> str:
        used = sum((max(4, len(data)) + 15) // 16 * 16 for _, _, data in spec.constant_plan_tables)
        if spec.softmax_reduce_scatter:
            used += spec.softmax_reduce_scatter.constant_bytes
        budget = min(spec.constant_plan_max_bytes, 60 * 1024)
        storage = "__constant__ " if used + len(self.words) * 4 <= budget else ""
        values = ",".join(f"{word}u" for word in self.words)
        return f"__device__ {storage}__align__(16) uint32_t dataflow_resolved_args[] = {{{values}}};\n"

    def call_args(
        self,
        artifact: DataflowHandlerCodegenArtifact,
        fields: tuple[DataflowFieldLayout, ...],
        input_fields: tuple[DataflowFieldLayout, ...],
        tensor_arg_count: int,
        *,
        exact_input_count: int | None = None,
    ) -> list[str] | None:
        """Only bypass runtime guards after proving them for every invocation."""
        records = [
            self.plan.args[inst.arg_offset // self.plan.arg_record_size]
            for inst in self.plan.instructions
            if inst.handler_id == artifact.handler_id
        ]
        if not records or (exact_input_count is not None and any(arg.input_slot_count != exact_input_count for arg in records)):
            return None
        args = []
        scalar_start = 1 + self.max_inputs + self.max_coords
        scalar_columns = {
            Role.RANGE_BEGIN: scalar_start,
            Role.RANGE_END: scalar_start + 1,
            Role.TASK_ID: scalar_start + 2,
        }
        for param in artifact.params:
            if param.role is Role.TENSOR_ARG:
                if param.tensor_arg_index >= tensor_arg_count:
                    return None
                const = "const " if param.is_const else ""
                args.append(
                    f"reinterpret_cast<{const}{param.c_type} *>(static_cast<uintptr_t>(tensor_args[{param.tensor_arg_index}].data_ptr))"
                )
            elif param.role in {Role.INPUT_SLOT_FIELD, Role.OUTPUT_SLOT_FIELD}:
                if param.slot_extent != 1:
                    return None
                is_output = param.role is Role.OUTPUT_SLOT_FIELD
                slot_index = param.slot_index or 0
                if is_output:
                    if any(arg.output_slot == UINT32_SENTINEL for arg in records):
                        return None
                elif any(arg.input_slot_count <= slot_index for arg in records):
                    return None
                layout = next((field for field in (fields if is_output else input_fields) if field.name == param.field_name), None)
                if layout is None:
                    return None
                column = 0 if is_output else slot_index + 1
                const = "const " if param.is_const else ""
                args.append(
                    f"reinterpret_cast<{const}{param.c_type} *>(reinterpret_cast<uint8_t *>("
                    f"dataflow_primfunc_scratch_base(shared_base)) + resolved[{column}] + {layout.offset}u)"
                )
            elif param.role is Role.TASK_COORD:
                if any(arg.task_coord_count <= param.task_coord_axis for arg in records):
                    return None
                args.append(f"static_cast<{param.c_type}>(resolved[{1 + self.max_inputs + param.task_coord_axis}])")
            elif param.role in scalar_columns:
                args.append(f"static_cast<{param.c_type}>(resolved[{scalar_columns[param.role]}])")
            elif param.role is Role.INPUT_COUNT:
                counts = {arg.input_slot_count for arg in records}
                args.append(str(next(iter(counts))) + "u" if len(counts) == 1 else "handler_args.input_slot_count")
            elif param.role is Role.TMA_DESCRIPTOR:
                args.append(param.descriptor_name)
            else:
                return None
        return args

    def binding(self, inst: str = "inst") -> str:
        if self.cta_indexed:
            return f"  const uint32_t *resolved = dataflow_resolved_args + tl::dataflow_cta_rank_in_grid() * {self.stride}u;"
        return f"  const uint32_t *resolved = dataflow_resolved_args + ({inst}.arg_offset / {self.plan.arg_record_size}u) * {self.stride}u;"
