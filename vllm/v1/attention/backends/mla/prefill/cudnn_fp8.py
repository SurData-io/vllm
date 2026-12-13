# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in fixed-layout FP8 cuDNN SDPA for long single-row MLA prefill."""

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any
from weakref import finalize

import torch
from packaging.version import Version

from vllm import _custom_ops as ops
from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.attention.backends.mla.prefill.cudnn import (
    CudnnMLAPrefillBackend,
)
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)
_FP8 = torch.float8_e4m3fn
_FP8_MAX = torch.finfo(_FP8).max
_FP8_WORKSPACE = ((256 << 20,), torch.uint8)
_MAX_PLANS = 8


def _absolute_peak(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_contiguous():
        lo, hi = torch.aminmax(tensor)
    else:
        # PyTorch's global aminmax makes a contiguous copy of its input.
        # Reduce each contiguous head first so strided V only creates a
        # pair of small [tokens, heads] temporary tensors.
        head_min, head_max = torch.aminmax(tensor, dim=-1)
        lo, hi = head_min.amin(), head_max.amax()
    return torch.maximum(lo.abs(), hi.abs()).float()


@dataclass
class _Plan:
    graph: Any
    bindings: tuple
    unit_scale: torch.Tensor
    output_stride: tuple[int, int, int, int]


class CudnnFP8MLAPrefillBackend(CudnnMLAPrefillBackend):
    @staticmethod
    def get_name() -> str:
        return "CUDNN_FP8"

    @classmethod
    def is_available(cls) -> bool:
        if not super().is_available():
            return False
        try:
            import cudnn
        except ImportError:
            return False
        return (
            cudnn.backend_version() >= 92900
            and Version(cudnn.__version__) >= Version("1.33.0")
            and hasattr(cudnn.pygraph, "sdpa_fp8")
        )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._handle = None
        self._plans: OrderedDict[tuple, _Plan | None] = OrderedDict()

    def prepare_metadata(self, prefill_metadata) -> None:
        super().prepare_metadata(prefill_metadata)
        current_workspace_manager().get_simultaneous(_FP8_WORKSPACE)

    def _build_plan(
        self, inputs, factors, output_shape, output_stride, stats, causal
    ) -> _Plan | None:
        import cudnn

        graph = cudnn.pygraph(
            handle=self._handle,
            io_data_type=cudnn.data_type.FP8_E4M3,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
        )
        q, k, v = (graph.tensor_like(x) for x in inputs)
        qs, ks, vs = (graph.tensor_like(s) for s in factors)
        one = torch.ones((1, 1, 1, 1), dtype=torch.float32, device=inputs[0].device)
        s, ds, o = (graph.tensor_like(one) for _ in range(3))
        y, lse, amax_s, amax_o = graph.sdpa_fp8(
            name="mla_fixed_layout_fp8",
            q=q,
            k=k,
            v=v,
            descale_q=qs,
            descale_k=ks,
            descale_v=vs,
            scale_s=s,
            descale_s=ds,
            scale_o=o,
            attn_scale=self.scale,
            generate_stats=True,
            use_padding_mask=False,
            use_causal_mask_bottom_right=causal,
        )
        y.set_output(True).set_dim(output_shape).set_stride(output_stride)
        y.set_data_type(cudnn.data_type.BFLOAT16)
        lse.set_output(True).set_dim(stats.shape).set_stride(stats.stride())
        lse.set_data_type(cudnn.data_type.FLOAT)
        for desc in (amax_s, amax_o):
            desc.set_output(False).set_dim((1, 1, 1, 1)).set_stride((1, 1, 1, 1))
            desc.set_data_type(cudnn.data_type.FLOAT)
        try:
            graph.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        except cudnn.cudnnGraphNotSupportedError:
            logger.debug(
                "cuDNN declined fixed-layout FP8 for %s with output stride %s",
                [x.shape for x in inputs],
                output_stride,
            )
            return None
        if graph.get_workspace_size() > _FP8_WORKSPACE[0][0]:
            logger.debug("cuDNN fixed-layout FP8 exceeds reserved workspace")
            return None
        return _Plan(graph, (q, k, v, qs, ks, vs, s, ds, o, y, lse), one, output_stride)

    def _fixed_fp8(self, q, k, v, causal):
        import cudnn

        tensors = (q, k, v)
        peaks = torch.stack([_absolute_peak(tensor) for tensor in tensors])
        # Keep non-finite values on the BF16 path. This is one scalar read
        # per long call and is included in the end-to-end candidate timing.
        with gpu_sync_allowed():
            if not bool(torch.isfinite(peaks).all()):
                return None
        scales = (peaks / _FP8_MAX).clamp_min(1e-9)
        scales = scales.unbind()
        factors = tuple(scale.view(1, 1, 1, 1) for scale in scales)
        inputs = []
        for tensor, scale in zip(tensors, scales, strict=True):
            encoded = torch.empty(tensor.shape, dtype=_FP8, device=tensor.device)
            ops.scaled_fp8_quant(
                tensor.flatten(0, 1), scale=scale, output=encoded.flatten(0, 1)
            )
            inputs.append(encoded.transpose(0, 1).unsqueeze(0))
        tokens, heads, width = q.shape
        shape = (1, heads, tokens, width)
        stats = torch.empty((*shape[:3], 1), dtype=torch.float32, device=q.device)
        key = (
            q.device,
            causal,
            tuple((x.shape, x.stride(), x.dtype) for x in inputs),
        )
        if self._handle is None:
            self._handle = cudnn.create_handle()
            finalizer = finalize(self, cudnn.destroy_handle, self._handle)
            finalizer.atexit = False
        cudnn.set_stream(self._handle, torch.cuda.current_stream(q.device).cuda_stream)
        if key not in self._plans:
            # Keep cuDNN's logical BHSD output while writing packed NHD for merge.
            batch_stride = tokens * heads * width
            output_strides = (
                (batch_stride, width, heads * width, 1),
                (batch_stride, tokens * width, width, 1),
            )
            plan = None
            for output_stride in output_strides:
                plan = self._build_plan(
                    inputs, factors, shape, output_stride, stats, causal
                )
                if plan is not None:
                    break
            self._plans[key] = plan
            if len(self._plans) > _MAX_PLANS:
                self._plans.popitem(last=False)
        else:
            self._plans.move_to_end(key)
        plan = self._plans[key]
        if plan is None:
            return None

        (workspace,) = current_workspace_manager().get_simultaneous(_FP8_WORKSPACE)
        result = torch.empty_strided(
            shape, plan.output_stride, dtype=torch.bfloat16, device=q.device
        )
        scale_one = plan.unit_scale
        operands = (*inputs, *factors, scale_one, scale_one, scale_one, result, stats)
        plan.graph.execute(
            dict(zip(plan.bindings, operands, strict=True)),
            workspace,
            handle=self._handle,
        )
        logger.info_once("Using fixed-layout cuDNN FP8 for long MLA prefill")
        # Only the compatibility layout needs a copy before the MLA merge.
        output = result[0].transpose(0, 1)
        if output.is_contiguous():
            logger.info_once("cuDNN FP8 writes packed NHD MLA prefill output")
        return output.contiguous(), stats[0, :, :, 0]

    def _run_cudnn(
        self, q, k, v, q_offsets, kv_offsets, max_q, max_k, causal, return_lse, out
    ):
        if (
            q_offsets.numel() == kv_offsets.numel() == 2
            and q.shape[0] == max_q
            and k.shape[0] == max_k
            and 8192 <= max_q <= 32768
            and max_k <= 65536
            and all(
                tensor.shape[1:] == (20, 256)
                and tensor.stride(-1) == 1
                and tensor.stride(1) >= 256
                and tensor.stride(0) == 20 * tensor.stride(1)
                for tensor in (q, k, v)
            )
        ):
            result = self._fixed_fp8(q, k, v, causal)
            if result is not None:
                output, stats = result
                if out is not None:
                    out.copy_(output)
                    output = out
                return (output, stats) if return_lse else output
        return super()._run_cudnn(
            q, k, v, q_offsets, kv_offsets, max_q, max_k, causal, return_lse, out
        )
