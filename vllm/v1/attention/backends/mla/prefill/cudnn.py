# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in cuDNN SDPA for long BF16 MLA prefill on SM120."""

from typing import TYPE_CHECKING, ClassVar

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.v1.attention.backends.mla.prefill.base import MLADimensions
from vllm.v1.attention.backends.mla.prefill.flash_attn import FlashAttnPrefillBackend
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention.mla_attention import (
        MLACommonPrefillMetadata,
    )
    from vllm.platforms.interface import DeviceCapability

logger = init_logger(__name__)
_WORKSPACE_SPEC = ((128 << 20,), torch.uint8)
_MIN_ATTENTION_PAIRS = 32 * 1024 * 1024


def _use_cudnn(q_lengths: list[int], kv_lengths: list[int], causal: bool) -> bool:
    if not q_lengths or len(q_lengths) != len(kv_lengths):
        return False
    if any(q <= 0 or k <= 0 for q, k in zip(q_lengths, kv_lengths)):
        return False
    if causal:
        if q_lengths != kv_lengths:
            return False
        pairs = sum(q * (q + 1) // 2 for q in q_lengths)
    else:
        pairs = sum(q * k for q, k in zip(q_lengths, kv_lengths))
    return pairs >= _MIN_ATTENTION_PAIRS


class CudnnMLAPrefillBackend(FlashAttnPrefillBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]

    @staticmethod
    def get_name() -> str:
        return "CUDNN"

    @classmethod
    def supports_compute_capability(cls, device_capability: "DeviceCapability | None"):
        return device_capability is not None and tuple(device_capability) == (12, 0)

    @classmethod
    def supports_mla_dimensions(cls, mla_dimensions: MLADimensions) -> bool:
        return mla_dimensions == MLADimensions(
            qk_nope_head_dim=192, qk_rope_head_dim=64, v_head_dim=256
        )

    @classmethod
    def is_available(cls) -> bool:
        if not super().is_available() or (torch.backends.cudnn.version() or 0) < 92400:
            return False
        try:
            from flashinfer.cudnn import cudnn_batch_prefill_with_kv_cache
        except ImportError:
            return False
        return callable(cudnn_batch_prefill_with_kv_cache)

    def prepare_metadata(self, prefill_metadata: "MLACommonPrefillMetadata") -> None:
        super().prepare_metadata(prefill_metadata)
        parallel = self.vllm_config.parallel_config
        q_lengths = prefill_metadata.query_lens_cpu
        self._cudnn_new_tokens = False
        self._cudnn_chunks: set[int] = set()
        if (
            q_lengths is None
            or envs.VLLM_BATCH_INVARIANT
            or self.num_heads != 20
            or parallel.world_size != 1
            or parallel.data_parallel_size != 1
            or parallel.use_ubatching
            or parallel.decode_context_parallel_size != 1
        ):
            return
        lengths = q_lengths.tolist()
        self._cudnn_new_tokens = _use_cudnn(lengths, lengths, causal=True)
        contexts = prefill_metadata.chunked_context
        if contexts:
            self._cudnn_chunks = {
                chunk.index
                for chunk in contexts.chunks
                if chunk.all_rows_active
                and _use_cudnn(
                    lengths[chunk.request_slice], chunk.seq_lens.tolist(), causal=False
                )
            }
        # Reserve during dummy/profile builds as well so the workspace is
        # included in the runner's memory budget before it gets locked.
        current_workspace_manager().get_simultaneous(_WORKSPACE_SPEC)

    def _run_cudnn(
        self, q, k, v, q_offsets, kv_offsets, max_q, max_k, causal, return_lse, out
    ):
        from flashinfer.cudnn import cudnn_batch_prefill_with_kv_cache

        (workspace,) = current_workspace_manager().get_simultaneous(_WORKSPACE_SPEC)
        q_lengths = q_offsets.diff()
        kv_lengths = q_lengths if causal else kv_offsets.diff()
        # The ragged cuDNN graph associates the token offsets with the
        # stats tensor even when the caller only consumes the attention output.
        lse = torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
        logger.info_once("Using cuDNN SDPA for long MLA prefill")
        result, stats = cudnn_batch_prefill_with_kv_cache(
            q,
            k,
            v,
            self.scale,
            workspace,
            max_token_per_sequence=max_q,
            max_sequence_kv=max_k,
            actual_seq_lens_q=q_lengths,
            actual_seq_lens_kv=kv_lengths,
            batch_offsets_q=q_offsets,
            batch_offsets_k=kv_offsets,
            batch_offsets_stats=q_offsets,
            batch_offsets_units="tokens",
            causal=causal,
            return_lse=True,
            lse_base="ln",
            lse=lse,
        )
        if out is not None:
            out.copy_(result)
            result = out
        if return_lse:
            assert stats is not None
            # The FlashAttention merge consumes [heads, packed query tokens].
            return result, stats.T.contiguous()
        return result

    def run_prefill_new_tokens(
        self, q, k, v, return_softmax_lse, out=None, output_scale=None
    ):
        if (
            self._cudnn_new_tokens
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and output_scale is None
            and not torch.cuda.is_current_stream_capturing()
        ):
            meta = self._prefill_metadata
            return self._run_cudnn(
                q,
                k,
                v,
                meta.query_start_loc,
                meta.query_start_loc,
                meta.max_query_len,
                meta.max_query_len,
                True,
                return_softmax_lse,
                out,
            )
        return super().run_prefill_new_tokens(
            q, k, v, return_softmax_lse, out, output_scale
        )

    def run_prefill_context_chunk(self, chunk, q, k, v, out=None):
        if (
            chunk.index in self._cudnn_chunks
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and not torch.cuda.is_current_stream_capturing()
        ):
            return self._run_cudnn(
                q,
                k,
                v,
                chunk.query_start_loc,
                chunk.cu_seq_lens,
                chunk.max_query_len,
                chunk.max_seq_len,
                False,
                True,
                out,
            )
        return super().run_prefill_context_chunk(chunk, q, k, v, out)
