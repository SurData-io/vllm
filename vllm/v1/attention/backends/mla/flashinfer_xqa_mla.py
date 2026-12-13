# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU SM120 MLA decode using XQA and E4M3 KV pages."""

from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm import envs
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import (
    MLACommonBackend,
    MLACommonDecodeMetadata,
    MLACommonImpl,
    MLACommonMetadata,
    MLACommonMetadataBuilder,
    QueryLenSupport,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionCGSupport, AttentionLayer
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)
_PAGE_SIZE = 16
_HEADS = 20
_XQA_HEADS = 128
_LATENT = 512
_ROPE = 64
_WIDTH = _LATENT + _ROPE
_FP8 = torch.float8_e4m3fn
_SEMAPHORE_WORDS = (8 << 20) // 4
_SCRATCH_SPEC = ((120 << 20,), torch.uint8)


def _workspace_specs(rows: int):
    return (
        _SCRATCH_SPEC,
        ((rows, _XQA_HEADS, _WIDTH), _FP8),
        ((rows, _XQA_HEADS, _LATENT), torch.bfloat16),
    )


def _xqa_rows(block_table, seq_lens, query_offsets, num_decode_tokens):
    """Flatten queries, preserving the causal visible length of each row."""
    positions = torch.arange(
        num_decode_tokens, device=block_table.device, dtype=torch.int32
    )
    requests = torch.searchsorted(query_offsets[1:], positions, right=True)
    remaining_queries = query_offsets[requests + 1] - positions - 1
    visible_lens = seq_lens[requests] - remaining_queries

    pages = block_table.index_select(0, requests).clamp_min_(0)
    pages = F.pad(pages, (0, -pages.shape[1] % (128 // _PAGE_SIZE)))
    return pages, visible_lens.unsqueeze(1).view(torch.uint32)


@dataclass
class FlashInferXQADecodeMetadata(MLACommonDecodeMetadata):
    xqa_pages: torch.Tensor
    xqa_visible_lens: torch.Tensor


class FlashInferXQAMetadataBuilder(MLACommonMetadataBuilder[MLACommonMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.NEVER
    query_len_support: ClassVar[QueryLenSupport] = QueryLenSupport.VARLEN

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        parallel = vllm_config.parallel_config
        max_queries = self.reorder_batch_threshold
        if (
            parallel.world_size != 1
            or parallel.data_parallel_size != 1
            or self.dcp_world_size != 1
            or parallel.use_ubatching
            or vllm_config.scheduler_config.async_scheduling
            or envs.VLLM_BATCH_INVARIANT
            or not 1 <= max_queries <= 3
            or self.page_size != _PAGE_SIZE
            or self.num_heads != _HEADS
            or self.mla_dims.kv_lora_rank != _LATENT
            or self.mla_dims.qk_rope_head_dim != _ROPE
        ):
            raise ValueError(
                "FLASHINFER_XQA_MLA requires one SM120 GPU, synchronous GLM MLA, "
                "16-token KV pages, and at most three query tokens per request."
            )
        workspace = current_workspace_manager()
        workspace.get_simultaneous(
            *_workspace_specs(vllm_config.scheduler_config.max_num_seqs * max_queries)
        )
        workspace.get_persistent(
            "flashinfer_xqa_mla_semaphore",
            (_SEMAPHORE_WORDS,),
            torch.uint32,
            zero_init=True,
        )

    def _build_decode(
        self,
        block_table_tensor: torch.Tensor,
        seq_lens_device: torch.Tensor,
        max_seq_len: int,
        query_start_loc_cpu: torch.Tensor,
        query_start_loc_device: torch.Tensor,
        num_decode_tokens: int,
        max_query_len: int,
        dcp_tot_seq_lens_device: torch.Tensor | None,
    ) -> FlashInferXQADecodeMetadata:
        pages, lengths = _xqa_rows(
            block_table_tensor,
            seq_lens_device,
            query_start_loc_device,
            num_decode_tokens,
        )
        return FlashInferXQADecodeMetadata(
            block_table=block_table_tensor,
            seq_lens=seq_lens_device,
            dcp_tot_seq_lens=dcp_tot_seq_lens_device,
            xqa_pages=pages,
            xqa_visible_lens=lengths,
        )


class FlashInferXQAMLABackend(MLACommonBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["fp8", "fp8_e4m3"]

    @staticmethod
    def get_name() -> str:
        return "FLASHINFER_XQA_MLA"

    @staticmethod
    def get_impl_cls() -> type["FlashInferXQAMLAImpl"]:
        return FlashInferXQAMLAImpl

    @staticmethod
    def get_builder_cls() -> type[FlashInferXQAMetadataBuilder]:
        return FlashInferXQAMetadataBuilder

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return tuple(capability) == (12, 0)

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [_WIDTH]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int]:
        return [_PAGE_SIZE]


class FlashInferXQAMLAImpl(MLACommonImpl[MLACommonMetadata]):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # The common MLA path otherwise quantizes the absorbed query with
        # the layer's static scale before XQA can compute its device scale.
        self.supports_quant_query_input = False
        from flashinfer.xqa import xqa_mla

        self._xqa_mla = xqa_mla
        self._sm_count = current_platform.num_compute_units()

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: MLACommonMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        decode = attn_metadata.decode
        assert isinstance(decode, FlashInferXQADecodeMetadata)
        assert attn_metadata.causal
        query = torch.cat(q, dim=-1) if isinstance(q, tuple) else q
        rows = query.shape[0]
        assert query.shape[1:] == (_HEADS, _WIDTH)
        assert kv_c_and_k_pe_cache.dtype == _FP8
        workspace = current_workspace_manager()
        scratch, padded_q, padded_out = workspace.get_simultaneous(
            *_workspace_specs(rows)
        )
        semaphores = workspace.get_persistent(
            "flashinfer_xqa_mla_semaphore", (_SEMAPHORE_WORDS,), torch.uint32
        )

        encoded, q_scale = ops.scaled_fp8_quant(query.reshape(-1, _WIDTH))
        padded_q[:, :_HEADS].copy_(encoded.view(rows, _HEADS, _WIDTH))
        padded_q[:, _HEADS:].zero_()
        cache = kv_c_and_k_pe_cache.unsqueeze(2)
        logger.info_once("Using FlashInfer XQA MLA with device-side FP8 scales")
        self._xqa_mla(
            padded_q.unsqueeze(1),
            cache,
            cache,
            decode.xqa_pages,
            decode.xqa_visible_lens,
            padded_out.unsqueeze(1),
            scratch,
            semaphores,
            _PAGE_SIZE,
            q_scale=q_scale * self.scale,
            kv_scale=layer._k_scale.reshape(1),
            sm_count=self._sm_count,
            enable_pdl=False,
        )
        return padded_out[:, :_HEADS].contiguous(), None
