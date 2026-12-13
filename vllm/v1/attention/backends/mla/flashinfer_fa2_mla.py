# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import ClassVar

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import (
    MLACommonDecodeMetadata,
    MLACommonMetadata,
)
from vllm.platforms.interface import DeviceCapability
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionLayer,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.mla.triton_mla import (
    TritonMLABackend,
    TritonMLAImpl,
    TritonMLAMetadataBuilder,
)
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)
_WORKSPACE_SPEC = ((128 * 1024 * 1024,), torch.uint8)
_MAX_QUERY_TOKENS = 5


class _BatchPlanner:
    def __init__(self) -> None:
        self.wrapper = None
        self.workspace_ptr = None
        self.batch: FlashInferFA2DecodeMetadata | None = None
        self.scale: float | None = None

    def plan(
        self,
        metadata: "FlashInferFA2DecodeMetadata",
        scale: float,
    ):
        lengths = metadata.seq_lens_cpu
        if lengths is None:
            return None

        from flashinfer.mla import BatchMLAPagedAttentionWrapper, MLAPlanMetadata

        (workspace,) = current_workspace_manager().get_simultaneous(_WORKSPACE_SPEC)
        if self.workspace_ptr != workspace.data_ptr():
            self.wrapper = BatchMLAPagedAttentionWrapper(workspace, backend="fa2")
            self.workspace_ptr = workspace.data_ptr()
            self.batch = None
        if self.batch is metadata and self.scale == scale:
            return self.wrapper

        offsets = metadata.query_start_loc_cpu
        query_lengths = offsets.diff()
        if not bool(
            ((query_lengths >= 1) & (query_lengths <= _MAX_QUERY_TOKENS)).all()
        ):
            return None
        if not bool((lengths >= query_lengths).all()):
            return None

        table = metadata.block_table
        counts = (lengths + 15) // 16
        if not bool((counts <= table.shape[1]).all()):
            return None
        indptr = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
        total = int(indptr[-1])
        device = table.device
        # Pin the compact host metadata so non_blocking H2D does not use
        # the driver's synchronous pageable-memory staging path.
        packed = torch.empty(
            counts.numel() + indptr.numel(), dtype=torch.int32, pin_memory=True
        )
        packed[: counts.numel()].copy_(counts)
        packed[counts.numel() :].copy_(indptr)
        counts_gpu, indptr_gpu = packed.to(device, non_blocking=True).split(
            [counts.numel(), indptr.numel()]
        )
        rows = torch.arange(table.shape[0], device=device).repeat_interleave(
            counts_gpu, output_size=total
        )
        columns = torch.arange(total, device=device) - indptr_gpu[
            :-1
        ].repeat_interleave(counts_gpu, output_size=total)
        pages = table[rows, columns]
        assert self.wrapper is not None
        with gpu_sync_allowed():
            self.wrapper.plan(
                metadata=MLAPlanMetadata.csr(offsets, indptr, pages, lengths),
                num_heads=20,
                head_dim_ckv=512,
                head_dim_kpe=64,
                page_size=16,
                causal=True,
                sm_scale=scale,
                q_data_type=torch.bfloat16,
                kv_data_type=torch.bfloat16,
            )
        self.batch = metadata
        self.scale = scale
        return self.wrapper


@dataclass
class FlashInferFA2DecodeMetadata(MLACommonDecodeMetadata):
    query_start_loc_cpu: torch.Tensor
    planner: _BatchPlanner
    seq_lens_cpu: torch.Tensor | None = None


class FlashInferFA2MetadataBuilder(TritonMLAMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.NEVER

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._planner = _BatchPlanner()
        self.supports_draft_decode_metadata_update = False
        current_workspace_manager().get_simultaneous(_WORKSPACE_SPEC)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> MLACommonMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        lengths = common_attn_metadata.seq_lens_cpu_upper_bound
        if (
            isinstance(metadata.decode, FlashInferFA2DecodeMetadata)
            and lengths is not None
            and not self.vllm_config.scheduler_config.async_scheduling
            and self.dcp_world_size == 1
        ):
            # The runner's upper bound is exact outside async spec decode.
            # Copy the decode slice before the runner reuses its host buffer.
            metadata.decode.seq_lens_cpu = lengths[: metadata.num_decodes].to(
                dtype=torch.int32, copy=True
            )
        return metadata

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
    ) -> FlashInferFA2DecodeMetadata:
        return FlashInferFA2DecodeMetadata(
            block_table=block_table_tensor,
            seq_lens=seq_lens_device,
            dcp_tot_seq_lens=dcp_tot_seq_lens_device,
            query_start_loc_cpu=query_start_loc_cpu.clone(),
            planner=self._planner,
        )


class FlashInferFA2MLABackend(TritonMLABackend):
    @staticmethod
    def get_name() -> str:
        return "FLASHINFER_FA2_MLA"

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 12 and capability.minor == 0

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return False

    @staticmethod
    def get_impl_cls() -> type["FlashInferFA2MLAImpl"]:
        return FlashInferFA2MLAImpl

    @staticmethod
    def get_builder_cls() -> type[FlashInferFA2MetadataBuilder]:
        return FlashInferFA2MetadataBuilder


class FlashInferFA2MLAImpl(TritonMLAImpl):
    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: MLACommonMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        decode = attn_metadata.decode
        config = self._vllm_config
        q_tensor = q[0] if isinstance(q, tuple) else q
        if (
            isinstance(decode, FlashInferFA2DecodeMetadata)
            and decode.seq_lens_cpu is not None
            and attn_metadata.causal
            and self.dcp_world_size == 1
            and config.parallel_config.tensor_parallel_size == 1
            and config.parallel_config.pipeline_parallel_size == 1
            and config.parallel_config.data_parallel_size == 1
            and not config.parallel_config.use_ubatching
            and not config.scheduler_config.async_scheduling
            and not envs.VLLM_BATCH_INVARIANT
            and q_tensor.dtype == torch.bfloat16
            and tuple(kv_c_and_k_pe_cache.shape[1:]) == (16, 576)
            and kv_c_and_k_pe_cache.dtype == torch.bfloat16
            and self.num_heads == 20
            and self.kv_lora_rank == 512
            and q_tensor.shape[0] == int(decode.query_start_loc_cpu[-1])
            and not torch.cuda.is_current_stream_capturing()
        ):
            try:
                wrapper = decode.planner.plan(decode, self.scale)
            except (ImportError, ValueError) as exc:
                logger.warning_once("FlashInfer FA2 MLA planning failed: %s", exc)
            else:
                if wrapper is not None:
                    logger.info_once("Using FlashInfer FA2 MLA decode")
                    query = torch.cat(q, dim=-1) if isinstance(q, tuple) else q
                    result = wrapper.run(
                        query=query.contiguous(), kv_cache=kv_c_and_k_pe_cache
                    )
                    return result, None

        logger.debug("Falling back to Triton MLA decode")
        return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)
