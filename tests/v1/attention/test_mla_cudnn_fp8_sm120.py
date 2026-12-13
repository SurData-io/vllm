# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerical coverage for fixed-layout cuDNN FP8 MLA prefill."""

import pytest
import torch

from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() != (12, 0),
    reason="fixed-layout FP8 MLA candidate uses SM120",
)
@pytest.mark.parametrize("causal", (True, False))
@pytest.mark.parametrize("reject_nhd_output", (False, True))
def test_fixed_layout_fp8_prefill_reuses_plan_with_fresh_output(
    causal, reject_nhd_output, monkeypatch
):
    from vllm.config import VllmConfig
    from vllm.v1.attention.backends.mla.prefill.cudnn_fp8 import (
        CudnnFP8MLAPrefillBackend,
    )
    from vllm.v1.attention.backends.mla.prefill.flash_attn import (
        FlashAttnPrefillBackend,
    )
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    if not CudnnFP8MLAPrefillBackend.is_available():
        pytest.skip("requires cuDNN >= 9.29 and frontend >= 1.33")

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(314)
    params = dict(
        num_heads=20,
        scale=256**-0.5,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        vllm_config=VllmConfig(),
    )
    candidate = CudnnFP8MLAPrefillBackend(**params)
    reference = FlashAttnPrefillBackend(**params)
    length = 8192
    offsets = torch.tensor([0, length], dtype=torch.int32, device=device)
    original_build_plan = candidate._build_plan
    layout_attempts = []

    def try_layout(inputs, factors, shape, stride, stats, is_causal):
        layout_attempts.append(stride)
        if reject_nhd_output and stride[1] == shape[-1]:
            return None
        return original_build_plan(inputs, factors, shape, stride, stats, is_causal)

    monkeypatch.setattr(candidate, "_build_plan", try_layout)

    def rand(dim):
        return torch.randn(
            length, 20, dim, dtype=torch.bfloat16, device=device, generator=generator
        )

    q, k, v = rand(256), rand(256), rand(448)[..., 192:]
    init_workspace_manager(device)
    try:
        first = candidate._fixed_fp8(q, k, v, causal)
        assert first is not None
        output, stats = first
        assert layout_attempts[0] == (length * 20 * 256, 256, 20 * 256, 1)
        if reject_nhd_output:
            assert layout_attempts == [
                (length * 20 * 256, 256, 20 * 256, 1),
                (length * 20 * 256, length * 256, 256, 1),
            ]
        initial_attempts = len(layout_attempts)
        expected, expected_stats = reference._flash_attn_varlen_diff_headdims(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=offsets,
            cu_seqlens_k=offsets,
            max_seqlen_q=length,
            max_seqlen_k=length,
            causal=causal,
            softmax_scale=params["scale"],
            return_softmax_lse=True,
        )
        rel_error = (output.float() - expected.float()).norm() / expected.float().norm()
        assert rel_error < 0.07
        assert (stats - expected_stats).abs().mean() < 0.08

        zero_v = torch.empty_strided(v.shape, v.stride(), dtype=v.dtype, device=device)
        zero_v.zero_()
        zeroed = candidate._fixed_fp8(torch.zeros_like(q), k, zero_v, causal)
        assert zeroed is not None
        assert len(layout_attempts) == initial_attempts
        assert not torch.count_nonzero(zeroed[0])
        assert torch.isfinite(zeroed[1]).all()
        assert output.stride() == zeroed[0].stride() == (20 * 256, 256, 1)
        merged = torch.empty_like(output)
        merge_attn_states(merged, output, stats, zeroed[0], zeroed[1])
        weight = (stats - torch.logaddexp(stats, zeroed[1])).exp().T.unsqueeze(-1)
        torch.testing.assert_close(merged, (output.float() * weight).to(output.dtype))
        assert output.data_ptr() != zeroed[0].data_ptr()
        assert torch.count_nonzero(output)
        q[0, 0, 0] = torch.inf
        assert candidate._fixed_fp8(q, k, v, causal) is None
    finally:
        reset_workspace_manager()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA allocator")
def test_fp8_strided_v_peak_avoids_full_tensor_copy():
    from vllm.v1.attention.backends.mla.prefill.cudnn_fp8 import _absolute_peak

    value = torch.zeros((8192, 20, 448), dtype=torch.bfloat16, device="cuda")
    view = value[..., 192:]
    view[-1, -1, -1] = -7.0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    peak = _absolute_peak(view)
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - before < 16 << 20
    assert peak.item() == 7.0

    view[-2, 0, 1] = torch.nan
    assert torch.isnan(_absolute_peak(view))


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() != (12, 0),
    reason="tests the SM120 FlashAttention fallback",
)
def test_flash_attn_equal_head_dims_use_strided_values_and_out(monkeypatch):
    from types import SimpleNamespace

    from vllm.config import VllmConfig
    from vllm.v1.attention.backends.mla.prefill import flash_attn

    monkeypatch.setattr(flash_attn, "get_flash_attn_version", lambda **kwargs: 2)
    params = dict(
        num_heads=20,
        scale=256**-0.5,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        vllm_config=VllmConfig(),
    )
    backend = flash_attn.FlashAttnPrefillBackend(v_head_dim=256, **params)
    narrower = flash_attn.FlashAttnPrefillBackend(v_head_dim=192, **params)
    assert backend.supports_out()
    assert not narrower.supports_out()

    def rand(length, width):
        return torch.randn((length, 20, width), device="cuda", dtype=torch.bfloat16)

    q, k, v = rand(128, 256), rand(512, 256), rand(512, 448)[..., 192:]
    chunk = SimpleNamespace(
        query_start_loc=torch.tensor([0, 128], dtype=torch.int32, device="cuda"),
        cu_seq_lens=torch.tensor([0, 512], dtype=torch.int32, device="cuda"),
        max_query_len=128,
        max_seq_len=512,
    )
    reference, reference_lse = backend.run_prefill_context_chunk(
        chunk, q, k, torch.nn.functional.pad(v, [0, 0])
    )
    out = torch.empty_like(reference)
    actual, actual_lse = backend.run_prefill_context_chunk(chunk, q, k, v, out=out)
    assert actual.data_ptr() == out.data_ptr()
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(actual_lse, reference_lse)
