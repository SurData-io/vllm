# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerical coverage for paged SM120 FlashInfer FA2 decode."""

from itertools import accumulate

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.flashinfer_fa2_mla import (
    FlashInferFA2DecodeMetadata,
    _BatchPlanner,
)
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() != (12, 0),
    reason="FlashInfer FA2 MLA candidate uses SM120",
)
@pytest.mark.parametrize("query_lengths", [(1, 2, 3), (1, 4, 5)])
def test_flashinfer_fa2_decode_replans_for_new_page_table(query_lengths):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(654)
    cache = torch.randn(
        6, 16, 576, device=device, dtype=torch.bfloat16, generator=generator
    )
    ends = list(accumulate(query_lengths))
    starts = [0, *ends[:-1]]
    query = torch.randn(
        ends[-1], 20, 576, device=device, dtype=torch.bfloat16, generator=generator
    )
    q_offsets = torch.tensor([0, *ends], dtype=torch.int32)
    lengths = torch.tensor([17, 33, 16], dtype=torch.int32)
    seq_lens = torch.zeros_like(lengths, device=device)
    scale = 256**-0.5
    init_workspace_manager(device)
    try:
        planner = _BatchPlanner()
        for rows in ([[3, 0], [5, 1, 4], [2]], [[2, 4], [1, 3, 0], [5]]):
            table = torch.tensor(
                [row + [-1] * (3 - len(row)) for row in rows],
                dtype=torch.int32,
                device=device,
            )
            meta = FlashInferFA2DecodeMetadata(
                block_table=table,
                seq_lens=seq_lens,
                dcp_tot_seq_lens=None,
                query_start_loc_cpu=q_offsets,
                planner=planner,
            )
            assert planner.plan(meta, scale) is None
            meta.seq_lens_cpu = lengths
            wrapper = planner.plan(meta, scale)
            assert wrapper is not None
            actual = wrapper.run(query=query, kv_cache=cache).float()
            expected = []
            for pages, length, start, stop in zip(
                rows, [17, 33, 16], starts, ends, strict=True
            ):
                tokens = cache[pages].reshape(-1, 576).float()
                for index in range(start, stop):
                    visible = length - (stop - index - 1)
                    kv = tokens[:visible]
                    weights = torch.softmax(query[index].float() @ kv.T * scale, -1)
                    expected.append(weights @ kv[:, :512])
            torch.testing.assert_close(
                actual, torch.stack(expected), atol=0.004, rtol=0.008
            )
    finally:
        reset_workspace_manager()
