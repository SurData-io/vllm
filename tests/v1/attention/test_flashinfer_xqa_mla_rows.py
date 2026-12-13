# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the visible pages and causal extents of the XQA decode adapter."""

import torch

from vllm.v1.attention.backends.mla.flashinfer_xqa_mla import _xqa_rows


def test_xqa_rows_cover_their_own_causal_tokens():
    table = torch.tensor([[12, -1, -1], [3, 7, -1], [8, 6, 11]], dtype=torch.int32)
    lengths = torch.tensor([16, 29, 33], dtype=torch.int32)
    offsets = torch.tensor([0, 1, 3, 6], dtype=torch.int32)
    pages, visible = _xqa_rows(table, lengths, offsets, 6)

    assert pages.shape == (6, 8)
    assert pages[:, :3].tolist() == [
        [12, 0, 0],
        [3, 7, 0],
        [3, 7, 0],
        [8, 6, 11],
        [8, 6, 11],
        [8, 6, 11],
    ]
    assert pages[:, 3:].count_nonzero() == 0
    assert visible.dtype == torch.uint32 and visible.shape == (6, 1)
    assert visible.flatten().tolist() == [16, 28, 29, 31, 32, 33]
