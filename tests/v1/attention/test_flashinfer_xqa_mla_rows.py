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


def test_xqa_rows_reflect_rollback_after_requests_change_order():
    table = torch.tensor([[3, 7, 11], [8, 6, -1]], dtype=torch.int32)
    q_offsets = torch.tensor([0, 2, 3], dtype=torch.int32)
    lengths = torch.tensor([33, 16], dtype=torch.int32)

    _, previous = _xqa_rows(table, lengths, q_offsets, 3)

    # Keep the reclaimed third page in the table. Rejected draft tokens stop
    # contributing to visible attention as soon as the true extent contracts.
    q_offsets = torch.tensor([0, 1, 3], dtype=torch.int32)
    lengths = torch.tensor([17, 32], dtype=torch.int32)
    pages, current = _xqa_rows(table.flip(0), lengths, q_offsets, 3)

    assert previous.flatten().tolist() == [32, 33, 16]
    assert current.flatten().tolist() == [17, 31, 32]
    assert pages[:, :3].tolist() == [[8, 6, 0], [3, 7, 11], [3, 7, 11]]
