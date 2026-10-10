# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2025 sgl-project
# SPDX-FileCopyrightText: Copyright (c) 2026 The LongSpark Authors
# Adapted from LongSpark's SpecForge Global16/Raw256 implementation.
# See LICENSE in this directory for the original license.
"""Source-wise attention statistics for LongSpark's bounded target memory."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass
class AttentionStatistics:
    max_logits: torch.Tensor
    normalizer: torch.Tensor
    weighted_values: torch.Tensor

    def output(self) -> torch.Tensor:
        return (
            self.weighted_values
            / self.normalizer.clamp_min(torch.finfo(self.weighted_values.dtype).tiny)[
                ..., None
            ]
        )


def attention_statistics_from_4d(
    *,
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    attention_mask: torch.Tensor,
) -> AttentionStatistics:
    """Compute statistics for one layer: Q [B,Hq,Q,D], K/V [B,Hkv,K,D]."""
    if query.ndim != 4 or keys.ndim != 4 or values.shape != keys.shape:
        raise ValueError("4-D query/K/V tensors are required")
    statistics = _attention_statistics(
        query=query[:, None],
        keys=keys[:, None],
        values=values[:, None],
        attention_mask=attention_mask,
    )
    return AttentionStatistics(
        statistics.max_logits[:, 0],
        statistics.normalizer[:, 0],
        statistics.weighted_values[:, 0],
    )


def merge_normalized_attention(
    parts: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge outputs and log normalizers, giving masked sources zero weight."""
    if not parts:
        raise ValueError("at least one normalized attention part is required")
    first_output, first_lse = parts[0]
    if first_output.shape[:-1] != first_lse.shape:
        raise ValueError("normalized output and logsumexp shapes do not align")
    for output, lse in parts[1:]:
        if output.shape != first_output.shape or lse.shape != first_lse.shape:
            raise ValueError("all normalized attention parts must have matching shapes")
    accumulator_dtype = (
        torch.float64
        if any(
            output.dtype == torch.float64 or lse.dtype == torch.float64
            for output, lse in parts
        )
        else torch.float32
    )
    lse_stack = torch.stack([lse.to(accumulator_dtype) for _, lse in parts], dim=0)
    merged_lse = torch.logsumexp(lse_stack, dim=0)
    safe_lse = torch.where(
        torch.isfinite(merged_lse), merged_lse, torch.zeros_like(merged_lse)
    )
    merged_output = torch.zeros_like(first_output, dtype=accumulator_dtype)
    for output, lse in parts:
        contribution = torch.where(
            torch.isfinite(lse),
            torch.exp(lse.to(accumulator_dtype) - safe_lse),
            torch.zeros_like(safe_lse),
        )
        merged_output = merged_output + contribution[..., None] * output.to(
            accumulator_dtype
        )
    return merged_output.to(first_output.dtype), merged_lse


def _attention_statistics(
    *,
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    attention_mask: torch.Tensor,
) -> AttentionStatistics:
    """Compute GQA statistics without expanding or concatenating K/V.

    K/V contractions retain the checkpoint dtype; scores and accumulators use
    FP32. Changing that order alters the BF16 checkpoint's proposal logits.
    """
    if query.ndim != 5 or keys.ndim != 5 or values.shape != keys.shape:
        raise ValueError("query and matching K/V tensors must be rank 5")
    batch, layers, query_heads, query_rows, head_dim = query.shape
    key_batch, key_layers, kv_heads, key_rows, key_head_dim = keys.shape
    if (key_batch, key_layers, key_head_dim) != (batch, layers, head_dim):
        raise ValueError("query and K/V batch/layer/head dimensions must align")
    if query_heads % kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    if attention_mask.dtype != torch.bool or attention_mask.shape != (
        batch,
        query_rows,
        key_rows,
    ):
        raise ValueError("attention_mask must be boolean [batch, queries, keys]")
    query_for_scores = query if query.dtype == keys.dtype else query.to(keys.dtype)
    groups = query_heads // kv_heads
    grouped_query = query_for_scores.reshape(
        batch, layers, kv_heads, groups, query_rows, head_dim
    )
    scores = torch.einsum("blhgrd,blhtd->blhgrt", grouped_query, keys).reshape(
        batch, layers, query_heads, query_rows, key_rows
    )
    accumulator_dtype = (
        torch.float64
        if keys.dtype == torch.float64 or query.dtype == torch.float64
        else torch.float32
    )
    scores = scores.to(accumulator_dtype) * (head_dim**-0.5)
    expanded_mask = attention_mask[:, None, None, :, :]
    has_visible_key = attention_mask.any(dim=-1)[:, None, None, :]
    masked_scores = scores.masked_fill(~expanded_mask, float("-inf"))
    max_logits = masked_scores.max(dim=-1).values
    safe_max = torch.where(has_visible_key, max_logits, torch.zeros_like(max_logits))
    weights = torch.exp(scores - safe_max[..., None]).masked_fill(~expanded_mask, 0)
    normalizer = weights.sum(dim=-1)
    grouped_weights = weights.to(values.dtype).reshape(
        batch, layers, kv_heads, groups, query_rows, key_rows
    )
    weighted_values = torch.einsum(
        "blhgrt,blhtd->blhgrd", grouped_weights, values
    ).reshape(batch, layers, query_heads, query_rows, head_dim)
    return AttentionStatistics(
        torch.where(has_visible_key, max_logits, torch.zeros_like(max_logits)),
        normalizer,
        weighted_values.to(accumulator_dtype),
    )
