"""The search rerank gate: rerank only an ambiguous result (weak top hit OR channel split)."""
from __future__ import annotations

import pytest

from keepclue.application.fusion.results import RetrievalSignals
from keepclue.application.search.rerank_policy import RerankPolicy


@pytest.mark.parametrize("dense_top1, agree, reranked", [
    (0.30, True, True),
    (0.90, False, True),
    (0.90, True, False),
    (0.45, True, False),  # the floor itself is not below it
])
def test_reranks_a_weak_top_hit_or_a_disagreement(dense_top1, agree, reranked):
    signals = RetrievalSignals(
        dense_top1=dense_top1, dense_margin=0.0, agree=agree, overlap=0.0, n_dense=5, n_lexical=5,
    )
    assert RerankPolicy(dense_top1_floor=0.45).should_rerank(signals) is reranked
