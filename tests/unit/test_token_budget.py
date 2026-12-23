"""The size cap of a memory and of a project's description."""
from __future__ import annotations

import pytest

from keepclue.application.token_budget import TokenBudget


class _Counter:
    """Counts words, so the boundary is exact without a real tokenizer."""

    def count_tokens(self, text: str) -> int:
        return len(text.split())


def test_the_cap_itself_fits_and_one_more_is_rejected_with_advice():
    budget = TokenBudget(_Counter())
    budget.ensure_within("one two", 2, subject="content", advice="condense it")
    with pytest.raises(ValueError) as exc:
        budget.ensure_within("one two three", 2, subject="content", advice="condense it")
    assert "content is 3 tokens, over the 2-token limit" in str(exc.value)
    assert str(exc.value).endswith("; condense it")
