"""The model that writes recall summaries, built as the service builds it (downloads weights)."""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.heavy


def test_the_default_generator_answers_from_what_it_is_given(tmp_path):
    from keepclue.infrastructure.composition import _build_generator
    from keepclue.infrastructure.config import Config

    generator = _build_generator(
        Config(data_dir=str(tmp_path), embedder="hash", models_dir=str(tmp_path))
    )

    answer = generator.generate(
        "The login service is called Heron. What is the login service called? "
        "Reply with the name only.",
        max_tokens=16,
    )

    assert "heron" in answer.lower()
