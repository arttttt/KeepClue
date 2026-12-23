"""Which model file the settings lead to. Nothing is downloaded or loaded.

A model named by a Hugging Face repository must be pinned to one revision, so what runs
does not change by itself.
"""
import pytest

from keepclue.infrastructure.composition import _build_generator, _build_reranker
from keepclue.infrastructure.config import (
    DEFAULT_GENERATOR,
    DEFAULT_GENERATOR_REVISION,
    DEFAULT_RERANKER,
    DEFAULT_RERANKER_FILE,
    DEFAULT_RERANKER_REVISION,
    Config,
)

_BUILD = {"GENERATOR": _build_generator, "RERANKER": _build_reranker}
_ROLES = pytest.mark.parametrize("role", list(_BUILD))


@pytest.fixture
def source_of(tmp_path, monkeypatch):
    """The model source a role is built from, given its KEEPCLUE_* settings."""
    monkeypatch.setenv("KEEPCLUE_DATA_DIR", str(tmp_path))
    built = []
    monkeypatch.setattr("llmkit.build.build_generator", built.append)
    monkeypatch.setattr("llmkit.build.build_reranker", built.append)

    def source_of(role, model, revision=None):
        monkeypatch.setenv(f"KEEPCLUE_{role}", model)
        monkeypatch.delenv(f"KEEPCLUE_{role}_FILE", raising=False)
        monkeypatch.delenv(f"KEEPCLUE_{role}_REVISION", raising=False)
        if revision:
            monkeypatch.setenv(f"KEEPCLUE_{role}_REVISION", revision)
        _BUILD[role](Config.from_env())
        return built.pop().source

    return source_of


def test_our_own_models_are_pinned(source_of):
    assert source_of("GENERATOR", DEFAULT_GENERATOR).revision == DEFAULT_GENERATOR_REVISION
    reranker = source_of("RERANKER", DEFAULT_RERANKER)
    assert reranker.revision == DEFAULT_RERANKER_REVISION
    assert reranker.filename == DEFAULT_RERANKER_FILE


@_ROLES
def test_another_repository_needs_a_revision(source_of, role):
    with pytest.raises(ValueError, match=f"KEEPCLUE_{role}_REVISION.*absolute path"):
        source_of(role, "org/custom-gguf")
    assert source_of(role, "org/custom-gguf", "a-commit").revision == "a-commit"


@_ROLES
def test_a_local_file_needs_no_revision(source_of, role, tmp_path):
    model = tmp_path / "model.gguf"
    model.touch()
    assert source_of(role, str(model)).revision is None


@_ROLES
def test_off_builds_nothing(role):
    settings = {role.lower(): "off"}
    assert _BUILD[role](Config(data_dir="/tmp", embedder="hash", **settings)) is None
