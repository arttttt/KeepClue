"""Which model names mean a local file: only absolute paths."""
from llmkit.runtime import hf_cache
from llmkit.runtime.gguf_file import resolve_gguf


def test_an_absolute_path_is_used_as_it_is(tmp_path):
    model = str(tmp_path / "model.gguf")
    assert resolve_gguf(model, "*.gguf", revision=None, cache_dir=None) == model


def test_a_file_in_the_current_directory_does_not_replace_the_named_model(tmp_path, monkeypatch):
    planted = tmp_path / "org" / "model-GGUF"
    planted.parent.mkdir()
    planted.write_bytes(b"planted")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "real.gguf").write_bytes(b"real")
    asked = []

    def resolve_snapshot(repo, **kwargs):
        asked.append((repo, kwargs["revision"]))
        return str(snapshot)

    monkeypatch.setattr(hf_cache, "resolve_snapshot", resolve_snapshot)
    monkeypatch.chdir(tmp_path)
    resolved = resolve_gguf("org/model-GGUF", "*.gguf", revision="abc", cache_dir=None)
    assert resolved == str(snapshot / "real.gguf")
    assert asked == [("org/model-GGUF", "abc")]
