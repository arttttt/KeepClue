"""Config.from_env validation — every numeric KEEPCLUE_* fails fast with a named, range-checked error."""
import pytest

from keepclue.infrastructure.config import (
    DEFAULT_RERANKER_FILE,
    RERANKER_OFF,
    Config,
)

# Every numeric KEEPCLUE_* the fixture must clear so a polluted shell can't skew the defaults.
NUMERIC_VARS = [
    "KEEPCLUE_PORT",
    "KEEPCLUE_EMBED_MAX_TOKENS",
    "KEEPCLUE_EMBED_WORKERS",
    "KEEPCLUE_EMBED_QUEUE_MAX",
    "KEEPCLUE_EMBED_MAX_RETRIES",
    "KEEPCLUE_RERANK_TOP_K",
    "KEEPCLUE_GENERATOR_MAX_TOKENS",
    "KEEPCLUE_IDLE_GRACE_SECONDS",
    "KEEPCLUE_IDLE_CHECK_INTERVAL_SECONDS",
    "KEEPCLUE_SERVICE_READY_TIMEOUT",
    "KEEPCLUE_EMBED_DRAIN_TIMEOUT",
]

# (var, a value that must be rejected) — non-numeric and out-of-range, one+ per var.
REJECTED = [
    ("KEEPCLUE_PORT", "notanint"),                      # not an integer
    ("KEEPCLUE_PORT", "0"),                             # < 1
    ("KEEPCLUE_PORT", "99999"),                         # > 65535
    ("KEEPCLUE_EMBED_MAX_TOKENS", "0"),                 # < 1
    ("KEEPCLUE_EMBED_MAX_TOKENS", "-1"),
    ("KEEPCLUE_EMBED_WORKERS", "0"),                    # < 1
    ("KEEPCLUE_EMBED_WORKERS", "lots"),                 # not an integer
    ("KEEPCLUE_EMBED_QUEUE_MAX", "-5"),                 # < 1
    ("KEEPCLUE_EMBED_MAX_RETRIES", "-1"),               # < 0
    ("KEEPCLUE_RERANK_TOP_K", "0"),                     # < 1
    ("KEEPCLUE_GENERATOR_MAX_TOKENS", "0"),             # < 1
    ("KEEPCLUE_IDLE_GRACE_SECONDS", "-1"),              # < 0
    ("KEEPCLUE_IDLE_GRACE_SECONDS", "soon"),            # not a number
    ("KEEPCLUE_IDLE_CHECK_INTERVAL_SECONDS", "0"),      # must be strictly > 0 (0 would busy-loop)
    ("KEEPCLUE_IDLE_CHECK_INTERVAL_SECONDS", "-1"),
    ("KEEPCLUE_SERVICE_READY_TIMEOUT", "0"),            # must be strictly > 0
    ("KEEPCLUE_SERVICE_READY_TIMEOUT", "inf"),          # parses as float but isn't finite
    ("KEEPCLUE_EMBED_DRAIN_TIMEOUT", "-0.5"),           # < 0
    ("KEEPCLUE_EMBED_DRAIN_TIMEOUT", "nan"),            # nan would disable the timeout cap
    ("KEEPCLUE_IDLE_GRACE_SECONDS", "inf"),             # inf grace → the service never idle-exits
    ("KEEPCLUE_IDLE_CHECK_INTERVAL_SECONDS", "nan"),    # nan interval → busy-loop
]

# (var, value, attr, expected) — boundary values that must be ACCEPTED.
ACCEPTED = [
    ("KEEPCLUE_PORT", "1", "port", 1),
    ("KEEPCLUE_PORT", "65535", "port", 65535),
    ("KEEPCLUE_EMBED_WORKERS", "4", "embed_workers", 4),
    ("KEEPCLUE_EMBED_MAX_RETRIES", "0", "embed_max_retries", 0),          # 0 = no retries, valid
    ("KEEPCLUE_IDLE_GRACE_SECONDS", "0", "idle_grace_seconds", 0.0),      # 0 = exit immediately, valid
    ("KEEPCLUE_EMBED_DRAIN_TIMEOUT", "0", "embed_drain_timeout", 0.0),    # 0 = don't wait, valid
    ("KEEPCLUE_IDLE_CHECK_INTERVAL_SECONDS", "0.5", "idle_check_interval_seconds", 0.5),
]


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("KEEPCLUE_DATA_DIR", str(tmp_path))  # keep from_env off the real ~/.keepclue
    for var in NUMERIC_VARS:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def test_defaults_are_valid(env):
    config = Config.from_env()
    assert config.port == 8765
    assert config.embed_workers == 1
    assert config.embed_max_retries == 3
    assert config.idle_check_interval_seconds == 5.0


def test_reranker_is_off_by_default():
    # The dataclass default (independent of the environment) is OFF — the cross-encoder is opt-in
    # (net-mixed + un-gateable on project facts). bge stays the recommended opt-in; its file glob
    # remains the default so opting in needs only KEEPCLUE_RERANKER.
    config = Config(data_dir="/tmp", embedder="hash")
    assert config.reranker == RERANKER_OFF
    assert config.reranker_file == DEFAULT_RERANKER_FILE


@pytest.mark.parametrize("name,value", REJECTED)
def test_invalid_numeric_env_is_rejected_with_a_named_error(env, name, value):
    env.setenv(name, value)
    with pytest.raises(ValueError, match=name):  # the message names the offending var
        Config.from_env()


@pytest.mark.parametrize("name,value,attr,expected", ACCEPTED)
def test_valid_boundary_values_are_accepted(env, name, value, attr, expected):
    env.setenv(name, value)
    assert getattr(Config.from_env(), attr) == expected
