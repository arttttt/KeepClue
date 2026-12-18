from datetime import date

from tools.release_version import next_tag


def test_first_release_uses_a_padded_date_and_ignores_unrelated_tags():
    tags = ["0.4.0", "2026.01.31.3", "v2026.02.01", "2026.02.01-rc1", "2026x02x01"]
    assert next_tag(date(2026, 2, 1), tags) == "2026.02.01"


def test_second_release_starts_at_one():
    assert next_tag(date(2026, 12, 19), ["2026.12.19"]) == "2026.12.19.1"


def test_use_highest_numeric_suffix_even_with_gaps_and_missing_base_tag():
    tags = ["2026.12.19.10", "2026.12.19.9", "2026.12.19.11.2", "2026.12.20.15"]
    assert next_tag(date(2026, 12, 19), tags) == "2026.12.19.11"
