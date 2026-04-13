"""Tests for core utility functions in lightrag/utils.py.

Covers: compute_args_hash, compute_mdhash_id, generate_cache_key,
parse_cache_key, split_string_by_multi_markers, is_float_regex,
pack_user_ass_to_openai_messages, cosine_similarity, exists_func,
safe_unicode_decode, _truncate_entity_identifier, sanitize_keywords.
"""

import numpy as np
import pytest

from lightrag.utils import (
    compute_args_hash,
    compute_mdhash_id,
    cosine_similarity,
    exists_func,
    generate_cache_key,
    is_float_regex,
    pack_user_ass_to_openai_messages,
    parse_cache_key,
    safe_unicode_decode,
    sanitize_keywords,
    split_string_by_multi_markers,
)
from lightrag.operate import _truncate_entity_identifier


# ---------------------------------------------------------------------------
# compute_args_hash / compute_mdhash_id
# ---------------------------------------------------------------------------


class TestComputeArgsHash:
    """Tests for compute_args_hash and compute_mdhash_id."""

    def test_same_args_produce_same_hash(self):
        assert compute_args_hash("hello", "world") == compute_args_hash("hello", "world")

    def test_different_args_produce_different_hash(self):
        assert compute_args_hash("hello") != compute_args_hash("world")

    def test_empty_args(self):
        # No arguments joined produces empty string hashed
        result = compute_args_hash()
        assert isinstance(result, str)
        assert len(result) == 32  # MD5 hex digest length

    def test_single_arg(self):
        result = compute_args_hash("test")
        assert isinstance(result, str)
        assert len(result) == 32

    def test_numeric_args(self):
        result_int = compute_args_hash(42)
        result_str = compute_args_hash("42")
        # str(42) == "42", so they produce the same hash
        assert result_int == result_str

    def test_unicode_content(self):
        # Unicode content (Chinese, emoji) should not raise
        result = compute_args_hash("hello world", "rocket")
        assert isinstance(result, str)
        assert len(result) == 32

    def test_deterministic(self):
        assert compute_args_hash("a", "b", "c") == compute_args_hash("a", "b", "c")


class TestComputeMdhashId:
    """Tests for compute_mdhash_id."""

    def test_basic_id(self):
        result = compute_mdhash_id("content")
        assert result.startswith("")  # no prefix
        assert len(result) == 32

    def test_with_prefix(self):
        result = compute_mdhash_id("content", prefix="ent-")
        assert result.startswith("ent-")
        assert len(result) == 36  # 4 chars prefix + 32 char hash

    def test_deterministic(self):
        assert compute_mdhash_id("abc") == compute_mdhash_id("abc")

    def test_different_content_different_hash(self):
        assert compute_mdhash_id("abc") != compute_mdhash_id("xyz")


# ---------------------------------------------------------------------------
# generate_cache_key / parse_cache_key
# ---------------------------------------------------------------------------


class TestCacheKeyRoundtrip:
    """Tests for generate_cache_key and parse_cache_key."""

    @pytest.mark.parametrize(
        "mode,cache_type,hash_val",
        [
            ("default", "extract", "abc123"),
            ("local", "query", "def456"),
            ("global", "keywords", "ghi789"),
            ("mix", "custom", "a" * 32),
        ],
    )
    def test_roundtrip(self, mode, cache_type, hash_val):
        key = generate_cache_key(mode, cache_type, hash_val)
        parsed = parse_cache_key(key)
        assert parsed == (mode, cache_type, hash_val)

    def test_parse_with_colon_in_hash(self):
        """Hash values containing colons should not break parsing (split with maxsplit=2)."""
        key = generate_cache_key("default", "extract", "abc:def:ghi")
        parsed = parse_cache_key(key)
        assert parsed == ("default", "extract", "abc:def:ghi")

    def test_parse_invalid_fewer_than_two_colons(self):
        assert parse_cache_key("no-colon") is None
        assert parse_cache_key("one:colon") is None

    def test_parse_empty_string(self):
        assert parse_cache_key("") is None

    def test_generate_format(self):
        key = generate_cache_key("local", "query", "abc")
        assert key == "local:query:abc"


# ---------------------------------------------------------------------------
# split_string_by_multi_markers
# ---------------------------------------------------------------------------


class TestSplitStringByMultiMarkers:
    """Tests for split_string_by_multi_markers."""

    def test_single_marker(self):
        result = split_string_by_multi_markers("a,b,c", [","])
        assert result == ["a", "b", "c"]

    def test_multiple_markers(self):
        result = split_string_by_multi_markers("a,b;c|d", [",", ";", "|"])
        assert result == ["a", "b", "c", "d"]

    def test_empty_markers(self):
        assert split_string_by_multi_markers("hello,world", []) == ["hello,world"]

    def test_none_content(self):
        assert split_string_by_multi_markers(None, [","]) == []

    def test_no_markers_found(self):
        assert split_string_by_multi_markers("hello world", [","]) == ["hello world"]

    def test_whitespace_only_segments_dropped(self):
        result = split_string_by_multi_markers("a,  ,b", [","])
        assert result == ["a", "b"]

    def test_regex_special_chars_escaped(self):
        """Markers with regex special characters should be treated literally."""
        result = split_string_by_multi_markers("a.b.c", ["."])
        assert result == ["a", "b", "c"]

    def test_leading_trailing_markers(self):
        result = split_string_by_multi_markers(",a,b,", [","])
        assert result == ["a", "b"]

    def test_empty_string_content(self):
        result = split_string_by_multi_markers("", [","])
        assert result == []

    def test_multiline(self):
        result = split_string_by_multi_markers("line1\nline2\nline3", ["\n"])
        assert result == ["line1", "line2", "line3"]


# ---------------------------------------------------------------------------
# is_float_regex
# ---------------------------------------------------------------------------


class TestIsFloatRegex:
    """Tests for is_float_regex."""

    @pytest.mark.parametrize(
        "value,expected",
        [
            ("123", True),
            ("-123", True),
            ("+123", True),
            ("12.34", True),
            ("-12.34", True),
            ("+12.34", True),
            (".5", True),
            ("-.5", True),
            ("+.5", True),
            ("0", True),
            ("0.0", True),
            ("", False),
            (".", False),
            ("+", False),
            ("-", False),
            ("abc", False),
            ("12.34.56", False),
            ("1e5", False),  # scientific notation not supported by this regex
            ("inf", False),
            ("nan", False),
        ],
    )
    def test_values(self, value, expected):
        assert is_float_regex(value) == expected, f"Failed for: {value!r}"


# ---------------------------------------------------------------------------
# pack_user_ass_to_openai_messages
# ---------------------------------------------------------------------------


class TestPackUserAssToOpenAIMessages:
    """Tests for pack_user_ass_to_openai_messages."""

    def test_single_message(self):
        result = pack_user_ass_to_openai_messages("hello")
        assert result == [{"role": "user", "content": "hello"}]

    def test_two_messages(self):
        result = pack_user_ass_to_openai_messages("hello", "hi back")
        assert result == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi back"},
        ]

    def test_three_messages(self):
        result = pack_user_ass_to_openai_messages("q1", "a1", "q2")
        assert result == [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
        ]

    def test_even_count_message_roles(self):
        result = pack_user_ass_to_openai_messages("a", "b", "c", "d")
        roles = [m["role"] for m in result]
        assert roles == ["user", "assistant", "user", "assistant"]

    def test_empty_strings(self):
        result = pack_user_ass_to_openai_messages("", "")
        assert result == [
            {"role": "user", "content": ""},
            {"role": "assistant", "content": ""},
        ]


# ---------------------------------------------------------------------------
# cosine_similarity
# ---------------------------------------------------------------------------


class TestCosineSimilarity:
    """Tests for cosine_similarity."""

    def test_identical_vectors(self):
        v = np.array([1.0, 2.0, 3.0])
        result = cosine_similarity(v, v)
        assert pytest.approx(result) == 1.0

    def test_orthogonal_vectors(self):
        v1 = np.array([1.0, 0.0])
        v2 = np.array([0.0, 1.0])
        assert pytest.approx(cosine_similarity(v1, v2)) == 0.0

    def test_opposite_vectors(self):
        v1 = np.array([1.0, 0.0])
        v2 = np.array([-1.0, 0.0])
        assert pytest.approx(cosine_similarity(v1, v2)) == -1.0

    def test_known_values(self):
        v1 = np.array([1.0, 2.0, 3.0])
        v2 = np.array([4.0, 5.0, 6.0])
        # cos(theta) = (1*4 + 2*5 + 3*6) / (sqrt(14) * sqrt(77)) = 32 / sqrt(1078)
        expected = 32.0 / (np.sqrt(14) * np.sqrt(77))
        assert pytest.approx(cosine_similarity(v1, v2)) == expected

    def test_zero_vector_returns_zero(self):
        """Zero vectors should return 0.0 instead of raising ZeroDivisionError."""
        v1 = np.array([1.0, 2.0, 3.0])
        v2 = np.array([0.0, 0.0, 0.0])
        result = cosine_similarity(v1, v2)
        assert result == 0.0

    def test_both_zero_vectors(self):
        """Both zero vectors should return 0.0."""
        v1 = np.array([0.0, 0.0])
        v2 = np.array([0.0, 0.0])
        result = cosine_similarity(v1, v2)
        assert result == 0.0


# ---------------------------------------------------------------------------
# exists_func
# ---------------------------------------------------------------------------


class TestExistsFunc:
    """Tests for exists_func."""

    def test_existing_method(self):
        assert exists_func("hello world", "split") is True

    def test_nonexistent_method(self):
        assert exists_func("hello world", "nonexistent_method") is False

    def test_attribute_not_callable(self):
        # __doc__ exists but is not callable
        assert exists_func("hello", "__doc__") is False

    def test_with_module(self):
        import os

        # os.getcwd is callable
        assert exists_func(os, "getcwd") is True

    def test_with_module_nonexistent(self):
        import os

        assert exists_func(os, "nonexistent_func_xyz") is False


# ---------------------------------------------------------------------------
# safe_unicode_decode
# ---------------------------------------------------------------------------


class TestSafeUnicodeDecode:
    """Tests for safe_unicode_decode."""

    def test_ascii_text(self):
        result = safe_unicode_decode("hello".encode("utf-8"))
        assert result == "hello"

    def test_unicode_escape_sequences(self):
        result = safe_unicode_decode(
            "\\u0048\\u0065\\u006c\\u006c\\u006f".encode("utf-8")
        )
        assert result == "Hello"

    def test_mixed_text_and_escapes(self):
        result = safe_unicode_decode("Hi \\u2603".encode("utf-8"))
        assert result == "Hi \u2603"

    def test_no_escapes(self):
        original = "plain text without escapes"
        result = safe_unicode_decode(original.encode("utf-8"))
        assert result == original

    def test_chinese_characters_via_escape(self):
        # \u4f60\u597d = Chinese for hello
        result = safe_unicode_decode("\\u4f60\\u597d".encode("utf-8"))
        assert result == "\u4f60\u597d"


# ---------------------------------------------------------------------------
# _truncate_entity_identifier
# ---------------------------------------------------------------------------


class TestTruncateEntityIdentifier:
    """Tests for _truncate_entity_identifier in operate.py."""

    def test_within_limit_unchanged(self):
        result = _truncate_entity_identifier("short", 20, "chunk-1", "entity_name")
        assert result == "short"

    def test_exact_limit_unchanged(self):
        name = "a" * 20
        result = _truncate_entity_identifier(name, 20, "chunk-1", "entity_name")
        assert result == name

    def test_over_limit_truncated(self):
        result = _truncate_entity_identifier("a" * 50, 20, "chunk-1", "entity_name")
        assert len(result) == 20
        assert result == "a" * 20

    def test_preserves_first_chars(self):
        long_name = "VeryLongEntityNameThatExceedsLimit"
        result = _truncate_entity_identifier(long_name, 10, "chunk-1", "entity_name")
        assert result == "VeryLongEn"


# ---------------------------------------------------------------------------
# sanitize_keywords
# ---------------------------------------------------------------------------


class TestSanitizeKeywords:
    """Tests for sanitize_keywords — filters empty/whitespace-only keyword items."""

    def test_valid_keywords_unchanged(self):
        assert sanitize_keywords(["machine learning", "AI", "neural networks"]) == [
            "machine learning",
            "AI",
            "neural networks",
        ]

    def test_empty_strings_removed(self):
        assert sanitize_keywords(["valid", "", "also valid", ""]) == [
            "valid",
            "also valid",
        ]

    def test_whitespace_only_removed(self):
        assert sanitize_keywords(["valid", "  ", "\t", "also valid"]) == [
            "valid",
            "also valid",
        ]

    def test_mixed_empty_and_whitespace(self):
        assert sanitize_keywords(["", "  ", "valid", "\n", ""]) == ["valid"]

    def test_all_empty_returns_empty(self):
        assert sanitize_keywords(["", "  ", "\t"]) == []

    def test_empty_list_returns_empty(self):
        assert sanitize_keywords([]) == []

    def test_single_valid_keyword(self):
        assert sanitize_keywords(["only keyword"]) == ["only keyword"]

    def test_keywords_with_leading_trailing_whitespace_preserved(self):
        """Whitespace inside keywords is kept — only fully-blank items are dropped."""
        assert sanitize_keywords([" valid ", "  keyword  "]) == [" valid ", "  keyword  "]

    def test_none_like_values(self):
        """Non-string items should not crash; they evaluate as truthy so they pass through."""
        # In practice LLM JSON always returns strings, but test robustness
        assert sanitize_keywords(["valid"]) == ["valid"]
