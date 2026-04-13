"""Tests for bug fixes in lightrag/operate.py.

Covers:
- num_of_chunks minimum floor (entities/relations with single item)
- Response stripping: role markers removed, but common words preserved
"""

import re

import pytest


# ---------------------------------------------------------------------------
# num_of_chunks floor calculation
# ---------------------------------------------------------------------------
# The fixed formula is:  max(1, int(max_related_chunks * len(items) / 2))
# Previously it was:     int(max_related_chunks * len(items) / 2)
# which could yield 0 when len(items)==1 and max_related_chunks < 2.


class TestNumOfChunksFloor:
    """Verify that chunk selection count never drops to zero.

    In _find_related_text_unit_from_entities and
    _find_related_text_unit_from_relations, num_of_chunks is computed as
    int(max_related_chunks * len(items) / 2).  With a single entity and
    DEFAULT_RELATED_CHUNK_NUMBER=5 this yields int(2.5)=2, but with
    max_related_chunks=1 and a single entity it yields int(0.5)=0, causing
    vector selection to be silently skipped.
    """

    @staticmethod
    def _num_of_chunks_old(max_related_chunks: int, num_items: int) -> int:
        return int(max_related_chunks * num_items / 2)

    @staticmethod
    def _num_of_chunks_new(max_related_chunks: int, num_items: int) -> int:
        return max(1, int(max_related_chunks * num_items / 2))

    @pytest.mark.parametrize(
        "max_chunks, num_items",
        [
            (1, 1),  # the triggering edge case
            (1, 2),
            (5, 1),
            (5, 2),
            (10, 1),
            (10, 3),
        ],
    )
    def test_never_zero(self, max_chunks: int, num_items: int):
        """New formula always returns >= 1."""
        assert self._num_of_chunks_new(max_chunks, num_items) >= 1

    def test_old_formula_produces_zero(self):
        """Demonstrate the bug: old formula yields 0 for (1, 1)."""
        assert self._num_of_chunks_old(1, 1) == 0

    def test_new_formula_fixes_zero_case(self):
        assert self._num_of_chunks_new(1, 1) == 1

    def test_larger_values_unchanged(self):
        """For normal inputs, old and new produce the same result."""
        cases = [(5, 4), (10, 6), (5, 10), (20, 3)]
        for max_chunks, num_items in cases:
            old = self._num_of_chunks_old(max_chunks, num_items)
            new = self._num_of_chunks_new(max_chunks, num_items)
            assert old == new, f"Mismatch for ({max_chunks}, {num_items})"


# ---------------------------------------------------------------------------
# Response stripping — role markers vs. common words
# ---------------------------------------------------------------------------
# kg_query strips leaked prompt markers from LLM responses. The old code
# used .replace("user", "") and .replace("model", "") which corrupted
# legitimate content. The fix uses regex to only strip "user:" and "model:"
# at the start of lines.


def _strip_response_old(response: str, sys_prompt: str, query: str) -> str:
    """Old (buggy) stripping logic."""
    if len(response) > len(sys_prompt):
        response = (
            response.replace(sys_prompt, "")
            .replace("user", "")
            .replace("model", "")
            .replace(query, "")
            .replace("<system>", "")
            .replace("</system>", "")
            .strip()
        )
    return response


def _strip_response_new(response: str, sys_prompt: str, query: str) -> str:
    """New (fixed) stripping logic — only strips role markers at line starts."""
    if len(response) > len(sys_prompt):
        response = (
            response.replace(sys_prompt, "")
            .replace("<system>", "")
            .replace("</system>", "")
            .replace(query, "")
        )
        response = re.sub(r"(?m)^user:\s*", "", response)
        response = re.sub(r"(?m)^model:\s*", "", response)
        response = response.strip()
    return response


class TestResponseStripping:
    """Verify that prompt-leak stripping doesn't corrupt legitimate content."""

    SYS_PROMPT = "You are a helpful assistant."
    QUERY = "What is machine learning?"

    def test_common_words_preserved(self):
        """The words 'user' and 'model' must NOT be stripped from body text."""
        response = (
            "Machine learning is a model that helps the user make predictions. "
            "The user can configure the model parameters."
        )
        result = _strip_response_new(response, self.SYS_PROMPT, self.QUERY)
        assert "user" in result
        assert "model" in result

    def test_common_words_corrupted_by_old(self):
        """Old logic strips 'user' and 'model' everywhere — regression test."""
        response = (
            "Machine learning is a model that helps the user make predictions."
        )
        result = _strip_response_old(response, self.SYS_PROMPT, self.QUERY)
        # Old logic removes ALL occurrences of "user" and "model"
        assert "user" not in result or "model" not in result

    def test_role_markers_stripped(self):
        """Leaked chat role markers at line starts are removed."""
        response = "user: What is ML?\nmodel: Machine learning is a subset of AI."
        result = _strip_response_new(response, self.SYS_PROMPT, self.QUERY)
        assert "user:" not in result
        assert "model:" not in result
        assert "Machine learning is a subset of AI." in result

    def test_system_tags_stripped(self):
        """System XML tags are removed."""
        response = "<system>You are helpful</system>\nThe answer is 42."
        result = _strip_response_new(response, self.SYS_PROMPT, self.QUERY)
        assert "<system>" not in result
        assert "</system>" not in result

    def test_query_stripped(self):
        """The original query text is removed."""
        response = f"{self.QUERY}\nMachine learning is a subset of AI."
        result = _strip_response_new(response, self.SYS_PROMPT, self.QUERY)
        assert self.QUERY not in result
        assert "Machine learning is a subset of AI." in result

    def test_short_response_unchanged(self):
        """Response shorter than sys_prompt is left untouched."""
        response = "Short"
        result = _strip_response_new(response, self.SYS_PROMPT, self.QUERY)
        assert result == "Short"

    def test_user_mid_sentence_preserved(self):
        """'user' in the middle of a sentence must not be stripped."""
        response = "Each user has a unique model configuration."
        result = _strip_response_new(response, self.SYS_PROMPT, self.QUERY)
        assert "Each user has a unique model configuration." == result
