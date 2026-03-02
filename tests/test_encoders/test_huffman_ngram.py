"""Tests for the HuffmanNgramCoder module."""

import pytest

from codinglab.encoders.huffman_ngram import HuffmanNgramCoder


class TestHuffmanNgramCoder:
    """Test suite for HuffmanNgramCoder."""

    def test_initialization_valid_probabilities(self) -> None:
        """Test successful initialization with valid probabilities."""
        probs = {"a": 0.5, "b": 0.3, "c": 0.2}
        assert HuffmanNgramCoder(probs, n=1) is not None

    def test_initialization_empty_probabilities(self) -> None:
        """Test that empty probabilities dictionary raises ValueError."""
        with pytest.raises(ValueError):
            HuffmanNgramCoder({}, n=1)

    def test_initialization_probabilities_not_sum_to_one(self) -> None:
        """Test that probabilities not summing to 1.0 raise ValueError."""
        with pytest.raises(ValueError):
            HuffmanNgramCoder({"a": 0.5, "b": 0.3}, n=1)

    def test_initialization_non_positive_probability(self) -> None:
        """Test that non-positive probabilities raise ValueError."""
        with pytest.raises(ValueError):
            HuffmanNgramCoder({"a": 0.5, "b": 0.0, "c": 0.5}, n=1)

    def test_initialization_n_less_than_one(self) -> None:
        """Test that n < 1 raises ValueError."""
        with pytest.raises(ValueError):
            HuffmanNgramCoder({"a": 0.5, "b": 0.5}, n=0)

    def test_round_trip(self) -> None:
        """Test that encoding and decoding returns the original message."""
        probs = {"a": 0.75, "b": 0.025, "c": 0.1, "d": 0.05, "e": 0.075}
        encoder = HuffmanNgramCoder(probs, n=1)
        message = ["a", "b", "c", "d", "e", "a", "a"]
        assert encoder.decode(encoder.encode(message)) == message

    def test_entropy_uniform(self) -> None:
        """Test Shannon entropy for uniform distribution."""
        probs = {"a": 0.5, "b": 0.5}
        encoder = HuffmanNgramCoder(probs, n=1)
        assert abs(encoder.entropy - 1.0) < 0.001

    def test_coding_efficiency(self) -> None:
        """Test that coding efficiency is between 0 and 1."""
        probs = {"a": 0.5, "b": 0.5}
        encoder = HuffmanNgramCoder(probs, n=1)
        assert 0 < encoder.coding_efficiency <= 1.0
