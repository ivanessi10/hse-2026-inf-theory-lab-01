import pytest
from collections import OrderedDict
from codinglab.encoders.shannon_fano_elias import ShannonFanoEliasBinaryCoder


class TestShannonFanoEliasBinaryCoder:
    """Test suite for ShannonFanoEliasBinaryCoder."""

    def test_initialization_valid_probabilities(self) -> None:
        """Test successful initialization with valid probabilities."""
        probs = OrderedDict([("a", 0.5), ("b", 0.3), ("c", 0.2)])
        encoder = ShannonFanoEliasBinaryCoder(probs)
        assert encoder is not None

    def test_initialization_empty_probabilities(self) -> None:
        """Test that empty probabilities dictionary raises ValueError."""
        with pytest.raises(ValueError):
            ShannonFanoEliasBinaryCoder(OrderedDict())

    def test_initialization_probabilities_not_sum_to_one(self) -> None:
        """Test that probabilities not summing to 1.0 raise ValueError."""
        with pytest.raises(ValueError):
            ShannonFanoEliasBinaryCoder(OrderedDict([("a", 0.5), ("b", 0.3)]))

    def test_initialization_non_positive_probability(self) -> None:
        """Test that non-positive probabilities raise ValueError."""
        with pytest.raises(ValueError):
            ShannonFanoEliasBinaryCoder(
                OrderedDict([("a", 0.5), ("b", 0.0), ("c", 0.5)])
            )

    def test_codes_are_prefix_free(self) -> None:
        """Test that generated codes form a prefix-free set."""
        probs = OrderedDict([("a", 0.5), ("b", 0.3), ("c", 0.2)])
        encoder = ShannonFanoEliasBinaryCoder(probs)
        assert encoder.code_table is not None
        codes = ["".join(code) for code in encoder.code_table.values()]
        for i, c1 in enumerate(codes):
            for c2 in codes[i + 1 :]:
                assert not c1.startswith(c2)
                assert not c2.startswith(c1)

    def test_codes_are_lexicographically_ordered(self) -> None:
        """Test that codes follow lexicographic order of source symbols."""
        probs = OrderedDict([("a", 0.5), ("b", 0.3), ("c", 0.2)])
        encoder = ShannonFanoEliasBinaryCoder(probs)
        assert encoder.code_table is not None
        codes = ["".join(encoder.code_table[sym]) for sym in encoder.source_alphabet]
        assert codes == sorted(codes)

    def test_round_trip(self) -> None:
        """Test that encoding and decoding returns the original message."""
        probs = OrderedDict(
            [("a", 0.75), ("b", 0.025), ("c", 0.1), ("d", 0.05), ("e", 0.075)]
        )
        encoder = ShannonFanoEliasBinaryCoder(probs)
        message = ["a", "b", "c", "d", "e", "a", "a"]
        assert list(encoder.decode(encoder.encode(message))) == message

    def test_entropy(self) -> None:
        """Test Shannon entropy for uniform distribution."""
        probs = OrderedDict([("a", 0.5), ("b", 0.5)])
        encoder = ShannonFanoEliasBinaryCoder(probs)
        assert abs(encoder.entropy - 1.0) < 0.001

    def test_coding_efficiency(self) -> None:
        """Test that coding efficiency is between 0 and 1."""
        probs = OrderedDict([("a", 0.5), ("b", 0.5)])
        encoder = ShannonFanoEliasBinaryCoder(probs)
        assert 0 < encoder.coding_efficiency <= 1.0
