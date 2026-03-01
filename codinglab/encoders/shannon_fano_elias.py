import math
from collections import OrderedDict
from enum import Enum

from .prefix_coder import PrefixEncoderDecoder
from ..types import SourceChar


class BinaryAlphabet(str, Enum):
    zero = "0"
    one = "1"


class ShannonFanoEliasBinaryCoder(PrefixEncoderDecoder[SourceChar, BinaryAlphabet]):
    """
    Shannon-Fano-Elias Coder for prefix codes.

    This coder implements the Shannon-Fano-Elias coding algorithm, which
    constructs prefix codes based on the cumulative distribution function.
    For each symbol x with probability p(x), the code length is:
    l(x) = -⌈log₂(p(x))⌉ + 1
    The code is the binary representation of the modified cumulative
    probability F̄(x) = Σ_{a<x} p(a) + p(x)/2, truncated to l(x) bits.

    Attributes:
        _probabilities: Ordered dictionary mapping source symbols to their probabilities
        _cumulative_probs: Dictionary mapping symbols to their cumulative probabilities
        _modified_cumulative: Dictionary mapping symbols to their modified cumulative F̄(x)
    """

    def __init__(
        self,
        probabilities: OrderedDict[SourceChar, float],
    ) -> None:
        """
        Initialize the Shannon-Fano-Elias encoder with symbol probabilities.

        Args:
            probabilities: Ordered dictionary mapping source symbols to their
                           probabilities (must sum to 1.0). The order determines
                           the cumulative probability calculation.

        Raises:
            ValueError: If probabilities don't sum to approximately 1.0
                       or if any probability is non-positive
        """
        if not probabilities:
            raise ValueError("Probabilities dictionary cannot be empty")

        for sym, prob in probabilities.items():
            if prob <= 0:
                raise ValueError(
                    f"Probability for symbol {sym} must be positive, but got {prob}"
                )

        prob_sum = sum(probabilities.values())
        if not (0.99 < prob_sum < 1.01):
            raise ValueError(f"Probabilities must sum to 1.0, but got {prob_sum}")

        self._probabilities = probabilities

        source_alphabet = list(probabilities.keys())
        channel_alphabet = list(BinaryAlphabet)

        super().__init__(
            source_alphabet=source_alphabet,
            channel_alphabet=channel_alphabet,
        )

    def _build_prefix_code_tree(self) -> None:
        cum_prob = 0.0
        symbols = list(self._probabilities.keys())

        for sym in symbols:
            prob = self._probabilities[sym]
            F = cum_prob + prob / 2
            code_length = -math.ceil(math.log2(prob)) + 1
            code: list[BinaryAlphabet] = []
            val = F
            for i in range(code_length):
                val *= 2
                if val >= 1:
                    code.append(BinaryAlphabet.one)
                    val -= 1
                else:
                    code.append(BinaryAlphabet.zero)
            if self._code_table is not None:
                self._code_table[sym] = code
            cum_prob += prob
        self._build_tree_from_table()

    @property
    def expected_code_length(self) -> float:
        """
        Calculate the expected code length.

        Returns:
            Expected number of channel symbols per source symbol,
            weighted by symbol probabilities
        """
        total = 0.0
        if self._code_table is None:
            return total
        for sym in self._source_alphabet:
            if sym in self._code_table:
                code_length = len(self._code_table[sym])
                prob = self._probabilities[sym]
                total += prob * code_length

        return total

    @property
    def entropy(self) -> float:
        """
        Calculate the Shannon entropy of the source.

        Returns:
            Shannon entropy in bits (for binary channel)
        """
        total = 0.0
        for sym in self._source_alphabet:
            prob = self._probabilities[sym]
            if prob > 0:
                total += prob * math.log2(prob)

        return -total

    @property
    def coding_efficiency(self) -> float:
        """
        Calculate the coding efficiency.

        Returns:
            Ratio of entropy to expected code length,
            representing how close the code is to optimal
        """
        entropy = self.entropy
        expected_length = self.expected_code_length

        if expected_length == 0:
            return 0.0

        return entropy / expected_length
