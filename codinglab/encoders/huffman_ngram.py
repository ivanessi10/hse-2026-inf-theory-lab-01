import itertools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = ["HuffmanNgramCoder"]

# special symbol
ss = "\x00"


def _ngram_prob(ngram: tuple, probs: Dict) -> float:
    """Probability of an ngram assuming independent symbols."""
    p = 1.0
    for s in ngram:
        p *= probs.get(s, 1e-10)
    return p


def _build_huffman(ngram_probs: Dict[tuple, float]) -> Dict[tuple, List[str]]:
    """Build Huffman code table from ngram probabilities."""
    # nodes: list of [prob, node], node is ("leaf", ngram) or ("branch", l, r)
    nodes: List[List[Any]] = [[p, ("leaf", ngram)] for ngram, p in ngram_probs.items()]

    if len(nodes) == 1:
        return {nodes[0][1][1]: ["0"]}

    while len(nodes) > 1:
        nodes.sort(key=lambda x: x[0])
        x = nodes.pop(0)
        y = nodes.pop(0)
        nodes.append([x[0] + y[0], ("branch", x[1], y[1])])

    root = nodes[0][1]
    codes: Dict[tuple, List[str]] = {}

    def dfs(v, px):
        if v[0] == "leaf":
            codes[v[1]] = px
        else:
            dfs(v[1], px + ["0"])
            dfs(v[2], px + ["1"])

    dfs(root, [])
    return codes


class HuffmanNgramCoder:
    """
    Huffman coder that works on blocks of n symbols at a time.

    Instead of coding symbols one by one, splits the message into
    groups of n symbols and builds a Huffman code over all possible
    groups. If the message length is not divisible by n, the last
    group is padded with ss = '\\x00'; padding is removed after decoding.

    Args:
        probabilities: Symbol probabilities (must sum to 1.0).
        n: Block size (>= 1).

    Raises:
        ValueError: If n < 1, probabilities are empty, any probability is
                    non-positive, or probabilities do not sum to approximately 1.0.
    """

    def __init__(self, probabilities: Dict, n: int) -> None:
        if n < 1:
            raise ValueError(f"n must be at least 1, but got {n}")
        if not probabilities:
            raise ValueError("Probabilities dictionary cannot be empty")
        for sym, p in probabilities.items():
            if p <= 0:
                raise ValueError(
                    f"Probability for symbol {sym} must be positive, but got {p}"
                )
        t = sum(probabilities.values())
        if not (0.99 < t < 1.01):
            raise ValueError(f"Probabilities must sum to 1.0, but got {t}")

        self._n = n
        self._probs = dict(probabilities)

        # Build all ngrams
        syms = list(probabilities.keys()) + [ss]
        ngram_probs = {
            ngram: _ngram_prob(ngram, self._probs)
            for ngram in itertools.product(syms, repeat=n)
        }

        self._code_table = _build_huffman(ngram_probs)
        # Reverse: code string to ngram
        self._decode_table = {"".join(v): k for k, v in self._code_table.items()}

    def encode(self, message: Sequence) -> List[str]:
        """
        Encode a message into a list of '0'/'1' strings.

        Args:
            message: Source symbols to encode.

        Returns:
            List of '0' and '1' characters.
        """
        msg = list(message)
        r = len(msg) % self._n
        if r:
            msg += [ss] * (self._n - r)

        out: List[str] = []
        for i in range(0, len(msg), self._n):
            ngram = tuple(msg[i : i + self._n])
            if ngram not in self._code_table:
                raise ValueError(f"Ngram {ngram} is not in the code table")
            out.extend(self._code_table[ngram])
        return out

    def decode(self, encoded: Sequence[str]) -> List:
        """
        Decode a list of '0'/'1' strings back to source symbols.

        Trailing ss symbols are stripped from the result.

        Args:
            encoded: Sequence of '0' and '1' characters.

        Returns:
            List of decoded source symbols.
        """
        out: List[Any] = []
        buf = ""
        for b in encoded:
            buf += str(b)
            if buf in self._decode_table:
                out.extend(self._decode_table[buf])
                buf = ""
        if buf:
            raise ValueError(f"Encoded sequence ended mid-codeword: {buf}")

        # strip ss
        while out and out[-1] == ss:
            out.pop()
        return out

    @property
    def n(self) -> int:
        """
        Return the block size.

        Returns:
            Number of source symbols per encoded block.
        """
        return self._n

    @property
    def code_table(self) -> Optional[Dict[tuple, List[str]]]:
        """
        Return the ngram to codeword mapping.

        Returns:
            Dictionary mapping each ngram tuple to its list of '0'/'1' symbols.
        """
        return self._code_table

    @property
    def entropy(self) -> float:
        """
        Calculate the Shannon entropy of the source.

        Returns:
            Shannon entropy in bits per source symbol.
        """
        total = 0.0
        for prob in self._probs.values():
            if prob > 0:
                total += prob * math.log2(prob)
        return -total

    @property
    def expected_code_length(self) -> float:
        """
        Calculate the expected code length.

        Returns:
            Expected number of bits per source symbol,
            weighted by ngram probabilities.
        """
        total = 0.0
        for ngram, code in self._code_table.items():
            prob = _ngram_prob(ngram, self._probs)
            total += prob * len(code)
        return total / self._n

    @property
    def coding_efficiency(self) -> float:
        """
        Calculate the coding efficiency.

        Returns:
            Ratio of entropy to expected code length,
            representing how close the code is to optimal.
        """
        entropy = self.entropy
        expected_length = self.expected_code_length

        if expected_length == 0:
            return 0.0

        return entropy / expected_length
