import io
from collections import Counter

from assignment1.bpe import Bpe


def test_count_pretokens():
    """
    Tests that count_pretokens correctly counts words in a given string.
    """
    text = """low low low low low
lower lower widest widest widest
newest newest newest newest newest newest
"""
    file = io.BytesIO(text.encode("utf-8"))

    expected_counts = Counter(
        {
            tuple(b"low"): 1,
            tuple(b" low"): 4,
            tuple(b"\n"): 3,
            tuple(b"lower"): 1,
            tuple(b" lower"): 1,
            tuple(b" widest"): 3,
            tuple(b"newest"): 1,
            tuple(b" newest"): 5,
        }
    )

    assert Bpe.count_pretokens(file) == expected_counts