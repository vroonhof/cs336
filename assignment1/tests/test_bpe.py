import os
import tempfile
from collections import Counter

from assignment1.bpe import Bpe

def mktuple(byte_str: bytes) -> tuple[bytes, ...]:
    """Helper function to convert a bytes string into a tuple of single-byte tuples."""
    return tuple(bytes([b]) for b in byte_str)

def test_count_pretokens():
    """
    Tests that count_pretokens correctly counts words in a given string.
    """
    text = """low low low low low
lower lower widest widest widest
newest newest newest newest newest newest
"""
    # Create a temporary file
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        temp_file.write(text.encode("utf-8"))
        temp_path = temp_file.name
    
    try:
        expected_counts = Counter(
            {
                mktuple(b"low"): 1,
                mktuple(b"lower"): 1,
                mktuple(b" low"): 4,
                mktuple(b" lower"): 1,
                mktuple(b"\n",): 3,
                mktuple(b" widest"): 3,
                mktuple(b"newest"): 1,
                mktuple(b" newest"): 5,
            }
        )

        assert Bpe.count_pretokens(temp_path, ["<|endoftext|>"]) == expected_counts
    finally:
        # Clean up the temporary file
        os.unlink(temp_path)


def test_count_pretokens_exclude_special_tokens():
    """
    Tests that count_pretokens correctly excludes special tokens from the counts.
    """
    # Text with a mix of regular words and special tokens
    text = "hello <|endoftext|> world <|padding|> test"
    
    # Create a temporary file
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        temp_file.write(text.encode("utf-8"))
        temp_path = temp_file.name
    
    try:
        # Define special tokens to exclude
        special_tokens = ["<|endoftext|>", "<|padding|>"]
        
        # Expected counts should not include the special tokens
        expected_counts = Counter(
            {
                mktuple(b"hello"): 1,
                mktuple(b" world"): 1,
                mktuple(b" test"): 1,
                # Note: special tokens should not be in the counts
                # Spaces around special tokens should still be counted
                mktuple(b" "): 2  # Space before "world" and before "test"
            }
        )
        
        result = Bpe.count_pretokens(temp_path, special_tokens)
        
        # Check that no special tokens are in the result
        for special_token in special_tokens:
            special_token_tuple = mktuple(special_token.encode("utf-8"))
            assert special_token_tuple not in result, f"Special token {special_token} should not be in counts"
        
        assert result == expected_counts
    finally:
        # Clean up the temporary file
        os.unlink(temp_path)


def test_compute_vocab_empty():
    """
    Tests that compute_vocab correctly handles an empty pretoken_counts dictionary.
    """
    empty_counts = Counter()
    special_tokens = ["<|endoftext|>", "<|padding|>"]
    vocab_size = 300  # Standard size including special tokens
    
    # Call compute_vocab with empty pretoken_counts
    vocab, merges = Bpe.compute_vocab(empty_counts, vocab_size, special_tokens)
    
    # Check that vocab has exactly 256 single-byte tokens + the special tokens
    assert len(vocab) == 256 + len(special_tokens)
    
    # Check that merges list is empty since there are no tokens to merge
    assert len(merges) == 0


def test_special_tokens_encoding():
    """
    Tests that special tokens are properly encoded in the vocabulary.
    """
    # Initialize with some special tokens
    special_tokens = ["<|endoftext|>", "<|padding|>"]
    
    # Get vocab directly from initialize_vocab
    vocab, _ = Bpe._initialize_vocab(special_tokens)
    
    # Check that special tokens are properly encoded in the vocabulary
    special_token_bytes = [token.encode("utf-8") for token in special_tokens]
    for token_bytes in special_token_bytes:
        assert token_bytes in vocab.values()


def test_compute_vocab_single_pair():
    """
    Tests compute_vocab with a single pretoken that consists of just two characters.
    """
    # Create a counter with a single pretoken pair
    pretoken_counts = Counter({(b'a',b'b'): 10})
    special_tokens = []
    vocab_size = 257  # 256 bytes + 1 merge
    
    # Call compute_vocab with this simple counter
    vocab, merges = Bpe.compute_vocab(pretoken_counts, vocab_size, special_tokens)
    
    # Should have a single merge
    assert len(merges) == 1
    assert merges[0] == (b'a', b'b')
    
    # Check that the vocab has 257 entries (256 bytes + 1 merge)
    assert len(vocab) == 257
    
    # The merged token should be in the vocabulary
    merged_token = b"ab"
    assert merged_token in vocab.values()


def test_compute_vocab_lexicographical_order():
    """
    Tests compute_vocab prefers the lexicographically greater pair when counts are equal.
    """
    # Create a counter with two different pretokens of equal counts
    pretoken_counts = Counter({
        (b"a", b"b"): 10,  # Lexicographically first
        (b"c", b"d"): 10   # Equal count but lexicographically second
    })
    special_tokens = []
    vocab_size = 257  # 256 bytes + 1 merge
    
    # Call compute_vocab, limiting to a single merge
    vocab, merges = Bpe.compute_vocab(pretoken_counts, vocab_size, special_tokens)
    
    # Should have only one merge, and it should be the lexicographically first
    assert len(merges) == 1
    assert merges[0] == (b'c', b'd')


def test_compute_vocab_frequency_overrides_order():
    """
    Tests compute_vocab prefers higher frequency pairs over lexicographical order.
    """
    # Create a counter with two different pretokens, where the lexicographically 
    # second one has a higher count
    pretoken_counts = Counter({
        (b"a", b"b"): 5,   # Lexicographically first but lower count
        (b"c", b"d"): 10   # Higher count but lexicographically second
    })
    special_tokens = []
    vocab_size = 257  # 256 bytes + 1 merge
    
    # Call compute_vocab, limiting to a single merge
    vocab, merges = Bpe.compute_vocab(pretoken_counts, vocab_size, special_tokens)
    
    # Should have only one merge, and it should be the higher frequency one
    assert len(merges) == 1
    assert merges[0] == (b'c', b'd')


def test_special_tokens_in_pretoken_count():
    """
    Tests that special tokens are not included in pretoken counts directly from the text.
    """
    # Create text with special tokens
    text = "hello <|special|> world"
    special_token_bytes = b"<|special|>"
    
    # Create a temporary file
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
        temp_file.write(text.encode("utf-8"))
        temp_path = temp_file.name
    
    try:
        # Process the file with the special token specified
        pretoken_counts = Bpe.count_pretokens(temp_path, [special_token_bytes])
        
        # Check that the special token is not in the counts
        special_token_tuple = mktuple(special_token_bytes)
        assert special_token_tuple not in pretoken_counts, "Special token should not be in pretoken counts"
        
        # Check that other tokens are still counted correctly
        assert mktuple(b"hello") in pretoken_counts
        assert mktuple(b" world") in pretoken_counts
    finally:
        # Clean up the temporary file
        os.unlink(temp_path)

