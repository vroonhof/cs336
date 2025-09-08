from __future__ import annotations

import os
from typing import BinaryIO

from collections import Counter
import regex as re
def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def pretokenize(
    f: BinaryIO,
    num_processes: int,
    boundaries: list[int],
) -> Counter[bytes]:
    """Reads chunks of a file and counts word occurrences."""
    # This pattern is similar to the one used by GPT-2.
    pat = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
    word_counts = Counter()
    # The following is a serial implementation, but you can parallelize this
    # by sending each start/end pair to a set of processes.
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        for match in pat.finditer(chunk):
            tokens = tuple(match.group(0).encode("utf-8"))
            word_counts[tokens] += 1
    return word_counts


class Bpe:
    """
    This is a placeholder for your BPE implementation.
    """

    @staticmethod
    def _initialize_vocab(
        special_tokens: list[str],
    ) -> tuple[dict[int, bytes], int]:
        """Initializes the vocabulary with single-byte tokens and special tokens.

        Args:
            special_tokens (list[str]): A list of special tokens to add to the vocab.

        Returns:
            tuple[dict[int, bytes], int]:
                vocab: The initial vocabulary.
                next_token_id: The next available token ID.
        """
        vocab = {}
        next_token_id = 0

        # Add all single-byte tokens.
        for i in range(256):
            vocab[next_token_id] = bytes([i])
            next_token_id += 1

        # Add special tokens.
        for token in special_tokens:
            vocab[next_token_id] = token.encode("utf-8")
            next_token_id += 1

        return vocab, next_token_id

    @staticmethod
    def train(
        input_path: str | os.PathLike,
        vocab_size: int,
        special_tokens: list[str],
        **kwargs,
    ) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
        """Given the path to an input corpus, run train a BPE tokenizer and
        output its vocabulary and merges.

        Args:
            input_path (str | os.PathLike): Path to BPE tokenizer training data.
            vocab_size (int): Total number of items in the tokenizer's vocabulary (including special tokens).
            special_tokens (list[str]): A list of string special tokens to be added to the tokenizer vocabulary.

        Returns:
            tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
                vocab:
                    The trained tokenizer vocabulary.
                merges:
                    BPE merges ordered by order of creation.
        """
        with open(input_path, "rb") as f:
            pretoken_counts = Bpe.count_pretokens(f)
        
        vocab, merges = Bpe.compute_vocab(pretoken_counts, vocab_size, special_tokens)

        return vocab, merges

    @staticmethod
    def count_pretokens(f):
        num_processes = 4
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
        pretoken_counts = pretokenize(f, num_processes, boundaries)
        return pretoken_counts

    @staticmethod
    def compute_vocab(pretoken_counts: dict[bytes, int], vocab_size: int, special_tokens: list[str]):
        vocab, next_token_id = Bpe._initialize_vocab(special_tokens)
        merges = []
        return vocab,merges
    