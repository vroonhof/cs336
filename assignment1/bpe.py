from __future__ import annotations

import os
from typing import BinaryIO

import multiprocessing
from collections import Counter
import regex as re

def mktuple(byte_str: bytes) -> tuple[bytes, ...]:
    """Helper function to convert a bytes string into a tuple of single-byte tuples."""
    return tuple(bytes([b]) for b in byte_str)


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

def regex_split_iter(pattern, text):
    last_end = 0
    for match in re.finditer(pattern, text):
        yield text[last_end:match.start()]
        last_end = match.end()
    yield text[last_end:]


def _process_chunk(input_path: str, start: int, end: int, special_tokens: list[str]) -> Counter[tuple[bytes]]:
    """Helper function to process a chunk of the file."""
    special_re = re.compile("|".join(f"({re.escape(token)})" for token in special_tokens))
    pat = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
    word_counts = Counter()
    with open(input_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
        for segment in regex_split_iter(special_re, chunk):
            for match in pat.finditer(segment):
                tokens = tuple(bytes([b]) for b in match.group(0).encode("utf-8"))
                word_counts[tokens] += 1
    return word_counts















def pretokenize(
    input_path: str,
    num_processes: int,
    boundaries: list[int],
    special_tokens: list[str]
) -> Counter[tuple[bytes]]:
    """Reads chunks of a file and counts word occurrences."""
    # This pattern is similar to the one used by GPT-2.
    pat = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    with multiprocessing.Pool(processes=num_processes) as pool:
        # Prepare arguments for each chunk
        chunk_args = [(input_path, start, end, special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]

        # Process chunks in parallel
        chunk_results = pool.starmap(_process_chunk, chunk_args)

    # Combine the results from all chunks
    word_counts = Counter()
    for result in chunk_results:
        word_counts.update(result)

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
        pretoken_counts = Bpe.count_pretokens(input_path, special_tokens)
        
        vocab, merges = Bpe.compute_vocab(pretoken_counts, vocab_size, special_tokens)

        return vocab, merges

    @staticmethod
    def count_pretokens(input_path, special_tokens):
        num_processes = 16
        with open(input_path, "rb") as f:
            boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
        pretoken_counts = pretokenize(input_path, num_processes, boundaries, special_tokens)
        return pretoken_counts

    @staticmethod
    def compute_vocab(pretoken_counts: Counter[tuple[bytes]], vocab_size: int, special_tokens: list[str]):
        vocab, next_token_id = Bpe._initialize_vocab(special_tokens)
        special_tuples = {mktuple(token.encode("utf-8")) for token in special_tokens}
        pretoken_counts = Counter({k: v for k, v in pretoken_counts.items() if k not in special_tuples})
        merges = []
        pair_counts = Counter()
        for token_tuple, count in pretoken_counts.items():
            for i in range(len(token_tuple) - 1):
                pair = (token_tuple[i], token_tuple[i + 1])
                pair_counts[pair] += count

        while len(vocab) < vocab_size and pair_counts:
            # Find the most common pair, breaking ties by choosing the smallest k such that the top k pairs are not tied
            k = 1
            while k <= 1024:
                top_candidates = pair_counts.most_common(k)
                if len(top_candidates) < k or top_candidates[0][1] != top_candidates[-1][1]:
                    break
                k *= 2
            if k > 1024:
                raise ValueError(f"Too many ties in pair counts for count {top_candidates[0][1]}")
            ties = [pair for pair, count in top_candidates if count == top_candidates[0][1]]
            most_common_pair = max(ties)

            # most_common_pair, _ = pair_counts.most_common(1)[0]
            merges.append(most_common_pair)
            new_token = most_common_pair[0] + most_common_pair[1]
            
            vocab[next_token_id] = new_token
            next_token_id += 1
            pair_counts.pop(most_common_pair)
            new_pretoken_counts = Counter()
            for token_tuple, count in pretoken_counts.items():
                new_token_tuple = []
                i = 0
                matched = False
                while i < len(token_tuple):
                    if i < len(token_tuple) - 1 and (token_tuple[i], token_tuple[i + 1]) == most_common_pair:
                        matched = True
                        if i > 0:
                            pair_counts[(token_tuple[i - 1], token_tuple[i])] -= count
                            pair_counts[(token_tuple[i - 1], new_token)] += count
                        if i < len(token_tuple) - 2:
                            pair_counts[(token_tuple[i + 1], token_tuple[i + 2])] -= count
                            pair_counts[(new_token, token_tuple[i + 2])] += count
                        new_token_tuple.append(new_token)
                        i += 2
                    else:
                        new_token_tuple.append(token_tuple[i])
                        i += 1
                new_pretoken_counts[tuple(new_token_tuple)] += count
            pretoken_counts = new_pretoken_counts

        return vocab, merges