"""Memory-mapped pretraining tokens for corpora larger than RAM."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tokenizer_fingerprint(tokenizer):
    digest = hashlib.sha256()
    digest.update(str(tokenizer.vocab_size).encode("ascii"))
    for token_id in range(tokenizer.vocab_size):
        digest.update(tokenizer.sp.id_to_piece(token_id).encode("utf-8"))
        digest.update(b"\0")
    for name in ("pad_id", "unk_id", "bos_id", "eos_id"):
        digest.update(str(getattr(tokenizer, name)).encode("ascii"))
    return digest.hexdigest()


class PackedTextDataset(Dataset):
    """Pack text documents into fixed-length blocks using an on-disk token cache.

    The cache key includes both the raw text and the tokenizer vocabulary. Token
    IDs are stored as uint32 and memory-mapped, avoiding a large Python integer
    list and allowing the same tokenization to be reused after a Kaggle restart.
    """

    def __init__(self, path, tokenizer, seq_len):
        if seq_len <= 0:
            raise ValueError("seq_len must be positive")
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Text corpus not found: {self.path}")
        if tokenizer.vocab_size > 2**32:
            raise ValueError("uint32 token cache cannot store this vocabulary")

        self.seq_len = int(seq_len)
        tok_hash = tokenizer_fingerprint(tokenizer)
        cache = self.path.with_name(f"{self.path.name}.{tok_hash[:16]}.tokens.bin")
        metadata = cache.with_suffix(cache.suffix + ".json")
        source_hash = _sha256_file(self.path)

        cache_ok = False
        if cache.is_file() and metadata.is_file():
            try:
                info = json.loads(metadata.read_text(encoding="utf-8"))
                count = int(info["token_count"])
                cache_ok = (
                    info.get("source_sha256") == source_hash
                    and info.get("tokenizer_sha256") == tok_hash
                    and cache.stat().st_size == count * np.dtype("<u4").itemsize
                )
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                cache_ok = False

        if not cache_ok:
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_suffix(cache.suffix + ".tmp")
            token_count = 0
            try:
                with self.path.open("r", encoding="utf-8") as source, temporary.open("wb") as dest:
                    for line in source:
                        ids = tokenizer.encode(line.strip(), eos=True)
                        if ids:
                            np.asarray(ids, dtype="<u4").tofile(dest)
                            token_count += len(ids)
                    dest.flush()
                    os.fsync(dest.fileno())
                os.replace(temporary, cache)
                info = {
                    "source_sha256": source_hash,
                    "tokenizer_sha256": tok_hash,
                    "token_count": token_count,
                    "token_dtype": "uint32",
                }
                meta_tmp = metadata.with_suffix(metadata.suffix + ".tmp")
                meta_tmp.write_text(json.dumps(info), encoding="utf-8")
                os.replace(meta_tmp, metadata)
                count = token_count
            finally:
                if temporary.exists():
                    temporary.unlink()

        self.token_count = count
        if count:
            self.data = np.memmap(cache, dtype="<u4", mode="r", shape=(count,))
        else:
            self.data = np.empty((0,), dtype=np.uint32)
        print(f"Token cache: {cache} ({self.token_count:,} tokens)", flush=True)

    def __len__(self):
        return max(0, (self.token_count - 1) // self.seq_len)

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        start = index * self.seq_len
        block = np.array(self.data[start:start + self.seq_len], dtype=np.int64, copy=True)
        tokens = torch.from_numpy(block)
        return tokens, tokens
