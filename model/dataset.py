"""
dataset.py -- the packed corpus as training examples
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class PackedDataset(Dataset):
    """Fixed windows of max_seq_len + 1 tokens cut from a flat uint16 file.

    Each example is {"input_ids": (max_seq_len + 1,) int64}.
    The input/target shift happens in the training step, not here.
    """

    def __init__(self, path, max_seq_len):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"No packed corpus at {self.path}.\nBuild it first with pack.py"
            )

        self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.max_seq_len = max_seq_len
        self.window = max_seq_len + 1          # +1 so the last input token has a target
        self.num_windows = len(self.tokens) // self.window
        self.meta = None

        if self.num_windows == 0:
            raise ValueError(
                f"{self.path} holds {len(self.tokens):,} tokens, fewer than the "
                f"{self.window} needed for a single window."
            )

    @classmethod
    def from_meta(cls, path, max_seq_len):
        """Same as the constructor, and also loads meta.json from the same folder."""
        dataset = cls(path, max_seq_len)
        meta_path = Path(path).parent / "meta.json"
        dataset.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return dataset

    @property
    def num_tokens(self):
        return len(self.tokens)

    def __len__(self):
        return self.num_windows

    def __getitem__(self, index):
        start = index * self.window
        window = self.tokens[start : start + self.window]
        # int64, because the embedding layer needs int IDs (uint16 is only the storage type)
        return {"input_ids": torch.from_numpy(window.astype(np.int64))}


if __name__ == "__main__":                     # the test only runs when you run this file directly
    ds = PackedDataset(Path(__file__).parent / "train.bin", 128)
    item = ds[0]
    print(len(ds), item["input_ids"].shape, item["input_ids"].dtype)
# ds_eval = PackedDataset("test.bin", 1024)
# print(Path("test.bin"))
# print(len(ds_eval))

# tests
# from tokenizer import Tokenizer, TOKENIZER_PATH
# path = Path(__file__).parent / "train.bin"
# ds = PackedDataset(path, 1024)
# print(len(ds))
# x, y = ds[0]
# print(x.shape, y.shape, x.dtype)       # dtype must say torch.int64
# print((x[1:] == y[:-1]).all())         # must be True
# from tokenizer import Tokenizer
# BASE_DIR = Path(__file__).parent
# TOKENIZER_PATH = BASE_DIR.parent / "assets" / "tokenizer.json"
# tok = Tokenizer.from_file(TOKENIZER_PATH)
# print(tok.decode(x.tolist(), skip_special_tokens=False)[:150])
# print()
# print(tok.decode(y.tolist(), skip_special_tokens=False)[:150])