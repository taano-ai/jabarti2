from torch.utils.data import Dataset
import numpy as np
import torch
from pathlib import Path

class PackedDataset(Dataset):

    def __init__(self, path, max_seq_len):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"no packed corpus at {self.path}"
                "\n build using pack.py file"
                )
        self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.max_seq_len = max_seq_len
        windows_len = len(self)
        if windows_len == 0:
            raise ValueError(
                f"{self.path} hold {len(self.tokens):,} tokens, fewer than "
                f"{self.max_seq_len} needed for a singel window"
            )

    def __len__(self):
        return len(self.tokens) // (self.max_seq_len + 1)
      
    def __getitem__(self, index):
        start = index * (self.max_seq_len + 1)
        window = self.tokens[start: start + self.max_seq_len + 1]
        # we conver to int64 because embedding layer has only this type
        window = torch.from_numpy(window.astype(np.int64))
        return window[:-1], window[1:]
    @property
    def num_tokens(self):
        return len(self.tokens)
ds_eval = PackedDataset("test.bin", 1024)
print(Path("test.bin"))
print(len(ds_eval))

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