import json
from pathlib import Path
from typing import Self
import numpy as np
import torch
from torch.utils.data import Dataset
from .config import ModelConfig


class PackedDataset(Dataset):
    """Fixed-length (max_seq_len + 1) windows sliced from a flat uint16 binary file."""

    def __init__(self, path: str | Path, config: ModelConfig) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"No packed corpus at {self.path}.\n"
                f"Build it first with uv run scripts/03_pack.py"
                " or run setup.sh file for the whole setup"
            )

        self.tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.max_seq_len = config.max_seq_len
        self.window = self.max_seq_len + 1
        self.num_windows = len(self.tokens) // self.window
        self.meta: dict | None = None

        if self.num_windows == 0:
            raise ValueError(
                f"{self.path} holds {len(self.tokens):,} tokens, fewer than the "
                f"{self.window} needed for a single window."
            )

    @classmethod
    def from_meta(cls, path: str | Path, config: ModelConfig) -> Self:
        """Instantiate dataset and attach sibling meta.json metadata."""
        dataset = cls(path, config)
        meta_path = Path(path).parent / "meta.json"
        dataset.meta = json.loads(meta_path.read_text())
        return dataset

    @property
    def num_tokens(self) -> int:
        """Total number of tokens in the memory-mapped file."""
        return len(self.tokens)

    def __len__(self) -> int:
        return self.num_windows

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = index * self.window
        window = self.tokens[start : start + self.window]
        # int64, for embedding layer
        return {"input_ids": torch.from_numpy(window.astype(np.int64))}
