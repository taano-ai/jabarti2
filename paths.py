"""
paths.py -- the one place that knows where everything lives.
Every script imports its paths from here, and none types a path by hand.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent      # folder of this file, clean and absolute

FILTERED_DIR = ROOT / "data" / "filtered"   # arabic/ and english/ parquet files
PACKED_DIR = ROOT / "data" / "packed"       # train.bin, test.bin, meta.json
ASSETS_DIR = ROOT / "assets"                # tokenizer.json
CKPT_DIR = ROOT / "checkpoints"             # checkpoint.pt

TOKENIZER_PATH = ASSETS_DIR / "tokenizer.json"
CHECKPOINT_PATH = CKPT_DIR / "checkpoint.pt"
DATASET_REPO_ID = "Gabrui/multilingual_TinyStories"
if __name__ == "__main__":                  # runs only when you run this file directly
    for name, value in list(globals().items()):
        if name.isupper():
            print(f"{name:16}{value}")