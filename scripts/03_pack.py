import json                                           # NEW
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import random
import numpy as np
from tokenizer.tokenizer import Tokenizer
from tqdm import tqdm
from paths import FILTERED_DIR, PACKED_DIR, TOKENIZER_PATH

tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
BATCH_SIZE = 1000

bos_id = tokenizer.BOS
eos_id = tokenizer.EOS

# guards: crash loudly if the hardcoded IDs don't match the real tokenizer
actual_bos_id = tokenizer._tokenizer.token_to_id("<bos>")
assert actual_bos_id == bos_id, f"<bos> ID mismatch: tokenizer says {actual_bos_id}, constant is {bos_id}"

actual_eos_id = tokenizer._tokenizer.token_to_id("<eos>")
assert actual_eos_id == eos_id, f"<eos> ID mismatch: tokenizer says {actual_eos_id}, constant is {eos_id}"

stats = {}                                            # NEW

for split in ("train", "test"):
    files = sorted(FILTERED_DIR.rglob(f"filtered_{split}*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No filtered_{split} parquet files in {FILTERED_DIR}.\n"
            "Run scripts/01_download_clean.py first."
        )
    all_stories = []

    for f in files:
        df = pd.read_parquet(f)
        stories = df["story"]
        all_stories.extend(stories)
    if not all_stories:
        raise ValueError(f"The {split} files were found, but contain no stories.") 
    rng = random.Random(7)
    rng.shuffle(all_stories)
    OUTPUT_PATH = PACKED_DIR / f"{split}.bin"

    total_tokens = 0                                  # NEW: reset for each split
    with open(OUTPUT_PATH, "wb") as handle:
        for start in tqdm(range(0, len(all_stories), BATCH_SIZE), desc="Encoding.."):
            batch = all_stories[start:start + BATCH_SIZE]
            encodings = tokenizer.encode_batch(batch)
            stream = []
            for encoding in encodings:
                stream.append(bos_id)
                stream.extend(encoding)
                stream.append(eos_id)

            total_tokens += len(stream)               # NEW: count before writing
            np.asarray(stream, dtype=np.uint16).tofile(handle)

    stats[split] = {"documents": len(all_stories), "tokens": total_tokens}   # NEW

print("Successfully saved all token IDs!")

# NEW: record how these .bin files were made
meta = {
    "source": "Gabrui/multilingual_TinyStories",
    "languages": ["arabic", "english"],
    "stories_per_language": {"train": 100_000, "test": 5_000},
    "dtype": "uint16",
    "vocab_size": tokenizer.vocab_size,
    "bos_id": bos_id,
    "eos_id": eos_id,
    "shuffle_seed": 7,
    "train": stats["train"],
    "test": stats["test"],
}
(PACKED_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(f"saved meta.json to {PACKED_DIR / 'meta.json'}")


# ---------------------------------------------------------------
# TESTS: uncomment to read the files back (select the block, Ctrl+/)
# ---------------------------------------------------------------

# for split in ("train", "test"):
#     arr = np.memmap(BASE_DIR / f"{split}.bin", dtype=np.uint16, mode="r")
#     print(split, arr.shape, "max id:", arr.max(), "| MB:", arr.nbytes / 1e6)
#     print("bos:", (arr == tokenizer.BOS).sum(), "| eos:", (arr == tokenizer.EOS).sum())
#
# arr = np.memmap(BASE_DIR / "train.bin", dtype=np.uint16, mode="r")
# print(tokenizer.decode(arr[:150].tolist(), skip_special_tokens=False))
# print(tokenizer.decode(arr[5_000_000:5_000_200].tolist(), skip_special_tokens=False))