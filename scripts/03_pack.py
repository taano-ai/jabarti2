import json                                           # NEW
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import random
import numpy as np
from tokenizer.tokenizer import Tokenizer
from tqdm import tqdm
from paths import FILTERED_DIR, PACKED_DIR, TOKENIZER_PATH, DATASET_REPO_ID

tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
BATCH_SIZE = 1000
SEED = 7
bos_id = tokenizer.BOS
eos_id = tokenizer.EOS

actual_bos_id = tokenizer._tokenizer.token_to_id("<bos>")
assert actual_bos_id == bos_id, f"<bos> ID mismatch: tokenizer says {actual_bos_id}, constant is {bos_id}"

actual_eos_id = tokenizer._tokenizer.token_to_id("<eos>")
assert actual_eos_id == eos_id, f"<eos> ID mismatch: tokenizer says {actual_eos_id}, constant is {eos_id}"

stats = {}                                         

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
    rng = random.Random(SEED)
    rng.shuffle(all_stories)
    
    PACKED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH = PACKED_DIR / f"{split}.bin"

    total_tokens = 0                              
    with open(OUTPUT_PATH, "wb") as handle:
        for start in tqdm(range(0, len(all_stories), BATCH_SIZE), desc="Encoding...", colour="green"):
            batch = all_stories[start:start + BATCH_SIZE]
            encodings = tokenizer.encode_batch(batch)
            stream = []
            for encoding in encodings:
                stream.append(bos_id)
                stream.extend(encoding)
                stream.append(eos_id)

            total_tokens += len(stream)       
            np.asarray(stream, dtype=np.uint16).tofile(handle)

    stats[split] = {"documents": len(all_stories), "tokens": total_tokens}   

print(f"Successfully saved token IDs!")
# save metadata
meta = {
    "source": DATASET_REPO_ID,
    "languages": ["arabic", "english"],
    "stories_per_language": {"train": 100_000, "test": 5_000},
    "dtype": "uint16",
    "vocab_size": tokenizer.vocab_size,
    "shuffle_seed": SEED,
    "train": stats["train"],
    "test": stats["test"],
}
Metadata_Path = PACKED_DIR / "meta.json"
Metadata_Path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
print(f"saved meta.json to {Metadata_Path}")


# for split in ("train", "test"):
#     arr = np.memmap(BASE_DIR / f"{split}.bin", dtype=np.uint16, mode="r")
#     print(split, arr.shape, "max id:", arr.max(), "| MB:", arr.nbytes / 1e6)
#     print("bos:", (arr == tokenizer.BOS).sum(), "| eos:", (arr == tokenizer.EOS).sum())
#