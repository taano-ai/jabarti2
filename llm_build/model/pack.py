from pathlib import Path
import pandas as pd
import random
import numpy as np
from tokenizer import Tokenizer
from tqdm import tqdm


BASE_DIR = Path(__file__).parent
TOKENIZER_PATH = BASE_DIR.parent / "assets" / "tokenizer.json"
DATA_DIR = BASE_DIR / "output"
tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
BATCH_SIZE = 1000

bos_id = tokenizer.BOS
eos_id = tokenizer.EOS

actual_bos_id = tokenizer._tokenizer.token_to_id("<bos>")
assert actual_bos_id == bos_id, f"<bos> ID mismatch: expected {actual_bos_id}, got {bos_id}"

actual_eos_id = tokenizer._tokenizer.token_to_id("<eos>")
assert actual_eos_id == eos_id, f"<eos> ID mismatch: expected {actual_eos_id}, got {eos_id}"


for split in ("train","test"):
    files = sorted(DATA_DIR.rglob(f"filtered_{split}*.parquet"))
    all_stories = []

    for f in files:
        df = pd.read_parquet(f)
        stories = df["story"]
        all_stories.extend(stories)
    rng = random.Random(7)
    rng.shuffle(all_stories)
    OUTPUT_PATH = BASE_DIR / f"{split}.bin"
    with open(OUTPUT_PATH, "wb") as handle:
        for start in tqdm(range(0, len(all_stories), BATCH_SIZE), desc="Encoding.."):
            batch = all_stories[start:start + BATCH_SIZE]
            encodings = tokenizer.encode_batch(batch)
            stream = []
            for encoding in encodings:
                stream.append(bos_id)
                stream.extend(encoding)
                stream.append(eos_id)

            np.asarray(stream, dtype=np.uint16).tofile(handle)

print("Successfully saved all token IDs!")


# always read the files back 

for split in ("train", "test"):
    arr = np.memmap(BASE_DIR / f"{split}.bin", dtype=np.uint16, mode="r")
    print(split, arr.shape, "max id:", arr.max(), "| MB:", arr.nbytes / 1e6)
    print("bos:", (arr == tokenizer.BOS).sum(), "| eos:", (arr == tokenizer.EOS).sum())

arr = np.memmap(BASE_DIR / "train.bin", dtype=np.uint16, mode="r")
# print(tokenizer.decode(arr[:150].tolist(), skip_special_tokens=False))
# print(tokenizer.decode(arr[5_000_000:5_000_200].tolist(), skip_special_tokens=False))
