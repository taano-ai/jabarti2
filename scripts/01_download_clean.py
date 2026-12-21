import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from huggingface_hub import snapshot_download
import pandas as  pd
import random
from paths import FILTERED_DIR, DATASET_REPO_ID

"""step 0 """

folder = snapshot_download(
    repo_id=DATASET_REPO_ID,
    repo_type="dataset",
    allow_patterns=[
    "arabic/train-00000-of-*.parquet",
    "arabic/test-*.parquet",
    "english/train-00000-of-*.parquet",
    "english/test-*.parquet",]
)

N = 100_000
SEED = 7
for language in ["arabic", "english"]:
    for split in ["train", "test"]:
        files = sorted((Path(folder)/language).rglob(f"{split}-*.parquet"))
        all_stories = []
        for f in files:
            df = pd.read_parquet(f)
            stories = df["story"].dropna().str.strip()
            stories = stories[stories != ""].tolist()
            all_stories.extend(stories)
        rng = random.Random(SEED)
        rng.shuffle(all_stories)
        n_keep = 5_000 if split == "test" else N
        all_stories = all_stories[:n_keep]
        all_stories = all_stories[:n_keep]

        output_dir = FILTERED_DIR / language
        output_dir.mkdir(parents=True, exist_ok=True)
        split = "eval" if split == "test" else split
        output_path = output_dir / f"filtered_{split}.parquet"

        pd.DataFrame({"story": all_stories}).to_parquet(
            output_path, index=False)

        print(f"{language} {split}: {len(all_stories):,} stories saved")



# some checks
# print("nulls:", df["text"].isnull().sum())
# lens = df["text"].str.len()
# print("min/max length:", lens.min(), lens.max())
# # here you have to index first, then slice: a bare Series[:100] slices ROWS, not characters
# print(df.loc[lens.idxmin(), "text"][:100])
# # series count alwasy takes regex unlike normal count
# print("newlines:", df["text"].str.count("\n").sum(),
#   double spaces:", df["text"].str.count("any regex"))