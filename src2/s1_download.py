from huggingface_hub import snapshot_download
from pathlib import Path
import pandas as  pd
import random


repo_id = "Gabrui/multilingual_TinyStories"
folder = snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    allow_patterns=[
    "arabic/train-00000-of-*.parquet",
    "arabic/test-*.parquet",
    "english/train-00000-of-*.parquet",
    "english/test-*.parquet",]
)

N = 100_000

for language in ["arabic", "english"]:
    for split in ["train", "test"]:
        files = sorted((Path(folder)/language).rglob(f"{split}-*.parquet"))
        all_stories = []
        for f in files:
            df = pd.read_parquet(f)
            stories = df["story"].dropna().str.strip()
            stories = stories[stories != ""].tolist()
            all_stories.extend(stories)
        rng = random.Random(7)
        rng.shuffle(all_stories)
        n_keep = 5_000 if split == "test" else N
        all_stories = all_stories[:n_keep]
        all_stories = all_stories[:n_keep]

        output_dir = Path(__file__).parent / "output"/ language
        output_dir.mkdir(parents=True, exist_ok=True)

        output_path = output_dir / f"filtered_{split}.parquet"

        pd.DataFrame({"story": all_stories}).to_parquet(
            output_path, index=False)

        print(f"{language} {split}: {len(all_stories):,} stories saved")

# test back 1
base = Path(__file__).parent
for p in sorted((base / "output").rglob("*.parquet")):
    print(p.relative_to(base), len(pd.read_parquet(p)))
# run to test back
# for lang in ["arabic", "english"]:
#     df = pd.read_parquet(FILTERED_PATH / f"filtered_{lang}.parquet")
#     print(lang, df.columns.tolist(), len(df))
#     print(repr(df["story"][0][:60]))


# some checks you make always why first donwloading a dataset

# the checks live under __main__ so importing load_df from tokenizer.py doesn't run them
# if __name__ == "__main__":
#     df = load_df()
#     print(df.shape, list(df.columns))
#     print("nulls:", df["text"].isnull().sum())
#     lens = df["text"].str.len()
#     print("min/max length:", lens.min(), lens.max())
#     # here you have to index first, then slice: a bare Series[:100] slices ROWS, not characters
#     print(df.loc[lens.idxmin(), "text"][:100])
#     # series count alwasy takes regex unlike normal count
#     print("newlines:", df["text"].str.count("\n").sum(),
#           "| tabs:", df["text"].str.count("\t").sum(),
#           "| double spaces:", df["text"].str.count("  +").sum())