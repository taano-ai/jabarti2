import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse

import pandas as pd
from tokenizers import Tokenizer, models, trainers, decoders

from tokenizer.normalizer import build_normalizer
from tokenizer.pre_tokenizer import build_pretokenizer
from paths import FILTERED_DIR, TOKENIZER_PATH

VOCAB_SIZE = 16_000
BATCH_SIZE = 1000
DEFAULT_DOCS_PER_LANGUAGE = 100_000    
MIN_FREQUENCY = 2
SPECIAL_TOKENS = [
    "<unk>", "<pad>", "<eos>", "<bos>",
    "<asst>", "<sys>", "<user>",
]


class TokenizerTrainer:
    """Reads the filtered train files, trains a BPE tokenizer and returns it."""

    def __init__(self, vocab_size=VOCAB_SIZE, special_tokens=SPECIAL_TOKENS,
                 min_frequency=MIN_FREQUENCY, batch_size=BATCH_SIZE):
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens
        self.min_frequency = min_frequency
        self.batch_size = batch_size

    @staticmethod
    def find_files():
        files = sorted(FILTERED_DIR.rglob("filtered_train*.parquet"))
        if not files:
            raise FileNotFoundError(
                f"No filtered_train parquet files in {FILTERED_DIR}.\n"
                "Run scripts/01_download_clean.py first."
            )
        languages = {f.parent.name for f in files}
        if languages != {"arabic", "english"}:
            raise FileNotFoundError(
                f"Expected arabic and english train files, found: {sorted(languages)}"
            )
        return files

    @staticmethod
    def load_corpus(files, docs_per_language):
        parts = []
        for f in files:
            df = pd.read_parquet(f, columns=["story"]).iloc[:docs_per_language]
            parts.append(df)
        counts = {f.parent.name: len(df) for f, df in zip(files, parts)}
        print(f"docs per language: {counts}  (total {sum(counts.values())})")
        return pd.concat(parts, ignore_index=True)["story"]

    def batches(self, corpus):
        for start in range(0, len(corpus), self.batch_size):
            yield corpus.iloc[start:start + self.batch_size].tolist()

    def build_tokenizer(self):
        tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
        tokenizer.normalizer = build_normalizer()
        tokenizer.pre_tokenizer = build_pretokenizer()
        tokenizer.decoder = decoders.Metaspace(prepend_scheme="always")
        return tokenizer

    def train(self, corpus):
        tokenizer = self.build_tokenizer()
        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=self.special_tokens,
            min_frequency=self.min_frequency,
            show_progress=True,
        )
        tokenizer.train_from_iterator(
            iterator=self.batches(corpus), trainer=trainer, length=len(corpus)
        )
        return tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs-per-language", type=int, default=DEFAULT_DOCS_PER_LANGUAGE,
                        help="stories taken from EACH language to train the tokenizer")
    args = parser.parse_args()

    files = TokenizerTrainer.find_files()
    corpus = TokenizerTrainer.load_corpus(files, args.docs_per_language)
    tokenizer = TokenizerTrainer().train(corpus)

    TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(TOKENIZER_PATH))
    print(f"Tokenizer file saved to {TOKENIZER_PATH}")


if __name__ == "__main__":
    main()