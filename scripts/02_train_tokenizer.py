
from pathlib import Path

import pandas as pd
from tokenizers import Tokenizer, models, trainers, decoders

from normalizer import build_normalizer
from pre_tokenizer import build_pretokenizer


VOCAB_SIZE = 16_000
BATCH_SIZE = 1000

SPECIAL_TOKENS = [
    "<unk>", "<pad>", "<eos>", "<bos>",
    "<asst>", "<sys>", "<user>"
]

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "output"
TOKENIZER_PATH = BASE_DIR / "tokenizer_bilingual.json"
MIN_FREQUENCY = 2

def batches(files, batch_size=BATCH_SIZE):
    for file in files:
        df = pd.read_parquet(file)

        stories = df["story"]

        for start in range(0, len(stories), batch_size):
            yield stories.iloc[start:start + batch_size].tolist()


files = sorted(DATA_DIR.rglob("filtered_train*.parquet"))

tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
tokenizer.normalizer = build_normalizer()
tokenizer.pre_tokenizer = build_pretokenizer()
tokenizer.decoder = decoders.Metaspace(prepend_scheme="always")

trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    special_tokens=SPECIAL_TOKENS,
    min_frequency=MIN_FREQUENCY,
    show_progress=True
)

tokenizer.train_from_iterator(
    batches(files),
    trainer,
    # len(df)
)

tokenizer.save(str(TOKENIZER_PATH))


# # Verification
# loaded = Tokenizer.from_file(str(TOKENIZER_PATH))

# encoded = loaded.encode("I like to travel to the mecca")

# print("Vocabulary size:", loaded.get_vocab_size())
# print("Token IDs:", encoded.ids)
# print("Tokens:", encoded.tokens)
# print("Decoded:", loaded.decode(encoded.ids))
