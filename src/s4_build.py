"""
ASSEMBLY - THE HUGGING FACE TOKENIZER (stages 1 + 2 + 3 together)
  stage 1 normalizer.py     -> cleaning
  stage 2 pre_tokenizer.py  -> chunks
  stage 3 BPE               -> models.BPE + BpeTrainer
This file plugs them together, trains BPE on corpus.txt, saves tokenizer.json,
then turns the whole corpus into token IDs for the model.
"""

from pathlib import Path

from tokenizers import Tokenizer, models, trainers, decoders


from s2_normalize import build_normalizer         
from s3_pretokenize import build_pre_tokenizer  



HERE = Path(__file__).parent                   
CORPUS_PATH = HERE / "corpus.txt"
TOKENIZER_PATH = HERE / "tokenizer.json"
VOCAB_SIZE = 16_000                                   
SPECIAL_TOKENS = ["<unk>", "<pad>", "<eos>","<bos>","<asst>","<sys>","<user>"]       

# 1. build the empty tokenizer and plug in the stages 
tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
tokenizer.normalizer = build_normalizer()         
tokenizer.pre_tokenizer = build_pre_tokenizer() 
tokenizer.decoder = decoders.Metaspace(prepend_scheme="always")  

#  2. train
# vocab_size = special tokens + single characters + merges
trainer = trainers.BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIAL_TOKENS)

with open(CORPUS_PATH, encoding="utf-8") as f:
    tokenizer.train_from_iterator((line.strip() for line in f), trainer)

# ---------- REMEMBER: the tutor's way for a big dataset (commented out, kept for revision) ----------
# Same training, but the texts come from a pandas DataFrame `df` with a "text" column,
# are fed in BATCHES, and the trainer gets two extra settings.
#
# def corpus_iterator(df, batch_size=1000):
#     texts = df["text"].tolist()                          # the whole column as a Python list
#     for i in range(0, len(texts), batch_size):           # jump 1000 texts at a time: 0, 1000, 2000...
#         yield texts[i: i + batch_size]                   # yield = hand over ONE batch, then pause
#                                                          # (a generator: never builds everything in memory)
#
# def train(tokenizer, df):
#     trainer = trainers.BpeTrainer(
#         vocab_size=VOCAB_SIZE,
#         min_frequency=MIN_FREQUENCY,    # a pair must appear at least this many times to be merged
#                                         # (default 0). Blocks merges made from one-off accidents.
#         special_tokens=SPECIAL_TOKENS,
#         show_progress=True,             # the progress bars you see in the terminal
#     )
#     tokenizer.train_from_iterator(
#         corpus_iterator(df),            # each item is a LIST of texts: a batch, which is faster
#         trainer=trainer,
#         length=len(df),                 # total number of texts: only so the progress bar knows the end
#     )
#     return tokenizer
#
# Our file version of the same idea: one text per line, no batches.
# With a tiny corpus like ours, a high min_frequency would stop the merges early.

#  3. save
# one file holds everything: normalizer, pre-tokenizer, vocab + merges, decoder
tokenizer.save(str(TOKENIZER_PATH))

# 4. check
loaded = Tokenizer.from_file(str(TOKENIZER_PATH))
text = "أَحْمَد في المدرسة"
out = loaded.encode(text)                 
print("tokens :", out.tokens)
print("ids    :", out.ids)
print("decoded:", loaded.decode(out.ids))      

vocab = loaded.get_vocab()                        
n_chars = len([p for p in vocab if len(p) == 1])   # single characters are the only pieces of length 1
print("vocab size :", loaded.get_vocab_size())
print("characters :", n_chars)
print("merges     :", VOCAB_SIZE - len(SPECIAL_TOKENS) - n_chars)

# ---------- 5. corpus -> one long list of IDs for the model ----------
eos_id = loaded.token_to_id("<eos>")

all_ids = []
with open(CORPUS_PATH, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:                                   # skip the blank lines between paragraphs
            all_ids.extend(loaded.encode(line).ids)
# With many articles, add one <eos> after each article.

all_ids.append(eos_id)

print("total IDs:", len(all_ids))
print("last IDs :", all_ids[-3:])            