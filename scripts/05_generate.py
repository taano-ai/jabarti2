import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from model.tiny_config import make_config
from model.gpt import GPT                           # CHANGE ME if your import differs
from model.tokenizer import Tokenizer               # your wrapper



BASE_DIR = Path(__file__).parent
TOKENIZER_PATH = BASE_DIR.parent / "assets" / "tokenizer.json"   # same path as pack.py

PROMPT = "one day, "        # also try an Arabic one
MAX_NEW_TOKENS = 50
SAMPLE = False                      # False = always the top token; True = random sampling
TEMPERATURE = 0.8

config = make_config()
model = GPT(config)
model.load_state_dict(torch.load(BASE_DIR / "checkpoint.pt", map_location="cpu"))
model.eval()

tok = Tokenizer.from_file(str(TOKENIZER_PATH))
ids = torch.tensor([[tok.BOS] + tok.encode(PROMPT)])     # shape (1, T)
print("start shape:", ids.shape)

with torch.no_grad():
    for _ in range(MAX_NEW_TOKENS):
        context = ids[:, -config.max_seq_len:]           # never longer than max_seq_len
        logits, _, _ = model(context)
        last = logits[:, -1, :]                          # (1, 16000): scores for the next token

        if SAMPLE:
            probs = torch.softmax(last / TEMPERATURE, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
        else:
            next_id = last.argmax(dim=-1, keepdim=True)  # (1, 1)

        ids = torch.cat([ids, next_id], dim=1)           # grows by 1 each step
        if next_id.item() == tok.EOS:
            break

print("end shape:", ids.shape)
print(tok.decode(ids[0].tolist()))