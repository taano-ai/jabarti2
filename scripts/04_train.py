import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
import torch
from torch.utils.data import DataLoader

from model.config import MyConfig                      # CHANGE ME: your import paths
from dataset import PackedDataset
from model.gpt import GPT
from model.tiny_config import make_config
# ---------- settings ----------
OVERFIT = False
MAX_STEPS = 1000
EVAL_EVERY = 100       # stage 2: try 300
BATCH_SIZE = 8
LR = 1e-3
EVAL_BATCHES = 10

torch.set_num_threads(max(1, os.cpu_count() - 2))    # leave 2 cores free so the PC doesn't freeze
BASE_DIR = Path(__file__).parent

# ---------- tiny config for CPU ----------
config = make_config()

model = GPT(config)
print("parameters:", model.num_parameters())

# ---------- data ----------
train_ds = PackedDataset(BASE_DIR / "train.bin", config.max_seq_len)
eval_ds = PackedDataset(BASE_DIR / "test.bin", config.max_seq_len)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
eval_loader = DataLoader(eval_ds, batch_size=BATCH_SIZE, shuffle=False)
print("windows:", len(train_ds), "| batches per epoch:", len(train_loader))

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)


def eval_loss():
    model.eval()
    losses = []
    with torch.no_grad():
        for i, (x, y) in enumerate(eval_loader):
            if i == EVAL_BATCHES:
                break
            _, loss, _ = model(x, targets=y)
            losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


# ---------- training ----------
model.train()

if OVERFIT:
    x, y = next(iter(train_loader))
    x, y = x[:1, :64], y[:1, :64]                     # one sequence, 64 tokens, reused every step
    for step in range(MAX_STEPS):
        _, loss, _ = model(x, targets=y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if step % 10 == 0:
            print(step, loss.item())
else:
    for step, (x, y) in enumerate(train_loader):
        if step == MAX_STEPS:
            break
        _, loss, _ = model(x, targets=y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if step % 10 == 0:
            print(step, "train loss:", round(loss.item(), 3))
        if step % EVAL_EVERY == 0 and step > 0:
            print(step, "EVAL loss: ", round(eval_loss(), 3))

    torch.save(model.state_dict(), BASE_DIR / "checkpoint.pt")
    print("saved checkpoint.pt")