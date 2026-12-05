from dataset import PackedDataset
from pathlib import Path
from torch.utils.data import DataLoader


BASE_DIR = Path(__file__).parent
ds = PackedDataset(BASE_DIR / "train.bin", 1024)
loader = DataLoader(ds, batch_size=8, shuffle=True)
print(type(loader))
xb, yb = next(iter(loader))
print(xb.shape, yb.shape, xb.dtype)
print(len(loader))


