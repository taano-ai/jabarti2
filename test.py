import numpy as np
import torch
# tokens = np.array([
#     10, 11, 12, 13, 14,
#     20, 21, 22, 23, 24,
#     30, 31, 32, 33, 34,
#     40, 41, 42, 43, 44,
#     50, 51, 52, 53, 54,
# ], dtype=np.uint16)

# tokens.tofile("traintest.bin")
from torch.utils.data import Dataset

class MyDataset(Dataset):
    def __init__(self):
        self.data = np.fromfile("traintest.bin")

        self.max_seq_len = 4


    def __len__(self):
        pass

    def __getitem__(self, index):

        pass

t = MyDataset()