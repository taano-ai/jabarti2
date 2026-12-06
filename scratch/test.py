import numpy as np
import pandas as pd

import os
df = pd.DataFrame(
    {"name": ["Alice", "   32", "Charlie", "  "],
     "age":[10, 20, 30,3]},
    
)
os.system("clear")

print(df["name"].str.count(r"\d{2,3}"))