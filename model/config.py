from dataclasses import dataclass

@dataclass
class MyConfig:
    vocab_size: int = 16_000
    d_model: int = 768  # dim
    d_ff:int = 4 * d_model
    max_seq_len: int  = 1024 # context window 
    tie_weights: bool = True
    dropout: float = 0.1
    n_heads: int = 12
    n_layers:int = 12
    pad_id:int = 1
    eos_id: int = 2
    bos_id:int = 3

    @property
    def d_k(self):
        return self.d_model / self.n_heads

    @classmethod
    def tiny_config(cls):
        return cls(              
            vocab_size=16_000,
            max_seq_len=128,
            n_layers=4,
            d_model=420,
            n_heads=4,
            dropout=0.1,
            pad_id=1,
            tie_weights=True)