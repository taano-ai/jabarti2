from config import MyConfig          # CHANGE ME if your import differs

def make_config():
    return MyConfig(                  # CHANGE ME if your config is built differently
        vocab_size=16_000,
        max_seq_len=128,
        n_layers=2,
        d_model=128,
        n_heads=4,
        dropout=0.0,
        pad_id=1,
        tie_weights=True,
    )