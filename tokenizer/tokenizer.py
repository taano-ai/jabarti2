import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tokenizers import Tokenizer as HFTokenizer
from paths import TOKENIZER_PATH

class Tokenizer:
    UNK, PAD, EOS, BOS, ASST, SYS,  USER = 0, 1, 2, 3, 4, 5, 6
    SPECIAL_TOKENS = {"<unk>": UNK, "<pad>": PAD, "<eos>": EOS,
                      "<bos>":BOS,"<asst>":ASST,"<sys>":SYS, "<user>":USER}

    def __init__(self, hf_tokenizer: HFTokenizer) -> None:
        self._tokenizer = hf_tokenizer
        self._compiled = hf_tokenizer.compile()

    @classmethod
    def from_file(cls, path: Path = TOKENIZER_PATH) -> "Tokenizer":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"No tokenizer at {path}.\nBuild it first with scripts/02_train_tokenizer.py"
                " or run setup.sh file for the whole setup"
            )
        return cls(HFTokenizer.from_file(str(path)))

    def normalize(self, text: str) -> str:
        return self._compiled.normalizer.normalize_str(text)

    def tokenize(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return self._compiled.encode(text, add_special_tokens=add_special_tokens).tokens

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._compiled.encode(text, add_special_tokens=add_special_tokens).ids
    def encode_batch(self, texts: list[str], add_special_tokens: bool = False) -> list[list[int]]:
        encodings = self._compiled.encode_batch(
            texts, add_special_tokens=add_special_tokens
        )
        return [encoding.ids for encoding in encodings]
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return self._compiled.decode(ids, skip_special_tokens=skip_special_tokens)

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

