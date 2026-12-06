from tokenizers import Regex
from tokenizers.normalizers import Sequence, NFC, Replace, Strip

def build_normalizer():
    return Sequence([
        NFC(),
        # remove tatweel (ـ) and the 8 diacritics: ً ٌ ٍ َ ُ ِ ّ ْ
        Replace(Regex("[ـًٌٍَُِّْ]"), ""),
        # alef with hamza/madda (أ إ آ) -> plain alef (ا)
        Replace(Regex("[أإآ]"), "ا"),
        # alef maqsura (ى) -> yaa (ي)
        Replace(Regex("ى"), "ي"),
        # collapse ALL whitespace (incl. "\n") into one space, because Metaspace only cuts at spaces
        Replace(Regex(r"\s+"), " "),
        Strip(),
    ])
