from tokenizers.pre_tokenizers import Metaspace

def build_pretokenizer():
    return Metaspace(prepend_scheme="always")


if __name__ == "__main__":
    # quick test: run `uv run pre_tokenizer.py`
    pre_tokenizer = build_pretokenizer()

    # each result is (chunk, (start, end)), the positions are in the ORIGINAL text
    print(pre_tokenizer.pre_tokenize_str("hello big world"))
    # [('▁hello', (0, 5)), ('▁big', (5, 9)), ('▁world', (9, 15))]

    # Metaspace cuts only at spaces, so punctuation stays glued to the word
    print(pre_tokenizer.pre_tokenize_str("hello, world!"))
    # [('▁hello,', (0, 6)), ('▁world!', (6, 13))]

    # two spaces in a row leave a lone "▁" chunk: this is why the normalizer
    # collapses spaces BEFORE this stage
    print(pre_tokenizer.pre_tokenize_str("a   b"))
    # [('▁a', ...), ('▁', ...), ('▁', ...), ('▁b', ...)]