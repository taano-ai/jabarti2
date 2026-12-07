import torch


def collate_fn(examples, pad_id=1):
    """Stack variable-length examples into one batch, padding on the right.

    Each example is {"input_ids": 1D LongTensor}. Returns two (B, T) tensors:
      input_ids: every token except the last
      targets:   the same tokens shifted by one (the next-token labels)
    Padding uses pad_id, and the loss skips it through ignore_index=pad_id.
    """
    if not examples:
        raise ValueError("collate_fn received an empty batch")

    chunks = [ex["input_ids"] for ex in examples]    
    longest = max(len(chunk) for chunk in chunks)

    padded = torch.full((len(chunks), longest), pad_id, dtype=torch.long)
    for i, chunk in enumerate(chunks):
        padded[i, :len(chunk)] = chunk

    return {"input_ids": padded[:, :-1], "targets": padded[:, 1:]}