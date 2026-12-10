"""
sampling.py -- choosing the next token from a row of logits

Every function here takes a 1-D logits vector over the vocabulary and is pure:
no model, no state, no randomness except where it says so. That is what makes
each strategy testable on its own, and comparable against the others on the
same numbers.
"""

import torch
import torch.nn.functional as F


def greedy(logits):
    """Always the likeliest token.
    """

    return int(torch.argmax(logits).item())

def apply_temperature(logits, temperature: float):
    """Divide the logits. Below 1 sharpens, above 1 flattens.

    Temperature acts before softmax, so it rescales the gaps between tokens
    rather than the probabilities themselves. At 0.5 a token twice as likely
    becomes four times as likely; at 2.0 the field levels out.
    """

    if temperature <= 0:
        raise ValueError("temperature must be > 0; use greedy() for temperature 0")

    return logits / temperature

def top_k_filter(logits, k):
    """Keep the k likeliest tokens, discard the rest.

    A fixed cutoff regardless of how confident the model is, which is the
    weakness: when one token is an obvious 99% favourite, k=50 still admits
    49 alternatives worth almost nothing.
    """

    if k is None or k >= logits.size(-1):
        return logits

    kth_best = torch.topk(logits, k).values[-1]
    return logits.masked_fill(logits < kth_best, float("-inf"))

def top_p_filter(logits, p):
    """Keep the likeliest tokens whose probabilities sum to p (nucleus).
    """

    if p is None or p >= 1.0:
        return logits
    values, indices = torch.sort(logits, descending=True)

    probs = F.softmax(values, dim=-1)
    cumulative = torch.cumsum(probs, dim=-1)

    removed = cumulative > p # [F, F, T, T, T]
    removed[1:] = removed[:-1].clone()
    removed[0] = False

    filtered = values.masked_fill(removed, float("-inf"))

    # put them back in token order

    # out : [1.0, 3.0, -inf, 2.0, -inf]     back to tok0..tok4
    #     → [0.09, 0.665, 0.0, 0.245, 0.0]

    # out.scatter_(-1, indices, filtered)
    # means:
    # for j in range(len(filtered)):
    #   out[ indices[j] ] = filtered[j]

    return torch.empty_like(logits).scatter_(-1, indices, filtered)

def sample(logits, config, generator=None):
    """Pick a token according to a GenerationConfig.

    Order matters: temperature reshapes the distribution, then the filters
    narrow it, then softmax turns what survives into probabilities. Filtering
    before temperature would decide which tokens are plausible using a
    distribution that is about to change.
    """

    if config.temperature == 0:
        return greedy(logits)

    logits = apply_temperature(logits, config.temperature)
    logits = top_k_filter(logits, config.top_k)
    logits = top_p_filter(logits, config.top_p)

    probabilities = F.softmax(logits, dim=-1)

    return int(
          torch.multinomial(
              probabilities,
              num_samples=1,
              generator=generator).item())

    