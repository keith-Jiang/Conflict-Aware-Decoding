"""Entropy-Weighted Mixture Decoding (EMD), Section 6."""

import torch
from torch.nn import functional as F

from .base import DecodingMethod


def distribution(logits):
    """Return log probabilities and entropy in nats, retaining the vocab axis."""
    logp = F.log_softmax(logits, dim=-1, dtype=torch.float32)
    # A masked token contributes zero to entropy.
    entropy = -(logp.exp() * logp.masked_fill(logp == -torch.inf, 0)).sum(-1, keepdim=True)
    return logp, entropy


class EMDDecoding(DecodingMethod):
    name = "emd"

    def get_next_token_logits(self, logits_ctx, logits_prior):
        """Compute log q, where q = (1 - w) p_prior + w p_ctx."""
        if logits_ctx.shape != logits_prior.shape or logits_ctx.device != logits_prior.device:
            raise ValueError("Both sources must use the same shape and device.")
        lp, hp = distribution(logits_prior)
        lc, hc = distribution(logits_ctx)
        w = torch.sigmoid(hp - hc)
        return torch.logaddexp(torch.log1p(-w) + lp, torch.log(w) + lc)
