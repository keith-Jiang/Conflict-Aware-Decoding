"""Gated Reversal Decoding (GRD), AAAI 2027."""

import torch
import torch.nn.functional as F

from .base import DecodingMethod


class GRDDecoding(DecodingMethod):
    """Choose a source at the first disagreement and keep it for one answer."""

    name = "grd"

    def __init__(self, grd_lambda: float = 0.75):
        if not 0 <= grd_lambda <= 1:
            raise ValueError("grd_lambda must be in [0, 1]")
        self.grd_lambda = grd_lambda
        self.reset()

    def reset(self):
        self.trusted = None

    def get_next_token_logits(self, logits_ctx, logits_prior):
        if logits_ctx.shape != logits_prior.shape or logits_ctx.ndim != 2 or logits_ctx.size(0) != 1:
            raise ValueError("GRD expects one pair of [1, vocab_size] tensors")
        ctx = F.log_softmax(logits_ctx.float(), dim=-1)
        prior = F.log_softmax(logits_prior.float(), dim=-1)
        a = ctx.argmax().item()
        b = prior.argmax().item()
        if a == b:
            return ctx

        if self.trusted is None:
            h_prior = -(prior.exp() * prior).sum()
            h_ctx = -(ctx.exp() * ctx).sum()
            use_prior = prior[0, b].exp() > 0.5 and h_prior < h_ctx
            self.trusted = "prior" if use_prior else "ctx"
        if self.trusted == "ctx":
            return ctx

        # Move from the pairwise tie toward the prior, then score the full vocabulary.
        m_ctx = (ctx[0, a] - ctx[0, b]).item()
        m_prior = (prior[0, b] - prior[0, a]).item()
        total = m_ctx + m_prior
        tau_star = m_prior / total if total > 1e-9 else 1.0
        tau = (1.0 - self.grd_lambda) * tau_star
        return tau * ctx + (1.0 - tau) * prior
