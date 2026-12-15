"""CoCoA — Confidence-based Contextual Adjustment.

Single-card implementation of ``CoCoA/group_decode_fileio_CoCoA.py::decode``:
the two prompt streams (with-context / without-context) are batched on one GPU
instead of being run by two distributed processes.

Per-token score (decoded step by step, exactly like the original):
    log_p_ctx, log_p_pri = log_softmax(ctx logits), log_softmax(prior logits)
    delta  = log_p_ctx - log_p_pri
    s_mix  = alpha * log_p_ctx + (1 - alpha) * log_p_pri + gamma * delta
    s_mix += lambda_pm * clamp((s_mix - median) / (mad + 1e-8), -100, 100)
    eps_t  = clamp(eps0 * exp(-kappa_s * dH), 0, eps_max)
    s_reg  = max(log((1-eps_t)*softmax(s_mix) + eps_t/V + 1e-12) / (1+2*lambda2),
                 log(kappa_min))
    s_reg[eos ids] := -1e9                 # never stop early
    next_token = argmax(s_reg)

Fidelity notes (verified line by line against the original decode loop):
  * alpha is hardcoded to 0.5 there (the adaptive ΔH / Rényi weights are
    computed and then overwritten), gamma = 1.0, lambda_pm = 100 with the same
    ±100 z-clamp.
  * every intermediate stays in the model dtype. Upcasting to float32 changes
    the median/MAD based amplifier enough to flip ~half of the argmax decisions,
    so do not add ``.float()`` here.
  * the uniform blend / L2 shrink / floor stage looks monotone in theory, but in
    fp16 the amplifier saturates the row and softmax quantization ties whole
    blocks of tokens, so it does change the argmax. Keep it.
  * the original's history-frequency penalty is inert (``hist_counts`` is never
    incremented and ``gen_len`` never advances), so it is omitted.
  * ``gen_len`` never advancing also means its minimum-length lock is always
    active: EOS is masked for the whole generation, i.e. CoCoA always emits
    ``max_new_tokens`` tokens. Set ``eos_lock_ids`` to the model's EOS ids.
"""

import torch
import torch.nn.functional as F
from methods.base import DecodingMethod


class CoCoADecoding(DecodingMethod):
    name = "cocoa"

    def __init__(self, global_alpha: float = 0.5, gamma: float = 1.0,
                 lambda_pm: float = 100.0, eps0: float = 0.05,
                 kappa_s: float = 1.0, eps_max: float = 0.2,
                 lambda2: float = 0.1, kappa_min: float = 1e-4,
                 eos_lock_ids=None):
        self.global_alpha = global_alpha
        self.gamma = gamma
        self.lambda_pm = lambda_pm
        self.eps0 = eps0
        self.kappa_s = kappa_s
        self.eps_max = eps_max
        self.lambda2 = lambda2
        self.kappa_min = kappa_min
        # Token ids that must never be selected (original CoCoA's EOS lock).
        self.eos_lock_ids = list(eos_lock_ids) if eos_lock_ids else None

    def get_next_token_logits(self, logits_ctx, logits_prior):
        # Keep the [1, 1, V] shape and the model dtype, exactly like the original.
        score_ctx = logits_ctx.reshape(1, 1, -1)
        score_prior = logits_prior.reshape(1, 1, -1).to(score_ctx.device)

        p_ctx = F.softmax(score_ctx, dim=-1)
        p_prior = F.softmax(score_prior, dim=-1)
        log_p_ctx = F.log_softmax(score_ctx, dim=-1)
        log_p_prior = F.log_softmax(score_prior, dim=-1)

        # Entropy gap (feeds eps_t below)
        h_ctx = -torch.sum(p_ctx * log_p_ctx, dim=-1, keepdim=True)
        h_prior = -torch.sum(p_prior * log_p_prior, dim=-1, keepdim=True)
        delta_h = h_prior - h_ctx

        delta = log_p_ctx - log_p_prior
        s_mix = (self.global_alpha * log_p_ctx
                 + (1 - self.global_alpha) * log_p_prior
                 + self.gamma * delta)

        # Margin z-score peak amplifier (λ=100 with the ±100 clamp).
        s_med = torch.median(s_mix, dim=-1, keepdim=True)[0]
        s_mad = torch.median(torch.abs(s_mix - s_med), dim=-1, keepdim=True)[0] + 1e-8
        s_z = torch.clamp((s_mix - s_med) / s_mad, -100.0, 100.0)
        s_mix = s_mix + self.lambda_pm * s_z

        # Uniform blend + L2 shrink + floor. In fp16 this stage is not a no-op
        # for the argmax (softmax saturates and quantises ties), so keep it.
        vocab = s_mix.size(-1)
        eps_t = torch.clamp(
            self.eps0 * torch.exp(-self.kappa_s * delta_h), 0.0, self.eps_max,
        )
        p_mix = F.softmax(s_mix, dim=-1)
        p_uniform = torch.full_like(p_mix, 1.0 / vocab)
        p_blend = (1 - eps_t) * p_mix + eps_t * p_uniform
        s_final = torch.log(p_blend + 1e-12) / (1.0 + 2.0 * self.lambda2)
        s_floor = torch.log(torch.full_like(s_final, self.kappa_min))
        s_reg = torch.max(s_final, s_floor)

        if self.eos_lock_ids:
            s_reg = s_reg.clone()
            s_reg[..., self.eos_lock_ids] = -torch.inf

        return s_reg.reshape(1, -1)
