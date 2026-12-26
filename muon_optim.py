"""Minimal PyTorch 2.9 Muon optimizer (pure PyTorch, compatible with PyTorch 2.8 + vLLM/flash-attn).

Matches ``torch.optim.Muon`` (PyTorch 2.9) for 2D weight matrices (all LoRA A/B tensors)
with optional AdamW fallback if any non-2D trainable parameters are present.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer

_NS_COEFFS = (3.4445, -4.7750, 2.0315)


def _zeropower_via_newtonschulz(
    grad: torch.Tensor,
    ns_steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization matching PyTorch 2.9's ``_zeropower_via_newtonschulz``."""
    a, b, c = _NS_COEFFS
    ortho_grad = grad.bfloat16()
    transposed = ortho_grad.size(0) > ortho_grad.size(1)
    if transposed:
        ortho_grad = ortho_grad.T
    ortho_grad.div_(ortho_grad.norm().clamp(min=eps))
    for _ in range(ns_steps):
        gram = ortho_grad @ ortho_grad.T
        gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        ortho_grad = torch.addmm(ortho_grad, gram_update, ortho_grad, beta=a)
    if transposed:
        ortho_grad = ortho_grad.T
    return ortho_grad


def _adjust_lr(lr: float, adjust_lr_fn: str | None, param_shape: torch.Size) -> float:
    a, b = param_shape[:2]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        return lr * math.sqrt(max(1.0, a / b))
    if adjust_lr_fn == "match_rms_adamw":
        return lr * 0.2 * math.sqrt(max(a, b))
    raise ValueError(f"Unknown adjust_lr_fn={adjust_lr_fn!r}. Expected 'original' or 'match_rms_adamw'.")


class Muon(Optimizer):
    """PyTorch 2.9 Muon optimizer for 2D parameters (with AdamW fallback for any non-2D params)."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-7,
        adjust_lr_fn: str | None = "match_rms_adamw",
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        adamw_eps: float = 1e-8,
    ):
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            eps=eps,
            adjust_lr_fn=adjust_lr_fn,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            eps = group["eps"]
            adjust_lr_fn = group["adjust_lr_fn"]
            beta1, beta2 = group["adamw_betas"]
            adamw_eps = group["adamw_eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients.")
                state = self.state[p]

                if p.ndim == 2:
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.zeros_like(grad)
                        state["momentum_buffer"] = buf
                    buf.lerp_(grad, 1.0 - momentum)
                    update = grad.lerp(buf, momentum) if nesterov else buf
                    update = _zeropower_via_newtonschulz(update, ns_steps=ns_steps, eps=eps)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    adj_lr = _adjust_lr(lr, adjust_lr_fn, p.shape)
                    p.add_(update.to(p.dtype), alpha=-adj_lr)
                else:
                    # Standard decoupled AdamW fallback for any 1D/scalar parameters
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** state["step"]
                    bc2 = 1.0 - beta2 ** state["step"]
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(adamw_eps)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-lr / bc1)

        return loss
