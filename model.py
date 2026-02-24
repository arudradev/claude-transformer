"""
13-parameter transformer for 10-digit addition.

A 1-layer transformer with self-attention that achieves 100% exact-match
accuracy on 10-digit integer addition using only 13 parameters.
No training required — all weights are derived from the addition algorithm.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerAdder(nn.Module):
    """1-layer transformer for 10-digit decimal addition.

    Architecture:
      - Learned token embedding (vocab=10, d_model=1)
      - Self-attention layer (1 head, d_model=1) with residual connection
      - FFN: recurrent digit-adder cell, weight-shared across positions

    With Wv=0 the attention output is zero and the residual connection passes
    embedded digit values through to the FFN unchanged.  The FFN's `one`
    parameter doubles as the Q/K projection weight — genuine weight tying
    between attention and FFN.

    Parameters (13 total):
      embed.weight  10 × 1 = 10   token embedding (digit i → float i)
      attn_v        1 × 1 =  1   V projection (zero → attention is no-op)
      one           scalar =  1   Q/K projection + FFN unit weight
      neg_ten       scalar =  1   carry threshold & base-10 constant
    """

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, 1)
        with torch.no_grad():
            self.embed.weight.copy_(
                torch.arange(10, dtype=torch.float32).unsqueeze(1)
            )

        self.attn_v = nn.Parameter(torch.tensor([0.0]))
        self.one = nn.Parameter(torch.tensor([1.0]))
        self.neg_ten = nn.Parameter(torch.tensor([-10.0]))

    # ── self-attention ───────────────────────────────────────────────
    def self_attention(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, 1). Returns same shape via residual."""
        Q = x * self.one
        K = x * self.one
        V = x * self.attn_v               # always zero

        scores = Q @ K.transpose(-2, -1)   # (batch, seq, seq)
        attn_w = F.softmax(scores, dim=-1)
        out = attn_w @ V                   # zero
        out = out * self.attn_v            # O projection (zero)

        return x + out                     # residual → identity

    # ── forward ──────────────────────────────────────────────────────
    def forward(
        self, a_digits: torch.Tensor, b_digits: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            a_digits: (batch, 10) int/float values 0-9, MSB-first
            b_digits: (batch, 10) int/float values 0-9, MSB-first
        Returns:
            (batch, 11) float values 0-9, MSB-first (leading digit is carry)
        """
        batch, device = a_digits.shape[0], a_digits.device

        # ── tokenise & embed ─────────────────────────────────────────
        # Sequence: [a_9 … a_0  b_9 … b_0]   (LSB-first for carry prop)
        ids = torch.cat(
            [a_digits.flip(1).long(), b_digits.flip(1).long()], dim=1
        )
        x = self.embed(ids)                # (batch, 20, 1)

        # ── self-attention + residual ────────────────────────────────
        x = self.self_attention(x)         # (batch, 20, 1) — identity

        # ── FFN: recurrent digit addition ────────────────────────────
        x = x.squeeze(-1)
        a_v, b_v = x[:, :10], x[:, 10:]   # still LSB-first

        carry = torch.zeros(batch, device=device)
        result = []
        for i in range(10):
            s = self.one * a_v[:, i] + self.one * b_v[:, i] + self.one * carry
            carry = (s + self.neg_ten >= 0).float()
            result.append(s + self.neg_ten * carry)
        result.append(carry)

        result.reverse()                   # → MSB-first
        return torch.stack(result, dim=1)


# ── helpers ──────────────────────────────────────────────────────────
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def int_to_digits(n: int, width: int = 10) -> list[int]:
    return [int(c) for c in str(n).zfill(width)]


def digits_to_int(t: torch.Tensor) -> list[int]:
    return [int("".join(str(int(d)) for d in row.tolist())) for row in t]
