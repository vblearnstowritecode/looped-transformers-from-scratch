"""
Day 14: Looped Transformer From Scratch (Readable PyTorch Edition)

Compares two architectures side by side:
1. StandardTransformer: stacks unique layers (more weights).
2. LoopedTransformer:   reuses one small block for N loops (fewer weights),
                        with x0 input injection and an optional early-exit gate.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Standard multi-head causal self-attention (each token only sees past tokens)."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # One linear layer computes Q, K, and V together for speed.
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq_len, d_model = x.shape

        # Split into Q, K, V and reshape into (batch, heads, seq_len, head_dim)
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # PyTorch's fast built-in causal attention (is_causal=True blocks future tokens)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # Merge heads back to (batch, seq_len, d_model)
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, d_model)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    """One standard Transformer layer: Attention + Feed-Forward Network."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class StandardTransformer(nn.Module):
    """Normal Transformer: every layer has its own separate weights."""

    def __init__(self, vocab_size: int, max_seq_len: int, d_model: int, n_heads: int, n_layers: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        batch, seq_len = idx.shape
        pos = torch.arange(seq_len, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)

        for layer in self.layers:
            x = layer(x)

        return self.lm_head(self.final_norm(x))


class LoopedTransformer(nn.Module):
    """
    Looped Transformer (Recurrent-Depth Architecture):
      1. Prelude:   1 normal layer to read raw text into "thinking space" -> x0
      2. Loop Core: a small block (e.g. 2 layers) run `n_loops` times with the SAME weights
      3. Anchor:    optional input injection (mixes x0 back in before each loop)
      4. Coda:      1 normal layer to turn final thoughts into next-token predictions
      5. Halt Gate: tiny 1-number classifier that scores "am I done thinking?" per token
    """

    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        d_model: int,
        n_heads: int,
        n_loop_layers: int = 2,
        n_loops: int = 4,
        use_input_injection: bool = True,
    ):
        super().__init__()
        self.n_loops = n_loops
        self.use_input_injection = use_input_injection

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        # 1. Prelude (translates tokens into thinking space)
        self.prelude = TransformerBlock(d_model, n_heads)

        # 2. The shared block that gets reused on EVERY loop
        self.loop_block = nn.ModuleList([
            TransformerBlock(d_model, n_heads) for _ in range(n_loop_layers)
        ])

        # 3. Input injection adapter: combines current draft `x` with original `x0`
        if use_input_injection:
            self.inject = nn.Linear(2 * d_model, d_model, bias=False)

        # 4. Tiny "Stop Gate" (outputs a 0..1 confidence score after each loop)
        self.halt_gate = nn.Linear(d_model, 1)

        # 5. Coda (translates final thought into vocabulary logits)
        self.coda = TransformerBlock(d_model, n_heads)
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying

    def forward(
        self,
        idx: torch.Tensor,
        n_loops: int | None = None,
        return_all_loops: bool = False,
    ):
        """
        n_loops: override how many loops to run at test time (e.g. train at 4, test at 8!).
        return_all_loops: if True, returns logits and halt scores after EVERY loop.
        """
        loops_to_run = self.n_loops if n_loops is None else n_loops
        batch, seq_len = idx.shape
        pos = torch.arange(seq_len, device=idx.device)

        # Step 1: Prelude -> save original anchor x0
        x0 = self.prelude(self.tok_emb(idx) + self.pos_emb(pos))
        x = x0

        all_logits = []
        all_halt_probs = []

        # Step 2: Run the EXACT SAME block weights in a loop
        for _ in range(loops_to_run):
            if self.use_input_injection:
                # Anchor the current draft `x` to the original input `x0`
                x = self.inject(torch.cat([x, x0], dim=-1))

            for layer in self.loop_block:
                x = layer(x)

            if return_all_loops:
                halt_prob = torch.sigmoid(self.halt_gate(x)).squeeze(-1)
                loop_logits = self.lm_head(self.final_norm(self.coda(x)))
                all_logits.append(loop_logits)
                all_halt_probs.append(halt_prob)

        if return_all_loops:
            return all_logits, all_halt_probs

        # Step 3: Coda -> predict next token
        return self.lm_head(self.final_norm(self.coda(x)))


def count_parameters(model: nn.Module) -> int:
    """Count unique trainable parameters (shared weights are counted only once)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
