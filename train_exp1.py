"""
Day 14 — GPU Experiment 1: Standard vs. Looped Transformer on TinyStories

Trains 3 models from scratch on the exact same real TinyStories tokens:
  1. Standard (4 layers)          — 4 layers deep, baseline weight budget
  2. Looped + x0 Injection (2x4)  — 10 layers deep (1 prelude + 2x4 loops + 1 coda), ~same weights!
  3. Looped NO x0 Injection (2x4) — 10 layers deep, exact same weights, tests drift!

Then tests dynamic loop scaling (k = 1, 2, 3, 4, 5, 6 loops) on unseen validation stories
using the trained Looped + x0 model without changing a single weight.
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer


# ---------------------------------------------------------------------------
# 1. Architecture (identical to our verified local model.py)
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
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
    def __init__(self, vocab_size: int, max_seq_len: int, d_model: int, n_heads: int, n_layers: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.layers = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, t = idx.shape
        pos = torch.arange(t, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.final_norm(x))


class LoopedTransformer(nn.Module):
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
        self.prelude = TransformerBlock(d_model, n_heads)
        self.loop_block = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_loop_layers)])
        if use_input_injection:
            self.inject = nn.Linear(2 * d_model, d_model, bias=False)
        self.coda = TransformerBlock(d_model, n_heads)
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor, n_loops: int | None = None) -> torch.Tensor:
        loops = self.n_loops if n_loops is None else n_loops
        _, t = idx.shape
        pos = torch.arange(t, device=idx.device)
        x0 = self.prelude(self.tok_emb(idx) + self.pos_emb(pos))
        x = x0
        for _ in range(loops):
            if self.use_input_injection:
                x = self.inject(torch.cat([x, x0], dim=-1))
            for layer in self.loop_block:
                x = layer(x)
        return self.lm_head(self.final_norm(self.coda(x)))


def count_non_emb_params(model: nn.Module) -> int:
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    emb = model.tok_emb.weight.numel() + model.pos_emb.weight.numel()
    return total - emb


# ---------------------------------------------------------------------------
# 2. Load real TinyStories tokens
# ---------------------------------------------------------------------------

def load_tinystories_tokens(tokenizer, max_train_tokens=1_500_000, max_val_tokens=120_000):
    print("Loading real TinyStories dataset from Hugging Face...", flush=True)
    ds_train = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    ds_val = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)

    eos = tokenizer.eos_token_id

    def collect(stream, limit):
        ids = []
        for row in stream:
            ids.extend(tokenizer.encode(row["text"]))
            ids.append(eos)
            if len(ids) >= limit:
                break
        return torch.tensor(ids[:limit], dtype=torch.long)

    train_ids = collect(ds_train, max_train_tokens)
    val_ids = collect(ds_val, max_val_tokens)
    print(f"Prepared TinyStories tokens: train={len(train_ids):,}, val={len(val_ids):,}", flush=True)
    return train_ids, val_ids


def get_batch(data: torch.Tensor, batch_size: int, seq_len: int, device: torch.device):
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i : i + seq_len] for i in ix]).to(device)
    y = torch.stack([data[i + 1 : i + seq_len + 1] for i in ix]).to(device)
    return x, y


@torch.no_grad()
def evaluate_ppl(model, val_ids, batch_size, seq_len, device, eval_batches=25, n_loops=None):
    model.eval()
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    losses = []
    # Deterministic slicing over validation set for fair comparison
    stride = (len(val_ids) - seq_len - 1) // (eval_batches * batch_size)
    stride = max(stride, 1)
    idx_ptr = 0
    for _ in range(eval_batches):
        xs, ys = [], []
        for _ in range(batch_size):
            xs.append(val_ids[idx_ptr : idx_ptr + seq_len])
            ys.append(val_ids[idx_ptr + 1 : idx_ptr + seq_len + 1])
            idx_ptr = (idx_ptr + stride) % (len(val_ids) - seq_len - 1)
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(x, n_loops=n_loops) if n_loops is not None else model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())
    model.train()
    mean_loss = sum(losses) / len(losses)
    return mean_loss, math.exp(mean_loss)


# ---------------------------------------------------------------------------
# 3. Train & Race!
# ---------------------------------------------------------------------------

def train_model(name, model, train_ids, val_ids, device, steps=600, batch_size=32, seq_len=128, lr=8e-4):
    model = model.to(device)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_params = sum(p.numel() for p in model.parameters())
    core_params = count_non_emb_params(model)
    print(f"\n=== Training {name} ===")
    print(f"Total params: {total_params:,} | Transformer core params: {core_params:,}")

    t0 = time.time()
    torch.manual_seed(42)
    for step in range(1, steps + 1):
        x, y = get_batch(train_ids, batch_size, seq_len, device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if step % 200 == 0 or step == steps:
            val_loss, val_ppl = evaluate_ppl(model, val_ids, batch_size, seq_len, device)
            elapsed = time.time() - t0
            print(f"  step {step:4d}/{steps} | train_loss={loss.item():.3f} | val_loss={val_loss:.3f} | val_PPL={val_ppl:.2f} | {elapsed:.1f}s")

    total_time = time.time() - t0
    val_loss, val_ppl = evaluate_ppl(model, val_ids, batch_size, seq_len, device)
    return {
        "name": name,
        "core_params": core_params,
        "val_loss": val_loss,
        "val_ppl": val_ppl,
        "time_s": total_time,
        "model": model,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    vocab_size = tokenizer.vocab_size
    seq_len = 128
    d_model = 256
    n_heads = 4
    steps = 400
    batch_size = 32  # 400 * 32 * 128 = 1.64M tokens seen per model

    train_ids, val_ids = load_tinystories_tokens(tokenizer)

    # 1. Standard 4-layer baseline (same core weight budget)
    torch.manual_seed(100)
    m_std = StandardTransformer(vocab_size, seq_len, d_model, n_heads, n_layers=4)
    res_std = train_model("Standard (4 layers, depth=4)", m_std, train_ids, val_ids, device, steps, batch_size, seq_len)

    # 2. Looped + x0 input injection (1 prelude + 2x4 loops + 1 coda = depth 10!)
    torch.manual_seed(100)
    m_loop = LoopedTransformer(vocab_size, seq_len, d_model, n_heads, n_loop_layers=2, n_loops=4, use_input_injection=True)
    res_loop = train_model("Looped + x0 Injection (2x4, depth=10)", m_loop, train_ids, val_ids, device, steps, batch_size, seq_len)

    # 3. Looped WITHOUT x0 input injection (ablation: tests drift!)
    torch.manual_seed(100)
    m_plain = LoopedTransformer(vocab_size, seq_len, d_model, n_heads, n_loop_layers=2, n_loops=4, use_input_injection=False)
    res_plain = train_model("Looped NO Injection (2x4, depth=10)", m_plain, train_ids, val_ids, device, steps, batch_size, seq_len)

    # Summary Table
    print("\n" + "=" * 78)
    print("EXPERIMENT 1 SUMMARY — TinyStories (2.46M tokens, equal core weights)")
    print("=" * 78)
    print(f"{'Model':<40} | {'Core Params':>11} | {'Val PPL':>8} | {'Time':>6}")
    print("-" * 78)
    for r in [res_std, res_loop, res_plain]:
        print(f"{r['name']:<40} | {r['core_params']:>11,} | {r['val_ppl']:>8.2f} | {r['time_s']:>5.1f}s")

    # Test-Time Loop Scaling Check on the trained Looped + x0 model
    print("\n" + "=" * 78)
    print("TEST-TIME LOOP SCALING (Looped + x0 model trained at k=4, tested at k=1..6)")
    print("=" * 78)
    for k in [1, 2, 3, 4, 5, 6]:
        loss_k, ppl_k = evaluate_ppl(res_loop["model"], val_ids, batch_size, seq_len, device, n_loops=k)
        tag = " <-- trained depth" if k == 4 else ""
        print(f"  loops = {k} (depth = {2*k + 2:2d}) | val_loss = {loss_k:.3f} | val_PPL = {ppl_k:6.2f}{tag}")


if __name__ == "__main__":
    main()
