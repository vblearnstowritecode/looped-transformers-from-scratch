# Day 14: Looped Transformers From Scratch

## For Humans

From-scratch **Looped Transformer** trained on `TinyStories` (Tesla T4) plus a live **NVIDIA L4** study of `ByteDance/Ouro-1.4B-Thinking` on `BIG-Bench Hard`—showing how reusing layers buys depth without more weights, and how vertical loops unlock horizontal Chain-of-Thought.

### Core Intuition
```text
Standard (4 stored blocks -> 4 layers deep):  input -> [B1] -> [B2] -> [B3] -> [B4] -> next word
Looped   (4 stored blocks -> 10 layers deep): input -> [Pre] -> ([A] -> [B]) x4 (+x0) -> [Coda] -> next word
```
- **Input injection (`x0`):** Re-injecting the prelude state on every loop prevents drift like a photocopy of a photocopy—dropping `TinyStories` perplexity from `116.20` (Standard) → `105.28` (No injection) → **`96.83`** (`+x0`).
- **Loops + CoT are partners:** On `Ouro-1.4B-Thinking`, scaling loops `k = 1 → 2 → 4` more than doubled CoT accuracy (**`23.3% → 36.7% → 50.0%`**) with the exact same `1.4B` weights, while revealing why adaptive early exit is needed (`3.65×` latency bill when looping on filler words).

![Loops Unlock CoT](images/exp2_cot_loops.png)

![Shorter CoT vs Higher Latency](images/exp2_speed_vs_cot.png)

![Vertical Loops + Horizontal CoT](images/exp2_loops_plus_cot.png)

> Interactive reports: open [`exp1_results.html`](exp1_results.html) or [`exp2_results.html`](exp2_results.html) in any browser.

### Headline GPU Results

| Experiment | Model / Setting | Key Metric | Takeaway |
| :--- | :--- | :---: | :--- |
| **Exp 1 (`TinyStories`, T4)** | Standard `4` layers (`3.15M`) | `116.20` Val PPL | Baseline depth `4` (`83.1s`) |
| **Exp 1 (`TinyStories`, T4)** | **Looped `2×4` + `x0` (`3.28M`)** | **`96.83` Val PPL** | Depth `10` in same weight budget (`117.0s`) |
| **Exp 2 (`BBH`, L4, 30 Qs)** | `Ouro-1.4B` `k=1` CoT ON | `23.3%` (`385s`) | Too shallow; rambled to `384`-tok cap (`29/30`) |
| **Exp 2 (`BBH`, L4, 30 Qs)** | **`Ouro-1.4B` `k=4` CoT ON** | **`50.0%`** (`1,405s`) | **`2.15×`** accuracy lift; `73.3%` on Boolean |

---

## For Agents

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)** for exact hardware prerequisites, install commands, local tests, GPU scripts, and file layout.
