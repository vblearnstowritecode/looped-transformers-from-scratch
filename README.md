# Day 14: Looped Transformers From Scratch

A **Looped Transformer** reuses the *same* small block of layers multiple times per token—buying deeper thinking without buying more weights.

```text
Standard Transformer (4 stored blocks -> 4 layers deep)
  input -> [B1] -> [B2] -> [B3] -> [B4] -> next word

Looped Transformer (4 stored blocks -> 10 layers deep)
                         +--------------------+
                         v                    | (x4 loops, + x0 anchor)
  input -> [Prelude] -> [Block A] -> [Block B]+ -> [Coda] -> next word
```

## Why This Matters

- **The trade-off:** You trade extra compute time for much smaller weight memory. Reusing `2` layers `4` times gives `10` layers of depth inside a `4`-layer weight budget.
- **Input injection (`x0`):** Plain looping drifts like a photocopy of a photocopy. Re-injecting the original prelude state `x0` on every loop keeps the draft anchored.
- **Multi-loop training:** If you only grade the final loop (`k = 4`), running `k = 2` or `k = 6` at test time breaks. Production LoopLMs (like `Ouro-1.4B`) fix this by grading *every* loop during training.

## Experiment 1 Results — Real `TinyStories` (Colab Tesla T4)

All three models share the same `~3.15M–3.28M` Transformer core weight budget (`d_model=256`, `4` heads, `1.5M` real `TinyStories` tokens, `400` steps). Lower validation perplexity (PPL) is better.

| Model | Core Params | Effective Depth | Val PPL | Train Time |
| :--- | ---: | ---: | ---: | ---: |
| **Standard (`4` layers)** | `3,148,032` | `4` | `116.20` | `83.1s` |
| **Looped NO Injection (`2×4`)** | `3,148,032` | `10` | `105.28` | `113.8s` |
| **Looped + `x0` Injection (`2×4`)** | `3,279,104` | `10` | **`96.83`** | `117.0s` |

### Test-Time Loop Scaling (Trained Only at `k = 4`)

| Test Loops (`k`) | Effective Depth | Val Loss | Val PPL |
| ---: | ---: | ---: | ---: |
| `k = 2` | `6` | `7.655` | `2,111.59` |
| `k = 3` | `8` | `5.160` | `174.22` |
| **`k = 4` (trained)** | **`10`** | **`4.573`** | **`96.83`** |
| `k = 5` | `12` | `4.976` | `144.96` |
| `k = 6` | `14` | `5.930` | `376.20` |

## Try It

```bash
# 1. Verify shapes, weight savings, dynamic looping, and gradients locally (5/5 tests)
python test_model.py

# 2. Reproduce the 3-way TinyStories GPU race + test-time loop sweep
python train_exp1.py
```

Visual report: open `exp1_results.html` in any browser.
