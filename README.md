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

# 3. Reproduce Experiment 2 (Ouro-1.4B-Thinking on BBH across k = 1, 2, 4 x CoT OFF/ON)
python eval_exp2.py
```

---

## Experiment 2 — Pretrained Looped LLM (`ByteDance/Ouro-1.4B-Thinking`) + CoT on `BIG-Bench Hard`

To test how vertical looping interacts with horizontal **Chain-of-Thought (CoT)** on a real multi-loop-trained model, we ran **`ByteDance/Ouro-1.4B-Thinking`** on **`30` real `BBH` problems** (`15` `boolean_expressions` + `15` `tracking_shuffled_objects_three_objects`) on an NVIDIA L4 GPU across `k = 1, 2, 4` loops (`max_new_tokens = 384`, greedy decoding):

| Loops (`k`) | Mode | Overall (30) | Boolean (15) | Shuffled (15) | Avg Tokens | L4 Time |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `k = 1` | CoT OFF | `53.3%` | `60.0%` | `46.7%` | `9.2` | `15.0s` |
| `k = 1` | CoT ON | `23.3%` | `20.0%` | `26.7%` | `383.9` | `384.7s` |
| `k = 2` | CoT OFF | `53.3%` | `73.3%` | `33.3%` | `8.5` | `18.8s` |
| `k = 2` | CoT ON | `36.7%` | `73.3%` | `0.0%` | `345.6` | `675.2s` |
| `k = 4` | CoT OFF | `43.3%*` | `53.3%*` | `33.3%` | `8.8` | `37.0s` |
| **`k = 4`** | **CoT ON** | **`50.0%`** | **`73.3%`** | **`26.7%`** | **`359.2`** | **`1,404.8s`** |

*\*Note on `k = 4 | CoT OFF`: when `<think>` was forced closed, the model sometimes answered `"False. The expression not (True)..."` and our simple last-match regex grabbed `"True"` from the explanation snippet.*

### Key Takeaways

1. **Vertical loops unlocked horizontal CoT (`23.3% → 36.7% → 50.0%`):** At `k = 1`, each CoT token was too shallow and rambled to the `384`-token cap on `29/30` problems. Adding loops more than doubled CoT accuracy using the exact same `1.4B` weights.
2. **Shorter CoT vs. `3.65×` latency bill:** On `bool_0`, CoT shrank from `384` tokens (`k = 1`, wrong) → `232` (`k = 2`) → `197` tokens (`k = 4`, right). Yet running `4` loops on *every* filler word still made total L4 latency jump `3.65×` (`385s → 1,405s`)—proving why adaptive early exit matters in production.
3. **Loops + CoT are partners:** Vertical loops sharpen each reasoning step; horizontal CoT provides the external scratchpad for multi-step tracking.

![Loops Unlock CoT](images/exp2_cot_loops.png)
![Shorter CoT vs Higher Latency](images/exp2_speed_vs_cot.png)
![Vertical Loops + Horizontal CoT](images/exp2_loops_plus_cot.png)

Visual HTML reports: open `exp1_results.html` or `exp2_results.html` in any browser.
