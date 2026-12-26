# Agent Replication Guide: `looped-transformers-from-scratch`

Exact instructions to verify the from-scratch `LoopedTransformer` locally and reproduce Experiment 1 (`TinyStories` on T4) and Experiment 2 (`ByteDance/Ouro-1.4B-Thinking` on `BIG-Bench Hard` on L4).

## Prerequisites & Hardware
- **Local unit tests:** Python 3.10+, PyTorch (CPU is sufficient).
- **Experiment 1 (`train_exp1.py`):** Any CUDA GPU with ≥8 GB VRAM (originally verified on Colab **NVIDIA Tesla T4**, ~`5.5 min` total for all 3 models + loop sweep).
- **Experiment 2 (`eval_exp2.py`):** NVIDIA GPU with ≥16–24 GB VRAM (originally verified on **NVIDIA L4**, ~`42 min` for all `6` configurations across `k = 1, 2, 4` × CoT OFF/ON).

## Environment Setup
```bash
pip install torch transformers datasets
```

## 1. Local Verification (CPU)
```bash
python test_model.py
```
Runs `5/5` tests verifying tensor shapes, parameter parity, dynamic test-time loop counts `k`, `x0` input injection, and gradient flow.

## 2. Experiment 1 — `TinyStories` 3-Way Race + Loop Sweep (CUDA)
```bash
python train_exp1.py
```
Trains Standard (`4` layers), Looped without `x0` (`2×4`), and Looped with `x0` (`2×4`) for `400` steps on `1.5M` `TinyStories` tokens (`d_model=256`, `4` heads), then sweeps test-time `k = 2, 3, 4, 5, 6`.

## 3. Experiment 2 — `Ouro-1.4B-Thinking` on `BBH` (CUDA)
```bash
# Full sweep (k = 1, 2, 4 x CoT OFF/ON across 30 BBH problems)
python eval_exp2.py

# Optional: run specific loop counts only
python eval_exp2.py --k 1 2 4
```

## Key File Map
- `model.py` — From-scratch `StandardTransformer` and `LoopedTransformer` (with optional `x0` injection).
- `test_model.py` — `5/5` local unit tests.
- `train_exp1.py` — Experiment 1 training and test-time loop sweep script.
- `eval_exp2.py` — Experiment 2 `Ouro-1.4B-Thinking` evaluator (`--k` CLI flag).
- `exp1_results.html`, `exp2_results.html`, `images/` — Interactive HTML reports and 3 PNG charts.
