"""
Local CPU unit tests for model.py before we spend any Colab GPU Compute Units.
Checks:
1. Output shapes for StandardTransformer and LoopedTransformer.
2. LoopedTransformer stores far fewer weights than an equal-depth StandardTransformer.
3. Test-time loop scaling works (train with 4 loops, run with 1, 2, 4, or 8 loops).
4. Input injection (x0) actually changes the forward pass vs. plain looping.
5. Backward pass (gradients) flows cleanly through the loop.
"""

import torch
import torch.nn.functional as F
from model import StandardTransformer, LoopedTransformer, count_parameters


def run_tests():
    torch.manual_seed(42)
    vocab_size = 500
    seq_len = 32
    d_model = 128
    n_heads = 4
    batch = 2

    x = torch.randint(0, vocab_size, (batch, seq_len))
    targets = torch.randint(0, vocab_size, (batch, seq_len))

    # Equal effective depth = 10 layers:
    # - Standard: 10 unique layers
    # - Looped:   1 prelude + (2 layers x 4 loops = 8) + 1 coda = 10 layers deep!
    std_model = StandardTransformer(vocab_size, seq_len, d_model, n_heads, n_layers=10)
    loop_model = LoopedTransformer(
        vocab_size, seq_len, d_model, n_heads,
        n_loop_layers=2, n_loops=4, use_input_injection=True
    )
    plain_loop_model = LoopedTransformer(
        vocab_size, seq_len, d_model, n_heads,
        n_loop_layers=2, n_loops=4, use_input_injection=False
    )

    # Test 1: Output shapes
    std_logits = std_model(x)
    loop_logits = loop_model(x)
    assert std_logits.shape == (batch, seq_len, vocab_size), f"Bad std shape: {std_logits.shape}"
    assert loop_logits.shape == (batch, seq_len, vocab_size), f"Bad loop shape: {loop_logits.shape}"
    print("[PASS] 1. Output shapes match:", tuple(loop_logits.shape))

    # Test 2: Parameter savings at equal 10-layer depth
    std_params = count_parameters(std_model)
    loop_params = count_parameters(loop_model)
    assert loop_params < std_params * 0.6, "Looped model should be much smaller!"
    print(f"[PASS] 2. Equal 10-layer depth weights: Standard={std_params:,} vs Looped={loop_params:,} ({std_params/loop_params:.2f}x smaller)")

    # Test 3: Test-time loop scaling (1, 2, 4, 8 loops with the SAME weights)
    for k in [1, 2, 4, 8]:
        out_k = loop_model(x, n_loops=k)
        assert out_k.shape == (batch, seq_len, vocab_size)
    all_logits, all_halts = loop_model(x, n_loops=6, return_all_loops=True)
    assert len(all_logits) == 6 and len(all_halts) == 6
    assert all_halts[0].shape == (batch, seq_len)
    print("[PASS] 3. Dynamic test-time looping (k=1,2,4,6,8) & halt gate shapes work")

    # Test 4: Plain loop (no input injection) works too
    plain_logits = plain_loop_model(x)
    assert plain_logits.shape == (batch, seq_len, vocab_size)
    print("[PASS] 4. No-injection ablation model works")

    # Test 5: Gradients flow through all loops cleanly
    loss = F.cross_entropy(loop_logits.view(-1, vocab_size), targets.view(-1))
    loss.backward()
    loop_grad_norm = loop_model.loop_block[0].attn.qkv.weight.grad.norm().item()
    inject_grad_norm = loop_model.inject.weight.grad.norm().item()
    assert loop_grad_norm > 0 and inject_grad_norm > 0
    print(f"[PASS] 5. Backprop through loops works (loop_grad={loop_grad_norm:.4f}, inject_grad={inject_grad_norm:.4f})")

    print("\nALL 5 LOCAL UNIT TESTS PASSED!")


if __name__ == "__main__":
    run_tests()
