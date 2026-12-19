"""
Day 14 — GPU Experiment 2: Real Pretrained Looped LLM (ByteDance/Ouro-1.4B-Thinking)
on BIG-Bench Hard (BBH): Loops (1 vs 2 vs 4) x CoT (OFF vs ON)

Tests 3 hypotheses on 40 real BBH problems (20 boolean_expressions + 20 tracking_shuffled_objects):
  1. Silent Loop Scaling (CoT OFF): Does k = 1 -> 2 -> 4 boost accuracy with zero CoT tokens?
  2. Vertical Loops vs. Horizontal CoT: Does k=4 (CoT OFF) beat k=1 (CoT ON)?
  3. How Looping Impacts CoT (CoT ON): Does k = 1 -> 2 -> 4 improve accuracy, shorten CoT, or both?
"""

import argparse
import json
import re
import sys
import time
import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "ByteDance/Ouro-1.4B-Thinking"
LOOP_COUNTS = [1, 2, 4]
N_PER_TASK_NOCOT = 15  # 30 real BBH problems (15 Boolean + 15 Shuffled Objects)
N_PER_TASK_COT = 15    # Same exact 30 real BBH problems for CoT-ON (apples-to-apples!)


def load_bbh_tasks(n_per_task=N_PER_TASK_NOCOT):
    tasks = [
        ("boolean_expressions", "bool"),
        ("tracking_shuffled_objects_three_objects", "mc"),
    ]
    problems = []
    for task_name, kind in tasks:
        ds = None
        for repo in ["lukaemon/bbh", "maveriq/bigbenchhard"]:
            try:
                ds = load_dataset(repo, task_name, split="test")
                print(f"Loaded {repo} / {task_name} ({len(ds)} rows)", flush=True)
                break
            except Exception as e:
                print(f"  fallback ({repo}): {e}", flush=True)
        assert ds is not None, f"Could not load BBH task {task_name}"
        for i in range(min(n_per_task, len(ds))):
            row = ds[i]
            problems.append({
                "id": f"{task_name[:4]}_{i}",
                "task": task_name,
                "kind": kind,
                "input": row["input"],
                "target": row["target"].strip(),
            })
    return problems


def build_prompt(tokenizer, problem, cot_on: bool) -> str:
    if problem["kind"] == "bool":
        fmt = "End your response with the exact format: Final Answer: True or Final Answer: False."
    else:
        fmt = "End your response with the exact format: Final Answer: (A), Final Answer: (B), or Final Answer: (C)."

    user_msg = f"{problem['input']}\n\n{fmt}"
    messages = [{"role": "user", "content": user_msg}]

    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        base = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        base = f"User: {user_msg}\nAssistant:"

    if cot_on:
        # Let the model think freely inside <think>...</think>
        if "<think>" not in base[-20:]:
            return base + "<think>\n"
        return base
    else:
        # Force CoT OFF by closing the <think> block immediately!
        if "<think>" in base[-20:]:
            return base + "\n</think>\nFinal Answer:"
        return base + "<think>\n</think>\nFinal Answer:"


def extract_answer(text: str, kind: str) -> str:
    # Prefer text after </think> if present
    after_think = text.split("</think>")[-1] if "</think>" in text else text

    if kind == "bool":
        # Check explicit "Final Answer: True/False" first
        m = re.findall(r"Final Answer:\s*(True|False)", after_think, flags=re.IGNORECASE)
        if m:
            return m[-1].capitalize()
        m = re.findall(r"\b(True|False)\b", after_think, flags=re.IGNORECASE)
        if m:
            return m[-1].capitalize()
        return ""
    else:
        # Multiple choice (A), (B), (C)
        m = re.findall(r"Final Answer:\s*\(?([ABC])\)?", after_think, flags=re.IGNORECASE)
        if m:
            return f"({m[-1].upper()})"
        m = re.findall(r"\(([ABC])\)", after_think, flags=re.IGNORECASE)
        if m:
            return f"({m[-1].upper()})"
        m = re.findall(r"\b([ABC])\b", after_think)
        if m:
            return f"({m[-1].upper()})"
        return ""


@torch.no_grad()
def evaluate_config(model, tokenizer, problems, cot_on: bool):
    correct = 0
    by_task = {"boolean_expressions": [0, 0], "tracking_shuffled_objects_three_objects": [0, 0]}
    total_new_tokens = 0
    t0 = time.time()
    samples = []

    max_new = 384 if cot_on else 12
    finished_think = 0

    for idx, p in enumerate(problems):
        prompt = build_prompt(tokenizer, p, cot_on=cot_on)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        in_len = inputs["input_ids"].shape[1]

        out = model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen_ids = out[0][in_len:]
        n_toks = len(gen_ids)
        total_new_tokens += n_toks
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        if "</think>" in gen_text:
            finished_think += 1

        pred = extract_answer(gen_text, p["kind"])
        is_right = (pred == p["target"])
        if is_right:
            correct += 1
            by_task[p["task"]][0] += 1
        by_task[p["task"]][1] += 1

        if cot_on:
            status = "OK" if is_right else "X "
            print(f"    [{idx+1:2d}/{len(problems)}] {p['id']} {status} | target={p['target']} pred={pred or '?'} | toks={n_toks}", flush=True)

        if idx in (0, len(problems) // 2):  # save 1 bool + 1 tracking sample for inspection
            samples.append({
                "id": p["id"],
                "target": p["target"],
                "pred": pred,
                "correct": is_right,
                "tokens": n_toks,
                "snippet": gen_text[:300].replace("\n", " "),
            })

    elapsed = time.time() - t0
    return {
        "acc": 100.0 * correct / len(problems),
        "correct": correct,
        "total": len(problems),
        "bool_acc": 100.0 * by_task["boolean_expressions"][0] / by_task["boolean_expressions"][1],
        "track_acc": 100.0 * by_task["tracking_shuffled_objects_three_objects"][0] / by_task["tracking_shuffled_objects_three_objects"][1],
        "avg_tokens": total_new_tokens / len(problems),
        "finished_think_pct": 100.0 * finished_think / len(problems),
        "time_s": elapsed,
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, nargs="+", default=LOOP_COUNTS)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    # T4 (Turing) runs native fp16 much faster than emulated bf16
    dtype = torch.float16 if "T4" in gpu_name else torch.bfloat16
    print(f"Device: {device} ({gpu_name}) | dtype: {dtype}", flush=True)

    problems_nocot = load_bbh_tasks(N_PER_TASK_NOCOT)
    problems_cot = [p for p in problems_nocot if p["task"] == "boolean_expressions"][:N_PER_TASK_COT] + \
                   [p for p in problems_nocot if p["task"] != "boolean_expressions"][:N_PER_TASK_COT]
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    all_results = []

    for k in args.k:
        print(f"\n================ Loading {MODEL_ID} with total_ut_steps = {k} ================", flush=True)
        config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
        config.total_ut_steps = k
        config.early_exit_threshold = 1.0  # force exact k loops
        if not hasattr(config, "pad_token_id"):
            config.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            config=config,
            trust_remote_code=True,
            torch_dtype=dtype,
            device_map="auto",
        )
        # Allow UniversalTransformerCache to set self.key_cache / self.value_cache cleanly on transformers 4.55.0
        ouro_mod = sys.modules.get(model.__class__.__module__)
        if ouro_mod is not None and hasattr(ouro_mod, "UniversalTransformerCache"):
            UTC = ouro_mod.UniversalTransformerCache
            UTC.key_cache = property(lambda self: self.__dict__.get("_kc", []), lambda self, v: self.__dict__.__setitem__("_kc", v))
            UTC.value_cache = property(lambda self: self.__dict__.get("_vc", []), lambda self, v: self.__dict__.__setitem__("_vc", v))
        model.eval()

        for cot_on in [False, True]:
            mode = "CoT ON " if cot_on else "CoT OFF"
            subset = problems_cot if cot_on else problems_nocot
            res = evaluate_config(model, tokenizer, subset, cot_on=cot_on)
            res["loops"] = k
            res["cot"] = cot_on
            all_results.append(res)
            print(
                f"  [k={k} | {mode}] Overall={res['acc']:5.1f}% ({res['correct']:2d}/{res['total']}) "
                f"| Bool={res['bool_acc']:5.1f}% | Track={res['track_acc']:5.1f}% "
                f"| AvgTok={res['avg_tokens']:5.1f} | {res['time_s']:5.1f}s",
                flush=True,
            )

        del model
        torch.cuda.empty_cache()

    print("\n" + "=" * 86)
    print("EXPERIMENT 2 SUMMARY — ByteDance/Ouro-1.4B-Thinking on BIG-Bench Hard (40 problems)")
    print("=" * 86)
    print(f"{'Loops':>5} | {'Mode':<7} | {'Overall':>8} | {'Boolean':>8} | {'Shuffled':>8} | {'Avg Toks':>8} | {'Time':>6}")
    print("-" * 86)
    for r in all_results:
        mode = "CoT ON" if r["cot"] else "CoT OFF"
        print(
            f"{r['loops']:>5} | {mode:<7} | {r['acc']:>7.1f}% | {r['bool_acc']:>7.1f}% | "
            f"{r['track_acc']:>7.1f}% | {r['avg_tokens']:>8.1f} | {r['time_s']:>5.1f}s"
        )

    print("\nJSON_RESULTS_START")
    print(json.dumps(all_results))
    print("JSON_RESULTS_END")


if __name__ == "__main__":
    main()
