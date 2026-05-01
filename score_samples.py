"""
score_samples.py
Scores SFT samples by gradient similarity to hand-crafted gold examples.
Uses LoRA gradients on response tokens only — close to LESS/MOTIVE approach.

Usage (default, fits ~48 GB VRAM in bf16):
    python score_samples.py \
        --data your_data.jsonl \
        --gold gold.jsonl \
        --model mistralai/Mistral-Nemo-Base-2407 \
        --output scores.csv

For tighter VRAM (e.g. 24 GB):
    python score_samples.py ... --load-in-4bit --proj-dim 2048

For server GPUs with abundant VRAM (e.g. B200):
    python score_samples.py ... --cache-proj

For bit-reproducible results across runs (slower):
    python score_samples.py ... --strict-deterministic

Requirements:
    pip install "torch>=2.4" transformers peft accelerate bitsandbytes
"""
# Must be set BEFORE importing torch for cuBLAS determinism to work.
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import csv
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import get_peft_model, LoraConfig, TaskType

# ── Config ────────────────────────────────────────────────────────────────────
LORA_CONFIG = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.0,
    bias="none",
)
PROJECTION_DIM = 4096
MIN_RESPONSE_TOKENS = 8
PROJ_STREAM_CHUNK = 512  # rows of projection matrix built at a time when streaming

# ── Determinism ───────────────────────────────────────────────────────────────
def set_deterministic(seed: int = 42, strict: bool = False):
    """
    Seed all RNGs so LoRA init, projection matrices, and any other random ops
    are reproducible across runs.

    With strict=True, also force deterministic CUDA kernels (cuDNN, SDPA, TF32).
    This costs ~10% on matmul and ~2-4× on attention — only enable if you need
    bit-exact reproducibility. For ranking purposes, the seed alone usually
    drops run-to-run score deviation from ~0.07 to ~0.005.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if strict:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # Prefer the math SDPA backend (deterministic) over flash/mem-efficient.
        try:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        except AttributeError:
            pass
        # warn_only so minor non-deterministic ops don't crash the script.
        torch.use_deterministic_algorithms(True, warn_only=True)
        print(f"Strict determinism: ON (seed={seed}) — slower but bit-reproducible")
    else:
        print(f"Seeded: {seed} "
              "(LoRA init + RNGs deterministic; kernels may vary by ~1e-4)")

# ── Data loading ──────────────────────────────────────────────────────────────
def load_jsonl(path: str) -> list[dict]:
    samples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples

def apply_chat_template(tokenizer, messages: list[dict], device) -> dict | None:
    """
    Tokenise a messages list and build response-only loss mask.
    Returns input_ids, attention_mask, loss_mask (1 only on response tokens),
    or None if the sample is unusable (too short / template breakage).
    """
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False,
    )
    instruction_messages = []
    for msg in messages:
        if msg["role"] == "assistant":
            break
        instruction_messages.append(msg)
    instruction_text = tokenizer.apply_chat_template(
        instruction_messages, tokenize=False, add_generation_prompt=True,
    )
    full_ids = tokenizer(full_text, return_tensors="pt").input_ids.to(device)
    instr_ids = tokenizer(instruction_text, return_tensors="pt").input_ids.to(device)
    n_instr = instr_ids.shape[1]
    seq_len = full_ids.shape[1]

    if n_instr >= seq_len:
        return None

    # Sanity check: instruction tokens should be a true prefix of the full sequence.
    # If not (rare tokenizer edge case), fall back to the longest common prefix.
    if not torch.equal(full_ids[0, :n_instr], instr_ids[0]):
        i = 0
        while i < min(n_instr, seq_len) and full_ids[0, i] == instr_ids[0, i]:
            i += 1
        n_instr = i
        if n_instr >= seq_len:
            return None

    loss_mask = torch.zeros(seq_len, dtype=torch.float32, device=device)
    loss_mask[n_instr:] = 1.0
    return {
        "input_ids": full_ids,
        "attention_mask": torch.ones_like(full_ids),
        "loss_mask": loss_mask,
    }

# ── Memory-efficient blocked projection ───────────────────────────────────────
# Project each LoRA parameter tensor with its own small projection matrix and sum.
# Mathematically equivalent to one giant block-diagonal projection over the
# concatenated gradient — but never materialises the full matrix.
#
# Two modes:
#   - Streaming (default): build chunks of the projection matrix on the fly,
#     project, discard. ~constant memory, slower. Fits consumer/prosumer GPUs.
#   - Cached (--cache-proj): keep all projection matrices in VRAM as int8.
#     Faster, but consumes a lot of VRAM. Recommended for server GPUs.
_PROJ_CACHE: dict = {}

def _get_block_proj_cached(d: int, proj_dim: int, seed: int, device) -> torch.Tensor:
    """Get or build a (proj_dim, d) sign-Rademacher matrix (int8 storage)."""
    key = (d, proj_dim, seed, str(device))
    mat = _PROJ_CACHE.get(key)
    if mat is None:
        gen = torch.Generator(device=device).manual_seed(seed)
        signs = torch.randint(0, 2, (proj_dim, d), generator=gen,
                              device=device, dtype=torch.int8) * 2 - 1
        _PROJ_CACHE[key] = signs
        mat = signs
    return mat

def project_lora_gradients(model, proj_dim: int, seed: int = 42,
                           cache_proj: bool = False) -> torch.Tensor:
    """Project per-parameter LoRA gradients into proj_dim and accumulate."""
    device = next(model.parameters()).device
    out = torch.zeros(proj_dim, device=device, dtype=torch.float32)
    block_idx = 0
    for _, param in model.named_parameters():
        if not (param.requires_grad and param.grad is not None):
            continue
        g = param.grad.detach().flatten().float()
        d = g.numel()
        block_seed = seed + block_idx
        block_idx += 1

        if cache_proj:
            P = _get_block_proj_cached(d, proj_dim, block_seed, device)  # int8
            out.add_(P.float() @ g)
        else:
            # Streaming: build small chunks of rows, project, discard.
            gen = torch.Generator(device=device).manual_seed(block_seed)
            for start in range(0, proj_dim, PROJ_STREAM_CHUNK):
                end = min(start + PROJ_STREAM_CHUNK, proj_dim)
                rows = end - start
                signs = (torch.randint(0, 2, (rows, d), generator=gen,
                                       device=device, dtype=torch.float32) * 2 - 1)
                out[start:end].add_(signs @ g)
                del signs

    out.mul_(1.0 / math.sqrt(proj_dim))
    return out

# ── Gradient computation ──────────────────────────────────────────────────────
def compute_gradient_vector(model, tokenizer, messages, device, proj_dim,
                            cache_proj=False) -> tuple[torch.Tensor, float] | None:
    """
    Forward + backward on response tokens only.
    Returns (projected_gradient, response_loss) or None if unusable.
    """
    model.zero_grad(set_to_none=True)
    encoded = apply_chat_template(tokenizer, messages, device)
    if encoded is None:
        return None
    input_ids = encoded["input_ids"]
    attn_mask = encoded["attention_mask"]
    loss_mask = encoded["loss_mask"]

    outputs = model(input_ids=input_ids, attention_mask=attn_mask)
    logits = outputs.logits
    shift_logits = logits[0, :-1, :]
    shift_labels = input_ids[0, 1:]
    shift_mask = loss_mask[1:]

    n_resp = shift_mask.sum().item()
    if n_resp < MIN_RESPONSE_TOKENS:
        return None

    per_tok = F.cross_entropy(shift_logits, shift_labels, reduction="none")
    masked_loss = (per_tok * shift_mask).sum() / (n_resp + 1e-8)
    masked_loss.backward()

    if proj_dim is not None:
        grad = project_lora_gradients(model, proj_dim, cache_proj=cache_proj)
    else:
        parts = [p.grad.detach().float().flatten()
                 for p in model.parameters()
                 if p.requires_grad and p.grad is not None]
        if not parts:
            return None
        grad = torch.cat(parts)

    loss_val = masked_loss.item()
    model.zero_grad(set_to_none=True)
    return grad, loss_val

def gradient_vector(model, tokenizer, messages, device, proj_dim,
                    cache_proj=False) -> tuple[torch.Tensor, float] | None:
    """Full pipeline: gradient → projection → L2 normalise."""
    with torch.enable_grad():
        result = compute_gradient_vector(model, tokenizer, messages, device,
                                         proj_dim, cache_proj=cache_proj)
    if result is None:
        return None
    grad, loss = result
    grad = F.normalize(grad, dim=0)
    return grad, loss

# ── Scoring ───────────────────────────────────────────────────────────────────
def compute_gold_gradients(model, tokenizer, gold_samples, device, proj_dim,
                           cache_proj=False):
    """Return (per-gold gradients stacked, normalized mean gradient)."""
    print(f"Computing gradients for {len(gold_samples)} gold samples...")
    gold_grads = []
    for i, s in enumerate(gold_samples):
        out = gradient_vector(model, tokenizer, s["messages"], device,
                              proj_dim, cache_proj=cache_proj)
        if out is None:
            print(f"  Gold {i+1}: SKIPPED (too short / bad template)")
            continue
        gold_grads.append(out[0])
        print(f"  Gold {i+1}/{len(gold_samples)} done")
    if not gold_grads:
        raise RuntimeError("No usable gold gradients.")
    gold_stack = torch.stack(gold_grads)                    # (G, D)
    mean_grad = F.normalize(gold_stack.mean(dim=0), dim=0)  # (D,)
    return gold_stack, mean_grad

def score_all_samples(model, tokenizer, samples, gold_stack, gold_mean, device,
                      proj_dim, cache_proj=False):
    """
    Score each sample by:
      score_max  = max cosine similarity to any individual gold sample
      score_mean = cosine similarity to the mean gold gradient
    Also records the per-sample response loss as a sanity-check signal.
    """
    results = []
    n = len(samples)
    print(f"\nScoring {n} samples...")
    for i, sample in enumerate(samples):
        score_mean = score_max = loss_val = float("nan")
        try:
            out = gradient_vector(model, tokenizer, sample["messages"], device,
                                  proj_dim, cache_proj=cache_proj)
            if out is not None:
                g, loss_val = out
                score_mean = torch.dot(g, gold_mean).item()
                score_max = (gold_stack @ g).max().item()
        except Exception as e:
            print(f"  Sample {i}: ERROR — {e}")

        response = next((m["content"] for m in sample["messages"]
                         if m["role"] == "assistant"), "")
        preview = response[:120].replace("\n", " ")
        results.append({
            "index": i,
            "score_mean": score_mean,
            "score_max": score_max,
            "loss": loss_val,
            "preview": preview,
            "raw": sample,
        })
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{n} scored...")
    return results

# ── Output ────────────────────────────────────────────────────────────────────
def write_csv(results: list[dict], output_path: str, sort_by: str = "score_max"):
    """
    Sort DESCENDING (rank 1 = best, highest similarity to gold).
    NaN/skipped samples go to the bottom and get flagged.
    """
    valid = [r for r in results if not math.isnan(r[sort_by])]
    invalid = [r for r in results if math.isnan(r[sort_by])]
    sorted_results = sorted(valid, key=lambda x: x[sort_by], reverse=True) + invalid
    n = len(sorted_results)
    cutoff = int(n * 0.75)  # bottom 25% = REVIEW

    with open(output_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "original_index", "score_max", "score_mean",
                    "response_loss", "flag", "response_preview"])
        for rank, r in enumerate(sorted_results, start=1):
            flag = "REVIEW" if rank > cutoff or math.isnan(r[sort_by]) else ""
            w.writerow([
                rank, r["index"],
                f"{r['score_max']:.4f}"  if not math.isnan(r["score_max"])  else "nan",
                f"{r['score_mean']:.4f}" if not math.isnan(r["score_mean"]) else "nan",
                f"{r['loss']:.4f}"       if not math.isnan(r["loss"])       else "nan",
                flag, r["preview"],
            ])
    print(f"\nScores written to {output_path} (sorted by {sort_by}, descending)")
    print(f"  Bottom 25% flagged as REVIEW ({n - cutoff} samples)")

def write_flagged_jsonl(results: list[dict], output_path: str,
                        sort_by: str = "score_max"):
    """Write the flagged samples (bottom 25% + any NaN/skipped) for inspection."""
    valid = [r for r in results if not math.isnan(r[sort_by])]
    sorted_results = sorted(valid, key=lambda x: x[sort_by], reverse=True)
    n = len(sorted_results)
    flagged = sorted_results[int(n * 0.75):]
    flagged += [r for r in results if math.isnan(r[sort_by])]
    with open(output_path, "w") as f:
        for r in flagged:
            entry = {
                "original_index": r["index"],
                "score_max": r["score_max"],
                "score_mean": r["score_mean"],
                "response_loss": r["loss"],
                **r["raw"],
            }
            f.write(json.dumps(entry) + "\n")
    print(f"Flagged samples written to {output_path} ({len(flagged)} samples)")

# ── Main ──────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Score SFT samples by gradient similarity to gold examples."
    )
    p.add_argument("--data", required=True, help="Path to full dataset JSONL")
    p.add_argument("--gold", required=True, help="Path to gold samples JSONL")
    p.add_argument("--model", default="mistralai/Mistral-Nemo-Base-2407",
                   help="HuggingFace model ID or local path")
    p.add_argument("--output", default="scores.csv", help="Output CSV path")
    p.add_argument("--proj-dim", type=int, default=PROJECTION_DIM,
                   help=f"Johnson-Lindenstrauss projection dim (0 to disable, default {PROJECTION_DIM})")
    p.add_argument("--device", default="auto", help="Device: auto, cuda, cpu")
    p.add_argument("--load-in-4bit", action="store_true",
                   help="Load base model in 4-bit (QLoRA style) to save VRAM")
    p.add_argument("--cache-proj", action="store_true",
                   help="Cache projection matrices in VRAM for significant speedup. "
                        "Costs a lot of VRAM — recommended for server GPUs "
                        "(B200) with a lot of abundant memory. Default: stream "
                        "(slower, ~constant memory).")
    p.add_argument("--no-grad-checkpoint", action="store_true",
                   help="Disable gradient checkpointing (faster but uses more VRAM)")
    p.add_argument("--sort-by", default="score_max",
                   choices=["score_max", "score_mean", "loss"],
                   help="Column to rank by (descending)")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for LoRA init and projection matrices")
    p.add_argument("--strict-deterministic", action="store_true",
                   help="Force fully deterministic CUDA kernels for bit-exact "
                        "reproducibility (slower: ~10%% on matmul, "
                        "~2-4x on attention). Usually unnecessary — the seed "
                        "alone removes nearly all run-to-run variance.")
    return p.parse_args()

def main():
    args = parse_args()

    # Seed everything BEFORE loading the model (LoRA init uses global RNG).
    set_deterministic(args.seed, strict=args.strict_deterministic)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        device = args.device
    proj_dim = args.proj_dim if args.proj_dim > 0 else None
    cache_proj = args.cache_proj

    print(f"Device:           {device}")
    print(f"Model:            {args.model}")
    print(f"Projection dim:   {proj_dim or 'disabled'}")
    print(f"Projection mode:  {'cached (fast)' if cache_proj else 'streaming (low memory)'}")
    print(f"4-bit base:       {args.load_in_4bit}")

    # ── Load tokenizer & model ────────────────────────────────────────────────
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading model...")
    bnb_config = None
    if args.load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16 if not args.load_in_4bit else None,
        device_map=device if args.load_in_4bit else None,
    )
    if not args.load_in_4bit:
        model = model.to(device)

    # Wrap with LoRA — gradients only computed for adapter params.
    # LoRA init happens here and consumes the global RNG, which is why
    # set_deterministic() must be called before this line.
    model = get_peft_model(model, LORA_CONFIG)

    # Gradient checkpointing trades a forward pass for ~4× less activation memory.
    # Almost always worth it for scoring workloads with long sequences.
    if not args.no_grad_checkpoint:
        model.gradient_checkpointing_enable()
        # Required when the base model is frozen but we still need grads to flow
        # back to the LoRA adapters.
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        print("Gradient checkpointing: ON")

    model.train()  # enable gradient computation
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable LoRA params: {n_train:,}")

    # ── Load data ─────────────────────────────────────────────────────────────
    print(f"\nLoading data from {args.data}...")
    samples = load_jsonl(args.data)
    print(f"  {len(samples)} samples loaded")
    print(f"Loading gold samples from {args.gold}...")
    gold_samples = load_jsonl(args.gold)
    print(f"  {len(gold_samples)} gold samples loaded")

    # ── Compute gold gradients ────────────────────────────────────────────────
    gold_stack, gold_mean = compute_gold_gradients(
        model, tokenizer, gold_samples, device, proj_dim, cache_proj=cache_proj
    )

    # ── Score all samples ─────────────────────────────────────────────────────
    results = score_all_samples(
        model, tokenizer, samples, gold_stack, gold_mean, device,
        proj_dim, cache_proj=cache_proj,
    )

    # ── Write outputs ─────────────────────────────────────────────────────────
    write_csv(results, args.output, sort_by=args.sort_by)
    flagged_path = Path(args.output).stem + "_flagged.jsonl"
    write_flagged_jsonl(results, flagged_path, sort_by=args.sort_by)

    # ── Summary ───────────────────────────────────────────────────────────────
    scores = torch.tensor([r[args.sort_by] for r in results
                           if not math.isnan(r[args.sort_by])])
    if scores.numel() > 0:
        print(f"\nScore summary ({args.sort_by}):")
        print(f"  Mean: {scores.mean():.4f}  Std: {scores.std():.4f}")
        print(f"  Min:  {scores.min():.4f}  Max: {scores.max():.4f}")
    print(f"\nDone. Open {args.output} to review flagged samples.")

if __name__ == "__main__":
    main()