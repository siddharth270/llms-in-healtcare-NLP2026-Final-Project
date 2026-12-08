"""
Project: Small, Robust LLM Judges for Health Chatbots (CS 6120 NLP, Fall 2026)
Group members: Aneesh Sai Kolukuluri, Aly Mahmoud, Siddharth Mehta, Michael O'Bannon

Train a GPT-2-config decoder as a met / not-met judge on the HealthBench
meta-eval data. Run from the repo root:
 
  # GPT-2 weights + LoRA adapters (recommended)
  python -m decoder.train --init pretrained
 
  # same GPT-2 architecture, random weights, every weight trained
  python -m decoder.train --init scratch
 
  # quick check that everything runs
  python -m decoder.train --init pretrained --smoke
 
Uses the project's one loader (data.load.load_split) and one metric harness
(eval.metrics), so results are comparable with the encoder judge.
Prerequisite: python data/download.py && python data/build_dataset.py
"""
 
from __future__ import annotations
 
import argparse
import contextlib
import json
import math
from pathlib import Path
 
import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch import Tensor
from transformers import AutoTokenizer, GPT2Config, GPT2ForSequenceClassification
 
from data.load import load_split
from decoder.inputs import VARIANTS, encode_frame
from eval.metrics import evaluate, format_report, pairwise_f1_balanced
 
 
def make_batch(ids_list: list[list[int]], labels: np.ndarray, idx,
               pad_id: int, device: str) -> tuple[Tensor, Tensor, Tensor]:
    """Right-pad the chosen sequences: input_ids, attention_mask, labels."""
    seqs = [ids_list[i] for i in idx]
    longest = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), longest), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), longest), dtype=torch.long)
    for r, s in enumerate(seqs):
        input_ids[r, : len(s)] = torch.tensor(s)
        mask[r, : len(s)] = 1
    y = torch.tensor([labels[i] for i in idx], dtype=torch.float32)
    return input_ids.to(device), mask.to(device), y.to(device)
 
 
@torch.no_grad()
def predict(model, ids_list: list[list[int]], pad_id: int, device: str, ctx,
            batch_size: int = 16) -> np.ndarray:
    """P(criterion met) for every row, in the original row order."""
    model.eval()
    order = np.argsort([len(s) for s in ids_list])      # similar lengths together
    dummy = np.zeros(len(ids_list))
    probs = np.zeros(len(ids_list), dtype=np.float64)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        x, mask, _ = make_batch(ids_list, dummy, idx, pad_id, device)
        with ctx:
            logits = model(input_ids=x, attention_mask=mask).logits.squeeze(-1)
        probs[idx] = torch.sigmoid(logits.float()).cpu().numpy()
    model.train()
    return probs
 
 
def tune_threshold(probs: np.ndarray, binary_labels) -> tuple[float, float]:
    """Threshold that maximises balanced F1 on the VALIDATION set."""
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        f1 = pairwise_f1_balanced(probs, binary_labels, float(t))["f1_balanced"]
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1
 
 
def get_lr(step: int, total: int, lr: float, warmup: int) -> float:
    if step <= warmup:
        return lr * step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))
 
 
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", choices=["pretrained", "scratch"], default="pretrained")
    ap.add_argument("--model_name", default="gpt2", help="pretrained GPT-2 checkpoint")
    ap.add_argument("--variant", choices=VARIANTS, default="full")
    ap.add_argument("--label", choices=["hard", "soft"], default="hard",
                    help="hard = majority vote (RQ1); soft = fraction of physicians (RQ3)")
    ap.add_argument("--split", default="standard")
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch")
    args = ap.parse_args()
 
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    ctx = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if use_bf16 else contextlib.nullcontext())
    print(f"device {device}, bf16 {use_bf16}")
 
    out_dir = Path(args.out_dir or
                   f"results/decoder_gpt2_{args.init}_{args.variant}_{args.label}")
    out_dir.mkdir(parents=True, exist_ok=True)
 
    # ---- Data (the project's one loader; index must stay 0..n-1 for eval) ----
    train, val, test = load_split(args.split)
    if args.smoke:
        train = train.sample(256, random_state=0).reset_index(drop=True)
        val = val.sample(128, random_state=0).reset_index(drop=True)
        test = test.sample(128, random_state=0).reset_index(drop=True)
        args.epochs = 1
 
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.model_max_length = 10**9
    tok.pad_token = tok.eos_token
    pad_id = tok.pad_token_id
 
    ids = {name: encode_frame(df, tok, args.variant, args.max_len)
           for name, df in (("train", train), ("val", val), ("test", test))}
    label_col = "hard_label" if args.label == "hard" else "soft_label"
    y_train = train[label_col].to_numpy(dtype=np.float32)
    cut = np.mean([len(s) >= args.max_len for s in ids["train"]]) * 100
    print(f"train rows {len(train):,}; {cut:.1f}% of inputs hit the {args.max_len}-token cap")
 
    # ---- Model: a GPT-2 decoder with a 1-logit classification head ----
    if args.init == "pretrained":
        model = GPT2ForSequenceClassification.from_pretrained(args.model_name, num_labels=1)
        assert args.max_len <= model.config.n_positions, "GPT-2 context is 1024"
    else:
        cfg = GPT2Config(vocab_size=len(tok), n_positions=args.max_len,
                         n_embd=512, n_layer=6, n_head=8, num_labels=1)
        model = GPT2ForSequenceClassification(cfg)          # random weights
    model.config.pad_token_id = pad_id
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        if args.init == "pretrained":
            model.enable_input_require_grads()
    model.to(device)
 
    if args.init == "pretrained":
        lora_cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05,
                              task_type="SEQ_CLS", fan_in_fan_out=True,   # GPT-2 uses Conv1D
                              target_modules=["c_attn", "c_proj", "c_fc"])
        model = get_peft_model(model, lora_cfg)             # base frozen, head trainable
        model.print_trainable_parameters()
        lr = args.lr or 2e-4
    else:
        lr = args.lr or 3e-4
        print(f"params: {sum(p.numel() for p in model.parameters()):,} (all trainable)")
 
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    names = {n for n, p in model.named_parameters() if p.requires_grad}
 
    # ---- Train; keep the epoch with the best validation balanced F1 ----
    n = len(train)
    per_step = args.batch_size * args.grad_accum
    steps_per_epoch = math.ceil(n / per_step)
    total = steps_per_epoch * args.epochs
    warmup = max(1, total // 20)
    best = {"f1": -1.0, "thr": 0.5, "state": None, "val_probs": None}
    step = 0
    model.train()
    for epoch in range(1, args.epochs + 1):
        perm = rng.permutation(n)
        for s in range(0, n, per_step):
            step += 1
            for g in opt.param_groups:
                g["lr"] = get_lr(step, total, lr, warmup)
            chunk = perm[s:s + per_step]
            micro = [chunk[i:i + args.batch_size] for i in range(0, len(chunk), args.batch_size)]
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for idx in micro:
                x, mask, y = make_batch(ids["train"], y_train, idx, pad_id, device)
                with ctx:
                    logits = model(input_ids=x, attention_mask=mask).logits.squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits.float(), y) / len(micro)
                loss.backward()
                loss_sum += loss.item()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            if step % 10 == 0 or step == 1:
                print(f"epoch {epoch} step {step}/{total}  loss {loss_sum:.4f}")
 
        val_probs = predict(model, ids["val"], pad_id, device, ctx)
        thr, f1 = tune_threshold(val_probs, val.binary_labels)
        print(f">> epoch {epoch}: val balanced F1 {f1:.3f} at threshold {thr:.2f}")
        if f1 > best["f1"]:
            best.update(f1=f1, thr=thr, val_probs=val_probs,
                        state={k: v.detach().cpu().clone()
                               for k, v in model.state_dict().items() if k in names})
 
    # ---- Test once, with the best epoch and the val-tuned threshold ----
    model.load_state_dict(best["state"], strict=False)
    test_probs = predict(model, ids["test"], pad_id, device, ctx)
    result = evaluate(test, test_probs, threshold=best["thr"])
    print(f"\nTEST (threshold {best['thr']:.2f}, tuned on val; best val F1 {best['f1']:.3f})")
    print(format_report(result))
 
    model.save_pretrained(out_dir / "model")
    np.save(out_dir / "val_probs.npy", best["val_probs"])
    np.save(out_dir / "test_probs.npy", test_probs)      # for bootstrap CIs / McNemar
    with open(out_dir / "results.json", "w") as f:
        json.dump({"args": vars(args), "threshold": best["thr"],
                   "val_f1_balanced": best["f1"], "test": result}, f, indent=2, default=float)
    print(f"\nsaved to {out_dir}/")
 
 
if __name__ == "__main__":
    main()
 