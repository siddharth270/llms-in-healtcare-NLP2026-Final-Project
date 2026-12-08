"""
Fine-tuning a long context encoder as a met/not-met judge.

Project: Small, Robust LLM Judges for Health Chatbots (CS 6120 NLP, Fall 2026)
Group members: Aneesh Sai Kolukuluri, Aly Mahmoud, Siddharth Mehta, Michael O'Bannon

Usage: 
python -m encoder.train --target hard --variant full --seed 1
python -m encoder.train --target soft --variant full --seed 1

Output: checkpoints/encoder/<variant>_<target>_s<seed>/best/ and run.json

Arguments for prediction can be passed as: python -m encoder.train --target hard --variant full --seed 1 --predict

The first run is for the hard label target, the second for the soft label target.
The two runs are independent, and the best checkpoints are saved in separate directories.
The training loop is a standard PyTorch fine-tuning loop, with gradient accumulation and mixed precision.
The model is evaluated on the validation split after each epoch, and the best checkpoint is saved.
The training can be resumed from a checkpoint if interrupted, and the best checkpoint is saved in the "best" subdirectory of the run directory. 

Pipeline position: This script uses encoder/inputs.py and its output feeds the encoder/predict.py
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from data.load import load_split
from encoder.inputs import MAX_LEN, VARIANTS, encode_frame
from eval.metrics import pairwise_f1_balanced


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "encoder"      # test predictions and metrics, written by predict.py
THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]
EXIT_RESUME = 3   # run_gpu.sh resubmits on this code

# arguments that change the optimisation; resuming with different values would silently mix runs
RESUME_KEYS = ("model", "target", "variant", "max_len", "lr", "epochs", "batch_size",
               "grad_accum", "warmup", "neg_weight", "seed", "limit")


def parse_args(argv=None) -> argparse.Namespace:

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="answerdotai/ModernBERT-base")
    ap.add_argument("--target", choices=("hard", "soft"), default="hard")
    ap.add_argument("--variant", choices=VARIANTS, default="full")
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--neg-weight", type=float, default=1.0, help="loss weight on the not-met side; >1 counters the 87.5%% met imbalance")
    ap.add_argument("--grad-checkpointing", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="sample N train and N val rows, for a quick smoke test")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", choices=("cuda", "mps", "cpu"), default=None, help="override auto-detection")
    ap.add_argument("--save-every-min", type=float, default=20.0, help="resume checkpoint interval")
    ap.add_argument("--predict", action="store_true", help="score the test split once training finishes")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing resume checkpoint and start over")

    return ap.parse_args(argv)


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(device: torch.device) -> torch.dtype | None:
    """bf16 on Ampere or newer (A100/H100/L40), fp16 on V100/P100, None off CUDA.

    Checks compute capability rather than torch.cuda.is_bf16_supported(), which also
    returns True for slow emulated bf16 on a V100.
    """
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def check_gpu_supported(device: torch.device) -> None:
    """Fail with a clear message if this torch build has no kernels for the GPU.

    Recent CUDA 12.8+ wheels dropped Pascal (P100, sm_60), and CUDA 13 wheels dropped
    Volta (V100, sm_70). Without this check the first kernel launch dies with
    'no kernel image is available for execution on the device'.
    """
    if device.type != "cuda":
        return
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"sm_{major}{minor}"
    built = torch.cuda.get_arch_list()
    # a binary built for sm_X0 runs on sm_X<n>, e.g. sm_60 kernels on a P100
    if arch not in built and f"sm_{major}0" not in built:
        sys.exit(f"torch {torch.__version__} has no kernels for {torch.cuda.get_device_name(device)} "
                 f"({arch}); built for {built}. Reinstall torch from the cu126 index, "
                 "see scripts/setup_cluster.sh.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(ids: list[list[int]], order: list[int], size: int, pad_id: int):
    """Yield (row indices, input_ids, attention_mask), padded to the longest row in the batch."""

    for start in range(0, len(order), size):

        idx = order[start:start + size]

        width = max(len(ids[i]) for i in idx)

        input_ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)

        for row, i in enumerate(idx):

            input_ids[row, :len(ids[i])] = torch.tensor(ids[i])
            mask[row, :len(ids[i])] = 1

        yield idx, input_ids, mask



@torch.no_grad()
def predict_probs(model, ids, batch_size, pad_id, device, amp) -> np.ndarray:
    """P(met) per row, in the same order as ids."""

    model.eval()
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    probs = np.empty(len(ids))

    for idx, x, m in batches(ids, order, batch_size, pad_id):

        with amp():

            logits = model(input_ids=x.to(device), attention_mask=m.to(device)).logits.squeeze(-1)

        probs[idx] = torch.sigmoid(logits.float()).cpu().numpy()

    model.train()

    return probs


def best_threshold_f1(probs, binary_labels) -> tuple[float, float, float]:
    """(best threshold, F1 at it, F1 at 0.5) on val, scored against every physician."""
    scores = {t: pairwise_f1_balanced(probs, binary_labels, t)["f1_balanced"] for t in THRESHOLDS}
    best = max(scores, key=scores.get)

    return best, scores[best], scores[0.5]


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def preflight(model, train_ids, val_ids, args, pad_id, device, amp, scaler) -> float:
    """Run the worst-case train and eval batches before training starts.

    Out-of-memory then fails in the first minute rather than hours in. Returns an
    upper-bound estimate of seconds per epoch, from the time of a full-length batch.
    """
    # a synthetic full-length batch: the true worst case even when --limit drops the long rows
    vocab = model.config.vocab_size
    x = torch.randint(10, vocab, (args.batch_size, args.max_len))
    m = torch.ones_like(x)
    fake_val = torch.randint(10, vocab, (args.batch_size * 2, args.max_len)).tolist()

    model.train()
    try:
        times = []
        for _ in range(3):                      # first one warms up kernels
            sync(device)
            t = time.time()
            with amp():
                logits = model(input_ids=x.to(device), attention_mask=m.to(device)).logits.squeeze(-1)
            loss = binary_cross_entropy_with_logits(logits.float(), torch.ones_like(logits.float()))
            scaler.scale(loss).backward()
            sync(device)
            times.append(time.time() - t)
            model.zero_grad(set_to_none=True)
        predict_probs(model, fake_val, args.batch_size * 2, pad_id, device, amp)
    except torch.OutOfMemoryError:
        sys.exit(f"Out of memory on a {tuple(x.shape)} batch. Rerun with --grad-checkpointing, "
                 f"or halve --batch-size and double --grad-accum (now {args.batch_size} x {args.grad_accum}).")
    finally:
        model.zero_grad(set_to_none=True)

    per_batch = min(times[1:])
    tokens = sum(map(len, train_ids))
    est = tokens / (x.shape[0] * x.shape[1]) * per_batch
    peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else float("nan")
    print(f"preflight ok: batch {tuple(x.shape)} {per_batch:.2f}s fwd+bwd, peak {peak:.1f} GB, "
          f"<= {est / 60:.0f} min per epoch", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return est


def save_resume(path: Path, model, opt, sched, scaler, state: dict) -> None:
    """Write everything needed to continue, atomically: a kill mid-write keeps the old file."""
    tmp = path.with_suffix(".tmp")
    torch.save({
        **state,
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
        "scaler": scaler.state_dict(),
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
    }, tmp)
    os.replace(tmp, path)
    print(f"saved resume checkpoint: epoch {state['epoch']} batch {state['k']}", flush=True)


def load_resume(path: Path, model, opt, sched, scaler, args, device) -> dict:
    ck = torch.load(path, map_location=device, weights_only=False)
    saved = ck["args"]
    diff = {k: (saved.get(k), getattr(args, k)) for k in RESUME_KEYS if saved.get(k) != getattr(args, k)}
    if diff:
        sys.exit(f"{path} was saved with different settings {diff}. Use --fresh to start over, "
                 "or --out to write elsewhere.")
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    sched.load_state_dict(ck["sched"])
    scaler.load_state_dict(ck["scaler"])
    rng = ck["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"].cpu())
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
    print(f"resumed from epoch {ck['epoch']} batch {ck['k']} (step {ck['step']})", flush=True)
    return ck


def main(argv=None) -> None:
    args = parse_args(argv)
    out = args.out or ROOT / "checkpoints" / "encoder" / f"{args.variant}_{args.target}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    resume_path = out / "last.pt"
    stop_at = float(os.environ.get("JOB_STOP_AT", "inf"))

    if (out / "run.json").exists() and not args.fresh:
        print(f"{out}/run.json exists, training already finished.")
        if args.predict and not (RESULTS_DIR / f"preds_encoder_{out.name}.parquet").exists():
            from encoder.predict import run_predict
            run_predict(out, device_name=args.device)
        return

    set_seed(args.seed)
    device = pick_device(args.device)
    check_gpu_supported(device)

    dtype = amp_dtype(device)
    amp = (lambda: torch.autocast("cuda", dtype=dtype)) if dtype else contextlib.nullcontext
    # fp16 needs loss scaling or small gradients round to zero; bf16 and fp32 do not
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    train, val, _ = load_split("standard")

    if args.limit:
        train = train.sample(min(args.limit, len(train)), random_state=args.seed).reset_index(drop=True)
        val = val.sample(min(args.limit, len(val)), random_state=args.seed).reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    train_ids = encode_frame(train, tok, args.variant, args.max_len)
    val_ids = encode_frame(val, tok, args.variant, args.max_len)

    # the only line that differs between the hard and soft runs
    col = "hard_label" if args.target == "hard" else "soft_label"
    y = torch.tensor(train[col].astype(float).to_numpy(), dtype=torch.float32)

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device)

    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    n_batches = math.ceil(len(train_ids) / args.batch_size)
    total_steps = math.ceil(n_batches / args.grad_accum) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)

    best, history, step, train_seconds = {"val_f1": -1.0}, [], 0, 0.0
    start_epoch, start_k, saved_order, running = 1, 0, None, 0.0

    if resume_path.exists() and not args.fresh:
        ck = load_resume(resume_path, model, opt, sched, scaler, args, device)
        best, history, step, train_seconds = ck["best"], ck["history"], ck["step"], ck["train_seconds"]
        start_epoch, start_k, saved_order, running = ck["epoch"], ck["k"], ck["order"], ck["running"]
        del ck
    else:
        preflight(model, train_ids, val_ids, args, tok.pad_token_id, device, amp, scaler)
        set_seed(args.seed)                     # so preflight does not change the run

    args_json = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}

    def state(epoch, k, order, running):
        return {"args": vars(args), "epoch": epoch, "k": k, "order": order, "running": running,
                "best": best, "history": history, "step": step,
                "train_seconds": train_seconds + time.time() - t0}

    # Training Loop

    model.train()       # from_pretrained returns the model in eval mode
    t0 = last_save = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        if epoch == start_epoch and saved_order is not None:
            order, k0 = saved_order, start_k
        else:
            order, k0, running = np.random.permutation(len(train_ids)).tolist(), 0, 0.0
        rest = batches(train_ids, order[k0 * args.batch_size:], args.batch_size, tok.pad_token_id)

        for k, (idx, x, m) in enumerate(rest, k0 + 1):
            with amp():
                logits = model(input_ids=x.to(device), attention_mask=m.to(device)).logits.squeeze(-1)
            target = y[idx].to(device)
            # weight 1 on met, neg_weight on not-met; a 0.5 soft label lands halfway
            weight = 1 + (args.neg_weight - 1) * (1 - target)
            loss = binary_cross_entropy_with_logits(logits.float(), target, weight=weight)
            if not torch.isfinite(loss):
                sys.exit(f"loss is {loss.item()} at epoch {epoch} batch {k}; lower --lr")
            scaler.scale(loss / args.grad_accum).backward()
            running += loss.item()

            if k % args.grad_accum == 0 or k == n_batches:
                scaler.unscale_(opt)                 # so clipping sees the real gradient size
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0:
                    print(f"epoch {epoch}  step {step}/{total_steps}  loss {running / k:.4f}", flush=True)

                # only at optimizer-step boundaries, so no half-accumulated gradient is lost
                now = time.time()
                if k < n_batches and (now >= stop_at or now - last_save >= 60 * args.save_every_min):
                    save_resume(resume_path, model, opt, sched, scaler, state(epoch, k, order, running))
                    last_save = now
                    if now >= stop_at:
                        print("near the job time limit, exiting for resubmission", flush=True)
                        sys.exit(EXIT_RESUME)

        probs = predict_probs(model, val_ids, args.batch_size * 2, tok.pad_token_id, device, amp)
        t, f1_t, f1_05 = best_threshold_f1(probs, val.binary_labels)
        history.append({"epoch": epoch, "train_loss": running / n_batches,
                        "val_f1": f1_t, "val_threshold": t, "val_f1_at_0.5": f1_05})
        print(history[-1], flush=True)

        if f1_t > best["val_f1"]:
            best = history[-1]
            model.save_pretrained(out / "best")
            tok.save_pretrained(out / "best")

        if epoch < args.epochs:
            save_resume(resume_path, model, opt, sched, scaler, state(epoch + 1, 0, None, 0.0))
            last_save = time.time()
            if last_save >= stop_at:
                print("near the job time limit, exiting for resubmission", flush=True)
                sys.exit(EXIT_RESUME)

    run = {
        "args": args_json,
        "device": device.type,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "precision": str(dtype).removeprefix("torch.") if dtype else "fp32",
        "best": best,
        "history": history,
        "train_seconds": round(train_seconds + time.time() - t0, 1),   # includes the per-epoch val passes
        "n_params": sum(p.numel() for p in model.parameters()),
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None,
        "train_rows": len(train_ids),
    }
    (out / "run.json").write_text(json.dumps(run, indent=2))
    resume_path.unlink(missing_ok=True)         # ~1.8 GB of optimizer state, no longer needed
    print(f"\nbest epoch {best['epoch']}  val F1 {best['val_f1']:.3f} @ {best['val_threshold']}  -> {out}")

    if args.predict:
        del model, opt
        from encoder.predict import run_predict
        run_predict(out, device_name=args.device)


if __name__ == "__main__":
    main()
