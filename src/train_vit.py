"""Fine-tune an ImageNet-pretrained ViT on PathMNIST three ways.

    lp    linear probe: backbone frozen, only the 9-way head trains
    lora  LoRA adapters on attention query/value + head (PEFT)
    full  every parameter trains

Each run writes runs/<run_id>/{metrics.json, history.json, report.csv,
confusion.npy, test_probs.npy} plus one line in runs/registry.jsonl.

Usage:
    python -m src.train_vit --mode lora --rank 8 --epochs 3
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import AutoModelForImageClassification

from src.data import CLASS_NAMES, ROOT, SEED, data_fingerprint, loaders, prep

BASE_MODEL = "facebook/deit-small-patch16-224"
RUNS = ROOT / "runs"
DEFAULT_LR = {"lp": 1e-3, "lora": 5e-4, "full": 5e-5}


def build_model(mode: str, rank: int) -> torch.nn.Module:
    model = AutoModelForImageClassification.from_pretrained(
        BASE_MODEL, num_labels=len(CLASS_NAMES), ignore_mismatched_sizes=True,
        attn_implementation="eager",
    )
    if mode == "lp":
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("classifier")
    elif mode == "lora":
        cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.1,
                         target_modules=["q_proj", "v_proj"], modules_to_save=["classifier"])
        model = get_peft_model(model, cfg)
    elif mode != "full":
        raise ValueError(f"unknown mode {mode}")
    return model


def count_params(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


@torch.no_grad()
def predict(model, loader, size, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, ys = [], []
    for xb, yb in loader:
        logits = model(pixel_values=prep(xb, size, device), interpolate_pos_encoding=True).logits
        probs.append(torch.softmax(logits.float(), -1).cpu().numpy())
        ys.append(yb.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def git_rev() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["lp", "lora", "full"], required=True)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--limit", type=int, help="cap train size for smoke tests")
    ap.add_argument("--tag", default="", help="suffix for the run id, e.g. ep8")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    lr = args.lr or DEFAULT_LR[args.mode]
    run_id = f"vit_{args.mode}" + (f"_r{args.rank}" if args.mode == "lora" else "")
    if args.tag:
        run_id += f"_{args.tag}"
    if args.limit:
        run_id += f"_smoke{args.limit}"
    out = RUNS / run_id
    out.mkdir(parents=True, exist_ok=True)

    dl = loaders(args.batch, args.limit)
    model = build_model(args.mode, args.rank).to(device)
    trainable, total = count_params(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.05)
    steps = args.epochs * len(dl["train"])
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    loss_fn = torch.nn.CrossEntropyLoss()

    history, best_f1, best_state = [], -1.0, None
    t0 = time.time()
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n = 0.0, 0
        for xb, yb in dl["train"]:
            logits = model(pixel_values=prep(xb, args.size, device), interpolate_pos_encoding=True).logits
            loss = loss_fn(logits, yb.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            running += loss.item() * len(yb)
            n += len(yb)
            if step % 50 == 0:
                history.append({"step": step, "train_loss": running / n})
        vp, vy = predict(model, dl["val"], args.size, device)
        val_acc = float((vp.argmax(1) == vy).mean())
        val_f1 = float(f1_score(vy, vp.argmax(1), average="macro"))
        history.append({"step": step, "epoch": epoch, "train_loss": running / n,
                        "val_acc": val_acc, "val_macro_f1": val_f1, "elapsed_s": round(time.time() - t0, 1)})
        print(f"[{run_id}] epoch {epoch} loss {running / n:.4f} val_acc {val_acc:.4f} val_f1 {val_f1:.4f}", flush=True)
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                          if args.mode == "full" or "lora" in k or "classifier" in k}
    train_s = time.time() - t0

    model.load_state_dict(best_state, strict=False)
    t1 = time.time()
    tp, ty = predict(model, dl["test"], args.size, device)
    infer_s = time.time() - t1
    pred = tp.argmax(1)
    metrics = {
        "run_id": run_id, "mode": args.mode, "rank": args.rank if args.mode == "lora" else None,
        "base_model": BASE_MODEL, "input_size": args.size, "epochs": args.epochs, "lr": lr,
        "batch": args.batch, "train_samples": len(dl["train"].dataset),
        "trainable_params": trainable, "total_params": total,
        "trainable_pct": round(100 * trainable / total, 3),
        "best_val_macro_f1": round(best_f1, 4),
        "test_acc": round(float((pred == ty).mean()), 4),
        "test_macro_f1": round(float(f1_score(ty, pred, average="macro")), 4),
        "train_seconds": round(train_s, 1), "test_infer_seconds": round(infer_s, 2),
        "device": str(device), "data_hash": data_fingerprint(), "git": git_rev(),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    np.save(out / "confusion.npy", confusion_matrix(ty, pred))
    np.save(out / "test_probs.npy", tp)
    rep = classification_report(ty, pred, target_names=CLASS_NAMES, output_dict=True)
    import pandas as pd
    pd.DataFrame(rep).T.to_csv(out / "report.csv")
    torch.save(best_state, out / "weights.pt")
    with open(RUNS / "registry.jsonl", "a") as f:
        f.write(json.dumps(metrics) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
