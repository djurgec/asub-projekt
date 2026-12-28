"""
Train one model on one cross-validation fold and save everything needed to
compare models afterwards.

Run from the repo root:

    python src/train.py --model resnet18 --fold 0 --epochs 8
    python src/train.py --model simple_cnn --fold 0 --epochs 8 --lr 3e-3
    python src/train.py --model resnet18 --fold 0 --epochs 1 --limit 4000   # smoke test

Each run writes to runs/<model>_fold<k>[_<tag>]/:

    config.json     all arguments + git commit, so a result can be reproduced
    history.csv     per-epoch train loss, val loss, val AUC/accuracy/recall, lr, time
    best.pt         weights of the epoch with the highest val AUC
    oof.csv         id, label, prob for the validation fold (best weights)
    submission.csv  Kaggle submission for the test set (only with --predict-test)

and appends one summary row to runs/results.csv, the table for comparing models.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.augmentations import get_train_transforms, get_valid_transforms  # noqa: E402
from src.dataset import HistopathologyDataset  # noqa: E402
from src.evaluation import calculate_metrics  # noqa: E402
from src.models import build_model, count_parameters  # noqa: E402


# --------------------------------------------------------------------------- setup

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="resnet18", help="'simple_cnn' or any timm model name")
    ap.add_argument("--fold", type=int, default=0, help="validation fold, 0-4")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3, help="peak learning rate of the one-cycle schedule")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--no-pretrained", action="store_true", help="random init instead of ImageNet weights")
    ap.add_argument("--no-augment", action="store_true", help="train without augmentation (for ablations)")
    ap.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True,
                    help="final evaluation averages the 8 flips/rotations of each image")
    ap.add_argument("--predict-test", action="store_true", help="also write submission.csv for Kaggle")
    ap.add_argument("--limit", type=int, default=0,
                    help="use only this many random train images (and a quarter as many val) - for quick tests")
    ap.add_argument("--workers", type=int, default=None, help="DataLoader workers (default: 4, 0 on Windows)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--root", type=Path, default=REPO, help="folder holding data/ and splits/")
    ap.add_argument("--out", type=Path, default=REPO / "runs")
    ap.add_argument("--tag", default="", help="suffix for the run folder, e.g. 'lr3e-4'")
    args = ap.parse_args()
    if args.workers is None:
        # On Windows every worker is a new process that receives a pickled copy of the
        # dataset, and pickling a memmap copies the whole 6 GB array. Linux forks instead.
        args.workers = 0 if platform.system() == "Windows" else min(4, os.cpu_count() or 1)
    return args


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def subset(ds, n: int, seed: int):
    if n <= 0 or n >= len(ds):
        return ds
    idx = np.random.default_rng(seed).choice(len(ds), size=n, replace=False)
    return Subset(ds, np.sort(idx).tolist())


def make_loader(ds, batch_size, shuffle, workers):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle,                 # avoid a tiny last batch upsetting BatchNorm
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


# ----------------------------------------------------------------------- train / eval

def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, use_amp):
    model.train()
    total_loss, n_seen = 0.0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        loss = criterion(logits.float(), labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item() * len(labels)
        n_seen += len(labels)
    return total_loss / n_seen


def _tta_logits(model, images):
    """Average logits over the 8 symmetries of the square (4 rotations x mirror).

    These are exactly the augmentations used in training, and none of them moves
    the centre 32x32 region, so the label is unchanged for every view.
    """
    out = 0
    for k in range(4):
        rotated = torch.rot90(images, k, dims=(2, 3))
        out = out + model(rotated) + model(rotated.flip(3))
    return out / 8


@torch.no_grad()
def predict(model, loader, device, use_amp, tta=False):
    """Return (ids, labels or None, probabilities) for every image in the loader."""
    model.eval()
    ids, labels, probs = [], [], []
    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = _tta_logits(model, images) if tta else model(images)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        if len(batch) == 3:                 # (images, labels, ids) - validation
            labels.append(batch[1].numpy())
            ids.extend(batch[2])
        else:                               # (images, ids) - test
            ids.extend(batch[1])
    probs = np.concatenate(probs)
    labels = np.concatenate(labels).astype(int) if labels else None
    return ids, labels, probs


def bce(y, p, eps=1e-7):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ------------------------------------------------------------------------------ main

def main():
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cpu":
        print("WARNING: no GPU found - this will be very slow. Use --limit for a quick test.", flush=True)

    run_name = f"{args.model}_fold{args.fold}" + (f"_{args.tag}" if args.tag else "")
    run_dir = args.out / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(run=run_name, commit=git_commit(), device=str(device),
                  gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                  started=datetime.now().isoformat(timespec="seconds"))
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    # ---- data
    train_tf = get_valid_transforms() if args.no_augment else get_train_transforms()
    train_ds = HistopathologyDataset("train", fold=args.fold, root=args.root, transform=train_tf)
    val_ds = HistopathologyDataset("val", fold=args.fold, root=args.root,
                                   transform=get_valid_transforms(), return_id=True)
    if args.limit:
        train_ds = subset(train_ds, args.limit, args.seed)
        val_ds = subset(val_ds, max(args.limit // 4, 256), args.seed)
    train_loader = make_loader(train_ds, args.batch_size, True, args.workers)
    val_loader = make_loader(val_ds, args.batch_size * 2, False, args.workers)
    print(f"run {run_name}: {len(train_ds)} train / {len(val_ds)} val images, "
          f"device={device}, workers={args.workers}", flush=True)

    # ---- model, loss, optimiser, schedule
    model = build_model(args.model, pretrained=not args.no_pretrained).to(device)
    n_params = count_parameters(model)
    print(f"model {args.model}: {n_params / 1e6:.2f}M parameters, "
          f"pretrained={not args.no_pretrained and args.model != 'simple_cnn'}", flush=True)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.1)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    # ---- training loop: keep the weights of the epoch with the best val AUC
    history, best_auc, best_epoch = [], -math.inf, 0
    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler,
                                     scaler, device, use_amp)
        _, y_val, p_val = predict(model, val_loader, device, use_amp)
        m = calculate_metrics(y_val, p_val)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": bce(y_val, p_val),
               "val_auc": m["roc_auc"], "val_acc": m["accuracy"], "val_recall": m["recall"],
               "lr": optimizer.param_groups[0]["lr"], "seconds": time.perf_counter() - t0}
        # lr gets 3 significant digits instead: it falls far below 0.001
        history.append({k: float(f"{v:.3g}") if k == "lr" else round(v, 3) for k, v in row.items()})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        improved = m["roc_auc"] > best_auc
        if improved:
            best_auc, best_epoch = m["roc_auc"], epoch
            torch.save(model.state_dict(), run_dir / "best.pt")
        print(f"epoch {epoch:2d}/{args.epochs}  train_loss {train_loss:.4f}  "
              f"val_loss {row['val_loss']:.4f}  val_auc {m['roc_auc']:.4f}  "
              f"val_acc {m['accuracy']:.4f}  val_recall {m['recall']:.4f}  {row['seconds']:.0f}s" + ("  *best*" if improved else ""),
              flush=True)
    train_minutes = (time.perf_counter() - t_start) / 60

    # ---- final evaluation with the best weights
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    ids, y_val, p_val = predict(model, val_loader, device, use_amp, tta=args.tta)
    final = calculate_metrics(y_val, p_val)
    pd.DataFrame({"id": ids, "label": y_val, "prob": p_val}).to_csv(run_dir / "oof.csv", index=False)
    print(f"\nbest epoch {best_epoch}: val AUC {best_auc:.4f}"
          + (f" | with TTA {final['roc_auc']:.4f}" if args.tta else ""), flush=True)
    print("final val metrics (threshold 0.5):",
          {k: round(v, 4) if isinstance(v, float) else v for k, v in final.items()}, flush=True)

    if args.predict_test:
        test_ds = HistopathologyDataset("test", root=args.root, transform=get_valid_transforms(),
                                        return_id=True)
        test_loader = make_loader(test_ds, args.batch_size * 2, False, args.workers)
        test_ids, _, test_p = predict(model, test_loader, device, use_amp, tta=args.tta)
        pd.DataFrame({"id": test_ids, "label": test_p}).to_csv(run_dir / "submission.csv", index=False)
        print(f"wrote {run_dir / 'submission.csv'} ({len(test_ids)} rows)", flush=True)

    # ---- one row in the shared comparison table
    # (the remaining settings - fold, augment, tta, commit, gpu, ... - are in config.json)
    summary = {
        "run": run_name, "model": args.model, "epochs": args.epochs, "best_epoch": best_epoch,
        "lr": args.lr, "batch_size": args.batch_size,
        "params_M": round(n_params / 1e6, 3), "train_minutes": round(train_minutes, 3),
        # final evaluation of the best epoch, with TTA unless --no-tta (history.csv is without TTA)
        "val_auc": round(final["roc_auc"], 3), "val_acc": round(final["accuracy"], 3), "val_recall": round(final["recall"], 3),
        "val_f1": round(final["f1"], 3),
    }
    results_path = args.out / "results.csv"
    table = pd.DataFrame([summary])
    if results_path.exists():       # match columns by name: older files may lack newer metrics
        table = pd.concat([pd.read_csv(results_path), table], ignore_index=True)
    table.to_csv(results_path, index=False)
    print(f"appended to {results_path}", flush=True)


if __name__ == "__main__":
    main()
