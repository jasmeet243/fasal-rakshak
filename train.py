"""Train FasalRakshak.

    python train.py --data data --epochs 8 --field-p 0.6 --out weights/fasalrakshak.pt
    python train.py --data data --epochs 8 --field-p 0.0 --out weights/baseline_lab_only.pt   # ablation
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fasalrakshak.data import LeafDataset, load_cached, scan, stratified_split
from fasalrakshak.knowledge import class_names
from fasalrakshak.model import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--field-p", type=float, default=0.6, help="probability of field-condition augmentation")
    ap.add_argument("--out", default="weights/fasalrakshak.pt")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.set_num_threads(2)
    paths, labels = scan(a.data)
    tr, va, te = stratified_split(labels, seed=0)
    Path("cache").mkdir(exist_ok=True)
    imgs = load_cached(paths, "cache/images256.npy")
    print(f"{len(paths)} images, {len(class_names())} classes | train {len(tr)} val {len(va)} test {len(te)}", flush=True)

    dl_tr = DataLoader(LeafDataset(imgs[tr], labels[tr], True, a.field_p, seed=a.seed), batch_size=a.bs, shuffle=True,
                       num_workers=a.workers, drop_last=True, persistent_workers=a.workers > 0)
    dl_va = DataLoader(LeafDataset(imgs[va], labels[va], False), batch_size=64, num_workers=0)

    model = build_model(len(class_names()))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    steps = a.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    best, hist = 0.0, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tl = 0; n = 0
        for i, (x, y) in enumerate(dl_tr):
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(y); n += len(y)
            if i % 20 == 0:
                print(f"  ep{ep+1} it{i}/{len(dl_tr)} loss {loss.item():.3f} ({time.time()-t0:.0f}s)", flush=True)
        model.eval(); ok = 0
        with torch.no_grad():
            for x, y in dl_va:
                ok += (model(x).argmax(1) == y).sum().item()
        acc = ok / len(va)
        hist.append({"epoch": ep + 1, "train_loss": tl / n, "val_acc": acc, "sec": time.time() - t0})
        print(f"epoch {ep+1}/{a.epochs} loss {tl/n:.3f} val_acc {acc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if acc >= best:
            best = acc
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "classes": class_names(), "val_acc": acc,
                        "field_p": a.field_p, "split": {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist()}}, a.out)
    json.dump(hist, open(Path(a.out).with_suffix(".history.json"), "w"), indent=1)
    print("best val acc", best)


if __name__ == "__main__":
    main()
