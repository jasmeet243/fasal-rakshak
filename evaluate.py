"""Full evaluation + OOD calibration. Produces outputs/metrics.json and report figures.

    python evaluate.py --data data --ckpt weights/fasalrakshak.pt --baseline weights/baseline_lab_only.pt
"""
import argparse, json, time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from fasalrakshak import knowledge as K
from fasalrakshak.data import LeafDataset, load_cached, make_field_testset, preprocess, scan
from fasalrakshak.diagnose import Diagnoser
from fasalrakshak.field_aug import field_augment, make_background
from fasalrakshak.model import load_trained
from fasalrakshak.ood import MahalanobisOOD, embed

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)


@torch.no_grad()
def predict(model, imgs, bs=64):
    probs, feats = [], []
    for i in range(0, len(imgs), bs):
        x = torch.stack([preprocess(im) for im in imgs[i:i + bs]])
        f = embed(model, x)
        probs.append(torch.softmax(model.get_classifier()(f), 1).numpy()); feats.append(f.numpy())
    return np.concatenate(probs), np.concatenate(feats)


def non_leaf_images(n=90, seed=5):
    """Photos that are NOT crop leaves: ground/soil/grass-only frames + generic scenes."""
    rng = np.random.default_rng(seed)
    out, names = [], []
    for _ in range(n // 2):
        out.append(make_background(256, 256, rng)); names.append("background-only")
    try:
        from skimage import data as sd
        for fn in ["astronaut", "coffee", "chelsea", "camera", "coins", "brick", "rocket", "retina", "page", "text", "moon"]:
            try:
                im = getattr(sd, fn)()
            except Exception:
                continue
            if im.ndim == 2:
                im = np.stack([im] * 3, -1)
            im = im[..., :3].astype(np.uint8)
            h, w = im.shape[:2]
            for _ in range(max(1, (n // 2) // 8)):
                s = int(min(h, w) * rng.uniform(0.5, 1.0)); y, x = rng.integers(0, h - s + 1), rng.integers(0, w - s + 1)
                out.append(cv2.resize(im[y:y + s, x:x + s], (256, 256))); names.append(fn)
    except Exception as e:
        print("skimage images unavailable:", e)
    return np.stack(out), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--ckpt", default="weights/fasalrakshak.pt")
    ap.add_argument("--baseline", default="weights/baseline_lab_only.pt")
    a = ap.parse_args()

    paths, labels = scan(a.data)
    imgs = load_cached(paths, "cache/images256.npy")
    model, ck = load_trained(a.ckpt)
    classes = ck["classes"]; sp = ck["split"]
    tr, va, te = [np.array(sp[k]) for k in ("train", "val", "test")]
    M = {"classes": classes, "n_train": len(tr), "n_val": len(va), "n_test": len(te)}

    # ---------- 1. lab vs field-simulated test accuracy (ours vs lab-only baseline)
    t0 = time.time()
    te_lab = imgs[te]; te_field = make_field_testset(te_lab, seed=123)
    va_field = make_field_testset(imgs[va], seed=7)
    np.save("cache/test_field.npy", te_field)
    res = {}
    models = {"FasalRakshak (field-aug)": model}
    if Path(a.baseline).exists():
        models["Baseline (lab-only)"] = load_trained(a.baseline)[0]
    for name, m in models.items():
        pl, _ = predict(m, te_lab); pf, _ = predict(m, te_field)
        res[name] = {"lab_acc": float((pl.argmax(1) == labels[te]).mean()),
                     "field_acc": float((pf.argmax(1) == labels[te]).mean()),
                     "lab_macro_f1": float(f1_score(labels[te], pl.argmax(1), average="macro")),
                     "field_macro_f1": float(f1_score(labels[te], pf.argmax(1), average="macro"))}
        if name.startswith("Fasal"):
            P_lab, P_field = pl, pf
    M["accuracy"] = res
    print(json.dumps(res, indent=1), f"({time.time()-t0:.0f}s)", flush=True)

    # ---------- 2. fit + calibrate Mahalanobis OOD detector
    rng = np.random.default_rng(11)
    tr_field = np.stack([field_augment(im, rng, 1.0) for im in imgs[tr][::2]])
    _, f_tr = predict(model, imgs[tr]); _, f_trf = predict(model, tr_field)
    ood = MahalanobisOOD().fit(np.concatenate([f_tr, f_trf]), np.concatenate([labels[tr], labels[tr][::2]]))
    _, f_va = predict(model, imgs[va]); _, f_vaf = predict(model, va_field)
    ood.calibrate(np.concatenate([ood.score(f_va), ood.score(f_vaf)]), q_soft=97, q_hard=99.9)
    ood.save("weights/ood.npz")
    print("OOD thresholds", ood.thr, ood.hard_thr, flush=True)

    # ---------- 3. run the real Diagnoser (verdicts) on test lab / field / non-leaf
    dg = Diagnoser(a.ckpt, "weights/ood.npz")
    nl, nl_names = non_leaf_images()

    def run(images):
        return [dg.diagnose(im) for im in images]
    d_lab, d_field, d_nl = run(te_lab), run(te_field), run(nl)
    y = labels[te]
    pred = lambda ds: np.array([classes.index(d.key) for d in ds])
    conf = lambda ds: np.array([d.verdict == "confident" for d in ds])
    sel = {}
    for nm, ds in (("lab", d_lab), ("field", d_field)):
        p, c = pred(ds), conf(ds)
        sel[nm] = {"accuracy_all": float((p == y).mean()), "coverage_confident": float(c.mean()),
                   "accuracy_when_confident": float((p[c] == y[c]).mean()) if c.any() else None,
                   "accuracy_when_uncertain": float((p[~c] == y[~c]).mean()) if (~c).any() else None}
    sel["non_leaf"] = {"n": len(nl), "flagged_not_confident": float(np.mean([d.verdict != "confident" for d in d_nl])),
                       "flagged_not_leaf": float(np.mean([d.verdict == "not_leaf" for d in d_nl])),
                       "softmax_only_wrongly_confident(>0.9)": float(np.mean([d.confidence > 0.9 for d in d_nl]))}
    sc_in = np.array([d.mahalanobis for d in d_lab + d_field]); sc_out = np.array([d.mahalanobis for d in d_nl])
    sel["ood_auroc_mahalanobis"] = float(roc_auc_score(np.r_[np.zeros(len(sc_in)), np.ones(len(sc_out))], np.r_[sc_in, sc_out]))
    mp_in = np.array([d.confidence for d in d_lab + d_field]); mp_out = np.array([d.confidence for d in d_nl])
    sel["ood_auroc_softmax_only"] = float(roc_auc_score(np.r_[np.zeros(len(mp_in)), np.ones(len(mp_out))], -np.r_[mp_in, mp_out]))
    M["selective_prediction"] = sel
    print(json.dumps(sel, indent=1), flush=True)

    # ---------- 4. severity sanity check (classical CV): diseased leaves should score higher than healthy
    healthy = np.array([classes[c].endswith("healthy") for c in y])
    def sev_stats(ds):
        sv = np.array([d.severity.percent for d in ds]); rel = np.array([d.severity.reliable for d in ds])
        m = rel
        return {"fraction_measurable(reliable)": float(rel.mean()),
                "mean_pct_healthy": float(sv[m & healthy].mean()), "mean_pct_diseased": float(sv[m & ~healthy].mean()),
                "median_pct_healthy": float(np.median(sv[m & healthy])), "median_pct_diseased": float(np.median(sv[m & ~healthy])),
                "auroc_diseased_vs_healthy(reliable only)": float(roc_auc_score(~healthy[m], sv[m]))}, sv
    st_lab, sev = sev_stats(d_lab); st_field, _ = sev_stats(d_field)
    st_lab["mean_pct_by_class"] = {classes[c]: float(sev[y == c].mean()) for c in range(len(classes))}
    M["severity"] = {"lab": st_lab, "field_simulated": st_field}
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "mean_pct_by_class"} for k, v in M["severity"].items()}, indent=1), flush=True)

    # Grad-CAM focus
    M["gradcam_focus_on_leaf"] = {"lab": float(np.mean([d.focus for d in d_lab])), "field": float(np.mean([d.focus for d in d_field]))}

    # ---------- 5. model size / speed
    t = time.time(); x = preprocess(te_lab[0])[None]
    with torch.no_grad():
        for _ in range(20): model(x)
    M["model"] = {"params_M": sum(p.numel() for p in model.parameters()) / 1e6, "cpu_ms_per_image": (time.time() - t) / 20 * 1000}
    json.dump(M, open(OUT / "metrics.json", "w"), indent=1)

    # ---------- figures
    short = [c.replace("___", " - ").replace("_", " ")[:30] for c in classes]
    cm = confusion_matrix(y, pred(d_lab), labels=range(len(classes)), normalize="true")
    fig, ax = plt.subplots(figsize=(10, 8.5)); im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(short, rotation=75, ha="right", fontsize=7); ax.set_yticklabels(short, fontsize=7)
    ax.set_title("Normalised confusion matrix - lab test set"); plt.colorbar(im); plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(6.5, 4)); w = 0.36; names = list(res)
    for i, nm in enumerate(names):
        ax.bar(np.arange(2) + i * w, [res[nm]["lab_acc"] * 100, res[nm]["field_acc"] * 100], w, label=nm)
        for j, v in enumerate([res[nm]["lab_acc"], res[nm]["field_acc"]]):
            ax.text(j + i * w, v * 100 + 0.8, f"{v*100:.1f}", ha="center", fontsize=9)
    ax.set_xticks(np.arange(2) + w / 2 * (len(names) - 1)); ax.set_xticklabels(["Lab photos", "Field-simulated photos"])
    ax.set_ylabel("Test accuracy (%)"); ax.set_ylim(0, 108); ax.legend(loc="lower left"); ax.set_title("Why field augmentation matters")
    plt.tight_layout(); plt.savefig(OUT / "lab_vs_field.png", dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(6.5, 3.8)); bins = np.linspace(0, max(sc_out.max(), sc_in.max()) * 1.02, 45)
    ax.hist(sc_in, bins, alpha=.7, label="crop leaves (lab+field)", color="#2e7d32"); ax.hist(sc_out, bins, alpha=.7, label="not a leaf", color="#c62828")
    ax.axvline(ood.thr, ls="--", c="k", label="'not sure' threshold"); ax.set_xlabel("Mahalanobis distance"); ax.legend(); ax.set_title("'I am not sure' detector")
    plt.tight_layout(); plt.savefig(OUT / "ood_hist.png", dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.boxplot([sev[healthy], sev[~healthy]], tick_labels=["healthy", "diseased"], showfliers=False)
    ax.set_ylabel("Estimated lesion area (%)"); ax.set_title("Classical-CV severity estimate"); plt.tight_layout(); plt.savefig(OUT / "severity_box.png", dpi=130); plt.close()

    hist_f = Path(a.ckpt).with_suffix(".history.json")
    if hist_f.exists():
        h = json.load(open(hist_f)); fig, ax = plt.subplots(figsize=(6.5, 3.8)); e = [r["epoch"] for r in h]
        ax.plot(e, [r["train_loss"] for r in h], "o-", label="train loss"); ax2 = ax.twinx()
        ax2.plot(e, [r["val_acc"] * 100 for r in h], "s-", c="g", label="val acc %"); ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax2.set_ylabel("val acc %")
        ax.set_title("Training curve"); plt.tight_layout(); plt.savefig(OUT / "training_curve.png", dpi=130); plt.close()

    # gallery: image | grad-cam | severity overlay, for 6 diverse test images (lab + field)
    pick = [int(np.where(y == c)[0][0]) for c in (1, 2, 5, 8, 10, 14)]
    rows = []
    for i in pick:
        for ds, im in ((d_lab, te_lab), (d_field, te_field)):
            d = ds[i]; r224 = lambda z: cv2.resize(z, (224, 224))
            row = np.hstack([r224(im[i]), d.heatmap, r224(d.severity.overlay)])
            cv2.putText(row, f"{K.get(d.key).crop_en[:8]} {K.get(d.key).name_en[:16]} {d.confidence*100:.0f}% sev {d.severity.percent:.0f}%",
                        (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            rows.append(row)
    g = np.vstack([np.hstack(rows[j:j + 2]) for j in range(0, len(rows), 2)])
    cv2.imwrite(str(OUT / "gallery.jpg"), cv2.cvtColor(g, cv2.COLOR_RGB2BGR))
    print("evaluation complete")


if __name__ == "__main__":
    main()
