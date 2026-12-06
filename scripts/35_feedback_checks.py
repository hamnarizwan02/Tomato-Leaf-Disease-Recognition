"""Stage 35: checks requested in the mid-semester feedback (raw set, same 10 grouped splits as stage 13).

    python scripts/35_feedback_checks.py --key <label_review>/KEY_do_not_show_reviewers.csv [--splits 10]

(a) Feature redundancy. Spearman |rho| between the 105 hand features; features are clustered (average linkage,
    distance 1 - |rho|) and one feature per cluster is kept. The clustering is done on the train+val rows of each
    split only, so the test rows never influence which features are kept.
(b) Random-forest overfitting. The stage-13 grid (deep trees) against a regularised grid (max_depth 4-12,
    min_samples_leaf 5-20). Training macro-F1 is measured on the refit (train+val) data.
(c) Suspected label errors. The suspects of the blind review sheet (confident-learning flags + septoria files named
    early blight) are removed from training only; every model is scored on all test images and on the test images
    that are not suspects. The flags come from out-of-fold predictions of the same features, so this bounds the effect
    of the suspects on the estimates; it does not show that they are mislabelled.
(d) Leaf-mask stability under lighting changes. IoU between the HSV mask of each clean image and of the same image
    under the brightness, contrast, gamma, colour-cast and shadow perturbations used in the robustness tests.

Outputs (results_dir/feedback/): metrics.csv, summary.csv, redundancy.json, redundant_pairs.csv, mask_iou.csv,
mask_iou_summary.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.data import load_cache, load_manifest  # noqa: E402
from src.features import load_all_features, worker_cfg  # noqa: E402
from src.models import make_model, tune  # noqa: E402
from src.perturb import perturb  # noqa: E402
from src.protocol import make_splits  # noqa: E402
from src.segment import segment_leaf  # noqa: E402
from src.utils import Timer  # noqa: E402

RF_REG_GRID = {"max_depth": [4, 8, 12], "min_samples_leaf": [5, 10, 20], "max_features": ["sqrt", 0.1]}
LIGHTING = {"brightness": [0.5, 0.7, 1.3, 1.6], "contrast": [0.5, 0.7, 1.5, 2.0], "gamma": [0.5, 0.7, 1.5, 2.0],
            "color_cast": [-0.3, -0.15, 0.15, 0.3], "shadow": [0.3, 0.5, 0.7]}


def abs_spearman(X):
    R = np.apply_along_axis(rankdata, 0, X)
    sd = R.std(0)
    C = np.corrcoef(R, rowvar=False)
    C[np.isnan(C)] = 0.0
    C[sd == 0, :] = 0.0
    C[:, sd == 0] = 0.0
    np.fill_diagonal(C, 1.0)
    return np.abs(C)


def keep_one_per_cluster(X, thr):
    """Indices of one feature per |rho| >= thr cluster (the member most correlated with the rest of its cluster)."""
    A = abs_spearman(X)
    D = np.clip(1.0 - A, 0, None)
    np.fill_diagonal(D, 0.0)
    lab = fcluster(linkage(squareform(D, checks=False), "average"), t=1.0 - thr, criterion="distance")
    keep = []
    for c in np.unique(lab):
        m = np.where(lab == c)[0]
        keep.append(m[np.argmax(A[np.ix_(m, m)].mean(1))])
    return np.sort(np.array(keep)), lab


def macro_f1(y, p):
    return f1_score(y, p, average="macro")


def fit_score(name, grid, Xtr, ytr, Xva, yva, Xtv, ytv, Xte, yte, ok_te, cfg):
    c = {**cfg, "models": {**cfg["models"], name: {**cfg["models"][name], "grid": grid}}}
    best, table = tune(name, Xtr, ytr, Xva, yva, c)
    m = make_model(name, best, c).fit(Xtv, ytv)
    p = m.predict(Xte)
    return {"params": str(best), "val_macro_f1": float(table.val_macro_f1.max()),
            "train_macro_f1": macro_f1(ytv, m.predict(Xtv)), "test_macro_f1": macro_f1(yte, p),
            "test_accuracy": accuracy_score(yte, p), "test_macro_f1_nonsuspect": macro_f1(yte[ok_te], p[ok_te])}


def mask_stability(cfg, df, out):
    imgs = load_cache(cfg, df)
    sub = worker_cfg(cfg)
    seg = cfg["segmentation"]
    rows = []
    with Timer("mask IoU under lighting perturbations"):
        for i in range(len(df)):
            img = np.asarray(imgs[i])
            m0 = segment_leaf(img, seg)
            for kind, levels in LIGHTING.items():
                for lv in levels:
                    m1 = segment_leaf(perturb(img, kind, lv, i, sub), seg)
                    u = np.logical_or(m0, m1).sum()
                    rows.append({"row": i, "kind": kind, "level": lv,
                                 "iou": float(np.logical_and(m0, m1).sum() / u) if u else 1.0,
                                 "area_clean": float(m0.mean()), "area_pert": float(m1.mean())})
    r = pd.DataFrame(rows)
    r.to_csv(out / "mask_iou.csv", index=False)
    s = r.groupby(["kind", "level"]).agg(iou_mean=("iou", "mean"), iou_median=("iou", "median"),
                                         share_iou_below_0_5=("iou", lambda v: float((v < 0.5).mean())),
                                         area_clean=("area_clean", "mean"), area_pert=("area_pert", "mean"))
    s.reset_index().round(4).to_csv(out / "mask_iou_summary.csv", index=False)
    print(s.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, help="KEY_do_not_show_reviewers.csv from scripts/33")
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--skip-mask", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    out = cfg["paths"]["results_dir"] / "feedback"
    out.mkdir(parents=True, exist_ok=True)
    df = load_manifest(cfg)
    X, names = load_all_features(cfg, df)
    X = np.asarray(X, np.float64)
    y = df["class_id"].values
    key = pd.read_csv(args.key)
    sus_paths = set(key.loc[~key.reason.str.startswith("control"), "path"])
    suspect = df["path"].astype(str).str.replace("\\", "/", regex=False).isin(sus_paths).values
    print(f"{suspect.sum()} of {len(df)} manifest images are suspects")

    # global redundancy description (all rows; descriptive only, the models below use train+val rows)
    A = abs_spearman(X)
    iu = np.triu_indices_from(A, 1)
    pairs = pd.DataFrame({"a": np.array(names)[iu[0]], "b": np.array(names)[iu[1]], "abs_rho": A[iu]})
    pairs.sort_values("abs_rho", ascending=False).query("abs_rho >= 0.8").round(4).to_csv(
        out / "redundant_pairs.csv", index=False)
    red = {"n_features": len(names), "n_pairs": int(len(pairs)),
           "pairs_ge_0_9": int((pairs.abs_rho >= 0.9).sum()), "pairs_ge_0_8": int((pairs.abs_rho >= 0.8).sum())}
    for thr in (0.9, 0.8):
        k, lab = keep_one_per_cluster(X, thr)
        red[f"kept_at_{thr}"] = int(len(k))
        red[f"features_in_multi_member_clusters_at_{thr}"] = int(sum((lab == c).sum() for c in np.unique(lab)
                                                                     if (lab == c).sum() > 1))
    print(red)

    rows = []
    for s in make_splits(df, cfg, mode="repeated_split", n=args.splits):
        tr, va, te = s["train"], s["val"], s["test"]
        tv = np.concatenate([tr, va])
        ok_te = ~suspect[te]
        with Timer(f"split {s['id']}"):
            variants = [("all", np.arange(len(names)), tr, va, tv)]
            for thr in (0.9, 0.8):
                k, _ = keep_one_per_cluster(X[tv], thr)
                variants.append((f"reduced_rho{thr}", k, tr, va, tv))
            variants.append(("all_train_without_suspects", np.arange(len(names)),
                             tr[~suspect[tr]], va[~suspect[va]], tv[~suspect[tv]]))
            for vname, cols, a, b, ab in variants:
                models = [("rf", cfg["models"]["rf"]["grid"]), ("svm", cfg["models"]["svm"]["grid"]),
                          ("lr", cfg["models"]["lr"]["grid"])]
                if vname == "all":
                    models.insert(1, ("rf_regularised", RF_REG_GRID))
                for label, grid in models:
                    name = "rf" if label.startswith("rf") else label
                    r = fit_score(name, grid, X[a][:, cols], y[a], X[b][:, cols], y[b], X[ab][:, cols], y[ab],
                                  X[te][:, cols], y[te], ok_te, cfg)
                    rows.append({"split": s["id"], "seed": s["seed"], "variant": vname, "model": label,
                                 "n_features": len(cols), "n_train": len(ab), **r})
    m = pd.DataFrame(rows)
    m.to_csv(out / "metrics.csv", index=False)
    cols = ["n_features", "train_macro_f1", "val_macro_f1", "test_macro_f1", "test_accuracy",
            "test_macro_f1_nonsuspect"]
    summ = m.groupby(["variant", "model"])[cols].agg(["mean", "std"]).round(4)
    summ.columns = ["_".join(c) for c in summ.columns]
    summ = summ.reset_index()
    base = m[m.variant == "all"].set_index(["split", "model"]).test_macro_f1
    for i, r in summ.iterrows():
        mm = "rf" if r.model == "rf_regularised" else r.model
        d = m[(m.variant == r.variant) & (m.model == r.model)].set_index("split").test_macro_f1 - \
            base.xs(mm, level="model")
        summ.loc[i, "delta_vs_all_mean"] = round(float(d.mean()), 4)
        summ.loc[i, "delta_wins"] = int((d > 0).sum())
    summ.to_csv(out / "summary.csv", index=False)
    red["suspects_in_manifest"] = int(suspect.sum())
    (out / "redundancy.json").write_text(json.dumps(red, indent=2))
    print(summ.to_string())
    if not args.skip_mask:
        mask_stability(cfg, df, out)


if __name__ == "__main__":
    main()
