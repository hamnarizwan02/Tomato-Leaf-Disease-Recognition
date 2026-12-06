"""Stage 32: matched random-holdout control for leave-one-cluster-out (LOCO).

Holding out a source cluster changes both the source AND the size and class mix of the test set. To separate the
two, every cluster is compared with random holdouts of whole duplicate groups that have (about) the same number of
images per class as that cluster but are drawn from all clusters. Tuning and refitting are identical to LOCO
(run_protocol; validation is a grouped holdout of the remaining images).

If accuracy on held-out clusters is clearly lower than on matched random holdouts, the drop is linked to the source;
if the two are similar, the LOCO drop is explained by the changed size/class mix.

    python scripts/32_loco_matched_random.py --repeats 5 [--clusters results/shortcut/clusters.csv]

Outputs (results_dir/loco_control/): metrics.csv (one row per holdout x model), summary.csv.
"""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data import load_manifest  # noqa: E402
from src.features import columns_for_set, load_all_features  # noqa: E402
from src.protocol import FeatureSet, group_holdout, run_protocol  # noqa: E402
from src.utils import set_seed  # noqa: E402


def matched_holdout(y, groups, target: dict, rng) -> np.ndarray:
    """Whole groups drawn at random, per class, until each class reaches its target count."""
    test = np.zeros(len(y), bool)
    for c, n in target.items():
        rows = np.where(y == c)[0]
        g = pd.unique(groups[rows])
        rng.shuffle(g)
        cum = 0
        for gi in g:
            if cum >= n:
                break
            sel = rows[groups[rows] == gi]
            test[sel] = True
            cum += len(sel)
    return test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--models", nargs="*", default=["rf", "svm", "lr"])
    ap.add_argument("--clusters", default=str(Path(__file__).resolve().parents[1] / "results/shortcut/clusters.csv"))
    args = ap.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    out = Path(cfg["paths"]["results_dir"]) / "loco_control"
    out.mkdir(parents=True, exist_ok=True)
    df = load_manifest(cfg)
    y, groups = df["class_id"].values, df["group"].values
    cl = pd.read_csv(args.clusters)
    assert (cl["path"].values == df["path"].values).all(), "cluster file does not match the manifest order"
    clusters = cl["cluster"].values
    X, names = load_all_features(cfg, df)
    fs = [FeatureSet("all", X, columns_for_set(names, "all"))]

    splits, info = [], []
    rng = np.random.default_rng(cfg["seed"])
    k = 0
    for c in sorted(np.unique(clusters)):
        te_c = np.where(clusters == c)[0]
        target = pd.Series(y[te_c]).value_counts().to_dict()
        designs = [("cluster", 0, clusters == c)]
        designs += [("matched_random", r, matched_holdout(y, groups, target, rng)) for r in range(args.repeats)]
        for kind, r, mask in designs:
            te, rest = np.where(mask)[0], np.where(~mask)[0]
            va = group_holdout(y[rest], groups[rest], cfg["protocol"]["val_frac"], cfg["seed"] + k)
            splits.append({"id": k, "seed": cfg["seed"], "train": rest[~va], "val": rest[va], "test": te})
            info.append({"split": k, "cluster": int(c), "design": kind, "repeat": r, "n_test": len(te)})
            k += 1

    res = run_protocol(splits, y, fs, args.models, cfg)
    pr = res["predictions"]
    info = pd.DataFrame(info).set_index("split")
    rows = []
    for (s, mo), g in pr.groupby(["split", "model"]):
        present = np.unique(g.y_true)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows.append({**info.loc[s].to_dict(), "split": s, "model": mo,
                         "accuracy": accuracy_score(g.y_true, g.y_pred),
                         "macro_f1_present": f1_score(g.y_true, g.y_pred, labels=present, average="macro")})
    m = pd.DataFrame(rows)
    m.to_csv(out / "metrics.csv", index=False)
    per_cluster = m.groupby(["model", "cluster", "design"])[["accuracy", "macro_f1_present"]].mean().reset_index()
    summ = per_cluster.groupby(["model", "design"])[["accuracy", "macro_f1_present"]].mean().unstack("design")
    wide = per_cluster.pivot_table(index=["model", "cluster"], columns="design", values="accuracy")
    summ[("cluster_lower_count", "")] = (wide["cluster"] < wide["matched_random"]).groupby("model").sum()
    summ.to_csv(out / "summary.csv")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
