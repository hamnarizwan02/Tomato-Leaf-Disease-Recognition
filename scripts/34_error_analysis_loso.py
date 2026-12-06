"""Stage 34: error analysis of the leave-one-source-out predictions (scripts/26).

Six-class task: per-class recall averaged over the held-out sources that contain the class, and the most frequent
confusions pooled over sources (each source weighted by its own share, so a large source does not dominate).
Binary task: healthy recall and disease detection per held-out source.

    python scripts/34_error_analysis_loso.py --run F:/NUST/ML/runs/p4_multisource [--sets hand+lesion clip] [--model lr]

Outputs: <run>/results/error_analysis/{per_class_recall.csv, top_confusions.csv, binary_per_source.csv}
"""
import argparse
from pathlib import Path

import pandas as pd

CLASSES = ["early_blight", "late_blight", "septoria_leaf_spot", "leaf_mold", "yellow_leaf_curl_virus", "healthy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sets", nargs="*", default=["hand+lesion", "clip"])
    ap.add_argument("--model", default="lr")
    a = ap.parse_args()
    run = Path(a.run)
    out = run / "results" / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)
    p = pd.concat([pd.read_csv(run / "work" / f"loso_predictions_{k}.csv.gz") for k in ("classical", "deep")])
    p = p[(p.protocol == "loso") & (p.model == a.model) & p.set.isin(a.sets)]

    six = p[p.task == "six"].copy()
    six["correct"] = six.y == six.pred
    rec = (six.groupby(["set", "fold", "y"]).correct.mean().reset_index()
           .groupby(["set", "y"]).correct.agg(["mean", "count"]).reset_index())
    rec["class"] = rec.y.map(dict(enumerate(CLASSES)))
    rec = rec.rename(columns={"mean": "recall_mean_over_sources", "count": "n_sources"})
    rec[["set", "class", "recall_mean_over_sources", "n_sources"]].to_csv(out / "per_class_recall.csv", index=False)

    err = six[~six.correct].copy()
    n_fold = six.groupby(["set", "fold"]).size().rename("n")
    c = err.groupby(["set", "fold", "y", "pred"]).size().rename("k").reset_index().join(n_fold, on=["set", "fold"])
    c["share"] = c.k / c.n
    top = (c.groupby(["set", "y", "pred"]).share.sum() / six.groupby("set").fold.nunique()).rename(
        "mean_share_of_source").reset_index()
    top["true"] = top.y.map(dict(enumerate(CLASSES)))
    top["predicted"] = top.pred.map(dict(enumerate(CLASSES)))
    top = top.sort_values(["set", "mean_share_of_source"], ascending=[True, False])
    top.groupby("set").head(6)[["set", "true", "predicted", "mean_share_of_source"]].to_csv(
        out / "top_confusions.csv", index=False)

    b = p[p.task == "bin"]
    rows = []
    for (s, f), g in b.groupby(["set", "fold"]):
        h, d = g[g.y == 0], g[g.y == 1]
        rows.append({"set": s, "source": f, "healthy_recall": (h.pred == 0).mean() if len(h) else None,
                     "disease_detection": (d.pred == 1).mean() if len(d) else None})
    pd.DataFrame(rows).to_csv(out / "binary_per_source.csv", index=False)
    print(rec.pivot(index="class", columns="set", values="recall_mean_over_sources").round(2))
    print(top.groupby("set").head(4)[["set", "true", "predicted", "mean_share_of_source"]].round(3).to_string(index=False))
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
