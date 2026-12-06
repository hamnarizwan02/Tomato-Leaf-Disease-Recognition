"""Stage 31: reconcile the two PlantDoc overlap counts.

- Cross-dataset stage (scripts/20): 263 of the 830 raw files are the best match of at least one of the 580 PlantDoc
  images in our six classes (270 PlantDoc files overlap).
- Multi-source stage (scripts/24): 296 of the 813 manifest images have a duplicate pair with ANY PlantDoc tomato image
  (pd_raw).
This stage compares the two sets image by image and explains every difference.

    python scripts/31_reconcile_plantdoc_overlap.py \
        --p3 F:/NUST/ML/runs/p3_cross_dataset/results/cross_dataset/plantdoc/overlap_with_raw.csv \
        --p4 F:/NUST/ML/runs/p4_multisource/sources --out F:/NUST/ML/runs/p5_final/results/plantdoc_reconcile
"""
import argparse
import json
from pathlib import Path

import pandas as pd

PRE = "Tomato Dataset/Dataset (raw)/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3", required=True)
    ap.add_argument("--p4", required=True)
    ap.add_argument("--manifest", default=str(Path(__file__).resolve().parents[1] / "data" / "manifest.csv"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    o = pd.read_csv(a.p3)
    A = set(o[o.overlap].best_raw_path)
    m = pd.read_csv(Path(a.p4) / "manifest_sources.csv")
    B = set(m[m.source == "pd_raw"].path.str.replace(PRE, "", regex=False))
    mf = pd.read_csv(a.manifest).set_index("path")
    d = pd.read_csv(Path(a.p4) / "dropped_cross_source.csv")
    gA = set(mf.loc[[p for p in A if p in mf.index], "group"])

    rows = []
    for p in sorted(A | B):
        if p in A and p in B:
            why = "in both"
        elif p in A:
            why = "removed image (cross-class copy), not in the 813" if p not in mf.index else "first count only"
        elif mf.loc[p, "group"] in gA:
            why = "copy in a duplicate group already matched (first count keeps one best match per PlantDoc file)"
        else:
            partners = d[d.kept_copy == PRE + p]
            pdp = partners[partners.source == "plantdoc"]
            why = ("matched only to PlantDoc classes outside our six" if len(pdp) and pdp.label6.isna().all()
                   else "linked to PlantDoc through another image")
        rows.append({"path": p, "in_first_count": p in A, "in_second_count": p in B, "reason": why})
    r = pd.DataFrame(rows)
    r.to_csv(out / "plantdoc_overlap_reconcile.csv", index=False)
    s = {"first_count": len(A), "second_count": len(B), "reasons": r.reason.value_counts().to_dict()}
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
