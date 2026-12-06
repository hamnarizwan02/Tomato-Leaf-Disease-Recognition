"""Stage 30: capture-session grouping (sensitivity check for the main protocol).

Photos taken by the same camera within a few minutes of each other usually show the same plant from a slightly
different angle. The duplicate rule (scripts/02) does not link them, so they can fall on both sides of a grouped split.
This stage reads the EXIF capture time and camera model of every raw image and merges duplicate groups of the SAME
class whose photos are linked by a chain of captures at most --gap seconds apart on the same camera model. Images
without an EXIF time keep their group.

    python scripts/30_session_groups.py --gap 60 300

Outputs (results_dir/session/): exif.csv (path, time, camera), session_summary.json, and one manifest per gap,
manifest_session_<gap>s.csv, identical to data/manifest.csv except the `group` column (same paths, same order, so the
feature caches are reused). Run the protocol on it with TOMATO_MANIFEST=<that file>.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402
from src.data import load_manifest  # noqa: E402


def exif_time_camera(path: Path):
    try:
        ex = Image.open(path).getexif()
        t = ex.get_ifd(0x8769).get(36867) or ex.get(306)
        cam = f"{ex.get(271, '')} {ex.get(272, '')}".strip()
        return (datetime.strptime(str(t).strip(), "%Y:%m:%d %H:%M:%S") if t else None), cam
    except Exception:
        return None, ""


def session_groups(df: pd.DataFrame, gap: float) -> tuple[np.ndarray, dict]:
    """Union-find over duplicate groups: same class, same camera, consecutive captures <= gap seconds apart."""
    groups = df["group"].values.copy()
    parent = {g: g for g in np.unique(groups)}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    links = 0
    t = df[df["time"].notna()].sort_values("time")
    for (_, _), g in t.groupby(["label", "camera"]):
        g = g.sort_values("time")
        times, grp = g["time"].values, g["group"].values
        for i in range(1, len(g)):
            if (times[i] - times[i - 1]) / np.timedelta64(1, "s") <= gap:
                a, b = find(grp[i - 1]), find(grp[i])
                if a != b:
                    parent[b] = a
                    links += 1
    new = np.array([find(g) for g in groups])
    sizes = pd.Series(new).value_counts()
    return new, {"gap_s": gap, "merges": links, "groups_before": int(len(np.unique(groups))),
                 "groups_after": int(len(np.unique(new))), "largest_group": int(sizes.max()),
                 "images_in_merged_groups": int(sizes[sizes > 1].sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap", type=float, nargs="+", default=[60, 300])
    args = ap.parse_args()
    cfg = load_config()
    root = Path(cfg["paths"]["data_root"])
    out = Path(cfg["paths"]["results_dir"]) / "session"
    out.mkdir(parents=True, exist_ok=True)

    df = load_manifest(cfg)
    tc = [exif_time_camera(root / p) for p in df["path"]]
    df["time"] = pd.to_datetime([t for t, _ in tc])
    df["camera"] = [c for _, c in tc]
    df[["path", "label", "group", "time", "camera"]].to_csv(out / "exif.csv", index=False)

    summary = {"n_images": int(len(df)), "n_with_exif_time": int(df["time"].notna().sum()),
               "n_with_exif_time_per_class": df[df["time"].notna()]["label"].value_counts().to_dict(), "runs": []}
    base = pd.read_csv(cfg["paths"]["manifest"])
    for gap in args.gap:
        new, s = session_groups(df, gap)
        m = base.copy()
        assert (m["path"].values == df["path"].values).all()
        m["group"] = new
        m.to_csv(out / f"manifest_session_{int(gap)}s.csv", index=False)
        summary["runs"].append(s)
        print(s)
    (out / "session_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("wrote", out)


if __name__ == "__main__":
    main()
