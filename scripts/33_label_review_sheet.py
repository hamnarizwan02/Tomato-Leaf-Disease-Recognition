"""Stage 33: blind label-review sheet for the suspected label errors.

Builds one self-contained HTML page (images embedded) that a reviewer opens in a browser. Each image gets the six
class buttons plus "unsure / not a tomato leaf". The page shows NO dataset label, NO audit flag and NO file name:
it mixes the suspect images (confident-learning flags + septoria files named "early blight") with an equal-sized
random sample of unflagged images, in random order. Answers are kept in the page and exported as a CSV
(review_<name>.csv) with the anonymous item id. The key (item id -> path, dataset label, why it is in the sheet) is
written separately and must not be shown to reviewers until all reviews are in.

    python scripts/33_label_review_sheet.py --out F:/NUST/ML/code/mid/label_review

Then score: python scripts/33_label_review_sheet.py --score --out F:/NUST/ML/code/mid/label_review (reads review_*.csv).
"""
import argparse
import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config  # noqa: E402

CLASSES = ["early_blight", "late_blight", "septoria_leaf_spot", "leaf_mold", "yellow_leaf_curl_virus", "healthy"]
NICE = {"early_blight": "Early blight", "late_blight": "Late blight", "septoria_leaf_spot": "Septoria leaf spot",
        "leaf_mold": "Leaf mold", "yellow_leaf_curl_virus": "Yellow leaf curl virus", "healthy": "Healthy",
        "unsure": "Unsure / not usable"}


def thumb(path: Path, side: int = 360) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode()


def build(out: Path, seed: int):
    cfg = load_config()
    root = Path(cfg["paths"]["data_root"])
    repo = Path(__file__).resolve().parents[1]
    audit = pd.read_csv(repo / "results" / "label_audit.csv")
    flagged = audit[audit.confident_learning_flag]
    named = audit[(audit.label == "septoria_leaf_spot") & audit.path.str.lower().str.contains("early")]
    suspect = pd.concat([flagged.assign(reason="confident-learning flag"),
                         named.assign(reason="septoria file named early blight")])
    suspect = suspect.groupby("path", as_index=False).agg({"label": "first", "reason": " + ".join})
    rng = np.random.default_rng(seed)
    pool = audit[~audit.path.isin(suspect.path)]
    control = pool.iloc[rng.choice(len(pool), size=min(len(suspect), len(pool)), replace=False)]
    items = pd.concat([suspect, control[["path", "label"]].assign(reason="control (not flagged)")], ignore_index=True)
    items = items.iloc[rng.permutation(len(items))].reset_index(drop=True)
    items.insert(0, "item", [f"I{i + 1:03d}" for i in range(len(items))])
    out.mkdir(parents=True, exist_ok=True)
    items.to_csv(out / "KEY_do_not_show_reviewers.csv", index=False)

    cards = []
    for r in items.itertuples():
        btns = "".join(f'<button data-v="{c}">{NICE[c]}</button>' for c in CLASSES + ["unsure"])
        cards.append(f'<div class="card" id="{r.item}"><div class="id">{r.item}</div>'
                     f'<img loading="lazy" src="data:image/jpeg;base64,{thumb(root / r.path)}" alt="{r.item}">'
                     f'<div class="btns">{btns}</div></div>')
    html = TEMPLATE.replace("__N__", str(len(items))).replace("__CARDS__", "\n".join(cards))
    (out / "label_review.html").write_text(html, encoding="utf-8")
    print(f"{len(suspect)} suspect + {len(control)} control images -> {out / 'label_review.html'}")


def score(out: Path):
    key = pd.read_csv(out / "KEY_do_not_show_reviewers.csv")
    files = sorted(out.glob("review_*.csv"))
    if not files:
        sys.exit("no review_*.csv files found")
    rows = []
    for f in files:
        r = pd.read_csv(f).rename(columns={"answer": f.stem})
        key = key.merge(r[["item", f.stem]], on="item", how="left")
        rows.append(f.stem)
    ans = key[rows]
    key["n_reviews"] = ans.notna().sum(1)
    key["majority"] = ans.mode(axis=1)[0]
    key["agree_all"] = ans.nunique(axis=1).eq(1) & key.n_reviews.eq(len(rows))
    key["majority_differs_from_label"] = key.majority.notna() & key.majority.ne(key.label) & key.majority.ne("unsure")
    key.to_csv(out / "review_scored.csv", index=False)
    summ = key.groupby(key.reason.str.startswith("control"))["majority_differs_from_label"].agg(["sum", "count"])
    summ.index = summ.index.map({True: "control", False: "suspect"})
    s = {"reviewers": rows, "relabel_candidates_unanimous": int((key.agree_all & key.majority_differs_from_label).sum()),
         "by_group": summ.to_dict(orient="index")}
    (out / "review_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Blind label review</title>
<style>
:root{--bg:#fafaf8;--ink:#1d1d1b;--mut:#6b6b66;--line:#dedcd6;--acc:#2a78d6;--card:#fff}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--ink:#ecebe7;--mut:#a3a29c;--line:#34332f;--acc:#6aa6ec;--card:#1f1f1d}}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:12px 16px;z-index:2;
display:flex;flex-wrap:wrap;gap:10px;align-items:center}
header h1{font-size:17px;margin:0 12px 0 0}#prog{color:var(--mut)}
input,header button{font:inherit;padding:6px 10px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--ink)}
header button{background:var(--acc);color:#fff;border-color:var(--acc);cursor:pointer}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px;padding:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px}
.card.done{border-color:var(--acc)}.id{font-size:12px;color:var(--mut);margin-bottom:6px}
img{width:100%;height:280px;object-fit:contain;background:#0001;border-radius:4px}
.btns{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.btns button{font:inherit;font-size:13px;padding:5px 8px;border:1px solid var(--line);border-radius:5px;background:transparent;color:var(--ink);cursor:pointer}
.btns button.on{background:var(--acc);border-color:var(--acc);color:#fff}
p.note{margin:12px 16px 0;color:var(--mut);max-width:70ch}
</style></head><body>
<header><h1>Blind label review</h1><input id="who" placeholder="Your name"><span id="prog"></span>
<button id="dl">Download my answers (CSV)</button></header>
<p class="note">__N__ tomato leaf photos. For each one, pick the disease you see, or "Unsure / not usable".
Work alone and do not look up the file names. Answers are kept in this browser until you download them.</p>
<main>__CARDS__</main>
<script>
const KEY='label-review-v1';let A={};try{A=JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){}
const who=document.getElementById('who');try{who.value=localStorage.getItem(KEY+'-who')||''}catch(e){}
who.oninput=()=>{try{localStorage.setItem(KEY+'-who',who.value)}catch(e){}};
function paint(){document.querySelectorAll('.card').forEach(c=>{const v=A[c.id];c.classList.toggle('done',!!v);
c.querySelectorAll('.btns button').forEach(b=>b.classList.toggle('on',b.dataset.v===v))});
document.getElementById('prog').textContent=Object.keys(A).length+' / __N__ answered'}
document.querySelectorAll('.btns button').forEach(b=>b.onclick=()=>{const id=b.closest('.card').id;
A[id]=b.dataset.v;try{localStorage.setItem(KEY,JSON.stringify(A))}catch(e){};paint()});
document.getElementById('dl').onclick=()=>{const name=(who.value||'reviewer').trim().replace(/[^A-Za-z0-9_-]+/g,'_');
const rows=['item,answer'].concat(Object.entries(A).sort().map(([k,v])=>k+','+v));
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.join('\\n')],{type:'text/csv'}));
a.download='review_'+name+'.csv';a.click()};paint();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    score(Path(a.out)) if a.score else build(Path(a.out), a.seed)


if __name__ == "__main__":
    main()
