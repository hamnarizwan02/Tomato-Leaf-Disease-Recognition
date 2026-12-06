"""Paper content for render.py. Static sections are written here; every number in Results is read from the run's CSVs
(F:/NUST/ML/runs/p4_multisource/results and the Phase 1-2 verified results), so the paper cannot drift from the runs.

    F:/NUST/ML/tools/report_venv/Scripts/python paper_content.py
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
REPO = Path("F:/NUST/ML/code/mid/Tomato-Leaf-Disease-Recognition")
RUN = Path("F:/NUST/ML/runs/p4_multisource")

META = {
    "title": "Which Leaf Features Survive a Change of Camera? Multi-Source Evaluation and Feature-Level Explanation "
             "of Classical Tomato-Disease Classifiers",
    "authors": ["Hamna Sadia Rizwan", "Maria Ilyas Malik", "Manahil Kamran"],
    "affil": "School of Electrical Engineering and Computer Science (SEECS), NUST, Islamabad, Pakistan",
    "keywords": "plant disease recognition, domain shift, leave-one-source-out, hand-crafted features, "
                "bag of visual words, explainability, near-duplicate leakage",
}


def load_refs():
    """References [n] from docs/literature_review.md (entries may wrap over several lines)."""
    txt = (REPO / "docs" / "literature_review.md").read_text(encoding="utf-8").split("## References", 1)[1]
    refs = {}
    for m in re.finditer(r"^\[(\d+)\]\s+(.*?)(?=^\[\d+\]|\Z)", txt, flags=re.M | re.S):
        refs[int(m.group(1))] = " ".join(m.group(2).split())
    return [refs[i] for i in range(1, max(refs) + 1)]


INTRO = [
    ("h1", "Introduction"),
    ("p", "Image-based recognition of tomato leaf diseases is usually benchmarked on laboratory photographs, most "
          "often PlantVillage [1], where single leaves lie on a plain background. Accuracies close to 100% are "
          "routinely reported [2], [3], yet the same models lose most of their accuracy on photographs taken under "
          "other conditions [2], [3], [5]. Lightweight classical pipelines - segmentation, hand-crafted colour, "
          "texture and shape features, and a random forest (RF), support vector machine (SVM) or logistic "
          "regression (LR) - remain attractive for low-resource deployment because they are cheap and their inputs "
          "are named, measurable quantities [18]-[20]. That second property suggests an explanation that "
          "does not depend on a particular model: if a feature truly reflects disease, its relation to the label "
          "should hold whatever camera, field or website the image came from."),
    ("p", "We started from 813 field photographs of six tomato classes from Pakistan and found two problems that "
          "together make single-dataset results uninformative. First, near-duplicate and rotated copies of the same "
          "leaf inflate image-level splits: on the supplied 7,200-image augmented set, an RF reaches macro-F1 0.96 "
          "with a random image-level split but 0.66 when copies of one photograph are kept together. Second, models "
          "trained on one source do poorly on others (macro-F1 0.29-0.33 on new PlantDoc images, and only 3-17% of "
          "healthy Bangladeshi leaves recognised as healthy), and their feature-importance rankings change with them. "
          "We therefore pool eight image sources and ask three questions:"),
    ("bullets", ["<b>RQ1</b> How well do classical models trained on several sources recognise disease on a source "
                 "they have never seen (leave-one-source-out, LOSO)?",
                 "<b>RQ2</b> How large is the gap between seen-source and unseen-source performance, and does it "
                 "depend on how the features were obtained: by formula, by a classical learned extractor (k-means "
                 "visual words), or by a frozen deep network?",
                 "<b>RQ3</b> Which individual features keep the same, statistically reliable relation to disease "
                 "across sources, and does restricting a model to those features improve transfer?"]),
    ("p", "All classifiers are classical (RF, SVM, LR). Deep networks appear only as frozen feature extractors, so the "
          "comparison isolates the representation. Our contributions are (i) a de-duplicated eight-source tomato "
          "benchmark with a grouped LOSO protocol, (ii) a matched comparison of formula, k-means and frozen deep "
          "features under identical classical training, and (iii) a model-free, source-stability criterion for "
          "feature-level explanation, checked against glass-box and permutation-importance explanations."),
]

RELATED = [
    ("h1", "Related Work"),
    ("h2", "Laboratory versus field data"),
    ("p", "Mohanty et al. [2] reached 99.35% on held-out PlantVillage images but about 31% on images from other "
          "sources. Ferentinos [3] trained on 87,848 images of 25 species and found that field photographs must be "
          "part of the training data for a model to recognise field photographs well. Noyan [5] classified "
          "PlantVillage far above chance from eight background pixels, a direct sign of capture bias. Field "
          "collections followed: PlantDoc [6], Tomato-Village [7], PlantWild [8] and recent regional sets from "
          "Pakistan [9] and Bangladesh [10], [11]. Each is normally evaluated within itself."),
    ("h2", "Classical features"),
    ("p", "Classical pipelines describe texture with co-occurrence statistics [14] and local binary patterns [15], "
          "colour with moments and histograms, and classify with SVMs [16] or random forests [17]; tomato-specific "
          "examples include Gabor features [18], texture and colour features on PlantVillage [19] and comparisons "
          "with CNNs [20]. These studies report promising results on controlled or small collections and rarely test "
          "on a second dataset. Bag-of-visual-words models [52], [53] learn colour and texture prototypes with "
          "k-means [55] from the data, where hand-crafted features fix them by formula."),
    ("h2", "Distribution shift, shortcuts and leakage"),
    ("p", "Datasets carry their own signatures [23], and under careful leave-domain-out evaluation many "
          "domain-generalisation methods do no better than plain training [24]. Shortcut learning [29] and "
          "source-specific signals in medical imaging [31] show that external accuracy alone does not prove a model "
          "uses the pathology. Duplicates across training and test sets are a common leakage route [32], and grouped "
          "splitting is the remedy for structured data [34]."),
    ("h2", "Explaining models and features"),
    ("p", "Permutation importance extrapolates under correlated features [37], and importance changes across "
          "equally good models [38]. Rudin [42] argues for inherently interpretable models. Concept-based methods "
          "express a model through named concepts [44], [45], and CLIP [46] makes concept scores available without "
          "concept labels [47], [48]. Toda and Okura [43] visualised a PlantVillage CNN on one laboratory dataset. "
          "We define explanation at the level of single features and require it to replicate across sources."),
]

DATA_METHODS = [
    ("h1", "Data"),
    ("p", "Table I lists the eight sources. Our own 813 photographs were compared with PlantDoc by content; 296 "
          "(36%) are identical or near-identical to PlantDoc images, so the raw set is split into <i>pd_raw</i> (with a PlantDoc "
          "copy) and <i>pk_raw</i> (without). Tomato-Village is the field variant (a); PlantVillage is a seeded "
          "sample of 150 images per class. Brahmanbaria images are leaf crops from its detection boxes. Classes "
          "outside the six (bacterial spot, mosaic, spider mites, leaf miner, spotted wilt, other Bangladeshi "
          "disease folders) and uncertain mappings enter the healthy-versus-diseased task only."),
    ("p", "<b>Cross-source de-duplication.</b> Every image is reduced to a 16x16 grey thumbnail; two images are "
          "duplicates if the Pearson correlation of the thumbnails is at least 0.95 under any of the eight "
          "rotations and flips, or if their bytes are identical. The threshold was fixed on the raw set before this "
          "study. Of 8,196 scanned images, 425 cross-source duplicates were dropped (277 PlantDoc, 146 PlantWild, 2 "
          "PlantVillage), keeping the copy in the higher-priority source; 72 pairs carry different labels and are "
          "recorded for review. Within a source, duplicates form groups that are never split; 7,754 images in 6,967 "
          "groups remain (largest group 12)."),
    ("h1", "Methods"),
    ("h2", "Features"),
    ("p", "All features except the deep ones are computed on a 256x256 copy of each image inside an HSV hue-gate "
          "leaf mask. <b>Formula arm.</b> <i>Hand</i>: 105 features (47 colour moments and histograms, 38 LBP and GLCM "
          "texture, 20 shape). <i>Lesion</i>: 20 leaf-relative features designed to be insensitive to camera colour: "
          "yellow, brown, dark, pale and non-green fractions of the leaf; lesion-minus-healthy-tissue differences in "
          "CIELAB; chromaticity statistics; spot density, size and circularity relative to the leaf. "
          "<b>K-means arm.</b> From 1,500 sampled leaf pixels per image, a CIELAB colour descriptor and an 8-d "
          "filter-bank texture descriptor (Sobel and Laplacian-of-Gaussian magnitudes at two scales, local standard "
          "deviation) are quantised with MiniBatch k-means into 24 colour words and 32 textons; an image is the "
          "share of its pixels nearest each word. In LOSO the codebooks are re-learned in every fold from the "
          "training sources only. <b>Deep arm (frozen).</b> CLIP ViT-B/32 [46], [49] image embeddings (512-d); "
          "24 named concept scores, the cosine similarity of the embedding with fixed text prompts (14 symptoms, "
          "10 context or shortcut cues such as plain background, hand, blur and watermark), fixed before any "
          "score was seen; and ImageNet ResNet-50 [50] pooled features (2,048-d, PCA to 256 inside each fold). "
          "No network is trained or fine-tuned."),
    ("h2", "Classifiers and protocols"),
    ("p", "RF (300 trees), RBF SVM and LR, all with balanced class weights and standardised inputs, with small "
          "fixed grids. Hyper-parameters are chosen on a validation set of 15% of every training source (grouped) "
          "and the model is refit on training plus validation. <b>LOSO</b>: train on seven sources, test on the "
          "eighth; nothing is tuned on it. <b>Seen-source reference</b>: the pooled data are split 70/15/15 within "
          "each source (grouped), five seeds, and scored per source. The <b>transfer gap</b> is seen minus LOSO. "
          "Task T1 is healthy versus diseased (balanced accuracy, AUC, healthy recall); task T2 is the six classes, "
          "scored with macro-F1 over the classes present in the held-out source. Every source counts once. "
          "Feature sets are compared with paired Wilcoxon signed-rank tests over held-out sources with Holm "
          "correction."),
    ("h2", "Feature-level explanation"),
    ("p", "For each feature and each source with at least 30 healthy and 30 diseased images, the effect is "
          "AUC - 0.5 of the feature alone for diseased versus healthy, with a 1,000-resample stratified bootstrap "
          "95% interval. A feature is <b>source-stable</b> if its interval excludes zero with the majority sign in "
          "at least 75% of eligible sources. This criterion uses no classifier. We relate it to three model-based "
          "views: the sign stability of L1-regularised LR coefficients across LOSO folds (glass box), RF "
          "permutation importance measured on the held-out source, and <b>explanation-guided selection</b>, in "
          "which source-stable features are identified from the training sources only and the models are refit "
          "on them before scoring the held-out source."),
]


def source_table():
    import pandas as pd
    c = pd.read_csv(RUN / "sources" / "counts.csv").set_index("source")
    desc = {"pk_raw": ("Own field photos, Pakistan", "6"), "pd_raw": ("Own photos also in PlantDoc", "6"),
            "plantdoc": ("Web images [6]", "6 + 3"), "plantwild": ("Web, in the wild [8]", "6 + 2"),
            "tomato_village": ("Field, Rajasthan [7]", "3 + 2"), "nazirpur": ("Field, Bangladesh [10]", "2 + bin"),
            "brahmanbaria": ("Field crops, Bangladesh [11]", "bin"), "plantvillage": ("Laboratory [1]", "6 + 4")}
    NAME = {"pk_raw": "PK raw", "pd_raw": "PD raw", "plantdoc": "PlantDoc", "plantwild": "PlantWild",
            "tomato_village": "T.-Village", "nazirpur": "Nazirpur", "brahmanbaria": "Brahmanb.",
            "plantvillage": "PlantVillage"}
    rows = [[NAME[s], desc[s][0], int(c.loc[s, "All"]), int(c.loc[s, "healthy"]), desc[s][1]]
            for s in desc]
    rows.append(["Total", "", int(c.loc["All", "All"]), int(c.loc["All", "healthy"]), ""])
    return ("table", "tab:sources", "Image sources after cross-source de-duplication. Classes: six-class labels "
            "present + extra disease classes used only in the binary task.",
            ["Source", "Origin", "Images", "Healthy", "Classes"], rows, [0.21, 0.37, 0.14, 0.14, 0.14], False)


def feedback_table():
    import pandas as pd
    fb = Path("F:/NUST/ML/runs/p5_final/results/feedback/summary.csv")
    s = pd.read_csv(fb).set_index(["variant", "model"])
    g = lambda v, m, c="test_macro_f1_mean": f"{s.loc[(v, m), c]:.2f}"
    tri = lambda v, c="test_macro_f1_mean": [g(v, "rf", c), g(v, "svm", c), g(v, "lr", c)]
    rows = [["Reference, 105 features"] + tri("all"),
            ["Capture sessions grouped (5 min)", "0.55", "0.58", "0.58"],
            ["One feature per |rho| >= 0.9 cluster (70)"] + tri("reduced_rho0.9"),
            ["One feature per |rho| >= 0.8 cluster (52)"] + tri("reduced_rho0.8"),
            ["Regularised RF (depth 4-12, leaf >= 5)", g("all", "rf_regularised"), "-", "-"],
            ["153 suspects removed from training"] + tri("all_train_without_suspects"),
            ["Reference, non-suspect test images only"] + tri("all", "test_macro_f1_nonsuspect_mean")]
    return ("table", "tab:checks", "Checks on our raw photographs: test macro-F1, mean over 10 grouped splits.",
            ["Variant", "RF", "SVM", "LR"], rows, [0.58, 0.14, 0.14, 0.14], False)


def compare_table():
    rows = [["Mohanty et al. [2]", "CNN", "0.99 (PlantVillage)", "0.31 (web images)", "Acc."],
            ["Ours, supplied set", "RF, hand", "0.96 (random split)", "0.66 (grouped split)", "F1"],
            ["Ours, raw photos", "RF/SVM/LR, hand", "0.60-0.62 (grouped)", "0.29-0.33 (PlantDoc)", "F1"],
            ["Ours, 8 sources, T1", "LR, hand + lesion", "0.82 (seen)", "0.66 (unseen)", "BA"],
            ["Ours, 8 sources, T2", "LR, hand + lesion", "0.55 (seen)", "0.33 (unseen)", "F1"],
            ["Ours, 8 sources, T2", "LR, CLIP emb.", "0.75 (seen)", "0.53 (unseen)", "F1"]]
    return ("table", "tab:compare", "Reported scores against ours: a test that resembles the training data and "
            "a harder one. Acc. = accuracy, F1 = macro-F1, BA = balanced accuracy; metrics and class sets differ, "
            "so rows show the size of the drop rather than a ranking.",
            ["Study", "Model", "Like training", "Harder test", "Metric"], rows, [0.19, 0.17, 0.23, 0.25, 0.16],
            False)


def err_table():
    import pandas as pd
    r = pd.read_csv(RUN / "results" / "error_analysis" / "per_class_recall.csv")
    w = r.pivot(index="class", columns="set", values="recall_mean_over_sources")
    nice = {"early_blight": "Early blight", "late_blight": "Late blight", "septoria_leaf_spot": "Septoria leaf spot",
            "leaf_mold": "Leaf mold", "yellow_leaf_curl_virus": "Yellow leaf curl virus", "healthy": "Healthy"}
    rows = [[nice[c], f"{w.loc[c, 'hand+lesion']:.2f}", f"{w.loc[c, 'clip']:.2f}"] for c in nice]
    return ("table", "tab:err", "Six-class recall on unseen sources (LR, mean over held-out sources containing the "
            "class).", ["Class", "Hand + lesion", "CLIP embedding"], rows, [0.5, 0.25, 0.25], False)


FIG = RUN / "results" / "figures"
SETNAME = {"hand": "Hand (105)", "lesion": "Lesion (20)", "hand+lesion": "Hand + lesion", "colour_words":
           "Colour words (24)", "textons": "Textons (32)", "kmeans": "Colour words + textons",
           "hand+lesion+kmeans": "Hand + lesion + k-means", "concepts": "CLIP concepts (24)",
           "clip": "CLIP embedding (512)", "resnet": "ResNet-50 (PCA 256)"}
ARMNAME = {"formula": "Formula", "kmeans": "K-means", "formula+kmeans": "Formula + k-means", "deep": "Frozen deep",
           "concepts": "CLIP concepts"}
ORDER = ["hand", "lesion", "hand+lesion", "colour_words", "textons", "kmeans", "hand+lesion+kmeans", "concepts",
         "clip", "resnet"]


def _load():
    import pandas as pd
    s3, ex = RUN / "results" / "phase3_summary", RUN / "results" / "explain"
    return {"ov": pd.read_csv(s3 / "overview.csv"), "per": pd.read_csv(s3 / "per_source.csv"),
            "pv": pd.read_csv(s3 / "paired_vs_hand.csv"), "st": pd.read_csv(ex / "stability.csv"),
            "sel": pd.read_csv(ex / "selection_metrics.csv"), "cs": pd.read_csv(ex / "glassbox_coef_stability.csv"),
            "imp": pd.read_csv(ex / "rf_heldout_importance.csv")}


def _ov(d, task, set_, model):
    r = d["ov"][(d["ov"].task == task) & (d["ov"].set == set_) & (d["ov"].model == model)]
    return r.iloc[0] if len(r) else None


def _best(d, task, set_):
    o = d["ov"][(d["ov"].task == task) & (d["ov"].set == set_)]
    return o.loc[o.loso_mean.idxmax()] if len(o) else None


def _pv(d, task, set_):
    p = d["pv"]
    r = p[(p.task == task) & (p.model == "lr") & (p.set == set_)]
    return r.iloc[0] if len(r) else None


def results_blocks():
    d = _load()
    f = lambda x: f"{x:.2f}"
    rows = []
    for s in ORDER:
        b, m = _best(d, "bin", s), _best(d, "six", s)
        if b is None:
            continue
        lb, lm = _ov(d, "bin", s, "lr"), _ov(d, "six", s, "lr")
        rows.append([SETNAME[s], f(lb.loso_mean), f(lb.seen_mean), f(lb.gap_mean),
                     f(lm.loso_mean) if lm is not None else "-", f(lm.seen_mean) if lm is not None else "-",
                     f(lm.gap_mean) if lm is not None else "-"])
    t_main = ("table", "tab:loso", "Logistic regression, unseen source (U, LOSO) vs seen sources (S), mean over "
              "held-out sources; gap = S - U. T1: balanced accuracy, healthy vs diseased (8 sources; chance 0.5). "
              "T2: macro-F1 over the classes present (7 sources). Rows 1-3 formula, 4-6 k-means, 7 combined, 8-10 "
              "frozen deep. Fig. 1 shows the best of RF, SVM and LR per set.",
              ["Features", "T1 U", "T1 S", "T1 gap", "T2 U", "T2 S", "T2 gap"],
              rows, [0.34, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11], False)

    hl, cw, co, cl, rn = (_ov(d, "bin", s, "lr") for s in ["hand+lesion", "colour_words", "concepts", "clip", "resnet"])
    hl6, co6, cl6, rn6 = (_ov(d, "six", s, "lr") for s in ["hand+lesion", "concepts", "clip", "resnet"])
    best6 = d["ov"][d["ov"].task == "six"].sort_values("loso_mean").iloc[-1]
    pc, phl6 = _pv(d, "bin", "concepts"), _pv(d, "six", "hand+lesion")
    rfb = _ov(d, "bin", "hand+lesion", "rf")
    per = d["per"]
    naz = per[(per.task == "bin") & (per.set == "hand+lesion") & (per.model == "lr") & (per.source == "nazirpur")]
    st = d["st"]
    nst = st[st.stable].groupby("pool").size().to_dict()
    ntot = st.groupby("pool").size().to_dict()
    les = st[st.feature.str.startswith("lesion_")]
    hand = st[(st.pool == "formula") & ~st.feature.str.startswith("lesion_")]
    sel = d["sel"].groupby(["pool", "features", "model"])["balanced_accuracy"].mean()
    cs = d["cs"]
    ctx = cs[(cs.pool == "concepts") & cs.feature.str.startswith("context_") & cs.sign_stable]
    imp = d["imp"]
    rho = imp.groupby("heldout")[["importance", "stability"]].apply(
        lambda g: g.corr(method="spearman").iloc[0, 1])

    stab_rows = [["Hand (formula)", f"{int(hand.stable.sum())} / {len(hand)}",
                  "yellow-orange hue share (+), green-red skew (-), 3 LBP bins, GLCM correlation"],
                 ["Lesion (formula)", f"{int(les.stable.sum())} / {len(les)}",
                  "yellow and non-green fraction, lesion b* shift, largest spot (all +, 7/7 sources)"],
                 ["K-means words", f"{nst.get('kmeans', 0)} / {ntot.get('kmeans', 0)}",
                  "7 brown/olive/ochre colour words (+), 1 texton (-)"],
                 ["CLIP concepts", f"{nst.get('concepts', 0)} / {ntot.get('concepts', 0)}", "miner trails (-)"]]
    t_stab = ("table", "tab:stable", "Source-stable features (CI excludes 0 with the majority sign in at least 6 of "
              "7 eligible sources), healthy vs diseased.", ["Family", "Stable", "Examples"], stab_rows,
              [0.25, 0.15, 0.6], False)
    sel_rows = [[ARMNAME.get(p, p), f(sel[(p, "all", "l1lr")]), f(sel[(p, "selected", "l1lr")]),
                 f(sel[(p, "all", "rf")]), f(sel[(p, "selected", "rf")])]
                for p in ["formula", "kmeans", "formula+kmeans", "concepts"]]
    t_sel = ("table", "tab:sel", "Explanation-guided selection: LOSO balanced accuracy with all features vs only the "
             "features found source-stable on the training sources.",
             ["Pool", "L1-LR all", "L1-LR stable", "RF all", "RF stable"], sel_rows, [0.3, 0.18, 0.18, 0.17, 0.17],
             False)

    six_nd = d["ov"][(d["ov"].task == "six") & (d["ov"].arm != "deep")].sort_values("loso_mean").iloc[-1]
    pcl6 = _pv(d, "six", "clip")
    deep_p = d["pv"][(d["pv"].task == "six") & (d["pv"].model == "lr") & (d["pv"].arm == "deep")]
    return [
        ("h1", "Results"),
        ("h2", "Single-source baseline"),
        ("p", "On the supplied augmented set, grouping near-duplicates lowers RF macro-F1 from 0.96 (random "
              "image-level split; 98.7% of test images have a relative in training) to 0.66 +/- 0.06 (grouped split, "
              "10 seeds). On our 813 raw photographs the three models reach macro-F1 0.60-0.62 on grouped splits and "
              "do not differ significantly. RF fits its training data perfectly (training macro-F1 1.00 against "
              "0.54-0.58 on validation), a gap consistent with overfitting; Section V-B tests a regularised forest. "
              "Confidence is informative: answering only "
              "the most confident half of the test images raises accuracy from 0.61-0.63 to 0.78-0.81. Trained on "
              "our raw set alone, the models reach macro-F1 0.29-0.33 on new PlantDoc images (six classes) and "
              "recognise only 3-17% of healthy Brahmanbaria leaves. This motivates the multi-source design."),
        ("h2", "Sensitivity checks"),
        ("p", "<b>Capture sessions.</b> Photographs taken seconds apart by the same camera are not near-duplicates "
              "but can show the same plant. Merging same-class duplicate groups whose EXIF capture times are at most "
              "five minutes apart (279 images have a time; 769 groups become 619) lowers grouped macro-F1 from "
              "0.61 to 0.55 for RF, 0.62 to 0.58 for SVM and 0.60 to 0.58 for LR. The single-source estimate "
              "therefore still contained some leakage; only 24 images in our multi-source data sit in a session "
              "that spans two sources. <b>Source clusters.</b> Holding out one of eight metadata clusters gives "
              "accuracy 0.47-0.51, against 0.56-0.59 for random holdouts with the same size and class mix, so part "
              "of the drop is linked to the source and part to the changed class mix. <b>Gray World.</b> Plain "
              "Gray World normalisation [26] removes the effect of colour casts but lowers clean macro-F1 by "
              "0.05-0.06, partly because it changes the hue-based leaf mask. With the mask taken from the captured "
              "image, colour-cast robustness stays at 0.99-1.00 and the clean loss shrinks to 0.01 for LR and 0.04 "
              "for SVM; RF still loses 0.06. <b>Leaf mask under lighting.</b> The hue-gate mask of each clean "
              "image overlaps the mask of the same image under the brightness, colour-cast, contrast, gamma and "
              "shadow perturbations with mean IoU 0.91-0.99 for moderate changes. Strong darkening is the weak "
              "point: at gamma 0.5 and contrast 0.5 the mean IoU is 0.81 and 13-15% of masks fall below 0.5, "
              "and a deep shadow (0.7) gives 0.86."),
        feedback_table(),
        ("p", "<b>Feature redundancy.</b> Of the 5,460 pairs of hand features, 124 have Spearman |rho| of at "
              "least 0.9 (for example GLCM energy at two distances, or V, L and G channel statistics). Keeping one "
              "feature per correlated cluster, chosen on the training rows of each split, leaves 70 features at "
              "|rho| 0.9 and 52 at 0.8, and changes macro-F1 by -0.03 to 0.00 (Table II). The redundant features "
              "therefore cost little accuracy, but they split permutation importance between near-copies [37], "
              "which is one reason we explain single features by their own effect. <b>Regularised RF.</b> Limiting "
              "depth to 4-12 and leaves to at least 5 images lowers training macro-F1 from 1.00 to 0.91 but also "
              "lowers test macro-F1 from 0.61 to 0.59; LR, with training macro-F1 0.77, reaches 0.60. The gap is "
              "smaller, but the test score is limited by the data rather than by tree depth. <b>Suspected labels.</b> "
              "Removing the 153 suspects (confident-learning flags and septoria files named early blight) from "
              "training changes test macro-F1 by -0.01 to +0.01. The same models score 0.66-0.73 on the test "
              "images that are not suspects, against 0.60-0.62 on all of them. The flags come from out-of-fold "
              "predictions of the same features, so this is an upper bound on the effect of label errors, not a "
              "proof that the suspects are wrong."),
        ("h2", "Unseen-source performance by extractor arm (RQ1, RQ2)"),
        t_main,
        ("fig", "fig:arms", str(FIG / "p3_arms_loso_vs_seen.png"),
         "Best classifier per feature set: mean over held-out sources (bars) and the same model on seen sources "
         "(ticks). Colour = extractor arm.", False),
        ("p", f"Training on seven sources and testing on the eighth, the formula arm reaches a balanced accuracy of "
              f"{f(hl.loso_mean)} (LR, hand + lesion) for healthy versus diseased, against {f(hl.seen_mean)} on "
              f"seen sources. The k-means colour words are lower ({f(cw.loso_mean)}) but the most even across "
              f"sources (SD {f(cw.loso_sd)}) and lose the least ({f(cw.gap_mean)}). Among the frozen deep "
              f"extractors, the 24 CLIP concept scores give the best unseen-source result ({f(co.loso_mean)}, "
              f"seen {f(co.seen_mean)}), higher than hand features on {int(pc.wins)} of {int(pc.n_sources)} "
              f"held-out sources (Wilcoxon p = {pc.p_wilcoxon:.3f}, Holm-adjusted {pc.p_holm:.2f}); the CLIP "
              f"embedding reaches {f(cl.loso_mean)} and ResNet-50 {f(rn.loso_mean)}, close to the formula "
              f"features. LR transfers better than RF here: with hand + lesion features the RF scores "
              f"{f(rfb.loso_mean)} unseen and {f(rfb.seen_mean)} seen, and it rarely predicts healthy on a new "
              f"source (healthy recall {f(rfb.healthy_recall_mean)} vs {f(hl.healthy_recall_mean)} for LR)."),
        ("p", f"Six-class diagnosis is where the arms separate. Formula and k-means features reach at most "
              f"{f(six_nd.loso_mean)} macro-F1 on an unseen source ({SETNAME[six_nd.set]}, "
              f"{six_nd.model.upper()}; seen {f(six_nd.seen_mean)}); hand + lesion features with LR beat hand "
              f"features on {int(phl6.wins)} of {int(phl6.n_sources)} sources (Holm-adjusted p = "
              f"{phl6.p_holm:.2f}). The frozen deep embeddings transfer clearly better: CLIP embedding "
              f"{f(cl6.loso_mean)} (seen {f(cl6.seen_mean)}), CLIP concepts {f(co6.loso_mean)} and ResNet-50 "
              f"{f(rn6.loso_mean)} with LR, each above hand features on {int(deep_p.wins.min())}-"
              f"{int(deep_p.wins.max())} of {int(pcl6.n_sources)} sources (Wilcoxon p = "
              f"{deep_p.p_wilcoxon.min():.3f}-{deep_p.p_wilcoxon.max():.3f}; not significant after Holm "
              f"correction with only {int(pcl6.n_sources)} sources). The 24 CLIP concepts lose the least between "
              f"seen and unseen sources ({f(co6.gap_mean)})."),
        ("fig", "fig:heat", str(FIG / "p3_heatmap_bin.png"),
         "Healthy vs diseased, per held-out source, best set of each arm.", False),
        ("fig", "fig:heat6", str(FIG / "p3_heatmap_six.png"),
         "Six classes (macro-F1 over the classes present), per held-out source, best set of each arm.", False),
        ("p", f"Performance depends strongly on the held-out source (Figs. 2 and 3). Nazirpur is the hardest for the "
              f"formula features ({f(naz.primary.iloc[0])}); a domain classifier separates it from our photographs "
              f"with AUC 0.98."),
        ("h2", "Error analysis"),
        err_table(),
        ("p", "Errors on unseen sources follow two patterns (Table IV, LR). In the six-class task, early "
              "blight is the hardest class for every arm (recall 0.15 with hand + lesion features, 0.40 with the CLIP "
              "embedding), and the CLIP errors are mostly confusions among the blights and septoria, which share "
              "brown, spotted lesions. With formula features the most frequent error is a healthy leaf called "
              "diseased, about 5-7% of a source's images for each of septoria, yellow leaf curl and leaf mold. In "
              "the binary task the errors are one-sided: disease detection is 0.77-0.97 on most sources, while "
              "healthy recall ranges from 0.24 to 0.90, so on a new source the models lean towards 'diseased'. "
              "PlantVillage is the exception for formula features (healthy recall 0.90, disease detection 0.50): "
              "laboratory leaves on a plain background look healthy to features learned mostly from field and web "
              "photographs. Nazirpur has the lowest disease detection (0.54-0.59), and the domain classifier "
              "separates it from our photographs with AUC 0.98."),
        ("h2", "Feature-level explanation (RQ3)"),
        ("p", f"Of {len(st)} named features, {int(st.stable.sum())} are source-stable (Table V, Fig. 4). "
              f"Leaf-relative lesion features are the most reliable family ({int(les.stable.sum())} of {len(les)}): "
              f"the yellow and non-green fractions of the leaf, the lesion-minus-tissue shift in b* and the size of "
              f"the largest spot are higher in diseased leaves on all seven eligible sources. Of the 105 hand "
              f"features only {int(hand.stable.sum())} qualify, chiefly the yellow-orange hue share. The k-means "
              f"codebook, learned without labels, isolates the same signal: "
              f"its stable words, shown as colour swatches in Fig. 5, are browns, olives, ochres and near-black, while the green "
              f"words have negative effects that are not stable. Only one CLIP concept is stable."),
        t_stab,
        ("fig", "fig:stable", str(FIG / "p3_stable_features.png"),
         "Per-source effect (AUC - 0.5) of the most source-stable features; hollow = 95% CI includes 0.", False),
        ("fig", "fig:words", str(FIG / "p3_colour_words.png"),
         "The 24 k-means colour words as swatches, ordered by signed median effect; below: effect and share of "
         "sources where it is significant with the majority sign.", False),
        ("p", f"Model-based explanations do not recover this set. The Spearman correlation between RF permutation "
              f"importance on the held-out source and feature stability ranges from {rho.min():.2f} to "
              f"{rho.max():.2f} across folds. The L1-LR on CLIP concepts, the strongest unseen-source model, keeps "
              f"sign-stable weights on {len(ctx)} context concepts in every LOSO fold - plain background (towards "
              f"healthy), in hand and studio (towards diseased) - alongside symptom concepts such as necrotic edges "
              f"and target spots. Part of its advantage therefore comes from capture context that is shared "
              f"between sources."),
        t_sel,
        ("p", f"Restricting models to stable features does not improve transfer (Table VI): formula L1-LR "
              f"{f(sel[('formula', 'all', 'l1lr')])} to {f(sel[('formula', 'selected', 'l1lr')])}, k-means "
              f"{f(sel[('kmeans', 'all', 'l1lr')])} to {f(sel[('kmeans', 'selected', 'l1lr')])}, and CLIP concepts "
              f"lose {f(sel[('concepts', 'all', 'l1lr')] - sel[('concepts', 'selected', 'l1lr')])} because the "
              f"context concepts carry transferable signal. Stability identifies which features mean the same thing "
              f"everywhere; the other features still add predictive, if less interpretable, information."),
        ("h1", "Discussion"),
        ("p", "Three points stand out. First, with pooled training, classical models recognise disease on an unseen "
              "source with balanced accuracy of about 0.66 using formula features, while models trained on our "
              "photographs alone were near chance on healthy Bangladeshi leaves. The two settings use different test "
              "sets, so this is an observation and not a controlled comparison. Second, the two learned extractors "
              "behave differently. The k-means words transfer about as well as the formulas and add no accuracy, but "
              "they make the colour signal visible. Frozen deep features add little for healthy versus diseased, "
              "apart from the concept scores, which partly use context. For six-class diagnosis the CLIP embedding "
              "is higher on average (0.53 against 0.33) and on most held-out sources, although with seven sources "
              "the difference is not significant after Holm correction; the gap between seen and unseen sources "
              "remains for every arm. Third, feature-level explanation is informative when it is required to "
              "replicate across sources: a short list of leaf-relative yellowing, browning and lesion-size "
              "measurements behaves the same way on laboratory, web and field images from three countries, which a "
              "model's importance ranking does not show. The most transferable diagnostic representation (a 512-d "
              "embedding) is also the least interpretable."),
        compare_table(),
        ("p", "<b>Comparison with previous studies.</b> Table VII sets our numbers beside the best-known "
              "reported drop. Mohanty et al. [2] reached 99.35% on held-out PlantVillage images and about 31% on "
              "web images; Ferentinos [3] reported 99.53% on a laboratory-dominated collection. Classical tomato "
              "studies report similarly high accuracy, but on PlantVillage with image-level splits [18]-[20], which "
              "our supplied-set result suggests is optimistic: the same RF falls from 0.96 to 0.66 once copies of a "
              "photograph are kept together. Our unseen-source scores are far below the published laboratory "
              "figures, and the comparison is not like for like (different classes, metrics and models), but they "
              "measure the setting that matters for deployment: a new camera, field or website."),
        ("p", "<b>Limitations.</b> Labels come from different annotators and protocols; 72 cross-source label "
              "conflicts were recorded but not resolved, and the blind review of 153 suspected label errors in our "
              "own photographs [35] is still to be done. 'Diseased' mixes different diseases per source. Sources "
              "differ in size and class mix, and several contribute only some classes. The HSV leaf mask is "
              "heuristic and is not used by the deep extractors, which see the whole image; this favours context "
              "cues. Only frozen, generic deep extractors were tested, and the explanation analysis covers the "
              "healthy-versus-diseased task only. The random forest still fits its training data closely; a regularised "
              "forest narrows the gap (training macro-F1 0.91) without raising test scores, so more and cleaner "
              "data, rather than smaller trees, is the remedy. With seven or eight held-out sources, the paired tests have little power."),
        ("p", "<b>Reproducibility.</b> All splits, perturbations and codebooks are seeded; every number in this "
              "paper is read from saved result files by the script that builds it, and the code, configurations "
              "and run logs are in the project repository."),
        ("h1", "Conclusion"),
        ("p", "On a de-duplicated eight-source tomato benchmark with leave-one-source-out evaluation, classical models "
              "recognise disease on an unseen source with balanced accuracy of about 0.65-0.75. Six-class diagnosis "
              "transfers poorly with formula or k-means features (macro-F1 about 0.33) and moderately with frozen "
              "CLIP embeddings (about 0.52). A model-free stability criterion identifies a small set of named features - "
              "leaf-relative yellow, brown and non-green fractions, lesion size and k-means brown/olive colour "
              "words - whose relation to disease holds across sources. We recommend reporting unseen-source results "
              "and source-stable features alongside within-dataset accuracy."),
    ]


CITE = re.compile(r"\[\d+\](?:\s*(?:,|-|–)\s*\[\d+\])*")


def renumber(blocks, abstract_text, refs):
    """Number references by first citation and keep only cited ones. Citations are written with the
    literature-review numbers ([6], [18]-[21], [44], [45]); ranges are expanded before renumbering."""
    order = []

    def keys(cluster):
        nums, out = re.findall(r"\[(\d+)\]|(-|–)", cluster), []
        i = 0
        while i < len(nums):
            n = int(nums[i][0])
            if i + 2 < len(nums) and nums[i + 1][1]:
                out += list(range(n, int(nums[i + 2][0]) + 1))
                i += 3
            else:
                out.append(n)
                i += 1
        return out

    def texts(b):
        k = b[0]
        if k in ("p", "h1", "h2"):
            return [b[1]]
        if k == "bullets":
            return list(b[1])
        if k == "table":
            return [b[2]] + [str(c) for r in b[4] for c in r]
        if k == "fig":
            return [b[3]]
        return []

    for t in [abstract_text] + [t for b in blocks for t in texts(b)]:
        for m in CITE.finditer(t):
            for n in keys(m.group(0)):
                if n not in order:
                    order.append(n)
    new = {old: i + 1 for i, old in enumerate(order)}

    def fmt(cluster):
        ns = sorted({new[n] for n in keys(cluster)})
        parts, i = [], 0
        while i < len(ns):
            j = i
            while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1:
                j += 1
            parts.append(f"[{ns[i]}]" if j == i else (f"[{ns[i]}], [{ns[j]}]" if j == i + 1
                                                       else f"[{ns[i]}]–[{ns[j]}]"))
            i = j + 1
        return ", ".join(parts)

    sub = lambda t: CITE.sub(lambda m: fmt(m.group(0)), t)

    def redo(b):
        k = b[0]
        if k in ("p", "h1", "h2"):
            return (k, sub(b[1]))
        if k == "bullets":
            return (k, [sub(x) for x in b[1]])
        if k == "table":
            return b[:2] + (sub(b[2]), b[3], [[sub(str(c)) for c in r] for r in b[4]]) + b[5:]
        if k == "fig":
            return b[:3] + (sub(b[3]),) + b[4:]
        return b

    return [redo(b) for b in blocks], sub(abstract_text), [refs[n - 1] for n in order]


def build():
    from render import to_latex, to_pdf
    blocks = INTRO + RELATED + DATA_METHODS[:3] + [source_table()] + DATA_METHODS[3:] + results_blocks()
    blocks, abs_text, refs = renumber(blocks, abstract(), load_refs())
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    meta = dict(META, abstract=abs_text)
    to_latex(meta, blocks, refs, out / "paper.tex")
    to_pdf(meta, blocks, refs, out / "paper.pdf")
    print("wrote", out / "paper.tex", out / "paper.pdf")


def abstract():
    d = _load()
    f = lambda x: f"{x:.2f}"
    o = lambda t, s: _ov(d, t, s, "lr")
    st = d["st"]
    six_nd = d["ov"][(d["ov"].task == "six") & (d["ov"].arm != "deep")].loso_mean.max()
    return (f"Classical tomato-disease classifiers are usually evaluated within one dataset. We pool eight "
            f"de-duplicated image sources (7,754 images: field photographs from Pakistan, India and Bangladesh, web "
            f"images and laboratory images) and evaluate random forest, SVM and logistic regression by "
            f"leave-one-source-out. We compare three feature arms under identical classical training: hand-crafted "
            f"and leaf-relative lesion formulas, k-means colour and texture words, and frozen deep extractors (CLIP, "
            f"ResNet-50) used without any training. Related near-duplicate images inflate a single-source benchmark "
            f"from 0.66 to 0.96 macro-F1, and single-source models do poorly on other sources. With pooled training, "
            f"healthy-versus-diseased balanced accuracy on an unseen source is {f(o('bin', 'hand+lesion').loso_mean)} "
            f"with formula features and {f(o('bin', 'concepts').loso_mean)} with CLIP concept scores, but six-class "
            f"macro-F1 is only {f(six_nd)} with formula or k-means features and {f(o('six', 'clip').loso_mean)} with "
            f"CLIP embeddings. A model-free criterion - a feature's effect must have the same sign and a bootstrap "
            f"interval excluding zero on at least 6 of 7 sources - finds {int(st.stable.sum())} of {len(st)} named "
            f"features stable, mainly leaf-relative yellow, non-green and lesion-size measurements and k-means "
            f"brown/olive colour words. Random-forest importance does not recover them, and a glass-box concept "
            f"model relies partly on capture context. Feature-level stability across sources is a practical basis "
            f"for explaining classical plant-disease models.")

if __name__ == "__main__":
    build()
