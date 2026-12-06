"""Mid-semester report (Deliverable 2), CS-871. Numbers are copied from docs/verified_results.md §§1-13 (Phase 1-2,
Task 2, cross-dataset, first feature-level analysis). Phase 3 results are deliberately kept for the final paper.

    F:/NUST/ML/tools/report_venv/Scripts/python build_midterm.py      (figures need matplotlib: run make_figs first
    with the project .venv: .venv/Scripts/python build_midterm.py --figs)
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
REPO = Path("F:/NUST/ML/code/mid/Tomato-Leaf-Disease-Recognition")
OUT = Path("F:/NUST/ML/code/mid/Mid_Semester_Report_CS871.pdf")
FIG = HERE / "fig"
OLD = Path("F:/NUST/ML/report/fig")


# ----------------------------------------------------------------------------------------------------------- figures
def make_figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    FIG.mkdir(exist_ok=True)
    INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e3df"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})

    # pipeline
    steps = [("Field photo", "813 images\n6 classes"), ("Resize", "256 x 256"), ("Leaf mask", "HSV hue gate\n+ morphology"),
             ("105 features", "colour 47\ntexture 38\nshape 20"), ("Grouped split", "70 / 15 / 15\n10 seeds"),
             ("RF / SVM / LR", "tuned on\nvalidation"), ("Test", "clean +\n50 perturbations")]
    fig, ax = plt.subplots(figsize=(9.5, 1.9))
    w, gap = 1.12, 0.26
    for i, (t, s) in enumerate(steps):
        x = i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0), w, 1.25, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    facecolor="#eaf1fb" if i not in (4, 6) else "#fdeee7",
                                    edgecolor="#2a78d6" if i not in (4, 6) else "#eb6834", lw=1.1))
        ax.text(x + w / 2, 0.98, t, ha="center", va="center", fontsize=8.2, weight="bold")
        ax.text(x + w / 2, 0.45, s, ha="center", va="center", fontsize=7, color=MUTED, linespacing=1.25)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, 0.62), xytext=(x + w + 0.02, 0.62),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1))
    ax.set_xlim(-0.05, len(steps) * (w + gap) - gap + 0.05)
    ax.set_ylim(-0.1, 1.35)
    ax.axis("off")
    fig.savefig(FIG / "pipeline.png", bbox_inches="tight")
    plt.close(fig)

    # robustness (verified_results §4)
    rob = [("Rotation", .96, .96, .96), ("JPEG", .95, .87, .87), ("Background", .91, .89, .89),
           ("Gamma", .87, .84, .90), ("Occlusion", .87, .67, .70), ("Scale", .86, .89, .99),
           ("Brightness", .83, .70, .79), ("Shadow", .81, .77, .90), ("Noise", .78, .68, .80),
           ("Colour cast", .70, .61, .70), ("Contrast", .61, .59, .65), ("Combined pairs", .58, .46, .65),
           ("Motion blur", .52, .53, .73), ("Gaussian blur", .43, .31, .48), ("Down-then-up scaling", .42, .32, .47)]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    cols = {"RF": "#2a78d6", "SVM": "#eb6834", "LR": "#1baf7a"}
    for i, (k, *v) in enumerate(rob[::-1]):
        ax.hlines(i, min(v), max(v), color=GRID, lw=3, zorder=1)
        for (m, c), x, dy in zip(cols.items(), v, (0, 0, 0)):
            ax.scatter(x, i, s=34, color=c, edgecolors="white", linewidths=1, zorder=3, label=m if i == 0 else None)
    ax.set_yticks(range(len(rob)), [r[0] for r in rob[::-1]])
    ax.axvline(1, color=MUTED, lw=1, ls="--")
    ax.set_xlim(0.2, 1.05)
    ax.set_xlabel("Perturbed macro-F1 / clean macro-F1 (mean over levels and 10 splits)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "robustness.png", bbox_inches="tight")
    plt.close(fig)
    print("figures written")


# ----------------------------------------------------------------------------------------------------------- refs
def load_refs():
    txt = (REPO / "docs" / "literature_review.md").read_text(encoding="utf-8").split("## References", 1)[1]
    refs = {}
    for m in re.finditer(r"^\[(\d+)\]\s+(.*?)(?=^\[\d+\]|\Z)", txt, flags=re.M | re.S):
        refs[str(int(m.group(1)))] = " ".join(m.group(2).split())
    refs["pc"] = ('M. S. Khan, K. Nisa, I. Ahmad, M. Zubair, and K. Alshammari, "PlantCity: A comprehensive image based '
                  'on multi crop leaves in Pakistan," Data in Brief, vol. 63, art. 112130, 2025, '
                  'doi:10.1016/j.dib.2025.112130.')
    refs["nb"] = ('C. Nadeau and Y. Bengio, "Inference for the generalization error," Machine Learning, vol. 52, '
                  'no. 3, pp. 239–281, 2003, doi:10.1023/A:1024068626366.')
    return refs


class Cite:
    """Citations are written as {2}, {2,3} or {10-12} with the literature-review numbers (and {pc} for PlantCity);
    they are renumbered in order of first appearance."""

    def __init__(self, refs):
        self.refs, self.order = refs, []

    def num(self, k):
        if k not in self.order:
            self.order.append(k)
        return self.order.index(k) + 1

    def __call__(self, text):
        def rep(m):
            keys = []
            for part in m.group(1).split(","):
                part = part.strip()
                if re.fullmatch(r"\d+-\d+", part):
                    a, b = map(int, part.split("-"))
                    keys += [str(i) for i in range(a, b + 1)]
                else:
                    keys.append(part)
            nums = sorted(self.num(k) for k in keys)
            out, i = [], 0
            while i < len(nums):
                j = i
                while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
                    j += 1
                out.append(f"[{nums[i]}]" if j == i else (f"[{nums[i]}], [{nums[j]}]" if j == i + 1
                                                          else f"[{nums[i]}]–[{nums[j]}]"))
                i = j + 1
            return ", ".join(out)
        return re.sub(r"\{([0-9a-z,\- ]+)\}", rep, text)


# ----------------------------------------------------------------------------------------------------------- pdf
def build():
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (CondPageBreak, Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table, TableStyle)

    fd = REPO / ".venv/Lib/site-packages/matplotlib/mpl-data/fonts/ttf"
    for n, f in (("SR", "DejaVuSerif.ttf"), ("SB", "DejaVuSerif-Bold.ttf"), ("SI", "DejaVuSerif-Italic.ttf"),
                 ("SBI", "DejaVuSerif-BoldItalic.ttf"), ("DV", "DejaVuSans.ttf"), ("DVB", "DejaVuSans-Bold.ttf")):
        pdfmetrics.registerFont(TTFont(n, str(fd / f)))
    pdfmetrics.registerFontFamily("SR", normal="SR", bold="SB", italic="SI", boldItalic="SBI")
    pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DV", boldItalic="DVB")

    INK, MUT, RULE, TINT = (colors.HexColor(c) for c in ("#111111", "#555555", "#cfcfcf", "#f2f2f2"))
    body = ParagraphStyle("b", fontName="SR", fontSize=10, leading=14.2, textColor=INK, alignment=TA_JUSTIFY,
                          spaceAfter=6)
    bl = ParagraphStyle("bl", parent=body, alignment=0, spaceAfter=2)
    cap = ParagraphStyle("cap", parent=body, fontSize=8.6, leading=11.2, textColor=MUT, alignment=0, spaceAfter=8)
    cell = ParagraphStyle("c", fontName="SR", fontSize=8.6, leading=11, textColor=INK)
    cellb = ParagraphStyle("cb", parent=cell, fontName="SB")
    h1 = ParagraphStyle("h1", fontName="SB", fontSize=15, leading=19, spaceBefore=12, spaceAfter=6, textColor=INK,
                        keepWithNext=1)
    h2 = ParagraphStyle("h2", fontName="SB", fontSize=11.5, leading=15, spaceBefore=8, spaceAfter=4, textColor=INK,
                        keepWithNext=1)
    ttl = ParagraphStyle("t", fontName="SB", fontSize=19, leading=25, spaceAfter=6, textColor=INK)
    refst = ParagraphStyle("r", fontName="SR", fontSize=8.6, leading=11.4, leftIndent=20, firstLineIndent=-20,
                           spaceAfter=3, textColor=INK)
    W = 16.0

    C = Cite(load_refs())
    P = lambda t, s=body: Paragraph(C(t), s)

    def bullets(items):
        return ListFlowable([ListItem(P(i, bl), leftIndent=14) for i in items], bulletType="bullet", start="•",
                            leftIndent=14, bulletFontSize=8, spaceAfter=6)

    def table(rows, widths, caption=None, num=[0]):
        num[0] += 1
        data = [[Paragraph(C(str(c)), cellb if r == 0 else cell) for c in row] for r, row in enumerate(rows)]
        t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
        st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK),
              ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK), ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK),
              ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
              ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
        st += [("BACKGROUND", (0, r), (-1, r), TINT) for r in range(2, len(rows), 2)]
        t.setStyle(TableStyle(st))
        parts = [Paragraph(f"<b>Table {num[0]}.</b> {C(caption)}", cap)] if caption else []
        return KeepTogether(parts + [t, Spacer(1, 8)])

    def fig(path, width, caption, num=[0]):
        num[0] += 1
        img = Image(str(path))
        img.drawWidth, img.drawHeight = width * cm, width * cm * img.imageHeight / img.imageWidth
        return KeepTogether([img, Paragraph(f"<b>Figure {num[0]}.</b> {C(caption)}", cap)])

    def footer(c, d):
        if d.page == 1:
            return
        c.saveState()
        c.setFont("SR", 8)
        c.setFillColor(MUT)
        c.drawString(2.5 * cm, 1.3 * cm, "CS-871 Machine Learning: Mid-Semester Report")
        c.drawRightString(A4[0] - 2.5 * cm, 1.3 * cm, str(d.page - 1))
        c.restoreState()

    s = []
    # ------------------------------------------------------------------ cover (same layout as the synopsis)
    cov = lambda t, size, lead, font="SB", col=INK, after=0: Paragraph(t, ParagraphStyle(
        "cv", fontName=font, fontSize=size, leading=lead, alignment=TA_CENTER, textColor=col, spaceAfter=after))
    logo = Image(str(HERE / "logo_0.png"))
    logo.drawWidth, logo.drawHeight = 7 * cm, 7 * cm * logo.imageHeight / logo.imageWidth
    s += [Spacer(1, 4.2 * cm), cov("MID-SEMESTER REPORT", 24, 30, after=18),
          cov("CS-871 Machine Learning<br/>MS(AI)", 22, 28, after=30),
          cov("Robust and Explainable Classical Machine Learning for Tomato Disease Recognition under "
              "Real-World Field Conditions", 12, 16, font="SI", col=MUT, after=2.2 * cm),
          cov("Hamna Sadia Rizwan 583282<br/>Maria Ilyas Malik 624045<br/>Manahil Kamran 582413", 12.5, 18,
              col=colors.HexColor("#444444"), after=2.6 * cm),
          logo, Spacer(1, 0.6 * cm), cov("NUST SEECS, Islamabad", 13, 17, font="SR"),
          cov("13 November 2026", 10, 14, font="SR", col=MUT), PageBreak()]

    # ------------------------------------------------------------------ title
    s += [Paragraph("Robust and Explainable Classical Machine Learning for Tomato Disease Recognition under "
                    "Real-World Field Conditions", ttl),
          Paragraph("Mid-semester progress report", ParagraphStyle("st", parent=body, fontName="SI", textColor=MUT,
                                                                    spaceAfter=10))]

    # ------------------------------------------------------------------ 1 introduction
    s += [Paragraph("1. Introduction", h1),
          P("Our synopsis set out to test how classical models with hand-crafted colour, texture and shape features "
            "cope with real field photos of tomato leaves: how much accuracy they lose when lighting, contrast or "
            "background change, which feature groups matter, and how stable the feature importances are."),
          P("The full pipeline now runs on our dataset with ten repeated duplicate-grouped splits, designed to keep "
            "detected related images from crossing the training, validation and test parts, under 50 image "
            "perturbations, and on three external tomato datasets. Along the way we found that the dataset is much "
            "smaller than described, that a third of it also appears in PlantDoc, that the supplied split leaks, and "
            "that our models transfer poorly to other datasets. Section 7 lists the resulting changes to the plan. "
            "Our research questions are:"),
          bullets(["<b>RQ1</b>  How well do classical models classify the six classes when copies of a photo are kept "
                   "out of the test set?",
                   "<b>RQ2</b>  How robust are they to changes in lighting, contrast, image quality and background, and "
                   "do simple remedies help?",
                   "<b>RQ3</b>  Do source shortcuts inflate the scores, and do the models work on other tomato datasets?",
                   "<b>RQ4</b>  Which features carry the information, and how stable are the explanations?"]),
          table([["Synopsis objective", "Status"],
                 ["Baseline pipeline (RF, with other models as a check)", "Done: RF, SVM and LR on 10 grouped splits "
                  "(5.1)"],
                 ["Loss under illumination, contrast and background changes", "Done, widened to 50 conditions; two "
                  "remedies tested (5.3)"],
                 ["Feature-group ablation", "Done (5.1)"],
                 ["Importance stability across folds and perturbations", "First results, extended to other datasets "
                  "(5.6)"],
                 ["Outside-dataset test (\"if there is time\")", "Done early on three datasets (5.5)"]],
                [7.6, 8.4], "Progress against the synopsis objectives.")]

    # ------------------------------------------------------------------ 2 literature
    s += [Paragraph("2. Literature survey", h1),
          Paragraph("2.1 Laboratory and field images", h2),
          P("Most plant disease work builds on PlantVillage, about 54,000 photos of single leaves on a plain "
            "background {1}. Mohanty et al. reached 99.35% accuracy on held-out PlantVillage images but about 31% "
            "on images taken under other conditions {2}. Ferentinos trained on 87,848 images of 25 species and "
            "reached 99.53%, and found that field photos must be part of the training data for a model to recognise "
            "field photos well {3}."),
          P("Field datasets followed, such as the web-collected PlantDoc {6}, our dataset from Pakistan {9} and three "
            "Bangladeshi tomato sets {10-12}. Each is "
            "usually evaluated within itself."),
          Paragraph("2.2 Hand-crafted features and classical classifiers", h2),
          P("Classical disease recognition segments the leaf and describes it with colour, texture and shape features, "
            "with texture usually from GLCM {14} and LBP {15}, and classifies with SVMs {16} or random forests "
            "{17}. For tomato, Mokhtar et al. combined Gabor features with SVMs on their own samples {18}, Hlaing and "
            "Zaw used texture and colour features on PlantVillage {19}, and Tan et al. compared classical models with "
            "CNNs on PlantVillage {20}. These studies report promising results on fairly controlled or small collections, but how they "
            "split the images and how they perform on clearly different field photos is not consistently reported. "
            "Our features follow this line of work (Section 4.2)."),
          Paragraph("2.3 Robustness, shortcuts and leakage", h2),
          P("Image classifiers lose accuracy under common corruptions such as blur, noise and brightness changes "
            "{22}, and every dataset carries its own signature, so models transfer poorly between datasets {23}. "
            "Domain generalisation evaluates this by holding out whole domains {24}. Gray World {26} and CLAHE {27} "
            "are standard ways to reduce lighting effects, and augmentation is the usual learning-based remedy. "
            "Models can also take shortcuts, using cues that work on the benchmark but are unrelated to the task "
            "{29}. Duplicates across "
            "training and test sets are a main source of leakage {32}, grouped cross-validation is recommended when "
            "data have structure {34}, and confident learning flags likely label errors {35}."),
          Paragraph("2.4 Explaining models and features", h2),
          P("We use two kinds of explanation. Feature importance measures how much a fitted model relies on each "
            "feature; a feature-level effect describes how a feature differs between classes in the data, with no "
            "model. Permutation importance can mislead when features are correlated {37}, so we check whether "
            "importances stay the same across folds, perturbations and datasets."),
          Paragraph("2.5 Where our work fits", h2),
          P("Based on the literature reviewed in this report, cross-dataset evaluation of classical tomato disease "
            "classifiers across regional field datasets appears to be relatively underexplored, and the studies we "
            "reviewed give little detail on splitting or on whether explanations hold elsewhere. We study these questions "
            "together with classical models and named features: grouped splits on field photos, the effect of "
            "related images on a benchmark, transfer to other tomato datasets, and the stability of explanations "
            "across folds, perturbations and datasets.")]

    # ------------------------------------------------------------------ 3 dataset
    s += [Paragraph("3. Dataset: what we received and what we found", h1),
          P("The synopsis described 7,200 balanced images with a fixed split. In fact, the 7,200 images are an "
            "augmented set derived from a raw folder of 830 photos (80 to 195 per class). We use the raw photos "
            "(Figure 1, Table 2). Our audit found:"),
          fig(REPO / "results" / "eda_samples.png", 11.0, "Sample raw photos, one row per class."),
          table([["Class", "Images", "Class", "Images"],
                 ["Early blight", "110", "Leaf mold", "185"],
                 ["Late blight", "110", "Yellow leaf curl virus", "80"],
                 ["Septoria leaf spot", "191", "Healthy", "137"]],
                [4.4, 3.6, 4.4, 3.6], "Raw images after cleaning: 813 images in 769 duplicate groups."),
          bullets(["<b>Same photo under two diseases:</b> 9 photos and their copies (17 images) removed.",
                   "<b>Copies inside the dataset:</b> resized, recompressed or flipped copies, grouped so they stay on "
                   "one side of a split (Section 4.3).",
                   "<b>Overlap with PlantDoc:</b> 263 of the 830 raw images (31.7%) also appear in PlantDoc {6}; 25 of "
                   "them have a different label there. Seen from the PlantDoc side, 270 PlantDoc files match these 263 "
                   "photos, because 7 of our photos each match two PlantDoc files.",
                   "<b>Suspected label noise:</b> 21 septoria files are named \"early blight\", and a confident-learning "
                   "audit {35} flags 139 images. No label has been changed yet.",
                   "<b>Leaky supplied split:</b> 361 of the 720 augmented test images have a related image in "
                   "training or validation."])]

    # ------------------------------------------------------------------ 4 methodology
    s += [Paragraph("4. Methodology", h1),
          fig(FIG / "pipeline.png", W, "The pipeline. Hyper-parameters are tuned on the validation part of each "
              "split; the test part is used once."),
          Paragraph("4.1 Preprocessing", h2),
          P("Photos are resized to 256 x 256. The leaf is separated with a hue gate in HSV space (OpenCV hue 20 to "
            "100) and morphological opening and closing. The rule has nothing to learn and behaves the same on every "
            "image; all features are computed inside the mask."),
          Paragraph("4.2 Features (feature engineering, correlated features, curse of dimensionality)", h2),
          bullets(["<b>Colour (47):</b> mean, standard deviation and skewness of each RGB, HSV and CIELAB channel, a "
                   "12-bin hue and an 8-bin saturation histogram.",
                   "<b>Texture (38):</b> uniform LBP at radius 1 and 2 {15}; GLCM statistics at distances 1 and 3 {14}.",
                   "<b>Shape, edge and lesion (20):</b> area, circularity, solidity, extent, eccentricity, seven Hu "
                   "moments, edge and gradient statistics, lesion count and size."]),
          P("That is 105 features for about 570 training images per split, many of them correlated, so flexible "
            "models can overfit and importances can be unstable {37}."),
          Paragraph("4.3 Grouped splits (data leakage, variance of estimates)", h2),
          P("Near-duplicates are found with a perceptual hash and confirmed when 16 x 16 thumbnails correlate at 0.98 "
            "or more. Linked images form one group, and each class is split 70/15/15 by whole groups {32, 34}, which "
            "also keeps the class proportions. These duplicate-grouped splits are designed to keep detected related "
            "images from crossing the training, validation and test parts. Copies changed beyond this rule and photos "
            "from the same capture session can still cross (Section 6). One test split has only 118 or 119 images (RF scored 0.665 on the "
            "first split against a mean of 0.600), so we repeat everything on ten grouped splits."),
          Paragraph("4.4 Models (bias-variance, ensembles, kernels, regularisation)", h2),
          bullets(["<b>Random forest</b> {17}, 300 trees: bagging lowers the variance of deep trees and handles "
                   "correlated features without scaling. Grid: depth (none, 20, 40), features per split (sqrt, 30%), "
                   "leaf size (1, 2).",
                   "<b>RBF SVM</b> {16}: a maximum-margin classifier with non-linear boundaries; C and gamma trade bias "
                   "against variance. Grid: C (1, 10, 100), gamma (scale, 0.01, 0.001).",
                   "<b>Logistic regression</b>, L2-regularised: a linear baseline with readable coefficients. Grid: "
                   "C (0.01, 0.1, 1, 10)."]),
          P("SVM and LR inputs are standardised with a scaler inside the model pipeline, so its mean and scale are "
            "estimated only on the data the model is fitted on (the training part during tuning, training plus "
            "validation for the final fit) and then applied to the held-out images. RF uses unscaled features. "
            "All use balanced class weights (the classes differ by a factor of 2.4). Each setting is fitted on "
            "training and scored on validation; the best is refitted on training plus validation and scored once "
            "on test. The most frequent choices were RF with no depth limit, 30% of features and leaf size 2; SVM "
            "with C = 10 and gamma = 0.001; LR with C = 0.1."),
          Paragraph("4.5 Metrics and tests (imbalanced metrics, calibration, multiple testing)", h2),
          P("The main metric is macro-F1. We also report accuracy, balanced accuracy, per-class F1 and calibration "
            "(top-label ECE over 10 bins, and the Brier score). For the six-class task, a random predictor that "
            "samples labels according to the observed class distribution gives an approximate macro-F1 reference of "
            "0.17. This reference applies only to the six-class task and is not used for the external evaluations. "
            "Configurations are compared on the same ten splits with a paired Wilcoxon test and "
            "Holm adjustment. Because the splits share images, we also use the corrected resampled t-test of Nadeau "
            "and Bengio {nb}, and call a difference significant only when both tests agree."),
          Paragraph("4.6 Robustness and remedies", h2),
          P("We apply 50 fixed perturbations to the test images only (Table 3); features and mask are recomputed on "
            "each perturbed image. Robustness is perturbed macro-F1 divided by clean macro-F1. Two remedies are "
            "tested: train-only augmentation (A1 flips and rotations; A2 adds brightness and contrast changes of "
            "0.8 to 1.2), and normalising every image with Gray World {26} or CLAHE {27}."),
          table([["Family", "Levels", "Family", "Levels"],
                 ["Brightness (x)", "0.5, 0.7, 1.3, 1.6", "JPEG quality", "50, 30, 15"],
                 ["Contrast (x), gamma", "0.5, 0.7, 1.5, 2.0", "Gaussian noise (sd)", "5, 10, 20"],
                 ["Colour cast", "±0.15, ±0.3", "Shrink and re-enlarge", "0.5, 0.25, 0.125"],
                 ["Soft shadow", "0.3, 0.5, 0.7", "Occlusion (share)", "0.1, 0.2, 0.3"],
                 ["Background", "grey, noise, soil, grass", "Rotation (degrees)", "15, 30, 45"],
                 ["Gaussian blur (sigma)", "1, 2, 3", "Zoom (x)", "0.8, 1.2, 1.4"],
                 ["Motion blur (px)", "5, 9, 15", "Combinations", "3 pairs"]],
                [3.9, 3.9, 4.0, 4.2], "The 50 test-time perturbations."),
          Paragraph("4.7 Shortcut controls (unsupervised clustering, confounders)", h2),
          P("A model that sees only image metadata (size, aspect ratio, file size); re-running with all images at the "
            "same resolution or JPEG quality; and k-means clustering of images on metadata, with k chosen by "
            "silhouette score, followed by holding out one cluster at a time. We also re-grouped the supplied "
            "7,200-image set (7,017 images in 936 groups after removing cross-class groups) and compared grouped "
            "with image-level splits on the same images."),
          Paragraph("4.8 External datasets (distribution shift)", h2),
          P("Models trained on our data are applied unchanged to PlantDoc {6}, Nazirpur {10} and Brahmanbaria {11}, "
            "using only classes whose names match ours (Table 4). A fourth set {12} was excluded because its labels "
            "mark lesions. External images that match our photos (same bytes, or thumbnail correlation of 0.95 or "
            "more) are scored separately: 270 of 580 PlantDoc images, including all 25 label conflicts, leaving 310 "
            "new images. Brahmanbaria's 1,028 photos give 1,035 leaf crops from its leaf boxes. The models always "
            "predict one of our six classes; Nazirpur is scored on its two classes and Brahmanbaria as healthy versus "
            "any disease, so the three results are not directly comparable."),
          table([["External set", "Classes used (ours)", "Images"],
                 ["PlantDoc", "all six (bacterial spot, mosaic virus and spider mites left out)", "310 new"],
                 ["Nazirpur", "septoria, healthy (other folders unclear or unmatched)", "91 / 287"],
                 ["Brahmanbaria", "healthy, diseased (disease not named)", "428 / 607 crops"]],
                [3.4, 9.2, 3.4], "External datasets and class mapping."),
          Paragraph("4.9 Explainability", h2),
          P("<b>Permutation importance:</b> the drop in mean true-class probability when one feature or group is "
            "shuffled, averaged over repeats, and its stability across folds, perturbations and datasets (Spearman "
            "correlation, top-10 overlap). <b>Feature-level effect:</b> ROC AUC minus 0.5 with the feature as a "
            "score for \"diseased\"; positive means higher in diseased leaves. It needs no model.")]

    # ------------------------------------------------------------------ 5 results
    s += [Paragraph("5. Preliminary results", h1),
          P("All numbers are test means over the ten grouped splits."),
          Paragraph("5.1 Clean performance and ablation (RQ1)", h2),
          table([["Features", "RF", "SVM", "LR"],
                 ["All (105)", "<b>0.600</b> ± 0.046", "<b>0.615</b> ± 0.026", "<b>0.596</b> ± 0.044"],
                 ["Colour + texture (85)", "0.611 ± 0.041", "0.630 ± 0.034", "0.598 ± 0.031"],
                 ["Colour (47)", "0.541 ± 0.050", "0.543 ± 0.048", "0.495 ± 0.037"],
                 ["Texture (38)", "0.483 ± 0.044", "0.515 ± 0.047", "0.518 ± 0.049"],
                 ["Shape, edge and lesion (20)", "0.408 ± 0.042", "0.382 ± 0.046", "0.380 ± 0.041"],
                 ["Metadata only", "0.487 ± 0.035", "0.424 ± 0.034", "0.351 ± 0.042"]],
                [5.2, 3.6, 3.6, 3.6], "Test macro-F1, mean ± sd over 10 splits. Six-class random reference about 0.17 (Section 4.5)."),
          bullets(["The three models do not differ significantly (adjusted p = 1.00).",
                   "Adding shape to colour and texture gives no measurable gain. Shape alone is clearly worse than all "
                   "features for every model. For colour alone and texture alone the drop is significant only in some "
                   "cases once the overlap between splits is accounted for (adjusted p 0.08 to 0.14 for the rest).",
                   "RF reaches training macro-F1 1.00 against 0.54 to 0.58 on validation, a gap consistent with "
                   "overfitting; the learning curve is flat beyond 40% of the data.",
                   "LR is best calibrated (ECE 0.106 against 0.142 for RF and 0.146 for SVM).",
                   "The largest error is early blight confused with septoria in both directions, possibly linked to the "
                   "suspected label noise."]),
          Paragraph("5.2 Effect of the split rule (RQ3)", h2),
          table([["Model", "Image-level split", "Supplied split", "Grouped split"],
                 ["RF", "0.961 ± 0.006", "0.814", "0.659 ± 0.058"],
                 ["SVM", "0.972 ± 0.004", "0.815", "0.669 ± 0.054"],
                 ["LR", "0.768 ± 0.011", "0.698", "0.638 ± 0.050"]],
                [3.2, 4.3, 4.2, 4.3], "Supplied augmented set (7,017 images): macro-F1 under three split rules."),
          P("Only the split rule differs. With image-level splits 98.7% of test images have a relative in training, "
            "and macro-F1 is about 0.30 higher for RF and SVM. As a check, grouped accuracy (0.64 to 0.67) is close "
            "to the accuracy on supplied-split test images with no detected relative (0.66 to 0.69)."),
          Paragraph("5.3 Robustness and remedies (RQ2)", h2),
          fig(FIG / "robustness.png", 11.5, "Share of clean macro-F1 kept under each perturbation family."),
          bullets(["Loss of resolution and blur hurt most (0.31 to 0.43 of clean macro-F1 kept), likely because "
                   "texture features depend on fine detail; contrast and colour cast follow. Rotation, JPEG and "
                   "background replacement are nearly harmless.",
                   "Photometric augmentation (A2) improves robustness to brightness and contrast for all models (RF "
                   "contrast 0.61 to 0.78) without changing clean macro-F1.",
                   "Gray World removes the effect of colour casts but lowers clean macro-F1 by 0.05 and shrinks the "
                   "leaf mask from 83% to 39% of the image. CLAHE is neutral."]),
          Paragraph("5.4 Shortcuts (RQ3)", h2),
          P("Metadata alone reaches 0.487, so the dataset carries a source signal, although all features beat it on "
            "every split. Equal resolution or JPEG quality leaves scores unchanged. k-means found 8 source clusters; "
            "when one cluster at a time is held out, mean accuracy over the held-out clusters is 0.47 for RF, 0.49 "
            "for SVM and 0.50 for LR, against 0.61 to 0.63 under the grouped splits. These results need caution, "
            "because holding out a cluster also changes the class distribution."),
          Paragraph("5.5 Other tomato datasets (RQ3)", h2),
          table([["Test data (task, n)", "Metric", "RF", "SVM", "LR"],
                 ["Our test split (6 classes, 118-119)", "Macro-F1", "0.613", "0.615", "0.595"],
                 ["PlantDoc new (6 classes, 310)", "Macro-F1", "0.290", "0.330", "0.329"],
                 ["Nazirpur (2 classes, 378)", "Macro-F1, 2 classes", "0.245", "0.234", "0.213"],
                 ["Brahmanbaria (healthy vs diseased, 1,035)", "Healthy recall", "0.03", "0.17", "0.12"],
                 ["", "Balanced accuracy", "0.48", "0.52", "0.50"]],
                [5.0, 3.4, 2.53, 2.53, 2.53], "Cross-dataset evaluation. One model is trained on each of the ten grouped "
                "splits and applied unchanged to every external dataset; external results are means over these ten "
                "models. The in-domain row is the mean over the same ten models' own test splits (118 or 119 "
                "images each) and is given as a reference. Compare within rows only. This run was made on a second "
                "machine with the same library versions; its features are not byte-identical to the first "
                "machine's, and RF, whose threshold splits are the most sensitive to small feature differences, "
                "scores 0.613 here against 0.600 in Table 5 (SVM and LR agree within 0.003). Table 5 keeps the "
                "original result."),
          bullets(["Performance falls sharply on every external set, for all three models.",
                   "Healthy leaves from other sources are mostly called diseased; on Brahmanbaria balanced accuracy "
                   "is at chance.",
                   "PlantDoc images that overlap with our data score far higher than new ones (RF 0.81 against 0.29).",
                   "A classifier tells our images from external ones with ROC AUC 0.85 to 0.99 using the same "
                   "features, so the feature distributions shift between sources."]),
          Paragraph("5.6 Explainability (RQ4)", h2),
          bullets(["Colour is the most important group (true-class probability drop 0.164, texture 0.083, shape, "
                   "edge and lesion 0.039).",
                   "Rankings are stable across folds (rank correlation 0.90) but change under strong contrast (0.17) "
                   "and across datasets (RF 0.61 with PlantDoc, -0.01 with Nazirpur). Where a model performs poorly, "
                   "its importances may reflect that dataset's quirks more than disease cues."]),
          fig(OLD / "fig3_feature_effects.png", 11.5, "Feature-level effects (ROC AUC minus 0.5; positive means "
              "higher in diseased leaves) in four datasets."),
          P("Only 2 of 105 features keep the same direction with an effect of at least 0.1 in all four datasets: the "
            "share of yellow-orange leaf pixels and the skewness of the green-red channel. These features may "
            "capture visual characteristics associated with yellowing and browning, but this is a preliminary feature-level finding and not evidence of universally "
            "reliable disease markers. Confidence intervals have not yet been calculated, and further validation is "
            "needed.")]

    # ------------------------------------------------------------------ 6 challenges
    s += [CondPageBreak(7 * cm), Paragraph("6. Challenges and how we are handling them", h1),
          table([["Challenge", "What we did or will do"],
                 ["Dataset far smaller than described, imbalanced, leaky split", "Own grouped splits on the raw "
                  "photos, balanced class weights"],
                 ["Duplicates, cross-class copies, PlantDoc overlap", "Grouped, removed, or scored separately"],
                 ["Suspected label noise (early blight vs septoria)", "Blind visual review; re-run with and without "
                  "suspect images"],
                 ["Capture-session photos can cross splits", "Sensitivity run grouped by session"],
                 ["Single split too noisy; splits not independent", "Ten splits, paired tests with correction for "
                  "overlap"],
                 ["RF overfits", "Regularised grid; compared with LR and SVM"],
                 ["Gray World changes the leaf mask", "Re-run with the mask fixed from the original image"],
                 ["Poor transfer to other datasets", "Multi-source training in the final paper (Section 8)"]],
                [7.2, 8.8], "Challenges so far.")]

    # ------------------------------------------------------------------ 7 revisions
    s += [Paragraph("7. Revisions to the original plan", h1),
          table([["Synopsis", "Now", "Reason"],
                 ["7,200 balanced images, supplied split", "813 raw photos, ten grouped splits", "Augmented copies "
                  "and a leaky split (Section 3)"],
                 ["RF main, SVM and LR as a check", "All three in full", "They score alike but differ in "
                  "robustness and stability"],
                 ["Lighting, contrast, background", "50 conditions plus two remedies", "Blur and resolution "
                  "matter most"],
                 ["No shortcut analysis", "Metadata, resolution and cluster controls", "Image size predicts the "
                  "class above chance"],
                 ["Outside test if time allows", "Done on three datasets", "Transfer became the key question"]],
                [4.8, 5.4, 5.8], "Changes to the plan.")]

    # ------------------------------------------------------------------ 8 plan
    s += [Paragraph("8. Plan for the final paper", h1),
          bullets(["<b>Multi-source evaluation:</b> train on several tomato sources and test on a held-out source "
                   "{24}.",
                   "<b>New features:</b> leaf-relative lesion features, k-means colour and texture words {52}, "
                   "and features from frozen pretrained networks {46, 50}, all with classical classifiers.",
                   "<b>Feature-level explanation:</b> per-source effects with confidence intervals, and whether "
                   "stable features transfer better.",
                   "<b>Open checks:</b> label review, capture-session run, and Gray World with a fixed mask."])]

    # ------------------------------------------------------------------ 9 generative AI
    link = "https://claude.ai/share/01ba6347-c7e4-4de1-8b76-2cf934b0d8c2"
    link2 = "https://claude.ai/artifact/3k51b6Afp3BxGbtRPHtQFq#30c15de8-5d19"
    s += [Paragraph("9. Use of generative AI", h1),
          P(f'<link href="{link}" color="#2a78d6">{link}</link>'),
          P(f'<link href="{link2}" color="#2a78d6">{link2}</link>')]

    # ------------------------------------------------------------------ references
    s += [Paragraph("References", h1)]
    for i, k in enumerate(C.order, 1):
        s.append(Paragraph(f"[{i}] " + C.refs[k].replace("&", "&amp;"), refst))

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.5 * cm, rightMargin=2.5 * cm, topMargin=2.3 * cm,
                            bottomMargin=2.3 * cm, title="Mid-Semester Report: Robust and Explainable Classical ML "
                            "for Tomato Disease Recognition", author="Hamna Sadia Rizwan, Maria Ilyas Malik, "
                            "Manahil Kamran")
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print("wrote", OUT, "references:", len(C.order))


if __name__ == "__main__":
    if "--figs" in sys.argv:
        make_figs()
    else:
        build()
