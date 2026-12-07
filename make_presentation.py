"""Build the December 7 PowerPoint from the exported analysis results."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent
FILENAME = "Parkinsons Voice - Final Presentation.pptx"
WIDTH, HEIGHT = 13.333, 7.5
LEFT, RIGHT = 0.83, 12.50
INK, MUTED, WHITE, LIGHT = "161616", "535353", "FFFFFF", "DDDDDD"
FONT = "Arial"


def color(hex_value):
    return RGBColor.from_string(hex_value)


def text(slide, value, x, y, w, h, size, *, bold=False, tone=INK, right=False, link=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.vertical_anchor = MSO_ANCHOR.TOP
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for i, line in enumerate(value.split("\n")):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.alignment = PP_ALIGN.RIGHT if right else PP_ALIGN.LEFT
        paragraph.line_spacing = 1.06
        paragraph.space_before = paragraph.space_after = Pt(0)
        run = paragraph.add_run()
        run.text = line
        if link:
            run.hyperlink.address = link
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color(tone)
        run.font.underline = bool(link)
    return box


def rule(slide, y, x=LEFT, end=RIGHT, tone=LIGHT):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(end - x), Inches(0.013)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(tone)
    shape.line.fill.background()


def canvas(deck, dark=False):
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = color(INK if dark else WHITE)
    return slide


def header(deck, section, title, subtitle=None, dark=False):
    slide = canvas(deck, dark)
    ink, muted = (WHITE, "C6C6C6") if dark else (INK, MUTED)
    text(slide, section.upper(), LEFT, 0.51, 11.6, 0.27, 12, bold=True, tone=muted)
    text(slide, title, LEFT, 0.91, 11.75, 0.70, 36, bold=True, tone=ink)
    if subtitle:
        text(slide, subtitle, LEFT, 1.68, 11.65, 0.49, 18, tone=muted)
    return slide


def footer(slide, detail, dark=False):
    rule(slide, 6.81, tone="5A5A5A" if dark else LIGHT)
    text(slide, detail, LEFT, 6.97, 11.65, 0.34, 11, tone="C6C6C6" if dark else MUTED)


def notes(slide, value):
    slide.notes_slide.notes_text_frame.text = value


def chart(slide, directory, name, x, y, w, alt):
    picture = slide.shapes.add_picture(str(directory / f"{name}.png"), Inches(x), Inches(y),
                                       width=Inches(w))
    picture.name = name.replace("_", " ").capitalize()
    picture._element.nvPicPr.cNvPr.set("descr", alt)


def table(slide, headers, rows, x, y, widths, row_height=0.60, highlight=()):
    end = x + sum(widths)
    for i, values in enumerate([headers, *rows]):
        row_y = y + i * row_height
        column_x = x
        for j, (value, width) in enumerate(zip(values, widths)):
            text(slide, str(value), column_x, row_y + 0.12, width - 0.11,
                 row_height - 0.11, 14 if i == 0 else 17, bold=i == 0 or i - 1 in highlight,
                 tone=MUTED if i == 0 else INK, right=j > 0)
            column_x += width
        rule(slide, row_y + row_height - 0.005, x, end)


def build(results, repo_url):
    deck = Presentation()
    deck.slide_width, deck.slide_height = Inches(WIDTH), Inches(HEIGHT)
    deck.core_properties.title = "What does Parkinson’s change in the voice?"
    deck.core_properties.author = "Jason Li"
    deck.core_properties.subject = "DATASCI 347 final project"
    deck.core_properties.created = datetime(2026, 12, 7)
    deck.core_properties.modified = datetime(2026, 12, 7)
    data = json.loads((results / "study_summary.json").read_text())
    cohort = data["detection"]
    tele_cohort = data["telemonitoring"]
    detection = pd.read_csv(results / "detection_metrics.csv").set_index(["model", "features"])
    importance = pd.read_csv(results / "feature_importance.csv").set_index("feature")
    descriptives = pd.read_csv(results / "feature_descriptives.csv").set_index("feature")
    comparison = pd.read_csv(results / "compact_comparison.csv").set_index("features")
    audit = pd.read_csv(results / "split_audit.csv").set_index(["model", "split"])
    severity = pd.read_csv(results / "telemonitoring_metrics.csv").set_index(["model", "features", "target"])
    parameters = pd.read_csv(results / "parameter_sensitivity.csv").set_index("c")
    sensitivity = pd.read_csv(results / "cohort_sensitivity.csv")
    figures = results / "figures"

    slide = canvas(deck, dark=True)
    text(slide, "DATASCI 347  /  FINAL PROJECT", LEFT, 0.76, 10, 0.35, 13, bold=True, tone="D2D2D2")
    rule(slide, 1.28, tone="5A5A5A")
    text(slide, "What does Parkinson’s\nchange in the voice?", LEFT, 1.98,
         11.8, 2.25, 56, bold=True, tone=WHITE)
    text(slide, "Acoustic features that distinguish speakers in the Oxford dataset",
         LEFT, 4.58, 10.4, 0.85, 23, tone="D2D2D2")
    rule(slide, 6.40, tone="5A5A5A")
    text(slide, "Jason Li", LEFT, 6.63, 6, 0.40, 17, tone=WHITE)
    text(slide, "December 7, 2026", 8.5, 6.63, 4, 0.42, 17, tone="D2D2D2", right=True)
    notes(slide, "Voice is inexpensive to record, and voice changes can accompany Parkinson’s disease. "
          "I used the Oxford dataset to ask which acoustic measures distinguish speakers in this cohort "
          "and how much survives when the model is tested on speakers it has never seen.")

    slide = header(deck, "Data", "Voice is easy to collect. The cohort is small.",
                   "Each recording is a sustained vowel summarized by acoustic measurements.")
    for x, value, label in (
        (LEFT, cohort["recordings"], "recordings"),
        (4.72, cohort["speaker_ids"], "speaker IDs"),
        (8.61, cohort["feature_count"], "acoustic features"),
    ):
        rule(slide, 2.55, x, x + 3.46)
        text(slide, str(value), x, 2.74, 3.45, 1.13, 63, bold=True)
        text(slide, label, x, 3.91, 3.45, 0.50, 23)
    text(slide, f'{cohort["parkinsons_ids"]} Parkinson’s IDs  ·  {cohort["control_ids"]} control IDs'
         "  ·  6–7 recordings per ID", LEFT, 4.77, 11.7, 0.49, 21)
    text(slide, "Base pitch, jitter, shimmer, noise ratios, and nonlinear measures",
         LEFT, 5.48, 11.7, 0.62, 19, tone=MUTED)
    footer(slide, "UCI Oxford detection dataset. Its narrative lists 31 people. The supplied CSV contains 32 distinct IDs.")
    notes(slide, "The measurement groups describe fundamental pitch, cycle-to-cycle timing variation or "
          "jitter, amplitude variation or shimmer, the ratio of noise to harmonics, and nonlinear "
          "properties of the signal. There are 147 Parkinson’s and 48 control recordings. I removed "
          "the final recording suffix from each name to get the speaker ID. The source narrative "
          "lists 31 people and 23 with Parkinson’s. The analysis retains all 32 IDs in the file. "
          "A sensitivity analysis checks each possible Parkinson’s-ID exclusion.")

    slide = header(deck, "Evaluation", "Test on speakers the model hasn’t seen",
                   "Four stratified speaker folds, repeated ten times")
    for x, title, body in (
        (LEFT, "Split by speaker", "Each test fold holds out\n6 Parkinson’s IDs and\n2 control IDs."),
        (4.72, "Fit on training folds", "Fit scaling, feature selection,\nand the model using\ntraining recordings."),
        (8.61, "Score each speaker", "Average each speaker’s\nrecording scores into\none prediction."),
    ):
        rule(slide, 2.70, x, x + 3.43)
        text(slide, title, x, 2.95, 3.47, 0.67, 22, bold=True)
        text(slide, body, x, 3.67, 3.47, 1.56, 19, tone=MUTED)
    text(slide, "Models", LEFT, 5.72, 1.35, 0.42, 16, bold=True)
    text(slide, "Logistic regression, RBF support vector machine, random forest",
         2.17, 5.70, 10.15, 0.45, 18)
    footer(slide, "Primary metric is speaker-level ROC AUC. Balanced accuracy, F1, sensitivity, and specificity are also reported.")
    notes(slide, "Each fold uses 24 training speaker IDs and eight test IDs. All recordings from an ID "
          "stay together. Logistic regression and the SVM are standardized from the training data, "
          "and all classifiers use balanced class weights. AUC measures the probability that a "
          "Parkinson’s speaker receives a higher score than a control, with half credit for ties. "
          "The metrics are computed from all held-out predictions in each repeat and then averaged.")

    nonlinear = detection.loc[("Random forest", "Nonlinear"), "auc"]
    shimmer = detection.loc[("RBF SVM", "Shimmer"), "auc"]
    slide = header(deck, "Question 1  /  Feature groups", "Nonlinear dynamics and shimmer lead",
                   "Each model was trained on one feature group at a time.")
    chart(slide, figures, "feature_groups", 0.60, 2.27, 8.51,
          "Nonlinear measurements lead for logistic regression and random forest. Shimmer leads for RBF SVM.")
    text(slide, f"{nonlinear:.3f}", 9.41, 2.37, 2.94, 0.92, 47, bold=True)
    text(slide, "Nonlinear features\nRandom forest", 9.44, 3.32, 2.96, 0.90, 19)
    text(slide, f"{shimmer:.3f}", 9.41, 4.46, 2.94, 0.81, 38, bold=True)
    text(slide, "Shimmer\nRBF SVM", 9.44, 5.30, 2.96, 0.88, 19)
    footer(slide, "Nonlinear features and shimmer each outscored the corresponding all-feature model in all three classifiers.")
    notes(slide, "Nonlinear features led for logistic regression and random forest. Shimmer, a "
          "measure of variation in loudness, led for the radial-basis-function SVM. Each of those "
          "groups exceeded the matching all-feature model for every classifier. Group sizes vary, "
          "so this is a comparison of predictive feature sets. Only eight controls support these estimates.")

    l1 = importance.nlargest(3, "l1_mean_abs_coef")
    forest = importance.nlargest(3, "forest_auc_drop")
    ppe = descriptives.loc["PPE"]
    correlation = cohort["ppe_spread1_speaker_spearman"]
    slide = header(deck, "Question 2  /  Feature importance", "Two rankings point to pitch irregularity",
                   "Spread1 and pitch period entropy (PPE) ranked highly in both models.")
    text(slide, "L1 logistic regression", LEFT, 2.28, 5.34, 0.43, 22, bold=True)
    text(slide, "Random forest permutation", 7.00, 2.28, 5.34, 0.43, 22, bold=True)
    table(slide, ("Feature", "Mean |coefficient|"),
          [(name, f"{row.l1_mean_abs_coef:.2f}") for name, row in l1.iterrows()],
          LEFT, 2.88, (2.06, 3.32), row_height=0.54)
    table(slide, ("Feature", "Mean AUC drop"),
          [(name, f"{row.forest_auc_drop:.3f}") for name, row in forest.iterrows()],
          7.00, 2.88, (2.06, 3.32), row_height=0.54)
    text(slide, f"PPE median  {ppe.parkinsons_median:.3f} in Parkinson’s  ·  {ppe.control_median:.3f} in controls",
         LEFT, 5.37, 11.59, 0.52, 20, bold=True)
    text(slide, f"PPE and spread1 moved together across speakers (Spearman ρ = {correlation:.2f}).",
         LEFT, 6.01, 11.59, 0.48, 18, tone=MUTED)
    footer(slide, "PPE and spread1 quantify aspects of pitch variation. Feature ranks describe model associations.")
    notes(slide, "The L1 list ranks absolute standardized coefficients from the training fits. For "
          "the random forest, I swapped a single feature across speaker blocks in the test fold "
          "and measured how much AUC fell. PPE was first in the forest and fifth under L1. Spread1 "
          "was first under L1 and second in the forest. D2 was third in both. The overall rank "
          f"correlation was {cohort['rank_spearman']:.2f}, so agreement is strongest near the top. "
          "The high correlation between spread1 and PPE makes it hard to assign independent importance.")

    top1 = detection.loc[("Logistic", "Top 1"), "auc"]
    full = detection.loc[("Logistic", "All 22"), "auc"]
    delta = comparison.loc["Top 1"]
    slide = header(deck, "Question 3  /  Feature count", "One selected feature beat all 22 here",
                   "Each subset was chosen inside the training fold, then tested on held-out speakers.")
    chart(slide, figures, "compact_models", 0.68, 2.46, 8.27,
          f"Logistic regression AUC is {top1:.3f} with one training-selected feature and {full:.3f} with all 22.")
    text(slide, f"{top1:.3f}", 9.36, 2.40, 3.07, 1.08, 58, bold=True)
    text(slide, "One selected feature", 9.41, 3.57, 2.99, 0.46, 18)
    text(slide, f"{full:.3f}", 9.36, 4.41, 3.07, 0.82, 42, bold=True)
    text(slide, "All 22 features", 9.41, 5.35, 2.99, 0.44, 18)
    footer(slide, "Whiskers are 95% speaker bootstrap intervals conditional on the fitted cross-validation predictions.")
    notes(slide, f"The one-feature model improved mean AUC by {delta.auc_difference:.3f}. Its paired "
          f"conditional bootstrap interval for the difference was {delta.auc_lo:.3f} to {delta.auc_hi:.3f}. "
          "Selection used a fresh L1 model in every outer training fold, and the reduced model was "
          "refit with the same L2 logistic settings as the all-feature model. The selected feature "
          "can vary by split. With stronger L2 regularization the full model reached an AUC of "
          f"{parameters.loc[0.1, 'auc']:.3f}, consistent with a variance or regularization effect.")

    svm = audit.loc["RBF SVM", "auc"]
    rf = audit.loc["Random forest", "auc"]
    slide = header(deck, "Validation check", "Splitting recordings inflates AUC",
                   "The same models were scored per recording under both split protocols.")
    chart(slide, figures, "split_audit", 0.66, 2.51, 8.10,
          "All three classifiers produce higher recording-level AUC when recordings are shuffled across splits.")
    overlap = cohort["recording_split_speaker_overlap_rate"]
    text(slide, f"{overlap:.0%}", 9.31, 2.56, 3.1, 0.95, 49, bold=True)
    text(slide, "of shuffled test recordings\nshared a speaker with training.",
         9.36, 3.57, 3.02, 1.05, 17)
    text(slide, f"SVM  {svm['Speaker']:.3f} → {svm['Recording']:.3f}",
         9.36, 5.10, 3.02, 0.44, 16, bold=True)
    footer(slide, "All 22 features. Speaker-split and recording-split AUC both use the recording as the scoring unit.")
    notes(slide, "Changing the split protocol lets the model benefit from voice characteristics of "
          "people already present in training. The random forest’s recording-level AUC rose from "
          f"{rf['Speaker']:.3f} to {rf['Recording']:.3f}. Both sides of the comparison score the same "
          "195 recordings. Twala reported the same direction on Oxford under a different "
          "cross-validation setup, with random forest AUC increasing from 0.808 to 0.959.")

    slide = header(deck, "Separate telemonitoring study", "Voice gave little gain on severity",
                   f'{tele_cohort["recordings"]:,} home recordings  ·  {tele_cohort["speaker_ids"]} people with Parkinson’s')
    rows = []
    for label, model, features in (
        ("Training median", "Median baseline", "No predictors"),
        ("Age, sex, and day", "Ridge", "Age, sex, day"),
        ("Voice only", "Ridge", "Voice only"),
        ("Voice with age, sex, and day", "Ridge", "Voice + age, sex, day"),
    ):
        rows.append((label, *[
            f"{severity.loc[(model, features, target), 'speaker_weighted_mae']:.2f}"
            for target in ("motor_UPDRS", "total_UPDRS")
        ]))
    table(slide, ("Input to ridge or baseline", "Motor MAE", "Total MAE"),
          rows, LEFT, 2.57, (4.15, 1.60, 1.60), row_height=0.60, highlight=(0, 2))
    motor_gain = (
        severity.loc[("Median baseline", "No predictors", "motor_UPDRS"), "speaker_weighted_mae"]
        - severity.loc[("Ridge", "Voice only", "motor_UPDRS"), "speaker_weighted_mae"]
    )
    text(slide, "Motor score", 8.80, 2.81, 3.52, 0.39, 19, bold=True)
    text(slide, f"Voice-only ridge improved\non the baseline by {motor_gain:.2f} points.",
         8.80, 3.34, 3.52, 1.10, 18)
    text(slide, "Total score", 8.80, 4.62, 3.52, 0.39, 19, bold=True)
    text(slide, "The training median had\nthe lowest error.", 8.80, 5.15, 3.52, 0.97, 18)
    footer(slide, "Five speaker-grouped folds. Lower mean absolute error (MAE) is better. UPDRS scores are interpolated.")
    notes(slide, "The telemonitoring cohort contains people with Parkinson’s and evaluates a separate "
          "regression task. I held out whole people and weighted each speaker equally when scoring. "
          "The outcomes were motor and total Unified Parkinson’s Disease Rating Scale scores, "
          f"interpolated between clinician visits. Voice-only ridge lowered motor MAE by {motor_gain:.2f} "
          "points relative to the training median. The median yielded the lowest total UPDRS MAE. "
          "Individual baseline severity and unmeasured differences are plausible "
          "sources of error in an unseen-person setting.")

    count = sensitivity.pivot(index="excluded_speaker_id", columns="features", values="auc")
    higher = int((count["Nonlinear"] > count["All 22"]).sum())
    slide = header(deck, "Discussion", "A small set of features carried the signal", dark=True)
    for y, heading, body in (
        (2.27, "Acoustic signal", "Nonlinear pitch and voice dynamics, plus shimmer, were the strongest feature groups."),
        (3.60, "Limits", "Eight controls and correlated measurements leave substantial uncertainty about generalization."),
        (4.93, "Next study", "Test the compact model on an independent cohort with more controls and different equipment."),
    ):
        text(slide, heading, LEFT, y, 2.50, 0.54, 20, bold=True, tone=WHITE)
        text(slide, body, 3.44, y, 8.96, 0.88, 21, tone="E1E1E1")
        rule(slide, y - 0.21, tone="535353")
    footer(slide, f"Nonlinear logistic AUC exceeded the full model after every single Parkinson’s-ID exclusion ({higher}/{len(count)}).",
           dark=True)
    notes(slide, "Feature importance summarizes associations in a small convenience cohort. This "
          "study uses sustained vowels and has limited demographic metadata. It cannot estimate "
          "specificity against other voice disorders or clinical groups. The published 91.4 percent "
          "accuracy from Little and colleagues used a different bootstrap protocol and metric. "
          "Their inclusion of PPE is consistent with this study’s feature ranking. The most valuable "
          "follow-up is a prespecified speaker-level test in a separate recording cohort.")

    slide = header(deck, "Code and sources", "Reproduce the experiments")
    repo_label = repo_url.removeprefix("https://")
    text(slide, repo_label, LEFT, 2.00, 11.56, 0.62, 24, bold=True, link=repo_url)
    text(slide, "README, execution commands, results tables, plots, and data attribution",
         LEFT, 2.79, 11.56, 0.49, 18, tone=MUTED)
    rule(slide, 3.53)
    sources = (
        ("UCI Parkinsons detection data", "https://doi.org/10.24432/C59C74"),
        ("UCI Parkinsons Telemonitoring data", "https://doi.org/10.24432/C5ZS3N"),
        ("Little et al. (2009), dysphonia and pitch period entropy", "https://doi.org/10.1109/TBME.2008.2005954"),
        ("Tsanas et al. (2010), remote severity monitoring", "https://pubmed.ncbi.nlm.nih.gov/19932995/"),
        ("Twala (2026), subject grouping and cross-dataset generalization", "https://doi.org/10.1016/j.ibmed.2026.100499"),
    )
    for i, (label, url) in enumerate(sources):
        text(slide, label, LEFT, 3.85 + i * 0.47, 11.5, 0.40, 17, link=url)
    footer(slide, "DATASCI 347  ·  Jason Li  ·  December 7, 2026")
    notes(slide, "The public repository contains the input tables and instructions to regenerate the "
          "metrics, figures, and PowerPoint. The source links include the original acoustic "
          "measurement and telemonitoring papers and the independent evaluation design study.")

    slide = header(deck, "Appendix  /  Metrics", "F1 can obscure missed controls",
                   "Mean speaker-level metrics across ten repeats")
    configs = (
        ("Majority baseline", "Majority baseline", "No predictors"),
        ("Logistic, all 22", "Logistic", "All 22"),
        ("RBF SVM, all 22", "RBF SVM", "All 22"),
        ("Random forest, all 22", "Random forest", "All 22"),
        ("Logistic, top 1", "Logistic", "Top 1"),
    )
    table(slide, ("Model", "ROC AUC", "Balanced acc.", "F1", "Sensitivity", "Specificity"),
          [(label, *[f"{detection.loc[(model, subset), metric]:.3f}" for metric in
                     ("auc", "balanced_accuracy", "f1", "sensitivity", "specificity")])
           for label, model, subset in configs],
          LEFT, 2.42, (3.10, 1.28, 1.88, 1.07, 1.96, 1.98), row_height=0.55, highlight=(0, 4))
    footer(slide, "The majority baseline labeled every speaker as Parkinson’s. The controls account for one quarter of speaker IDs.")
    notes(slide, "The all-feature forest had the highest F1 of the all-feature models. Its specificity "
          "was around 36 percent. F1 emphasizes the positive class and is high for a classifier "
          "that always predicts Parkinson’s in this imbalanced sample. Balanced accuracy gives "
          "sensitivity and specificity equal weight.")

    slide = header(deck, "Appendix  /  Parameters", "Model settings and sensitivity")
    text(slide, "Detection models", LEFT, 2.13, 6.55, 0.50, 22, bold=True)
    for i, line in enumerate((
        "L2 and L1 logistic  ·  C = 1",
        "RBF SVM  ·  C = 1, gamma = scale",
        "Random forest  ·  250 trees, leaf minimum of 2",
        "All models  ·  balanced class weights",
    )):
        text(slide, line, LEFT, 2.84 + 0.56 * i, 6.4, 0.44, 17)
    text(slide, "Full logistic model", 7.47, 2.13, 4.94, 0.50, 22, bold=True)
    table(slide, ("C", "ROC AUC"),
          [(f"{c:g}", f"{row.auc:.3f}") for c, row in parameters.iterrows()],
          7.47, 2.78, (2.12, 2.72), row_height=0.56)
    first = importance["top1_selection_rate"].nlargest(2)
    folds = data["protocol"]["repeats"] * data["protocol"]["folds"]
    first_counts = (first * folds).round().astype(int)
    text(slide, f"The one-feature model used {first.index[0]} in {first_counts.iloc[0]} of {folds} fits "
         f"and {first.index[1]} in {first_counts.iloc[1]}.", LEFT, 5.70, 11.57, 0.69, 18, bold=True)
    footer(slide, "Lower C applies stronger logistic regularization. All sensitivity settings use the same speaker folds.")
    notes(slide, "Fixed parameters keep the group comparisons aligned and limit tuning on 32 "
          "speaker IDs. The 250 trees reduce the effect of random tree draws. A leaf minimum of "
          "two limits the smallest fitted regions. The logistic sensitivity test shows that "
          "regularization matters and that the full model can improve even without selecting features. "
          "The separate severity analysis uses ridge alpha 10 and a 150-tree regression forest.")
    return deck


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / FILENAME)
    parser.add_argument("--repo-url", default="https://github.com/razerblae/parkinsons-voice-datasci347")
    args = parser.parse_args()
    deck = build(args.results_dir, args.repo_url)
    deck.save(args.output)
    print(f"Wrote {len(deck.slides)} slides to {args.output}")


if __name__ == "__main__":
    main()
