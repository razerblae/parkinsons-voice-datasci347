"""Run the speaker-grouped Parkinson's voice experiments and export results."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parent
SEED = 347
REPEATS = 10
FOLDS = 4
BOOTSTRAPS = 2000
PERMUTATIONS = 20
FEATURE_GROUPS = {
    "Base pitch": ["MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)"],
    "Jitter": ["MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP"],
    "Shimmer": [
        "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3",
        "Shimmer:APQ5", "MDVP:APQ", "Shimmer:DDA",
    ],
    "Noise ratios": ["NHR", "HNR"],
    "Nonlinear": ["RPDE", "DFA", "spread1", "spread2", "D2", "PPE"],
}
ALL = "All 22"
FEATURE_SETS = {ALL: sum(FEATURE_GROUPS.values(), []), **FEATURE_GROUPS}
CLASSIFIERS = ("Logistic", "RBF SVM", "Random forest")
TOP_K = (1, 3, 5)
LOGISTIC_C = (0.1, 1.0, 10.0)


def logistic(c=1.0, penalty="l2"):
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, penalty=penalty, solver=solver, class_weight="balanced",
                           max_iter=3000, random_state=SEED),
    )


def classifiers(seed):
    return {
        "Logistic": logistic(),
        "RBF SVM": make_pipeline(
            StandardScaler(), SVC(C=1.0, gamma="scale", class_weight="balanced")
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=250, max_features="sqrt", min_samples_leaf=2,
            class_weight="balanced", random_state=seed,
        ),
    }


def detection_data(path):
    data = pd.read_csv(path)
    if (
        data.isna().any().any()
        or data["name"].duplicated().any()
        or not data["name"].str.fullmatch(r"phon_R\d+_S\d+_\d+").all()
        or set(data.columns) != {"name", "status", *FEATURE_SETS[ALL]}
        or set(data["status"]) != {0, 1}
    ):
        raise ValueError("Expected the complete Oxford detection CSV and unique recording names.")
    speaker = data["name"].str.rsplit("_", n=1).str[0]
    labels = data["status"].groupby(speaker)
    if not labels.nunique().eq(1).all():
        raise ValueError("Each speaker must have one diagnosis label.")
    people, codes = np.unique(speaker, return_inverse=True)
    return data, people, codes, labels.first().reindex(people).to_numpy()


def speaker_folds(codes, speaker_y, repeat):
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + repeat)
    for train_people, test_people in splitter.split(speaker_y, speaker_y):
        train = np.flatnonzero(np.isin(codes, train_people))
        test = np.flatnonzero(np.isin(codes, test_people))
        yield train, test, test_people


def scores(model, features):
    if hasattr(model, "decision_function"):
        return model.decision_function(features)
    return model.predict_proba(features)[:, 1] - 0.5


def speaker_average(values, local_codes):
    return np.bincount(local_codes, weights=values) / np.bincount(local_codes)


def speaker_permutations(local_codes, rng):
    """Map each recipient's rows to recordings from a randomly assigned donor."""
    blocks = [np.flatnonzero(local_codes == i) for i in range(local_codes.max() + 1)]
    permutations = np.empty((PERMUTATIONS, local_codes.size), dtype=int)
    for mapping in permutations:
        for recipient, donor in enumerate(rng.permutation(len(blocks))):
            rows = blocks[recipient]
            source = blocks[donor]
            # Match relative positions when a speaker has six vs. seven recordings.
            positions = np.rint(np.linspace(0, len(source) - 1, len(rows))).astype(int)
            mapping[rows] = source[positions]
    return permutations


def forest_importance(model, test_x, test_y, local_codes, raw_scores, rng):
    mappings = speaker_permutations(local_codes, rng)
    baseline = roc_auc_score(test_y, speaker_average(raw_scores, local_codes))
    drops = []
    for column in range(test_x.shape[1]):
        permuted = np.broadcast_to(test_x, (PERMUTATIONS, *test_x.shape)).copy()
        permuted[:, :, column] = test_x[mappings, column]
        predictions = scores(model, permuted.reshape(-1, test_x.shape[1]))
        permuted_auc = [
            roc_auc_score(test_y, speaker_average(row, local_codes))
            for row in predictions.reshape(PERMUTATIONS, -1)
        ]
        drops.append(baseline - np.mean(permuted_auc))
    return np.asarray(drops)


def metrics(y, prediction):
    hard = prediction >= 0
    return {
        "auc": roc_auc_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(y, hard),
        "f1": f1_score(y, hard, zero_division=0),
        "sensitivity": hard[y == 1].mean(),
        "specificity": 1 - hard[y == 0].mean(),
    }


def summarize(y, predictions):
    per_repeat = pd.DataFrame([metrics(y, row) for row in predictions])
    return {**per_repeat.mean().to_dict(), "auc_split_sd": per_repeat["auc"].std()}


def bootstrap_auc(y, predictions, positive_draws, negative_draws):
    # Using the same speaker draws for each model preserves the pairing.
    difference = predictions[:, y == 1, None] - predictions[:, None, y == 0]
    pair_scores = ((difference > 0) + 0.5 * (difference == 0)).mean(axis=0)
    sampled_pairs = pair_scores[positive_draws[:, :, None], negative_draws[:, None, :]]
    return sampled_pairs.mean(axis=(1, 2))


def interval(values):
    return dict(zip(("auc_lo", "auc_hi"), np.quantile(values, [0.025, 0.975])))


def leave_one_pd_id_out(x, codes, speaker_y):
    """Re-run each logistic comparison after each possible extra PD ID is removed."""
    results = []
    all_people = np.arange(len(speaker_y))
    nonlinear_columns = [FEATURE_SETS[ALL].index(f) for f in FEATURE_GROUPS["Nonlinear"]]
    y = speaker_y[codes]
    for dropped in np.flatnonzero(speaker_y == 1):
        held_y = np.delete(speaker_y, dropped)
        mapping = np.searchsorted(np.delete(all_people, dropped), codes[codes != dropped])
        held_x, held_rows_y = x[codes != dropped], y[codes != dropped]
        for name, subset in ((ALL, held_x), ("Nonlinear", held_x[:, nonlinear_columns])):
            aucs = []
            for repeat in range(REPEATS):
                predicted = np.empty(len(held_y))
                for train, test, test_people in speaker_folds(mapping, held_y, repeat):
                    model = logistic().fit(subset[train], held_rows_y[train])
                    local_codes = np.searchsorted(test_people, mapping[test])
                    predicted[test_people] = speaker_average(scores(model, subset[test]), local_codes)
                aucs.append(roc_auc_score(held_y, predicted))
            results.append({"excluded_index": int(dropped), "features": name, "auc": np.mean(aucs)})
    return results


def classification(data_dir, output_dir):
    data, people, codes, speaker_y = detection_data(data_dir / "parkinsons.data")
    y = data["status"].to_numpy()
    x = {name: data[columns].to_numpy() for name, columns in FEATURE_SETS.items()}
    features = FEATURE_SETS[ALL]
    fold_predictions = {
        (model, name): np.full((REPEATS, len(people)), np.nan)
        for model in CLASSIFIERS for name in FEATURE_SETS
    }
    fold_predictions.update({
        ("Logistic", f"Top {k}"): np.full((REPEATS, len(people)), np.nan) for k in TOP_K
    })
    grouped_rows = {model: np.full((REPEATS, len(y)), np.nan) for model in CLASSIFIERS}
    shuffled_rows = {model: np.full((REPEATS, len(y)), np.nan) for model in CLASSIFIERS}
    parameter_predictions = {
        c: np.full((REPEATS, len(people)), np.nan) for c in LOGISTIC_C if c != 1.0
    }
    l1_weights, forest_drops, ranks_3, overlap_rates = [], [], [], []

    for repeat in range(REPEATS):
        for fold, (train, test, test_people) in enumerate(speaker_folds(codes, speaker_y, repeat)):
            seed = SEED + repeat * FOLDS + fold
            test_codes = np.searchsorted(test_people, codes[test])
            for name, subset in x.items():
                for model_name, model in classifiers(seed).items():
                    model.fit(subset[train], y[train])
                    raw = scores(model, subset[test])
                    fold_predictions[model_name, name][repeat, test_people] = speaker_average(raw, test_codes)
                    if name == ALL:
                        grouped_rows[model_name][repeat, test] = raw
                        if model_name == "Logistic":
                            l2_weights = model[-1].coef_.ravel()
                        if model_name == "Random forest":
                            forest_drops.append(forest_importance(
                                model, subset[test], speaker_y[test_people], test_codes,
                                raw, np.random.default_rng(seed),
                            ))

            for c, predictions in parameter_predictions.items():
                model = logistic(c=c).fit(x[ALL][train], y[train])
                predictions[repeat, test_people] = speaker_average(scores(model, x[ALL][test]), test_codes)

            sparse_model = logistic(penalty="l1").fit(x[ALL][train], y[train])
            coefficients = sparse_model[-1].coef_.ravel()
            l1_weights.append(coefficients)
            ranked = np.lexsort((np.asarray(features), -np.abs(l2_weights), -np.abs(coefficients)))
            ranks_3.append(ranked[:3])
            for k in TOP_K:
                subset = x[ALL][:, ranked[:k]]
                final_model = logistic().fit(subset[train], y[train])
                fold_predictions["Logistic", f"Top {k}"][repeat, test_people] = speaker_average(
                    scores(final_model, subset[test]), test_codes
                )

        row_cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + repeat)
        for fold, (train, test) in enumerate(row_cv.split(x[ALL], y)):
            overlap_rates.extend(np.isin(codes[test], codes[train]).tolist())
            for model_name, model in classifiers(SEED + repeat * FOLDS + fold).items():
                model.fit(x[ALL][train], y[train])
                shuffled_rows[model_name][repeat, test] = scores(model, x[ALL][test])
        print(f"Detection repeat {repeat + 1}/{REPEATS}", flush=True)

    fold_predictions["Majority baseline", "No predictors"] = np.ones((REPEATS, len(people)))
    rng = np.random.default_rng(SEED)
    positive = rng.integers((speaker_y == 1).sum(), size=(BOOTSTRAPS, int((speaker_y == 1).sum())))
    negative = rng.integers((speaker_y == 0).sum(), size=(BOOTSTRAPS, int((speaker_y == 0).sum())))
    auc_distributions = {}
    results = []
    for (model, name), predictions in fold_predictions.items():
        if not np.isfinite(predictions).all():
            raise RuntimeError("Missing out-of-fold speaker scores.")
        sampled = bootstrap_auc(speaker_y, predictions, positive, negative)
        auc_distributions[model, name] = sampled
        results.append({
            "model": model, "features": name, **summarize(speaker_y, predictions), **interval(sampled)
        })
    pd.DataFrame(results).to_csv(output_dir / "detection_metrics.csv", index=False)
    comparisons = []
    for k in TOP_K:
        name = f"Top {k}"
        sampled = auc_distributions["Logistic", name] - auc_distributions["Logistic", ALL]
        mean_difference = (
            summarize(speaker_y, fold_predictions["Logistic", name])["auc"]
            - summarize(speaker_y, fold_predictions["Logistic", ALL])["auc"]
        )
        comparisons.append({"features": name, "auc_difference": mean_difference, **interval(sampled)})
    pd.DataFrame(comparisons).to_csv(output_dir / "compact_comparison.csv", index=False)
    parameter_predictions[1.0] = fold_predictions["Logistic", ALL]
    pd.DataFrame([
        {"c": c, **summarize(speaker_y, parameter_predictions[c])} for c in LOGISTIC_C
    ]).to_csv(output_dir / "parameter_sensitivity.csv", index=False)

    audit = [
        {"model": model, "split": name, **summarize(y, predictions[model])}
        for model in CLASSIFIERS
        for name, predictions in (("Speaker", grouped_rows), ("Recording", shuffled_rows))
    ]
    pd.DataFrame(audit).to_csv(output_dir / "split_audit.csv", index=False)

    l1_weights = np.asarray(l1_weights)
    drops = np.asarray(forest_drops)
    top_counts = np.bincount(np.concatenate(ranks_3), minlength=len(features))
    first_counts = np.bincount(np.asarray(ranks_3)[:, 0], minlength=len(features))
    feature_to_group = {feature: group for group, names in FEATURE_GROUPS.items() for feature in names}
    feature_stats = pd.DataFrame({
        "feature": features,
        "group": [feature_to_group[f] for f in features],
        "l1_mean_abs_coef": np.abs(l1_weights).mean(axis=0),
        "l1_mean_coef": l1_weights.mean(axis=0),
        "l1_nonzero_rate": (np.abs(l1_weights) > 1e-8).mean(axis=0),
        "top1_selection_rate": first_counts / (REPEATS * FOLDS),
        "top3_selection_rate": top_counts / (REPEATS * FOLDS),
        "forest_auc_drop": drops.mean(axis=0),
        "forest_auc_drop_fold_sd": drops.std(axis=0, ddof=1),
    })
    feature_stats.to_csv(output_dir / "feature_importance.csv", index=False)
    speaker_means = data[features].groupby(codes).mean().assign(status=speaker_y)
    median_by_label = speaker_means.groupby("status").median().T
    median_by_label.columns = ["control_median", "parkinsons_median"]
    median_by_label.rename_axis("feature").to_csv(output_dir / "feature_descriptives.csv")

    sensitivity = pd.DataFrame(leave_one_pd_id_out(x[ALL], codes, speaker_y))
    sensitivity["excluded_speaker_id"] = people[sensitivity.pop("excluded_index")]
    sensitivity.to_csv(output_dir / "cohort_sensitivity.csv", index=False)
    summary = {
        "recordings": len(data),
        "speaker_ids": len(people),
        "feature_count": len(features),
        "parkinsons_ids": int((speaker_y == 1).sum()),
        "control_ids": int((speaker_y == 0).sum()),
        "parkinsons_recordings": int((y == 1).sum()),
        "control_recordings": int((y == 0).sum()),
        "recordings_per_id": [int(np.bincount(codes).min()), int(np.bincount(codes).max())],
        "recording_split_speaker_overlap_rate": np.mean(overlap_rates),
        "rank_spearman": float(spearmanr(feature_stats["l1_mean_abs_coef"], feature_stats["forest_auc_drop"]).statistic),
        "ppe_spread1_speaker_spearman": float(speaker_means["PPE"].corr(speaker_means["spread1"], method="spearman")),
    }
    return summary


def telemonitoring(data_dir, output_dir):
    data = pd.read_csv(data_dir / "telemonitoring" / "parkinsons_updrs.data")
    targets = ["motor_UPDRS", "total_UPDRS"]
    context = ["age", "sex", "test_time"]
    ids = data["subject#"]
    excluded = {"subject#", *targets, *context}
    acoustic = [name for name in data if name not in excluded]
    if data.isna().any().any() or len(acoustic) != 16:
        raise ValueError("Expected complete telemonitoring data with 16 acoustic features.")
    x = {
        "Age, sex, day": data[context],
        "Voice only": data[acoustic],
        "Voice + age, sex, day": data[acoustic + context],
    }
    splitter = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = []
    for target in targets:
        y = data[target].to_numpy()
        predictions = {("Median baseline", "No predictors"): np.empty(len(y))}
        predictions.update({
            (model, name): np.empty(len(y)) for model in ("Ridge", "Random forest") for name in x
        })
        for fold, (train, test) in enumerate(splitter.split(data, y, ids)):
            dummy = DummyRegressor(strategy="median").fit(data.iloc[train], y[train])
            predictions["Median baseline", "No predictors"][test] = dummy.predict(data.iloc[test])
            for name, subset in x.items():
                models = {
                    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10)),
                    "Random forest": RandomForestRegressor(
                        n_estimators=150, max_features=0.7, min_samples_leaf=8,
                        random_state=SEED + fold, n_jobs=2,
                    ),
                }
                for model_name, model in models.items():
                    model.fit(subset.iloc[train], y[train])
                    predictions[model_name, name][test] = model.predict(subset.iloc[test])
        for (model, name), predicted in predictions.items():
            person_mae = pd.Series(np.abs(y - predicted)).groupby(ids).mean()
            results.append({
                "target": target, "features": name, "model": model,
                "speaker_weighted_mae": person_mae.mean(),
            })
        print(f"Telemonitoring: {target} complete", flush=True)
    pd.DataFrame(results).to_csv(output_dir / "telemonitoring_metrics.csv", index=False)
    recordings_per_person = ids.value_counts()
    return {
        "recordings": len(data), "speaker_ids": ids.nunique(), "voice_features": len(acoustic),
        "recordings_per_id": [int(recordings_per_person.min()), int(recordings_per_person.max())],
        "age_range": [int(data["age"].min()), int(data["age"].max())],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data_parkinsons")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    detection = classification(args.data_dir, args.output_dir)
    monitoring = telemonitoring(args.data_dir, args.output_dir)
    summary = {
        "detection": detection,
        "telemonitoring": monitoring,
        "protocol": {"seed": SEED, "repeats": REPEATS, "folds": FOLDS,
                     "bootstraps": BOOTSTRAPS, "permutations_per_feature_per_fold": PERMUTATIONS},
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
        },
    }
    (args.output_dir / "study_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote results in {time.monotonic() - start:.1f} seconds to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
