"""Compare classifiers fairly with training-only stratified cross-validation."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from src.baseline_model import build_preprocessor


def candidate_models(random_state=42):
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "Linear SVM": LinearSVC(random_state=random_state, max_iter=5000),
    }


def compare_models(X_train, X_test, y_train, y_test, reports_dir, models_dir, random_state=42):
    reports_dir, models_dir = Path(reports_dir), Path(models_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {m: m for m in ("accuracy", "precision", "recall", "f1")}
    rows, fitted = [], {}
    for name, estimator in candidate_models(random_state).items():
        model = Pipeline([("preprocessor", build_preprocessor()), ("classifier", estimator)])
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring,
                                return_train_score=False, n_jobs=1, error_score="raise")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        row = {"model": name}
        for metric in scoring:
            vals = scores[f"test_{metric}"]
            row[f"cv_{metric}_mean"] = float(vals.mean())
            row[f"cv_{metric}_std"] = float(vals.std(ddof=1))
        row.update({
            "test_accuracy": float(accuracy_score(y_test, pred)),
            "test_precision": float(precision_score(y_test, pred, zero_division=0)),
            "test_recall": float(recall_score(y_test, pred, zero_division=0)),
            "test_f1": float(f1_score(y_test, pred, zero_division=0)),
        })
        row["recall_gap"] = abs(row["cv_recall_mean"] - row["test_recall"])
        row["f1_gap"] = abs(row["cv_f1_mean"] - row["test_f1"])
        rows.append(row)
        fitted[name] = model
    # Recall prioritizes finding low-yield fields; CV F1 breaks ties.
    rows.sort(key=lambda r: (r["cv_recall_mean"], r["cv_f1_mean"]), reverse=True)
    selected = rows[0]
    for row in rows:
        row["selected"] = row["model"] == selected["model"]
    pd.DataFrame(rows).to_csv(reports_dir / "model_comparison.csv", index=False)
    joblib.dump(fitted[selected["model"]], models_dir / "project_model.joblib")
    summary = {
        "selected_model": selected["model"],
        "selection_rule": "Highest mean stratified 5-fold CV recall; CV F1 breaks ties.",
        "cross_validation": {m: selected[f"cv_{m}_mean"] for m in scoring},
        "cross_validation_std": {m: selected[f"cv_{m}_std"] for m in scoring},
        "test_scores": {m: selected[f"test_{m}"] for m in scoring},
        "random_state": random_state, "cv_folds": 5,
    }
    (reports_dir / "selected_model.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_report(rows, summary, reports_dir / "model_comparison.md")
    return pd.DataFrame(rows), summary


def _write_report(rows, summary, path):
    lines = ["# Week 2 model comparison", "",
        "All candidates use the Week 1 stratified 80:20 split. Stratified 5-fold CV "
        "uses training rows only; the held-out test set is evaluated once per model.", "",
        "| Model | CV accuracy (mean +/- SD) | CV precision (mean +/- SD) | CV recall (mean +/- SD) | CV F1 (mean +/- SD) | Test accuracy | Test precision | Test recall | Test F1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        cv = ["{:.4f} +/- {:.4f}".format(r[f"cv_{m}_mean"], r[f"cv_{m}_std"])
              for m in ("accuracy", "precision", "recall", "f1")]
        test = [f"{r[f'test_{m}']:.4f}" for m in ("accuracy", "precision", "recall", "f1")]
        lines.append("| " + r["model"] + (" **(selected)**" if r["selected"] else "")
                     + " | " + " | ".join(cv + test) + " |")
    lines += ["", "## Selected project model", "",
        f"**{summary['selected_model']}** was selected by highest mean CV recall; CV F1 breaks ties. "
        "Recall is prioritized because a missed at-risk field remains unflagged; F1 balances "
        "false alarms that require farm follow-up.", "",
        "Selected-model test scores: " + ", ".join(
            f"{m} {summary['test_scores'][m]:.4f}" for m in ("accuracy", "precision", "recall", "f1")) + ".",
        "", "## Cross-validation and test-set differences", ""]
    gaps = [r for r in rows if r["recall_gap"] >= .05 or r["f1_gap"] >= .05]
    if gaps:
        lines.append("Models with a recall or F1 CV/test gap of at least 0.05:")
        lines += [f"- **{r['model']}**: recall gap {r['recall_gap']:.4f}, F1 gap {r['f1_gap']:.4f}. "
                  "A holdout may differ from the five-fold average due to sampling variation "
                  "and sensitivity to the held-out examples." for r in gaps]
    else:
        lines.append("No model has a recall or F1 difference of 0.05 or more between its CV mean and "
                     "test score. Smaller gaps are consistent with variation between folds and "
                     "one independent holdout.")
    lines += ["", "Test scores were not used for model selection. The selected model was refit on "
              "all training rows and saved to `models/project_model.joblib`.", "",
              "These results describe this dataset and split; they do not establish performance "
              "on new farms or seasons."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
