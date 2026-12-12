from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, normalize
from sklearn.svm import SVC


def _get_senses(rows) -> List[str]:
    if isinstance(rows, pd.DataFrame):
        col = "sense" if "sense" in rows.columns else "sense_id"
        return rows[col].fillna("").astype(str).tolist()
    if isinstance(rows, list) and len(rows) > 0 and isinstance(rows[0], dict):
        key = "sense" if "sense" in rows[0] else "sense_id"
        return ["" if r.get(key) is None else str(r.get(key)) for r in rows]
    raise TypeError(f"Unsupported rows format: {type(rows)}")


def _build_classifier(
    model_name: str, random_state: int = 42, early_stopping: bool = True
):
    if model_name == "logreg":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        )
    elif model_name == "svm_rbf":
        return SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced",
            random_state=random_state,
        )
    elif model_name == "mlp":
        mlp = MLPClassifier(
            hidden_layer_sizes=(256,),
            max_iter=1000,
            n_iter_no_change=20,
            early_stopping=early_stopping,
            random_state=random_state,
        )
        return make_pipeline(StandardScaler(), mlp)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")


def _can_use_mlp_early_stopping(y_train: np.ndarray, min_train_per_class: int = 10) -> bool:
    if len(y_train) < 30:
        return False
    train_counts = np.bincount(y_train)
    if len(train_counts) == 0 or int(train_counts.min()) < min_train_per_class:
        return False
    return True


def evaluate_multiclass_for_lemma(
    store,
    lemma: str,
    models: List[str] = ("logreg", "svm_rbf", "mlp"),
    test_size: float = 0.2,
    min_per_class: int = 2,
    cv_threshold_per_class: int = 5,
    n_splits_max: int = 5,
    random_state: int = 42,
    l2_norm: bool = True,
) -> List[Dict]:
    """
    Predict multi-class `sense` for each usage of `lemma`.
    - Skips any lemma where any sense has fewer than max(2, min_per_class) usages.
    - Uses StratifiedKFold when the rarest sense has < `cv_threshold_per_class` usages.
    - Uses StratifiedShuffleSplit otherwise.
    - Disables MLP early_stopping on CV or small training splits to avoid internal
      stratified validation split errors on rare classes.
    """
    X, rows = store.for_lemma(lemma)
    if X is None or len(X) == 0:
        return []

    X_arr = np.asarray(X, dtype=np.float32)
    senses = _get_senses(rows)

    n_rows = min(len(X_arr), len(senses))
    if n_rows == 0:
        return []
    X_arr = X_arr[:n_rows]
    senses = [s for s in senses[:n_rows] if s != ""]
    if len(senses) != n_rows or len(senses) == 0:
        return []

    if l2_norm:
        X_arr = normalize(X_arr, norm="l2")

    le = LabelEncoder()
    y = le.fit_transform(senses)
    n_classes = len(le.classes_)
    if n_classes < 2:
        return []

    counts = np.bincount(y)
    min_count = int(counts.min())
    effective_min = max(2, int(min_per_class))
    if min_count < effective_min:
        return []

    n_splits = min(int(n_splits_max), min_count)
    if n_splits < 2:
        return []

    use_cv = min_count < int(cv_threshold_per_class)
    if not use_cv:
        n_test = max(n_classes, int(np.floor(len(y) * test_size)))
        if len(y) - n_test < n_classes:
            use_cv = True

    records = []
    for model_name in models:
        if use_cv:
            clf = _build_classifier(
                model_name, random_state=random_state, early_stopping=False
            )
            skf = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=random_state
            )
            y_pred = cross_val_predict(clf, X_arr, y, cv=skf)
            y_true = y
            eval_mode = f"stratified_{n_splits}fold"
            n_train_eval = int(len(y) * (n_splits - 1) / n_splits)
            n_test_eval = len(y)
        else:
            splitter = StratifiedShuffleSplit(
                n_splits=1, test_size=test_size, random_state=random_state
            )
            train_idx, test_idx = next(splitter.split(X_arr, y))
            if (
                len(np.unique(y[train_idx])) < n_classes
                or len(np.unique(y[test_idx])) < n_classes
            ):
                clf = _build_classifier(
                    model_name, random_state=random_state, early_stopping=False
                )
                skf = StratifiedKFold(
                    n_splits=n_splits, shuffle=True, random_state=random_state
                )
                y_pred = cross_val_predict(clf, X_arr, y, cv=skf)
                y_true = y
                eval_mode = f"stratified_{n_splits}fold"
                n_train_eval = int(len(y) * (n_splits - 1) / n_splits)
                n_test_eval = len(y)
            else:
                use_es = _can_use_mlp_early_stopping(y[train_idx])
                clf = _build_classifier(
                    model_name, random_state=random_state, early_stopping=use_es
                )
                clf.fit(X_arr[train_idx], y[train_idx])
                y_pred = clf.predict(X_arr[test_idx])
                y_true = y[test_idx]
                eval_mode = "holdout_80_20"
                n_train_eval = len(train_idx)
                n_test_eval = len(test_idx)

        records.append({
            "lemma": lemma,
            "model": model_name,
            "eval_mode": eval_mode,
            "n_total": len(y),
            "n_train": n_train_eval,
            "n_test": n_test_eval,
            "n_senses": n_classes,
            "min_sense_count": min_count,
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        })

    return records


def run_multiclass_benchmark(
    store,
    lemmas: List[str],
    models: List[str] = ("logreg", "svm_rbf", "mlp"),
    test_size: float = 0.2,
    min_per_class: int = 2,
    cv_threshold_per_class: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    all_rows = []
    for lemma in lemmas:
        all_rows.extend(
            evaluate_multiclass_for_lemma(
                store=store,
                lemma=lemma,
                models=list(models),
                test_size=test_size,
                min_per_class=min_per_class,
                cv_threshold_per_class=cv_threshold_per_class,
                random_state=random_state,
            )
        )

    df = pd.DataFrame(all_rows)
    if df.empty:
        return df, pd.DataFrame()

    summary = (
        df.groupby("model", as_index=False)
        .agg(
            n_lemmas=("lemma", "nunique"),
            n_cv_lemmas=("eval_mode", lambda s: (s != "holdout_80_20").sum()),
            mean_macro_f1=("macro_f1", "mean"),
            std_macro_f1=("macro_f1", "std"),
            mean_weighted_f1=("weighted_f1", "mean"),
            mean_accuracy=("accuracy", "mean"),
        )
    )
    return df, summary