from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


FALSE_NEGATIVE_COST = 5.0
FALSE_POSITIVE_COST = 1.0
DEFAULT_REVIEW_BUDGETS = (0.10, 0.20, 0.30)
DEFAULT_SCORER_NAME = "auto"


@dataclass(frozen=True)
class SplitData:
    x_train: pd.DataFrame
    x_valid: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_valid: pd.Series
    y_test: pd.Series


@dataclass(frozen=True)
class ScoredSplit:
    x_valid: pd.DataFrame
    x_test: pd.DataFrame
    y_valid: np.ndarray
    y_test: np.ndarray
    valid_score: np.ndarray
    test_score: np.ndarray
    rows_train: int
    rows_valid: int
    rows_test: int
    positive_rate_test: float


class XGBoostBinaryClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        n_estimators: int = 250,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        subsample: float = 0.9,
        colsample_bytree: float = 0.9,
        reg_lambda: float = 1.0,
        min_child_weight: float = 1.0,
        scale_pos_weight: float = 1.0,
        n_jobs: int = 1,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_lambda = reg_lambda
        self.min_child_weight = min_child_weight
        self.scale_pos_weight = scale_pos_weight
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, x: np.ndarray, y: np.ndarray) -> "XGBoostBinaryClassifier":
        from xgboost import XGBClassifier

        self.estimator_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            reg_lambda=self.reg_lambda,
            min_child_weight=self.min_child_weight,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=self.scale_pos_weight,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        self.estimator_.fit(x, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.estimator_.predict_proba(x)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.estimator_.predict(x)


def positive_class_weight(y: pd.Series | np.ndarray) -> float:
    y_array = np.asarray(y)
    positives = max(int((y_array == 1).sum()), 1)
    negatives = max(int((y_array == 0).sum()), 1)
    return float(negatives / positives)


def build_scoring_model(
    x: pd.DataFrame,
    y: pd.Series | np.ndarray,
    random_state: int,
    scorer_name: str = DEFAULT_SCORER_NAME,
) -> Pipeline:
    numeric_cols = x.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [col for col in x.columns if col not in numeric_cols]

    use_scaler = scorer_name in {"auto", "logistic_regression"}
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        *([("scaler", StandardScaler())] if use_scaler else []),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )

    if scorer_name == "auto":
        scorer_name = "logistic_regression" if categorical_cols else "hist_gradient_boosting"

    if scorer_name == "logistic_regression":
        base_model = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state,
        )
    elif scorer_name == "random_forest":
        base_model = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=random_state,
        )
    elif scorer_name == "hist_gradient_boosting":
        base_model = HistGradientBoostingClassifier(
            learning_rate=0.08,
            max_depth=6,
            max_iter=250,
            random_state=random_state,
        )
    elif scorer_name == "xgboost":
        base_model = XGBoostBinaryClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            min_child_weight=1.0,
            scale_pos_weight=positive_class_weight(y),
            n_jobs=1,
            random_state=random_state,
        )
    elif scorer_name == "lightgbm":
        from lightgbm import LGBMClassifier

        base_model = LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=-1,
            min_child_samples=20,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            class_weight="balanced",
            n_jobs=1,
            random_state=random_state,
            verbosity=-1,
        )
    elif scorer_name == "catboost":
        from catboost import CatBoostClassifier

        base_model = CatBoostClassifier(
            iterations=250,
            depth=6,
            learning_rate=0.05,
            loss_function="Logloss",
            eval_metric="Logloss",
            auto_class_weights="Balanced",
            random_seed=random_state,
            verbose=False,
            allow_writing_files=False,
        )
    else:
        raise ValueError(f"Unsupported scorer_name: {scorer_name}")

    calibrated = CalibratedClassifierCV(estimator=base_model, method="sigmoid", cv=3, n_jobs=1)
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", calibrated),
    ])


def build_routing_model(x: pd.DataFrame, random_state: int) -> Pipeline:
    numeric_cols = x.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [col for col in x.columns if col not in numeric_cols]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )

    try:
        from lightgbm import LGBMClassifier

        model = LGBMClassifier(
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=15,
            max_depth=-1,
            min_child_samples=20,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            class_weight="balanced",
            n_jobs=1,
            random_state=random_state,
            verbosity=-1,
        )
    except ImportError:
        model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


def build_routing_design_frame(x: pd.DataFrame, score: np.ndarray) -> pd.DataFrame:
    design = x.copy()
    design["main_score"] = np.asarray(score, dtype=float)
    return design


def fit_side_error_risk_model(
    x_valid_side: pd.DataFrame,
    y_error_valid: np.ndarray,
    x_test_side: pd.DataFrame,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    x_valid_local = x_valid_side.reset_index(drop=True)
    x_test_local = x_test_side.reset_index(drop=True)
    y_local = np.asarray(y_error_valid, dtype=int)

    if len(x_valid_local) == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    unique_labels, label_counts = np.unique(y_local, return_counts=True)
    base_rate = float(y_local.mean())
    if unique_labels.size <= 1:
        return (
            np.full(len(x_valid_local), base_rate, dtype=float),
            np.full(len(x_test_local), base_rate, dtype=float),
        )

    min_class_count = int(label_counts.min())
    if min_class_count < 2:
        return (
            np.full(len(x_valid_local), base_rate, dtype=float),
            np.full(len(x_test_local), base_rate, dtype=float),
        )

    n_splits = min(3, min_class_count)
    if n_splits < 2:
        return (
            np.full(len(x_valid_local), base_rate, dtype=float),
            np.full(len(x_test_local), base_rate, dtype=float),
        )

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_prob = np.zeros(len(x_valid_local), dtype=float)

    for fold_id, (train_idx, hold_idx) in enumerate(splitter.split(x_valid_local, y_local)):
        model = build_routing_model(x_valid_local.iloc[train_idx], random_state=random_state + fold_id)
        model.fit(x_valid_local.iloc[train_idx], y_local[train_idx])
        oof_prob[hold_idx] = model.predict_proba(x_valid_local.iloc[hold_idx])[:, 1]

    final_model = build_routing_model(x_valid_local, random_state=random_state + 97)
    final_model.fit(x_valid_local, y_local)
    test_prob = final_model.predict_proba(x_test_local)[:, 1] if len(x_test_local) else np.zeros(0, dtype=float)
    return oof_prob, test_prob


def clip_probability(probability: np.ndarray | float, eps: float = 1e-4) -> np.ndarray:
    return np.clip(np.asarray(probability, dtype=float), eps, 1.0 - eps)


def safe_logit(probability: np.ndarray | float) -> np.ndarray:
    clipped = clip_probability(probability)
    return np.log(clipped / (1.0 - clipped))


def safe_sigmoid(logit_value: np.ndarray | float) -> np.ndarray:
    value = np.asarray(logit_value, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(value, -40.0, 40.0)))


def smooth_context_group_rates(
    frame: pd.DataFrame,
    label_col: str,
    group_cols: list[str],
    alpha: float = 50.0,
) -> tuple[float, dict[str, dict[str, tuple[float, int]]]]:
    global_rate = float(frame[label_col].mean())
    tables: dict[str, dict[str, tuple[float, int]]] = {}

    for col in group_cols:
        stats = (
            frame.groupby(col, dropna=False)[label_col]
            .agg(["sum", "count"])
            .reset_index()
        )
        stats["rate"] = (stats["sum"] + alpha * global_rate) / (stats["count"] + alpha)
        tables[col] = {
            str(value): (float(rate), int(count))
            for value, rate, count in zip(stats[col], stats["rate"], stats["count"])
        }

    return global_rate, tables


def fit_contextual_residual_risk_model(
    x_valid_side: pd.DataFrame,
    valid_score_side: np.ndarray,
    y_error_valid: np.ndarray,
    x_test_side: pd.DataFrame,
    test_score_side: np.ndarray,
    base_positive: bool,
    alpha: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    x_valid_local = x_valid_side.reset_index(drop=True).copy()
    x_test_local = x_test_side.reset_index(drop=True).copy()

    if len(x_valid_local) == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    try:
        valid_bins = pd.qcut(pd.Series(valid_score_side), q=10, duplicates="drop")
        x_valid_local["score_bin"] = valid_bins.astype(str)
        x_test_local["score_bin"] = pd.cut(pd.Series(test_score_side), valid_bins.cat.categories).astype(str)
    except ValueError:
        x_valid_local["score_bin"] = "all"
        x_test_local["score_bin"] = "all"

    label_col = "__context_error_label__"
    x_valid_local[label_col] = np.asarray(y_error_valid, dtype=int)

    candidate_group_cols = [col for col in x_valid_local.columns if col != label_col]
    selected_group_cols: list[str] = []
    max_unique = max(2, len(x_valid_local) // 5)
    for col in candidate_group_cols:
        unique_count = x_valid_local[col].astype(str).nunique(dropna=False)
        if unique_count <= max_unique:
            selected_group_cols.append(col)

    global_rate, group_tables = smooth_context_group_rates(
        x_valid_local,
        label_col=label_col,
        group_cols=selected_group_cols,
        alpha=alpha,
    )
    global_rate = float(clip_probability(global_rate))
    global_logit = float(safe_logit(global_rate))

    def predict(frame: pd.DataFrame, base_score: np.ndarray) -> np.ndarray:
        base_risk = clip_probability(base_score if base_positive else 1.0 - np.asarray(base_score, dtype=float))
        adjustment_sum = np.zeros(len(frame), dtype=float)
        adjustment_weight = np.zeros(len(frame), dtype=float)

        for col in selected_group_cols:
            values = frame[col].astype(str).tolist()
            table = group_tables[col]
            for row_idx, value in enumerate(values):
                rate_and_count = table.get(value)
                if rate_and_count is None:
                    continue
                rate, count = rate_and_count
                weight = float(np.log1p(count))
                adjustment_sum[row_idx] += weight * (float(safe_logit(rate)) - global_logit)
                adjustment_weight[row_idx] += weight

        mean_adjustment = np.divide(
            adjustment_sum,
            np.where(adjustment_weight > 0.0, adjustment_weight, 1.0),
        )
        return safe_sigmoid(safe_logit(base_risk) + mean_adjustment)

    valid_risk = predict(x_valid_local, np.asarray(valid_score_side, dtype=float))
    test_risk = predict(x_test_local, np.asarray(test_score_side, dtype=float))
    return valid_risk, test_risk


def make_split(x: pd.DataFrame, y: pd.Series, random_state: int) -> SplitData:
    x_train, x_temp, y_train, y_temp = train_test_split(
        x,
        y,
        test_size=0.4,
        stratify=y,
        random_state=random_state,
    )
    x_valid, x_test, y_valid, y_test = train_test_split(
        x_temp,
        y_temp,
        test_size=0.5,
        stratify=y_temp,
        random_state=random_state,
    )
    return SplitData(
        x_train=x_train,
        x_valid=x_valid,
        x_test=x_test,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
    )


def make_temporal_split(
    x: pd.DataFrame,
    y: pd.Series,
    order: np.ndarray | pd.Index | list[int],
    train_fraction: float = 0.6,
    valid_fraction: float = 0.2,
) -> SplitData:
    ordered_index = np.asarray(order, dtype=int)
    if ordered_index.ndim != 1 or ordered_index.size != len(x):
        raise ValueError("Temporal split order must be a one-dimensional permutation of the dataset indices")

    n = len(ordered_index)
    n_train = int(round(n * train_fraction))
    n_valid = int(round(n * valid_fraction))
    n_train = max(1, min(n_train, n - 2))
    n_valid = max(1, min(n_valid, n - n_train - 1))
    n_test = n - n_train - n_valid
    if n_test <= 0:
        raise ValueError("Temporal split leaves no test cases")

    train_idx = ordered_index[:n_train]
    valid_idx = ordered_index[n_train:n_train + n_valid]
    test_idx = ordered_index[n_train + n_valid:]

    return SplitData(
        x_train=x.iloc[train_idx].reset_index(drop=True),
        x_valid=x.iloc[valid_idx].reset_index(drop=True),
        x_test=x.iloc[test_idx].reset_index(drop=True),
        y_train=y.iloc[train_idx].reset_index(drop=True),
        y_valid=y.iloc[valid_idx].reset_index(drop=True),
        y_test=y.iloc[test_idx].reset_index(drop=True),
    )


def temporal_order_index(
    x: pd.DataFrame,
    order_columns: tuple[str, ...] = ("source_month", "day_of_month", "scheduled_departure_hour"),
) -> np.ndarray:
    missing = [col for col in order_columns if col not in x.columns]
    if missing:
        raise KeyError(f"Temporal order columns not found: {missing}")

    order_frame = x.loc[:, list(order_columns)].copy()
    order_frame["__row_id__"] = np.arange(len(order_frame))
    order_frame = order_frame.sort_values(list(order_columns) + ["__row_id__"], kind="mergesort")
    return order_frame["__row_id__"].to_numpy(dtype=int)


def expected_cost(y_true: np.ndarray, y_pred: np.ndarray, fp_cost: float = FALSE_POSITIVE_COST, fn_cost: float = FALSE_NEGATIVE_COST) -> float:
    fp = np.logical_and(y_true == 0, y_pred == 1).sum()
    fn = np.logical_and(y_true == 1, y_pred == 0).sum()
    return float((fp_cost * fp + fn_cost * fn) / len(y_true))


def binary_metrics(
    y_true: np.ndarray,
    score: np.ndarray,
    decision_threshold: float = 0.5,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
) -> dict[str, float]:
    pred = (score >= decision_threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, score)),
        "pr_auc": float(average_precision_score(y_true, score)),
        "brier": float(brier_score_loss(y_true, score)),
        "baseline_expected_cost": expected_cost(y_true, pred, fp_cost=fp_cost, fn_cost=fn_cost),
        "baseline_positive_recall": float(recall_score(y_true, pred, zero_division=0)),
    }


def evaluate_auto_policy(
    y_true: np.ndarray,
    score: np.ndarray,
    decision_threshold: float,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
) -> dict[str, float]:
    pred = (score >= decision_threshold).astype(int)
    fp = np.logical_and(y_true == 0, pred == 1).sum()
    fn = np.logical_and(y_true == 1, pred == 0).sum()
    tp = np.logical_and(y_true == 1, pred == 1).sum()
    tn = np.logical_and(y_true == 0, pred == 0).sum()
    total_positive = max(int((y_true == 1).sum()), 1)
    total_negative = max(int((y_true == 0).sum()), 1)
    return {
        "review_count": 0,
        "review_rate": 0.0,
        "automation_rate": 1.0,
        "auto_error_rate": float((fp + fn) / len(y_true)),
        "auto_expected_cost": float((fp_cost * fp + fn_cost * fn) / len(y_true)),
        "auto_positive_recall_within_auto": float(recall_score(y_true, pred, zero_division=0)),
        "positive_capture_rate": float(tp / total_positive),
        "negative_capture_rate": float(tn / total_negative),
        "review_positive_rate": 0.0,
        "decision_threshold": float(decision_threshold),
    }


def evaluate_review_policy(
    y_true: np.ndarray,
    score: np.ndarray,
    review_mask: np.ndarray,
    decision_threshold: float = 0.5,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
) -> dict[str, float]:
    auto_mask = ~review_mask
    auto_scores = score[auto_mask]
    auto_true = y_true[auto_mask]
    auto_pred = (auto_scores >= decision_threshold).astype(int)

    fp = np.logical_and(auto_true == 0, auto_pred == 1).sum()
    fn = np.logical_and(auto_true == 1, auto_pred == 0).sum()
    tp_auto = np.logical_and(auto_true == 1, auto_pred == 1).sum()
    tn_auto = np.logical_and(auto_true == 0, auto_pred == 0).sum()

    review_true = y_true[review_mask]
    total_positive = max(int((y_true == 1).sum()), 1)
    total_negative = max(int((y_true == 0).sum()), 1)
    return {
        "review_count": int(review_mask.sum()),
        "review_rate": float(review_mask.mean()),
        "automation_rate": float(auto_mask.mean()),
        "auto_error_rate": float((fp + fn) / max(auto_mask.sum(), 1)),
        "auto_expected_cost": float((fp_cost * fp + fn_cost * fn) / len(y_true)),
        "auto_positive_recall_within_auto": float(recall_score(auto_true, auto_pred, zero_division=0)),
        "positive_capture_rate": float(tp_auto / total_positive),
        "negative_capture_rate": float(tn_auto / total_negative),
        "review_positive_rate": float(review_true.mean()) if review_true.size else 0.0,
        "decision_threshold": float(decision_threshold),
    }


def evaluate_threshold_band(
    y_true: np.ndarray,
    score: np.ndarray,
    lower_threshold: float | None,
    upper_threshold: float | None,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
) -> dict[str, float]:
    auto_negative = np.ones(len(score), dtype=bool) if lower_threshold is None else score <= lower_threshold
    auto_positive = np.zeros(len(score), dtype=bool) if upper_threshold is None else score >= upper_threshold
    review_mask = ~(auto_negative | auto_positive)
    auto_mask = ~review_mask
    auto_true = y_true[auto_mask]
    auto_negative_auto = auto_negative[auto_mask]
    auto_positive_auto = auto_positive[auto_mask]

    fp = np.logical_and(auto_true == 0, auto_positive_auto).sum()
    fn = np.logical_and(auto_true == 1, auto_negative_auto).sum()
    tp_auto = np.logical_and(auto_true == 1, auto_positive_auto).sum()
    tn_auto = np.logical_and(auto_true == 0, auto_negative_auto).sum()

    review_true = y_true[review_mask]
    total_positive = max(int((y_true == 1).sum()), 1)
    total_negative = max(int((y_true == 0).sum()), 1)
    metrics = {
        "review_count": int(review_mask.sum()),
        "review_rate": float(review_mask.mean()),
        "automation_rate": float(auto_mask.mean()),
        "auto_error_rate": float((fp + fn) / max(auto_mask.sum(), 1)),
        "auto_expected_cost": float((fp_cost * fp + fn_cost * fn) / len(y_true)),
        "auto_positive_recall_within_auto": float(tp_auto / max(int((auto_true == 1).sum()), 1)),
        "positive_capture_rate": float(tp_auto / total_positive),
        "negative_capture_rate": float(tn_auto / total_negative),
        "review_positive_rate": float(review_true.mean()) if review_true.size else 0.0,
        "decision_threshold": None,
        "lower_threshold": lower_threshold,
        "upper_threshold": upper_threshold,
    }
    return metrics


def evaluate_count_band(
    y_true: np.ndarray,
    score: np.ndarray,
    auto_negative_count: int,
    auto_positive_count: int,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
) -> dict[str, float]:
    n = len(score)
    auto_negative_count = max(0, min(int(auto_negative_count), n))
    auto_positive_count = max(0, min(int(auto_positive_count), n - auto_negative_count))

    order = np.argsort(score)
    auto_negative = np.zeros(n, dtype=bool)
    auto_positive = np.zeros(n, dtype=bool)

    if auto_negative_count > 0:
        auto_negative[order[:auto_negative_count]] = True
    if auto_positive_count > 0:
        auto_positive[order[n - auto_positive_count:]] = True

    review_mask = ~(auto_negative | auto_positive)
    auto_mask = ~review_mask
    auto_true = y_true[auto_mask]
    auto_negative_auto = auto_negative[auto_mask]
    auto_positive_auto = auto_positive[auto_mask]

    fp = np.logical_and(auto_true == 0, auto_positive_auto).sum()
    fn = np.logical_and(auto_true == 1, auto_negative_auto).sum()
    tp_auto = np.logical_and(auto_true == 1, auto_positive_auto).sum()
    tn_auto = np.logical_and(auto_true == 0, auto_negative_auto).sum()

    review_true = y_true[review_mask]
    total_positive = max(int((y_true == 1).sum()), 1)
    total_negative = max(int((y_true == 0).sum()), 1)

    lower_threshold = None if auto_negative_count == 0 else float(score[order[auto_negative_count - 1]])
    upper_threshold = None if auto_positive_count == 0 else float(score[order[n - auto_positive_count]])

    return {
        "review_count": int(review_mask.sum()),
        "review_rate": float(review_mask.mean()),
        "automation_rate": float(auto_mask.mean()),
        "auto_error_rate": float((fp + fn) / max(auto_mask.sum(), 1)),
        "auto_expected_cost": float((fp_cost * fp + fn_cost * fn) / len(y_true)),
        "auto_positive_recall_within_auto": float(tp_auto / max(int((auto_true == 1).sum()), 1)),
        "positive_capture_rate": float(tp_auto / total_positive),
        "negative_capture_rate": float(tn_auto / total_negative),
        "review_positive_rate": float(review_true.mean()) if review_true.size else 0.0,
        "decision_threshold": None,
        "lower_threshold": lower_threshold,
        "upper_threshold": upper_threshold,
    }


def sensitivity_cost_with_review(
    y_true: np.ndarray,
    review_mask: np.ndarray,
    auto_positive_mask: np.ndarray,
    auto_negative_mask: np.ndarray,
    review_unit_cost: float,
    review_accuracy: float,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
) -> float:
    auto_fp = np.logical_and(y_true == 0, auto_positive_mask).sum()
    auto_fn = np.logical_and(y_true == 1, auto_negative_mask).sum()

    review_true = y_true[review_mask]
    review_positives = int((review_true == 1).sum())
    review_negatives = int((review_true == 0).sum())
    review_errors = 1.0 - float(review_accuracy)

    expected_review_fn = review_errors * review_positives
    expected_review_fp = review_errors * review_negatives

    total_cost = (
        fp_cost * auto_fp
        + fn_cost * auto_fn
        + review_unit_cost * int(review_mask.sum())
        + fn_cost * expected_review_fn
        + fp_cost * expected_review_fp
    )
    return float(total_cost / len(y_true))


def derive_auto_masks_from_threshold(
    score: np.ndarray,
    decision_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    auto_positive_mask = score >= decision_threshold
    auto_negative_mask = ~auto_positive_mask
    review_mask = np.zeros(len(score), dtype=bool)
    return review_mask, auto_positive_mask, auto_negative_mask


def derive_auto_masks_from_band(
    score: np.ndarray,
    lower_threshold: float | None,
    upper_threshold: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    auto_negative_mask = np.ones(len(score), dtype=bool) if lower_threshold is None else score <= lower_threshold
    auto_positive_mask = np.zeros(len(score), dtype=bool) if upper_threshold is None else score >= upper_threshold
    review_mask = ~(auto_negative_mask | auto_positive_mask)
    return review_mask, auto_positive_mask, auto_negative_mask


def derive_auto_masks_from_counts(
    score: np.ndarray,
    auto_negative_count: int,
    auto_positive_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(score)
    auto_negative_count = max(0, min(int(auto_negative_count), n))
    auto_positive_count = max(0, min(int(auto_positive_count), n - auto_negative_count))

    order = np.argsort(score)
    auto_negative_mask = np.zeros(n, dtype=bool)
    auto_positive_mask = np.zeros(n, dtype=bool)
    if auto_negative_count > 0:
        auto_negative_mask[order[:auto_negative_count]] = True
    if auto_positive_count > 0:
        auto_positive_mask[order[n - auto_positive_count:]] = True
    review_mask = ~(auto_negative_mask | auto_positive_mask)
    return review_mask, auto_positive_mask, auto_negative_mask


def evaluate_policy_sensitivity_from_scores(
    y_true: np.ndarray,
    score: np.ndarray,
    policy_name: str,
    policy_metrics: dict[str, float | int | None],
    review_unit_cost: float,
    review_accuracy: float,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
    scored: ScoredSplit | None = None,
    random_state: int | None = None,
) -> float:
    if policy_name in {"contextual_residual_routing", "instance_residual_routing"}:
        if scored is None or random_state is None:
            raise ValueError(f"{policy_name} sensitivity requires scored data and random_state")
        if policy_name == "contextual_residual_routing":
            dual_queue_outputs = build_dual_queue_policy_outputs(
                scored=scored,
                random_state=random_state,
                budget=float(policy_metrics["budget"]),
                decision_threshold=float(policy_metrics["reference_decision_threshold"]),
                positive_capture_floor=float(policy_metrics["positive_capture_floor"]),
                fp_cost=fp_cost,
                fn_cost=fn_cost,
                validation_negative_review_count=int(policy_metrics["validation_negative_review_count"]),
                validation_positive_review_count=int(policy_metrics["validation_positive_review_count"]),
            )
        else:
            dual_queue_outputs = build_instance_residual_policy_outputs(
                scored=scored,
                random_state=random_state,
                budget=float(policy_metrics["budget"]),
                decision_threshold=float(policy_metrics["reference_decision_threshold"]),
                positive_capture_floor=float(policy_metrics["positive_capture_floor"]),
                fp_cost=fp_cost,
                fn_cost=fn_cost,
                validation_negative_review_count=int(policy_metrics["validation_negative_review_count"]),
                validation_positive_review_count=int(policy_metrics["validation_positive_review_count"]),
            )
        review_mask = np.asarray(dual_queue_outputs["review_mask"], dtype=bool)
        auto_positive_mask = np.logical_and(~review_mask, score >= float(policy_metrics["reference_decision_threshold"]))
        auto_negative_mask = np.logical_and(~review_mask, ~auto_positive_mask)
    elif policy_name in {"baseline_auto", "cost_sensitive_auto"}:
        review_mask, auto_positive_mask, auto_negative_mask = derive_auto_masks_from_threshold(
            score=score,
            decision_threshold=float(policy_metrics["decision_threshold"]),
        )
    elif policy_name.startswith("strict_"):
        review_mask, auto_positive_mask, auto_negative_mask = derive_auto_masks_from_counts(
            score=score,
            auto_negative_count=int(policy_metrics["test_auto_negative_count"]),
            auto_positive_count=int(policy_metrics["test_auto_positive_count"]),
        )
    elif "validation_auto_negative_count" in policy_metrics and "validation_auto_positive_count" in policy_metrics:
        review_mask, auto_positive_mask, auto_negative_mask = derive_auto_masks_from_band(
            score=score,
            lower_threshold=policy_metrics.get("lower_threshold"),
            upper_threshold=policy_metrics.get("upper_threshold"),
        )
    elif "lower_threshold" in policy_metrics or "upper_threshold" in policy_metrics:
        review_mask, auto_positive_mask, auto_negative_mask = derive_auto_masks_from_band(
            score=score,
            lower_threshold=policy_metrics.get("lower_threshold"),
            upper_threshold=policy_metrics.get("upper_threshold"),
        )
    else:
        raise ValueError(f"Unsupported policy for sensitivity evaluation: {policy_name}")

    return sensitivity_cost_with_review(
        y_true=y_true,
        review_mask=review_mask,
        auto_positive_mask=auto_positive_mask,
        auto_negative_mask=auto_negative_mask,
        review_unit_cost=review_unit_cost,
        review_accuracy=review_accuracy,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )


def random_review_mask(n: int, budget: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_review = int(round(n * budget))
    review_idx = rng.choice(n, size=n_review, replace=False)
    review_mask = np.zeros(n, dtype=bool)
    review_mask[review_idx] = True
    return review_mask


def top_priority_review_mask(priority: np.ndarray, budget: float) -> np.ndarray:
    n = len(priority)
    n_review = int(round(n * budget))
    review_mask = np.zeros(n, dtype=bool)
    if n_review <= 0 or n == 0:
        return review_mask
    order = np.argsort(np.asarray(priority, dtype=float), kind="mergesort")[::-1]
    review_mask[order[:n_review]] = True
    return review_mask


def threshold_margin_review_mask(score: np.ndarray, decision_threshold: float, budget: float) -> np.ndarray:
    margin_priority = -np.abs(np.asarray(score, dtype=float) - float(decision_threshold))
    return top_priority_review_mask(margin_priority, budget)


def score_global_benefit_priority(
    score: np.ndarray,
    decision_threshold: float,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
) -> np.ndarray:
    score_array = np.asarray(score, dtype=float)
    negative_priority = fn_cost * score_array
    positive_priority = fp_cost * (1.0 - score_array)
    return np.where(score_array < decision_threshold, negative_priority, positive_priority)


def fit_symmetric_band(valid_score: np.ndarray, budget: float) -> tuple[float, float, float]:
    n_review = int(round(len(valid_score) * budget))
    uncertainty = np.abs(valid_score - 0.5)
    if n_review <= 0:
        return 0.5, 0.5, 0.0
    sorted_uncertainty = np.sort(uncertainty)
    tau = float(sorted_uncertainty[min(n_review - 1, len(sorted_uncertainty) - 1)])
    lower_threshold = max(0.0, 0.5 - tau)
    upper_threshold = min(1.0, 0.5 + tau)
    return lower_threshold, upper_threshold, tau


def optimize_cost_sensitive_single_threshold(
    y_true: np.ndarray,
    score: np.ndarray,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
) -> tuple[float, int]:
    order = np.argsort(score)
    sorted_score = score[order]
    sorted_true = y_true[order]
    n = len(sorted_score)

    prefix_pos = np.concatenate([[0], np.cumsum(sorted_true)])
    prefix_neg = np.concatenate([[0], np.cumsum(1 - sorted_true)])

    candidate_left_counts = np.concatenate([
        [0],
        np.flatnonzero(np.diff(sorted_score) > 0) + 1,
        [n],
    ])

    best_cost = None
    best_left = 0
    for left_count in candidate_left_counts:
        fn = prefix_pos[left_count]
        fp = prefix_neg[n] - prefix_neg[left_count]
        total_cost = fn_cost * fn + fp_cost * fp
        if best_cost is None or total_cost < best_cost:
            best_cost = total_cost
            best_left = int(left_count)

    if best_left == 0:
        threshold = float(np.nextafter(sorted_score[0], -np.inf))
    elif best_left == n:
        threshold = float(np.nextafter(sorted_score[-1], np.inf))
    else:
        threshold = float(sorted_score[best_left])
    return threshold, best_left


def optimize_cost_sensitive_band(
    y_true: np.ndarray,
    score: np.ndarray,
    budget: float,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
) -> tuple[float | None, float | None, int, int]:
    order = np.argsort(score)
    sorted_score = score[order]
    sorted_true = y_true[order]
    n = len(sorted_score)
    n_review = int(round(n * budget))
    n_auto = n - n_review

    prefix_pos = np.concatenate([[0], np.cumsum(sorted_true)])
    prefix_neg = np.concatenate([[0], np.cumsum(1 - sorted_true)])

    best_cost = None
    best_left = 0
    best_right = 0

    for left_count in range(n_auto + 1):
        right_count = n_auto - left_count
        fn = prefix_pos[left_count]
        fp = prefix_neg[n] - prefix_neg[n - right_count]
        total_cost = fn_cost * fn + fp_cost * fp
        if best_cost is None or total_cost < best_cost:
            best_cost = total_cost
            best_left = left_count
            best_right = right_count

    lower_threshold = None if best_left == 0 else float(sorted_score[best_left - 1])
    upper_threshold = None if best_right == 0 else float(sorted_score[n - best_right])
    return lower_threshold, upper_threshold, best_left, best_right


def optimize_cost_sensitive_band_with_recall_floor(
    y_true: np.ndarray,
    score: np.ndarray,
    budget: float,
    positive_capture_floor: float,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
) -> tuple[float | None, float | None, int, int, bool]:
    order = np.argsort(score)
    sorted_score = score[order]
    sorted_true = y_true[order]
    n = len(sorted_score)
    n_review = int(round(n * budget))
    n_auto = n - n_review

    prefix_pos = np.concatenate([[0], np.cumsum(sorted_true)])
    prefix_neg = np.concatenate([[0], np.cumsum(1 - sorted_true)])
    total_positive = max(int(sorted_true.sum()), 1)

    best_cost = None
    best_left = 0
    best_right = 0
    feasible_found = False

    for left_count in range(n_auto + 1):
        right_count = n_auto - left_count
        tp_auto = prefix_pos[n] - prefix_pos[n - right_count]
        positive_capture = tp_auto / total_positive
        if positive_capture + 1e-12 < positive_capture_floor:
            continue

        fn = prefix_pos[left_count]
        fp = prefix_neg[n] - prefix_neg[n - right_count]
        total_cost = fn_cost * fn + fp_cost * fp
        feasible_found = True

        if best_cost is None or total_cost < best_cost:
            best_cost = total_cost
            best_left = left_count
            best_right = right_count

    if not feasible_found:
        return optimize_cost_sensitive_band(y_true, score, budget, fp_cost=fp_cost, fn_cost=fn_cost) + (False,)

    lower_threshold = None if best_left == 0 else float(sorted_score[best_left - 1])
    upper_threshold = None if best_right == 0 else float(sorted_score[n - best_right])
    return lower_threshold, upper_threshold, best_left, best_right, True


def project_validation_band_counts_to_test(
    left_count: int,
    right_count: int,
    test_size: int,
    budget: float,
) -> tuple[int, int]:
    n_review = int(round(test_size * budget))
    n_auto = test_size - n_review
    total_auto = max(int(left_count) + int(right_count), 1)
    left_share = float(left_count) / total_auto
    left_test = int(round(n_auto * left_share))
    left_test = max(0, min(left_test, n_auto))
    right_test = n_auto - left_test
    return left_test, right_test


def rank_queue_indices_by_risk(
    queue_indices: np.ndarray,
    queue_risk: np.ndarray,
    queue_score: np.ndarray,
    prefer_higher_score: bool,
) -> np.ndarray:
    if len(queue_indices) == 0:
        return np.zeros(0, dtype=int)
    tie_break = -queue_score if prefer_higher_score else queue_score
    order = np.lexsort((tie_break, -queue_risk))
    return np.asarray(queue_indices[order], dtype=int)


def search_dual_queue_review_counts(
    y_true: np.ndarray,
    score: np.ndarray,
    decision_threshold: float,
    budget: float,
    positive_capture_floor: float,
    ranked_negative_indices: np.ndarray,
    ranked_positive_indices: np.ndarray,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
) -> tuple[int, int, bool, float]:
    total_positive = max(int((y_true == 1).sum()), 1)
    review_total = int(round(len(y_true) * budget))

    baseline_positive_mask = score >= decision_threshold
    baseline_positive_true = y_true[baseline_positive_mask]
    baseline_capture_tp = int((baseline_positive_true == 1).sum())

    ranked_negative_true = y_true[ranked_negative_indices] if len(ranked_negative_indices) else np.zeros(0, dtype=int)
    ranked_positive_true = y_true[ranked_positive_indices] if len(ranked_positive_indices) else np.zeros(0, dtype=int)

    negative_gain = np.concatenate([[0.0], fn_cost * np.cumsum(ranked_negative_true, dtype=float)])
    positive_gain = np.concatenate([[0.0], fp_cost * np.cumsum(1 - ranked_positive_true, dtype=float)])
    positive_capture_loss = np.concatenate([[0], np.cumsum(ranked_positive_true, dtype=int)])

    best_negative_count = 0
    best_positive_count = 0
    best_gain = float("-inf")
    best_capture = float("-inf")
    feasible_found = False

    max_positive_reviews = min(review_total, len(ranked_positive_indices))
    for positive_review_count in range(max_positive_reviews + 1):
        negative_review_count = review_total - positive_review_count
        if negative_review_count > len(ranked_negative_indices):
            continue

        retained_capture = (baseline_capture_tp - int(positive_capture_loss[positive_review_count])) / total_positive
        if retained_capture + 1e-12 < positive_capture_floor:
            continue

        feasible_found = True
        total_gain = float(negative_gain[negative_review_count] + positive_gain[positive_review_count])
        if (
            total_gain > best_gain + 1e-12
            or (abs(total_gain - best_gain) <= 1e-12 and retained_capture > best_capture + 1e-12)
        ):
            best_gain = total_gain
            best_capture = retained_capture
            best_negative_count = negative_review_count
            best_positive_count = positive_review_count

    if feasible_found:
        return best_negative_count, best_positive_count, True, best_capture

    fallback_negative_count = min(review_total, len(ranked_negative_indices))
    fallback_positive_count = min(review_total - fallback_negative_count, len(ranked_positive_indices))
    fallback_capture = (
        baseline_capture_tp - int(positive_capture_loss[fallback_positive_count])
    ) / total_positive
    return fallback_negative_count, fallback_positive_count, False, float(fallback_capture)


def project_dual_queue_review_counts(
    valid_negative_review_count: int,
    valid_positive_review_count: int,
    test_size: int,
    budget: float,
    available_negative: int,
    available_positive: int,
) -> tuple[int, int]:
    test_review_total = int(round(test_size * budget))
    valid_review_total = max(int(valid_negative_review_count) + int(valid_positive_review_count), 1)

    positive_share = float(valid_positive_review_count) / valid_review_total
    test_positive_review_count = int(round(test_review_total * positive_share))
    test_positive_review_count = max(0, min(test_positive_review_count, available_positive))
    test_negative_review_count = max(0, min(test_review_total - test_positive_review_count, available_negative))

    assigned = test_negative_review_count + test_positive_review_count
    if assigned < test_review_total:
        negative_room = max(available_negative - test_negative_review_count, 0)
        add_negative = min(test_review_total - assigned, negative_room)
        test_negative_review_count += add_negative
        assigned += add_negative

    if assigned < test_review_total:
        positive_room = max(available_positive - test_positive_review_count, 0)
        add_positive = min(test_review_total - assigned, positive_room)
        test_positive_review_count += add_positive

    return test_negative_review_count, test_positive_review_count


def build_dual_queue_review_mask(
    score: np.ndarray,
    decision_threshold: float,
    negative_risk: np.ndarray,
    positive_risk: np.ndarray,
    negative_review_count: int,
    positive_review_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    negative_indices = np.flatnonzero(score < decision_threshold)
    positive_indices = np.flatnonzero(score >= decision_threshold)

    ranked_negative = rank_queue_indices_by_risk(
        negative_indices,
        negative_risk,
        score[negative_indices],
        prefer_higher_score=True,
    )
    ranked_positive = rank_queue_indices_by_risk(
        positive_indices,
        positive_risk,
        score[positive_indices],
        prefer_higher_score=False,
    )

    review_mask = np.zeros(len(score), dtype=bool)
    if negative_review_count > 0:
        review_mask[ranked_negative[:negative_review_count]] = True
    if positive_review_count > 0:
        review_mask[ranked_positive[:positive_review_count]] = True

    return review_mask, ranked_negative, ranked_positive


def finalize_dual_queue_policy_outputs(
    scored: ScoredSplit,
    budget: float,
    decision_threshold: float,
    positive_capture_floor: float,
    valid_negative_risk: np.ndarray,
    test_negative_risk: np.ndarray,
    valid_positive_risk: np.ndarray,
    test_positive_risk: np.ndarray,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
    validation_negative_review_count: int | None = None,
    validation_positive_review_count: int | None = None,
) -> dict[str, object]:
    valid_negative_mask = scored.valid_score < decision_threshold
    valid_positive_mask = ~valid_negative_mask
    test_negative_mask = scored.test_score < decision_threshold
    test_positive_mask = ~test_negative_mask

    valid_negative_indices = np.flatnonzero(valid_negative_mask)
    valid_positive_indices = np.flatnonzero(valid_positive_mask)
    ranked_valid_negative = rank_queue_indices_by_risk(
        valid_negative_indices,
        valid_negative_risk,
        scored.valid_score[valid_negative_indices],
        prefer_higher_score=True,
    )
    ranked_valid_positive = rank_queue_indices_by_risk(
        valid_positive_indices,
        valid_positive_risk,
        scored.valid_score[valid_positive_indices],
        prefer_higher_score=False,
    )

    if validation_negative_review_count is None or validation_positive_review_count is None:
        (
            validation_negative_review_count,
            validation_positive_review_count,
            floor_feasible,
            validation_capture_estimate,
        ) = search_dual_queue_review_counts(
            y_true=scored.y_valid,
            score=scored.valid_score,
            decision_threshold=decision_threshold,
            budget=budget,
            positive_capture_floor=positive_capture_floor,
            ranked_negative_indices=ranked_valid_negative,
            ranked_positive_indices=ranked_valid_positive,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )
    else:
        floor_feasible = True
        validation_capture_estimate = float("nan")

    validation_review_mask, _, _ = build_dual_queue_review_mask(
        scored.valid_score,
        decision_threshold=decision_threshold,
        negative_risk=valid_negative_risk,
        positive_risk=valid_positive_risk,
        negative_review_count=int(validation_negative_review_count),
        positive_review_count=int(validation_positive_review_count),
    )
    validation_metrics = evaluate_review_policy(
        scored.y_valid,
        scored.valid_score,
        validation_review_mask,
        decision_threshold=decision_threshold,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )

    test_negative_review_count, test_positive_review_count = project_dual_queue_review_counts(
        valid_negative_review_count=int(validation_negative_review_count),
        valid_positive_review_count=int(validation_positive_review_count),
        test_size=len(scored.y_test),
        budget=budget,
        available_negative=int(test_negative_mask.sum()),
        available_positive=int(test_positive_mask.sum()),
    )
    test_review_mask, _, _ = build_dual_queue_review_mask(
        scored.test_score,
        decision_threshold=decision_threshold,
        negative_risk=test_negative_risk,
        positive_risk=test_positive_risk,
        negative_review_count=test_negative_review_count,
        positive_review_count=test_positive_review_count,
    )
    test_metrics = evaluate_review_policy(
        scored.y_test,
        scored.test_score,
        test_review_mask,
        decision_threshold=decision_threshold,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )

    return {
        "reference_decision_threshold": float(decision_threshold),
        "positive_capture_floor": float(positive_capture_floor),
        "validation_negative_candidate_count": int(valid_negative_mask.sum()),
        "validation_positive_candidate_count": int(valid_positive_mask.sum()),
        "validation_negative_review_count": int(validation_negative_review_count),
        "validation_positive_review_count": int(validation_positive_review_count),
        "validation_positive_review_share": (
            float(validation_positive_review_count)
            / max(int(validation_negative_review_count) + int(validation_positive_review_count), 1)
        ),
        "test_negative_review_count": int(test_negative_review_count),
        "test_positive_review_count": int(test_positive_review_count),
        "floor_feasible": bool(floor_feasible),
        "validation_capture_estimate": float(validation_capture_estimate),
        "validation_positive_capture_rate": float(validation_metrics["positive_capture_rate"]),
        "review_mask": test_review_mask,
        "test_metrics": test_metrics,
    }


def evaluate_validation_dual_queue_metrics(
    scored: ScoredSplit,
    decision_threshold: float,
    negative_risk: np.ndarray,
    positive_risk: np.ndarray,
    negative_review_count: int,
    positive_review_count: int,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
) -> dict[str, float]:
    validation_review_mask, _, _ = build_dual_queue_review_mask(
        score=scored.valid_score,
        decision_threshold=decision_threshold,
        negative_risk=negative_risk,
        positive_risk=positive_risk,
        negative_review_count=int(negative_review_count),
        positive_review_count=int(positive_review_count),
    )
    return evaluate_review_policy(
        scored.y_valid,
        scored.valid_score,
        validation_review_mask,
        decision_threshold=decision_threshold,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )


def build_dual_queue_policy_outputs(
    scored: ScoredSplit,
    random_state: int,
    budget: float,
    decision_threshold: float,
    positive_capture_floor: float,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
    validation_negative_review_count: int | None = None,
    validation_positive_review_count: int | None = None,
) -> dict[str, object]:
    valid_design = build_routing_design_frame(scored.x_valid, scored.valid_score)
    test_design = build_routing_design_frame(scored.x_test, scored.test_score)

    valid_negative_mask = scored.valid_score < decision_threshold
    valid_positive_mask = ~valid_negative_mask
    test_negative_mask = scored.test_score < decision_threshold
    test_positive_mask = ~test_negative_mask

    valid_negative_error = scored.y_valid[valid_negative_mask]
    valid_positive_error = 1 - scored.y_valid[valid_positive_mask]
    valid_negative_frame = valid_design.loc[valid_negative_mask].reset_index(drop=True)
    valid_positive_frame = valid_design.loc[valid_positive_mask].reset_index(drop=True)
    test_negative_frame = test_design.loc[test_negative_mask].reset_index(drop=True)
    test_positive_frame = test_design.loc[test_positive_mask].reset_index(drop=True)

    valid_negative_risk, test_negative_risk = fit_contextual_residual_risk_model(
        valid_negative_frame,
        scored.valid_score[valid_negative_mask],
        valid_negative_error,
        test_negative_frame,
        scored.test_score[test_negative_mask],
        base_positive=True,
    )
    valid_positive_risk, test_positive_risk = fit_contextual_residual_risk_model(
        valid_positive_frame,
        scored.valid_score[valid_positive_mask],
        valid_positive_error,
        test_positive_frame,
        scored.test_score[test_positive_mask],
        base_positive=False,
    )

    return finalize_dual_queue_policy_outputs(
        scored=scored,
        budget=budget,
        decision_threshold=decision_threshold,
        positive_capture_floor=positive_capture_floor,
        valid_negative_risk=valid_negative_risk,
        test_negative_risk=test_negative_risk,
        valid_positive_risk=valid_positive_risk,
        test_positive_risk=test_positive_risk,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
        validation_negative_review_count=validation_negative_review_count,
        validation_positive_review_count=validation_positive_review_count,
    )


def build_global_error_floor_policy_outputs(
    scored: ScoredSplit,
    random_state: int,
    budget: float,
    decision_threshold: float,
    positive_capture_floor: float,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
    validation_negative_review_count: int | None = None,
    validation_positive_review_count: int | None = None,
) -> dict[str, object]:
    valid_design = build_routing_design_frame(scored.x_valid, scored.valid_score)
    test_design = build_routing_design_frame(scored.x_test, scored.test_score)
    valid_auto_pred = (scored.valid_score >= decision_threshold).astype(int)
    valid_auto_error = (valid_auto_pred != scored.y_valid).astype(int)

    valid_global_risk, test_global_risk = fit_side_error_risk_model(
        valid_design,
        valid_auto_error,
        test_design,
        random_state=random_state + 211,
    )

    valid_negative_mask = scored.valid_score < decision_threshold
    valid_positive_mask = ~valid_negative_mask
    test_negative_mask = scored.test_score < decision_threshold
    test_positive_mask = ~test_negative_mask

    return finalize_dual_queue_policy_outputs(
        scored=scored,
        budget=budget,
        decision_threshold=decision_threshold,
        positive_capture_floor=positive_capture_floor,
        valid_negative_risk=np.asarray(valid_global_risk[valid_negative_mask], dtype=float),
        test_negative_risk=np.asarray(test_global_risk[test_negative_mask], dtype=float),
        valid_positive_risk=np.asarray(valid_global_risk[valid_positive_mask], dtype=float),
        test_positive_risk=np.asarray(test_global_risk[test_positive_mask], dtype=float),
        fp_cost=fp_cost,
        fn_cost=fn_cost,
        validation_negative_review_count=validation_negative_review_count,
        validation_positive_review_count=validation_positive_review_count,
    )


def build_instance_residual_policy_outputs(
    scored: ScoredSplit,
    random_state: int,
    budget: float,
    decision_threshold: float,
    positive_capture_floor: float,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
    validation_negative_review_count: int | None = None,
    validation_positive_review_count: int | None = None,
) -> dict[str, object]:
    valid_design = build_routing_design_frame(scored.x_valid, scored.valid_score)
    test_design = build_routing_design_frame(scored.x_test, scored.test_score)

    valid_negative_mask = scored.valid_score < decision_threshold
    valid_positive_mask = ~valid_negative_mask
    test_negative_mask = scored.test_score < decision_threshold
    test_positive_mask = ~test_negative_mask

    valid_negative_risk, test_negative_risk = fit_side_error_risk_model(
        valid_design.loc[valid_negative_mask].reset_index(drop=True),
        scored.y_valid[valid_negative_mask],
        test_design.loc[test_negative_mask].reset_index(drop=True),
        random_state=random_state,
    )
    valid_positive_risk, test_positive_risk = fit_side_error_risk_model(
        valid_design.loc[valid_positive_mask].reset_index(drop=True),
        1 - scored.y_valid[valid_positive_mask],
        test_design.loc[test_positive_mask].reset_index(drop=True),
        random_state=random_state + 97,
    )

    return finalize_dual_queue_policy_outputs(
        scored=scored,
        budget=budget,
        decision_threshold=decision_threshold,
        positive_capture_floor=positive_capture_floor,
        valid_negative_risk=valid_negative_risk,
        test_negative_risk=test_negative_risk,
        valid_positive_risk=valid_positive_risk,
        test_positive_risk=test_positive_risk,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
        validation_negative_review_count=validation_negative_review_count,
        validation_positive_review_count=validation_positive_review_count,
    )


def build_conditional_positive_instance_policy_outputs(
    scored: ScoredSplit,
    random_state: int,
    budget: float,
    decision_threshold: float,
    positive_capture_floor: float,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
    validation_negative_review_count: int | None = None,
    validation_positive_review_count: int | None = None,
) -> dict[str, object]:
    valid_design = build_routing_design_frame(scored.x_valid, scored.valid_score)
    test_design = build_routing_design_frame(scored.x_test, scored.test_score)

    valid_negative_mask = scored.valid_score < decision_threshold
    valid_positive_mask = ~valid_negative_mask
    test_negative_mask = scored.test_score < decision_threshold
    test_positive_mask = ~test_negative_mask

    valid_negative_error = scored.y_valid[valid_negative_mask]
    valid_positive_error = 1 - scored.y_valid[valid_positive_mask]

    valid_negative_frame = valid_design.loc[valid_negative_mask].reset_index(drop=True)
    valid_positive_frame = valid_design.loc[valid_positive_mask].reset_index(drop=True)
    test_negative_frame = test_design.loc[test_negative_mask].reset_index(drop=True)
    test_positive_frame = test_design.loc[test_positive_mask].reset_index(drop=True)

    valid_negative_risk, test_negative_risk = fit_contextual_residual_risk_model(
        valid_negative_frame,
        scored.valid_score[valid_negative_mask],
        valid_negative_error,
        test_negative_frame,
        scored.test_score[test_negative_mask],
        base_positive=True,
    )
    valid_positive_context_risk, test_positive_context_risk = fit_contextual_residual_risk_model(
        valid_positive_frame,
        scored.valid_score[valid_positive_mask],
        valid_positive_error,
        test_positive_frame,
        scored.test_score[test_positive_mask],
        base_positive=False,
    )

    contextual_outputs = finalize_dual_queue_policy_outputs(
        scored=scored,
        budget=budget,
        decision_threshold=decision_threshold,
        positive_capture_floor=positive_capture_floor,
        valid_negative_risk=valid_negative_risk,
        test_negative_risk=test_negative_risk,
        valid_positive_risk=valid_positive_context_risk,
        test_positive_risk=test_positive_context_risk,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
        validation_negative_review_count=validation_negative_review_count,
        validation_positive_review_count=validation_positive_review_count,
    )

    if contextual_outputs["floor_feasible"]:
        contextual_outputs["used_instance_positive_queue"] = False
        return contextual_outputs

    valid_positive_instance_risk, test_positive_instance_risk = fit_side_error_risk_model(
        valid_positive_frame,
        valid_positive_error,
        test_positive_frame,
        random_state=random_state + 97,
    )

    hybrid_outputs = finalize_dual_queue_policy_outputs(
        scored=scored,
        budget=budget,
        decision_threshold=decision_threshold,
        positive_capture_floor=positive_capture_floor,
        valid_negative_risk=valid_negative_risk,
        test_negative_risk=test_negative_risk,
        valid_positive_risk=valid_positive_instance_risk,
        test_positive_risk=test_positive_instance_risk,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
        validation_negative_review_count=validation_negative_review_count,
        validation_positive_review_count=validation_positive_review_count,
    )
    hybrid_outputs["used_instance_positive_queue"] = True
    return hybrid_outputs


def build_validation_selected_positive_instance_policy_outputs(
    scored: ScoredSplit,
    random_state: int,
    budget: float,
    decision_threshold: float,
    positive_capture_floor: float,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
    validation_negative_review_count: int | None = None,
    validation_positive_review_count: int | None = None,
) -> dict[str, object]:
    valid_design = build_routing_design_frame(scored.x_valid, scored.valid_score)
    test_design = build_routing_design_frame(scored.x_test, scored.test_score)

    valid_negative_mask = scored.valid_score < decision_threshold
    valid_positive_mask = ~valid_negative_mask
    test_negative_mask = scored.test_score < decision_threshold
    test_positive_mask = ~test_negative_mask

    valid_negative_error = scored.y_valid[valid_negative_mask]
    valid_positive_error = 1 - scored.y_valid[valid_positive_mask]

    valid_negative_frame = valid_design.loc[valid_negative_mask].reset_index(drop=True)
    valid_positive_frame = valid_design.loc[valid_positive_mask].reset_index(drop=True)
    test_negative_frame = test_design.loc[test_negative_mask].reset_index(drop=True)
    test_positive_frame = test_design.loc[test_positive_mask].reset_index(drop=True)

    valid_negative_risk, test_negative_risk = fit_contextual_residual_risk_model(
        valid_negative_frame,
        scored.valid_score[valid_negative_mask],
        valid_negative_error,
        test_negative_frame,
        scored.test_score[test_negative_mask],
        base_positive=True,
    )
    valid_positive_context_risk, test_positive_context_risk = fit_contextual_residual_risk_model(
        valid_positive_frame,
        scored.valid_score[valid_positive_mask],
        valid_positive_error,
        test_positive_frame,
        scored.test_score[test_positive_mask],
        base_positive=False,
    )

    contextual_outputs = finalize_dual_queue_policy_outputs(
        scored=scored,
        budget=budget,
        decision_threshold=decision_threshold,
        positive_capture_floor=positive_capture_floor,
        valid_negative_risk=valid_negative_risk,
        test_negative_risk=test_negative_risk,
        valid_positive_risk=valid_positive_context_risk,
        test_positive_risk=test_positive_context_risk,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
        validation_negative_review_count=validation_negative_review_count,
        validation_positive_review_count=validation_positive_review_count,
    )

    contextual_validation_metrics = evaluate_validation_dual_queue_metrics(
        scored=scored,
        decision_threshold=decision_threshold,
        negative_risk=valid_negative_risk,
        positive_risk=valid_positive_context_risk,
        negative_review_count=int(contextual_outputs["validation_negative_review_count"]),
        positive_review_count=int(contextual_outputs["validation_positive_review_count"]),
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )

    contextual_outputs["used_instance_positive_queue"] = False
    contextual_outputs["contextual_validation_expected_cost"] = float(contextual_validation_metrics["auto_expected_cost"])
    contextual_outputs["instance_validation_expected_cost"] = float(contextual_validation_metrics["auto_expected_cost"])
    contextual_outputs["selected_validation_expected_cost"] = float(contextual_validation_metrics["auto_expected_cost"])
    contextual_outputs["contextual_validation_positive_capture_rate"] = float(contextual_validation_metrics["positive_capture_rate"])
    contextual_outputs["instance_validation_positive_capture_rate"] = float(contextual_validation_metrics["positive_capture_rate"])
    contextual_outputs["selected_validation_positive_capture_rate"] = float(contextual_validation_metrics["positive_capture_rate"])
    contextual_outputs["validation_model_selection_rule"] = "contextual_feasible"

    if contextual_outputs["floor_feasible"]:
        return contextual_outputs

    valid_positive_instance_risk, test_positive_instance_risk = fit_side_error_risk_model(
        valid_positive_frame,
        valid_positive_error,
        test_positive_frame,
        random_state=random_state + 97,
    )

    hybrid_outputs = finalize_dual_queue_policy_outputs(
        scored=scored,
        budget=budget,
        decision_threshold=decision_threshold,
        positive_capture_floor=positive_capture_floor,
        valid_negative_risk=valid_negative_risk,
        test_negative_risk=test_negative_risk,
        valid_positive_risk=valid_positive_instance_risk,
        test_positive_risk=test_positive_instance_risk,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
        validation_negative_review_count=validation_negative_review_count,
        validation_positive_review_count=validation_positive_review_count,
    )
    instance_validation_metrics = evaluate_validation_dual_queue_metrics(
        scored=scored,
        decision_threshold=decision_threshold,
        negative_risk=valid_negative_risk,
        positive_risk=valid_positive_instance_risk,
        negative_review_count=int(hybrid_outputs["validation_negative_review_count"]),
        positive_review_count=int(hybrid_outputs["validation_positive_review_count"]),
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )

    contextual_validation_cost = float(contextual_validation_metrics["auto_expected_cost"])
    instance_validation_cost = float(instance_validation_metrics["auto_expected_cost"])
    contextual_validation_capture = float(contextual_validation_metrics["positive_capture_rate"])
    instance_validation_capture = float(instance_validation_metrics["positive_capture_rate"])

    choose_instance = False
    if instance_validation_cost + 1e-12 < contextual_validation_cost:
        choose_instance = True
    elif abs(instance_validation_cost - contextual_validation_cost) <= 1e-12:
        choose_instance = instance_validation_capture > contextual_validation_capture + 1e-12

    if choose_instance:
        hybrid_outputs["used_instance_positive_queue"] = True
        hybrid_outputs["contextual_validation_expected_cost"] = contextual_validation_cost
        hybrid_outputs["instance_validation_expected_cost"] = instance_validation_cost
        hybrid_outputs["selected_validation_expected_cost"] = instance_validation_cost
        hybrid_outputs["contextual_validation_positive_capture_rate"] = contextual_validation_capture
        hybrid_outputs["instance_validation_positive_capture_rate"] = instance_validation_capture
        hybrid_outputs["selected_validation_positive_capture_rate"] = instance_validation_capture
        hybrid_outputs["validation_model_selection_rule"] = "positive_instance_selected"
        return hybrid_outputs

    contextual_outputs["used_instance_positive_queue"] = False
    contextual_outputs["contextual_validation_expected_cost"] = contextual_validation_cost
    contextual_outputs["instance_validation_expected_cost"] = instance_validation_cost
    contextual_outputs["selected_validation_expected_cost"] = contextual_validation_cost
    contextual_outputs["contextual_validation_positive_capture_rate"] = contextual_validation_capture
    contextual_outputs["instance_validation_positive_capture_rate"] = instance_validation_capture
    contextual_outputs["selected_validation_positive_capture_rate"] = contextual_validation_capture
    contextual_outputs["validation_model_selection_rule"] = "contextual_retained"
    return contextual_outputs


def fit_score_model_from_split(
    split: SplitData,
    random_state: int,
    scorer_name: str = DEFAULT_SCORER_NAME,
) -> ScoredSplit:
    model = build_scoring_model(split.x_train, split.y_train, random_state=random_state, scorer_name=scorer_name)
    model.fit(split.x_train, split.y_train)
    valid_score = model.predict_proba(split.x_valid)[:, 1]
    test_score = model.predict_proba(split.x_test)[:, 1]

    return ScoredSplit(
        x_valid=split.x_valid.reset_index(drop=True),
        x_test=split.x_test.reset_index(drop=True),
        y_valid=split.y_valid.to_numpy(),
        y_test=split.y_test.to_numpy(),
        valid_score=valid_score,
        test_score=test_score,
        rows_train=int(len(split.x_train)),
        rows_valid=int(len(split.x_valid)),
        rows_test=int(len(split.x_test)),
        positive_rate_test=float(split.y_test.mean()),
    )


def fit_score_model(
    x: pd.DataFrame,
    y: pd.Series,
    random_state: int,
    scorer_name: str = DEFAULT_SCORER_NAME,
) -> ScoredSplit:
    split = make_split(x, y, random_state=random_state)
    return fit_score_model_from_split(split, random_state=random_state, scorer_name=scorer_name)


def evaluate_policies_from_scores(
    scored: ScoredSplit,
    random_state: int,
    review_budgets: tuple[float, ...] = DEFAULT_REVIEW_BUDGETS,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
) -> list[dict[str, object]]:
    valid_score = scored.valid_score
    test_score = scored.test_score
    y_valid = scored.y_valid
    y_test = scored.y_test

    results: list[dict[str, object]] = []

    baseline = binary_metrics(y_test, test_score, fp_cost=fp_cost, fn_cost=fn_cost)
    baseline_valid = binary_metrics(y_valid, valid_score, fp_cost=fp_cost, fn_cost=fn_cost)
    baseline_policy_metrics = evaluate_auto_policy(y_test, test_score, decision_threshold=0.5, fp_cost=fp_cost, fn_cost=fn_cost)
    results.append({
        "policy": "baseline_auto",
        "budget": 0.0,
        "lower_threshold": None,
        "upper_threshold": None,
        **baseline_policy_metrics,
        **baseline,
    })

    cost_sensitive_threshold, valid_left_count = optimize_cost_sensitive_single_threshold(
        y_valid,
        valid_score,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )
    cost_sensitive_valid = binary_metrics(
        y_valid,
        valid_score,
        decision_threshold=cost_sensitive_threshold,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )
    cost_sensitive_auto_metrics = evaluate_auto_policy(
        y_test,
        test_score,
        decision_threshold=cost_sensitive_threshold,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )
    results.append({
        "policy": "cost_sensitive_auto",
        "budget": 0.0,
        "lower_threshold": None,
        "upper_threshold": None,
        "validation_threshold_left_count": int(valid_left_count),
        "validation_threshold_positive_recall": float(cost_sensitive_valid["baseline_positive_recall"]),
        **cost_sensitive_auto_metrics,
    })

    valid_design = build_routing_design_frame(scored.x_valid, valid_score)
    test_design = build_routing_design_frame(scored.x_test, test_score)
    valid_cost_sensitive_pred = (valid_score >= cost_sensitive_threshold).astype(int)
    valid_auto_error = (valid_cost_sensitive_pred != y_valid).astype(int)
    _, test_global_error_prob = fit_side_error_risk_model(
        valid_design,
        valid_auto_error,
        test_design,
        random_state=random_state + 701,
    )
    test_global_defer_priority = test_global_error_prob * score_global_benefit_priority(
        test_score,
        decision_threshold=cost_sensitive_threshold,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )

    for budget in review_budgets:
        random_metrics = evaluate_review_policy(
            y_test,
            test_score,
            random_review_mask(len(test_score), budget, seed=random_state + 1000),
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )
        results.append({
            "policy": "random_review",
            "budget": float(budget),
            **random_metrics,
        })

        cost_sensitive_random_metrics = evaluate_review_policy(
            y_test,
            test_score,
            random_review_mask(len(test_score), budget, seed=random_state + 2000),
            decision_threshold=cost_sensitive_threshold,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )
        results.append({
            "policy": "cost_sensitive_random_review",
            "budget": float(budget),
            "reference_decision_threshold": float(cost_sensitive_threshold),
            **cost_sensitive_random_metrics,
        })

        threshold_margin_metrics = evaluate_review_policy(
            y_test,
            test_score,
            threshold_margin_review_mask(test_score, cost_sensitive_threshold, budget),
            decision_threshold=cost_sensitive_threshold,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )
        results.append({
            "policy": "threshold_margin_review",
            "budget": float(budget),
            "reference_decision_threshold": float(cost_sensitive_threshold),
            **threshold_margin_metrics,
        })

        global_score_triage_metrics = evaluate_review_policy(
            y_test,
            test_score,
            top_priority_review_mask(
                score_global_benefit_priority(
                    test_score,
                    decision_threshold=cost_sensitive_threshold,
                    fp_cost=fp_cost,
                    fn_cost=fn_cost,
                ),
                budget,
            ),
            decision_threshold=cost_sensitive_threshold,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )
        results.append({
            "policy": "score_global_triage",
            "budget": float(budget),
            "reference_decision_threshold": float(cost_sensitive_threshold),
            **global_score_triage_metrics,
        })

        global_error_defer_metrics = evaluate_review_policy(
            y_test,
            test_score,
            top_priority_review_mask(test_global_defer_priority, budget),
            decision_threshold=cost_sensitive_threshold,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )
        results.append({
            "policy": "global_error_defer",
            "budget": float(budget),
            "reference_decision_threshold": float(cost_sensitive_threshold),
            **global_error_defer_metrics,
        })

        lower, upper, tau = fit_symmetric_band(valid_score, budget)
        symmetric_metrics = evaluate_threshold_band(
            y_test,
            test_score,
            lower,
            upper,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )
        results.append({
            "policy": "symmetric_band",
            "budget": float(budget),
            "symmetry_radius": tau,
            **symmetric_metrics,
        })

        lower, upper, left_count, right_count = optimize_cost_sensitive_band(
            y_valid,
            valid_score,
            budget,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )
        optimized_metrics = evaluate_threshold_band(
            y_test,
            test_score,
            lower,
            upper,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )
        results.append({
            "policy": "optimized_band",
            "budget": float(budget),
            "validation_auto_negative_count": int(left_count),
            "validation_auto_positive_count": int(right_count),
            **optimized_metrics,
        })

        strict_left_count, strict_right_count = project_validation_band_counts_to_test(
            left_count,
            right_count,
            len(y_test),
            budget,
        )
        strict_optimized_metrics = evaluate_count_band(
            y_test,
            test_score,
            strict_left_count,
            strict_right_count,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )
        results.append({
            "policy": "strict_optimized_band",
            "budget": float(budget),
            "validation_auto_negative_count": int(left_count),
            "validation_auto_positive_count": int(right_count),
            "test_auto_negative_count": int(strict_left_count),
            "test_auto_positive_count": int(strict_right_count),
            **strict_optimized_metrics,
        })

        baseline_floor = float(baseline_valid["baseline_positive_recall"])
        cost_sensitive_floor = float(cost_sensitive_valid["baseline_positive_recall"])
        midpoint_floor = float((baseline_floor + cost_sensitive_floor) / 2.0)
        floor_specs = (
            ("recall_constrained_band", baseline_floor, "baseline_auto"),
            ("midpoint_floor_band", midpoint_floor, "midpoint_between_baseline_and_cost_sensitive_auto"),
            ("cost_sensitive_floor_band", cost_sensitive_floor, "cost_sensitive_auto"),
        )
        for policy_name, recall_floor, floor_source in floor_specs:
            lower, upper, left_count, right_count, feasible = optimize_cost_sensitive_band_with_recall_floor(
                y_valid,
                valid_score,
                budget,
                positive_capture_floor=recall_floor,
                fp_cost=fp_cost,
                fn_cost=fn_cost,
            )
            constrained_metrics = evaluate_threshold_band(
                y_test,
                test_score,
                lower,
                upper,
                fp_cost=fp_cost,
                fn_cost=fn_cost,
            )
            results.append({
                "policy": policy_name,
                "budget": float(budget),
                "positive_capture_floor": float(recall_floor),
                "constraint_source": floor_source,
                "validation_auto_negative_count": int(left_count),
                "validation_auto_positive_count": int(right_count),
                "floor_feasible": bool(feasible),
                **constrained_metrics,
            })

            strict_left_count, strict_right_count = project_validation_band_counts_to_test(
                left_count,
                right_count,
                len(y_test),
                budget,
            )
            strict_metrics = evaluate_count_band(
                y_test,
                test_score,
                strict_left_count,
                strict_right_count,
                fp_cost=fp_cost,
                fn_cost=fn_cost,
            )
            results.append({
                "policy": f"strict_{policy_name}",
                "budget": float(budget),
                "positive_capture_floor": float(recall_floor),
                "constraint_source": floor_source,
                "validation_auto_negative_count": int(left_count),
                "validation_auto_positive_count": int(right_count),
                "test_auto_negative_count": int(strict_left_count),
                "test_auto_positive_count": int(strict_right_count),
            "floor_feasible": bool(feasible),
            **strict_metrics,
        })

        global_error_floor_outputs = build_global_error_floor_policy_outputs(
            scored=scored,
            random_state=random_state,
            budget=budget,
            decision_threshold=cost_sensitive_threshold,
            positive_capture_floor=cost_sensitive_floor,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )
        global_error_floor_metrics = dict(global_error_floor_outputs["test_metrics"])
        global_error_floor_metrics.pop("decision_threshold", None)
        global_error_floor_outputs.pop("review_mask", None)
        global_error_floor_outputs.pop("test_metrics", None)
        results.append({
            "policy": "global_error_floor_routing",
            "budget": float(budget),
            "constraint_source": "cost_sensitive_auto",
            **global_error_floor_outputs,
            **global_error_floor_metrics,
        })

        dual_queue_outputs = build_dual_queue_policy_outputs(
            scored=scored,
            random_state=random_state,
            budget=budget,
            decision_threshold=cost_sensitive_threshold,
            positive_capture_floor=cost_sensitive_floor,
            fp_cost=fp_cost,
            fn_cost=fn_cost,
        )
        dual_queue_metrics = dict(dual_queue_outputs["test_metrics"])
        dual_queue_metrics.pop("decision_threshold", None)
        dual_queue_outputs.pop("review_mask", None)
        dual_queue_outputs.pop("test_metrics", None)
        results.append({
            "policy": "contextual_residual_routing",
            "budget": float(budget),
            "constraint_source": "cost_sensitive_auto",
            **dual_queue_outputs,
            **dual_queue_metrics,
        })

    return results


def run_single_experiment(
    x: pd.DataFrame,
    y: pd.Series,
    random_state: int,
    review_budgets: tuple[float, ...] = DEFAULT_REVIEW_BUDGETS,
    fp_cost: float = FALSE_POSITIVE_COST,
    fn_cost: float = FALSE_NEGATIVE_COST,
    scorer_name: str = DEFAULT_SCORER_NAME,
) -> dict[str, object]:
    scored = fit_score_model(x, y, random_state=random_state, scorer_name=scorer_name)
    results = evaluate_policies_from_scores(
        scored,
        random_state=random_state,
        review_budgets=review_budgets,
        fp_cost=fp_cost,
        fn_cost=fn_cost,
    )

    return {
        "rows_train": scored.rows_train,
        "rows_valid": scored.rows_valid,
        "rows_test": scored.rows_test,
        "positive_rate_test": scored.positive_rate_test,
        "fp_cost": float(fp_cost),
        "fn_cost": float(fn_cost),
        "scorer_name": scorer_name,
        "results": results,
    }
