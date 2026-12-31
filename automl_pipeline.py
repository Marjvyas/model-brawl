# ===== WHERE TO CHANGE WHAT (search the name in [brackets] with Ctrl+F) =====
#  Settings (missing-value limit, rare class size, CV repeats): [SETTINGS]
#  Loading the CSV: [load_csv_dataset]
#  Column split / type change / drop column: [review_columns_interactively], [split_column_into_parts], [convert_column_to_dtype]
#  Feature engineering (new columns): [create_new_columns_from_formulas_interactively]
#  Regression vs classification rule: [detect_problem_type_from_target]
#  Cleaning (nulls, duplicates, constants): [clean_dataset_and_split_features_target]
#  Train/test split ratio: [split_into_train_and_test_sets]
#  Outliers and skew: [handle_outliers_and_skewness_interactively], [ContinuousPreparer]
#  Encoding: [choose_categorical_encodings_interactively], [build_preprocessing_pipeline]
#  Scaling and imputation: [build_preprocessing_pipeline]
#  Feature importance and heat map: [explore_data_and_drop_columns_interactively]
#  Add or remove a regression model: [build_regression_model_registry]
#  Add or remove a classification model: [build_classification_model_registry]
#  Metric used to rank models: [rank_regression_models_by_cross_validation], [rank_classification_models_by_cross_validation]
#  Number of CV folds: [choose_regression_evaluation_strategy], [choose_classification_evaluation_strategy]
#  Hyperparameter tuning: [build_tunable_hyperparameter_table], [build_random_search_spaces]
#  Class imbalance (SMOTE etc.): [choose_imbalance_technique_interactively], [build_resampler]
#  Decision threshold: [choose_decision_threshold_from_menu]
#  Final test metrics and plots: [evaluate_regressor_on_test_set], [evaluate_classifier_on_test_set]
#  Saving model / predicting new data: [save_trained_model_bundle], [predict_with_saved_model]
#  Logic shared with the website: search [SHARED ML LOGIC], [score_..._models], [compute_test_results]
#  Overall order of steps: [main], [run_regression_workflow], [run_classification_workflow]
# ==========================================================================
# =====================================================================================
#  AUTOMATED MACHINE-LEARNING PIPELINE  (regression + classification)
# =====================================================================================
#  The whole program is written as small functions. Every function:
#    - has a name that says what it does,
#    - declares the type of every parameter and of its return value,
#    - has a comment block above it that lists the main tasks it performs,
#    - is recorded in a "call log" (see log_pipeline_step) so that, at any moment, the
#      sequence of calls tells what happened to the dataset.
#
#  What main() does, in order:
#    STAGE 1  load the CSV, review the columns, choose the execution mode, create new columns
#    STAGE 2  decide "regression" or "classification" from the target (last) column
#    STAGE 3  clean the data, split train/test, handle outliers, encode, scale, impute
#    STAGE 4  explore the processed data (feature importance, correlations)
#    STAGE 5  rank the candidate models with cross-validation (the "tournament")
#    STAGE 6  optionally tune the winning model's hyperparameters
#    STAGE 7  (classification with 2 classes) optionally choose the decision threshold
#    STAGE 8  final exam on the untouched test set
#
#  Reading the call log:
#    - get_call_log()            -> list of dictionaries (one per function call)
#    - format_call_log_as_text() -> the same log as readable indented text
#    - set PRINT_CALL_LOG_TO_CONSOLE = False to stop printing it while the pipeline runs
# =====================================================================================

import ast
import functools
import inspect
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
# pyrefly: ignore[missing-import]
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (activates IterativeImputer)
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import (ElasticNetCV, LassoCV, LinearRegression,
                                  LogisticRegressionCV, RidgeCV)
from sklearn.metrics import (ConfusionMatrixDisplay, make_scorer, accuracy_score, average_precision_score,
                             balanced_accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score, log_loss, matthews_corrcoef,
                             mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, precision_recall_curve,
                             precision_recall_fscore_support, r2_score, roc_auc_score,
                             roc_curve)
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import (KFold, RandomizedSearchCV, RepeatedKFold, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict, cross_val_score, cross_validate,
                                     train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (LabelEncoder, OneHotEncoder, OrdinalEncoder,
                                   PolynomialFeatures, PowerTransformer, StandardScaler,
                                   TargetEncoder)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
import sys
import joblib
import sklearn
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from xgboost import XGBClassifier, XGBRegressor


# -------------------------------------------------------------------------------------
# SETTINGS AND CALL-LOG STORAGE (the only module-level values besides the imports)
# -------------------------------------------------------------------------------------
# >>> [SETTINGS] Values you can change
MIN_CLASS_ROWS: int = 3      # hard technical floor for splitting + cross-validation
MISSING_COLUMN_LIMIT: float = 0.4     # columns with a bigger share of missing values are dropped (adjustable on the website)
DEFAULT_NA_WORDS: List[str] = ["#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND",
                               "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"]
RARE_CLASS_WARN: int = 30    # below this the user is asked what to do (about 30 rows is a common minimum for a stable per-class estimate)
SMALL_DATASET_ROWS: int = 300        # training tables smaller than this are scored with REPEATED cross-validation//because the rows which are hard predict, might get randomly distributed in every repetation.
CV_REPEATS_SMALL_DATA: int = 10      # how many times the folds are re-drawn for small training tables
PRINT_CALL_LOG_TO_CONSOLE: bool = True       # True = print every call as it happens    
CALL_LOG: List[Dict[str, Any]] = []          # one dictionary per function call, in call order
_CALL_DEPTH: List[int] = [0]                 # how deeply nested the current call is


# =====================================================================================
#  CALL-LOG MACHINERY
# =====================================================================================

# ------------------------------------------------------------------------------------
# FUNCTION: describe_value_briefly
# PURPOSE : Turns any value into a short text for the call log, so that the log shows
#           WHAT was passed in and returned (table sizes, list lengths, ...) without
#           dumping the whole data.
# MAIN TASKS:
#   1. DataFrame -> "DataFrame[rows x cols]",  Series -> "Series[rows, name]".
#   2. Lists/tuples -> the first few items described one by one.
#   3. Numbers, text and None -> shown as they are (long text is shortened).
#   4. Anything else (models, encoders, ...) -> just its class name.
# INPUT   : value (Any)  - any Python object
# OUTPUT  : str          - one short line of text
# ------------------------------------------------------------------------------------
# >>> [describe_value_briefly] Short text of a value for the call log
def describe_value_briefly(value: Any) -> str:
    if isinstance(value, pd.DataFrame):
        return f"DataFrame[{value.shape[0]} rows x {value.shape[1]} cols]"
    if isinstance(value, pd.Series):
        return f"Series[{len(value)} rows, name={value.name!r}]"
    if isinstance(value, np.ndarray):
        return f"ndarray{value.shape}"
    if isinstance(value, (list, tuple, set)):
        shown = ", ".join(describe_value_briefly(item) for item in list(value)[:4])
        extra = f", ... (+{len(value) - 4} more)" if len(value) > 4 else ""
        opening, closing = ("(", ")") if isinstance(value, tuple) else ("[", "]")
        return f"{opening}{shown}{extra}{closing}"
    if isinstance(value, dict):
        return f"dict[{len(value)} keys]"
    if isinstance(value, str):
        return repr(value if len(value) <= 40 else value[:37] + "...")
    if isinstance(value, (bool, int, float)) or value is None:
        return repr(value)
    if callable(value):
        return f"function {getattr(value, '__name__', '?')}"
    return type(value).__name__


# ------------------------------------------------------------------------------------
# FUNCTION: log_pipeline_step   (a decorator: put it on the line above a function)
# PURPOSE : Records every call of the decorated function in CALL_LOG, so the whole
#           pipeline can be replayed from the log.
# MAIN TASKS (each time the decorated function is called):
#   1. Describe the arguments briefly and store a new log entry (step number, nesting
#      depth, function name, description, arguments).
#   2. Run the real function.
#   3. Store how it ended ("done" or "FAILED: error"), how long it took, and a short
#      description of what it returned.
#   4. Print the entry (indented by nesting depth) when PRINT_CALL_LOG_TO_CONSOLE is True.
# INPUT   : description (str) - one sentence saying what the decorated function does
# OUTPUT  : Callable          - the decorated function (it behaves exactly as before)
# ------------------------------------------------------------------------------------
# >>> [log_pipeline_step] Decorator that records every function call
def log_pipeline_step(description: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = signature.bind_partial(*args, **kwargs)
            arguments_text = ", ".join(
                f"{name}={describe_value_briefly(value)}" for name, value in bound.arguments.items())
            entry: Dict[str, Any] = {
                "step": len(CALL_LOG) + 1,
                "depth": _CALL_DEPTH[0],
                "function": func.__name__,
                "description": description,
                "arguments": arguments_text,
                "result": None,
                "seconds": None,
                "status": "running",
            }
            CALL_LOG.append(entry)
            indent = "  " * entry["depth"]
            if PRINT_CALL_LOG_TO_CONSOLE:
                print(f"{indent}▶ #{entry['step']} {func.__name__}({arguments_text})")
            started_at = time.time()
            _CALL_DEPTH[0] += 1
            try:
                result = func(*args, **kwargs)
                entry["status"] = "done"
                entry["result"] = describe_value_briefly(result)
                return result
            except Exception as error:
                entry["status"] = f"FAILED: {type(error).__name__}: {error}"
                raise
            finally:
                _CALL_DEPTH[0] -= 1
                entry["seconds"] = round(time.time() - started_at, 3)
                if PRINT_CALL_LOG_TO_CONSOLE:
                    mark = "✔" if entry["status"] == "done" else "✘"
                    print(f"{indent}{mark} #{entry['step']} {func.__name__} - {description}"
                          f"  [{entry['seconds']}s] -> {entry['result']}")
        return wrapper
    return decorator


# ------------------------------------------------------------------------------------
# FUNCTION: get_call_log
# PURPOSE : Gives other code (for example a website) the call log as data.
# MAIN TASKS:
#   1. Return a copy of CALL_LOG: one dictionary per call with keys step, depth,
#      function, description, arguments, result, seconds, status.
# INPUT   : (none)
# OUTPUT  : List[Dict[str, Any]] - the log, oldest call first
# ------------------------------------------------------------------------------------
# >>> [get_call_log] Returns the call log as a list
def get_call_log() -> List[Dict[str, Any]]:
    return [dict(entry) for entry in CALL_LOG]


# ------------------------------------------------------------------------------------
# FUNCTION: format_call_log_as_text
# PURPOSE : Shows the call log as readable text, nested calls indented under the call
#           that made them, so the story of the pipeline can be read top to bottom.
# MAIN TASKS:
#   1. Write one line per call: step number, function, arguments, result, status, time.
#   2. Indent each line by its nesting depth and add the function's description.
# INPUT   : (none)
# OUTPUT  : str - the whole log as multi-line text
# ------------------------------------------------------------------------------------
# >>> [format_call_log_as_text] Returns the call log as readable text
def format_call_log_as_text() -> str:
    lines = []
    for entry in CALL_LOG:
        indent = "  " * entry["depth"]
        lines.append(f"{indent}#{entry['step']} {entry['function']}({entry['arguments']}) -> {entry['result']}"
                     f"  [{entry['status']}, {entry['seconds']}s]")
        lines.append(f"{indent}    {entry['description']}")
    return "\n".join(lines)


# =====================================================================================
#  SMALL HELPERS (not logged: they are called very often and only read a table)
# =====================================================================================

# FUNCTION: count_rows - returns how many rows a table has.
# >>> [count_rows] Number of rows
def count_rows(df: pd.DataFrame) -> int:
    return df.shape[0]


# FUNCTION: get_column_names - returns the column names of a table.
# >>> [get_column_names] Column names
def get_column_names(df: pd.DataFrame) -> pd.Index:
    return df.columns


# ------------------------------------------------------------------------------------
# FUNCTION: print_extra_classification_metrics
# PURPOSE : Prints the extra headline metrics of the final exam (MCC, Cohen's kappa,
#           log loss, PR-AUC) and the scikit-learn classification report.
# MAIN TASKS:
#   1. Print MCC and Cohen's kappa.
#   2. If probabilities exist: print log loss (and PR-AUC for two classes).
#   3. Print the classification report (precision / recall / F1 / support per class,
#      plus accuracy, macro avg and weighted avg).
# INPUT   : y_true, pred (np.ndarray), proba (Optional[np.ndarray]), names (List[str]),
#           binary (bool), pos (Optional[int])
# OUTPUT  : None (prints to the screen)
# NOTE    : placed here (after log_pipeline_step) because the decorator must already exist.
# ------------------------------------------------------------------------------------
# >>> [print_extra_classification_metrics] Print MCC, Cohen's kappa, log loss, PR-AUC and the sklearn classification report
@log_pipeline_step("Print MCC, Cohen's kappa, log loss, PR-AUC and the sklearn classification report")
def print_extra_classification_metrics(
        y_true: np.ndarray, pred: np.ndarray, proba: Optional[np.ndarray],
        names: List[str], binary: bool, pos: Optional[int]) -> None:
    labels = np.arange(len(names))
    print(f"Final MCC (Matthews):    {matthews_corrcoef(y_true, pred):.4f}")
    print(f"Final Cohen's kappa:     {cohen_kappa_score(y_true, pred):.4f}")
    if proba is not None:
        try:
            print(f"Final Log loss:          {log_loss(y_true, proba, labels=labels):.4f}")
            if binary:
                print(f"Final PR-AUC:            {average_precision_score((y_true == pos).astype(int), proba[:, pos]):.4f}")
        except ValueError as e:
            print(f"Log loss / PR-AUC not computed ({e})")
    print("\nClassification report (scikit-learn format):")
    print(classification_report(y_true, pred, labels=labels, target_names=names, digits=4, zero_division=0))


# ------------------------------------------------------------------------------------
# FUNCTION: print_extra_regression_metrics_and_plots
# PURPOSE : Prints MAE and MAPE and draws the predicted-vs-actual, residual-vs-predicted
#           and residual-distribution plots of the final exam.
# MAIN TASKS:
#   1. Print MAE; print MAPE only when the target has no zeros.
#   2. Draw three diagnostic plots.
# INPUT   : y_true (np.ndarray), pred (np.ndarray)
# OUTPUT  : None (prints and shows a plot)
# ------------------------------------------------------------------------------------
# >>> [print_extra_regression_metrics_and_plots] Print MAE, MAPE and draw predicted-vs-actual and residual plots
@log_pipeline_step("Print MAE, MAPE and draw predicted-vs-actual and residual plots")
def print_extra_regression_metrics_and_plots(y_true: np.ndarray, pred: np.ndarray) -> None:
    print(f"Final MAE:                  {mean_absolute_error(y_true, pred):.4f}")
    if np.min(np.abs(y_true)) > 1e-8:
        print(f"Final MAPE:                 {100 * mean_absolute_percentage_error(y_true, pred):.2f}%")
    else:
        print("MAPE skipped: the target contains zeros, so percentage errors are meaningless.")
    residuals = y_true - pred
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    ax[0].scatter(pred, y_true, s=10, alpha=0.5)
    lims = [min(pred.min(), y_true.min()), max(pred.max(), y_true.max())]
    ax[0].plot(lims, lims, "r--")
    ax[0].set(xlabel="Predicted", ylabel="Actual", title="Predicted vs actual")
    ax[1].scatter(pred, residuals, s=10, alpha=0.5)
    ax[1].axhline(0, color="red", ls="--")
    ax[1].set(xlabel="Predicted", ylabel="Residual (actual - predicted)", title="Residuals vs predicted")
    ax[2].hist(residuals, bins=40, edgecolor="black")
    ax[2].set(xlabel="Residual", title="Residual distribution")
    plt.tight_layout()
    plt.show()


# =====================================================================================
#  SHARED ML LOGIC (no input() here): used by the terminal program AND by app.py
# =====================================================================================

# >>> [split_raw_data_before_cleaning] Split the raw table 80/20 BEFORE cleaning, so test rows cannot influence it
@log_pipeline_step("Split the raw table into train and test before cleaning")
def split_raw_data_before_cleaning(df: pd.DataFrame, task: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    target = df.columns[-1]
    df = df.dropna(subset=[target]).drop_duplicates()
    stratify = None
    if task == "classification":
        df = df[df[target].map(df[target].value_counts()) >= MIN_CLASS_ROWS]
        stratify = df[target]
    # sort_index keeps the original row order, so row-number columns are still detected
    train_part, test_part = (part.sort_index() for part in train_test_split(
        df, test_size=0.2, random_state=42, stratify=stratify))
    return train_part, test_part


# >>> [describe_target_type] The regression / classification rule. Returns (task, is_ambiguous, n_unique)
def describe_target_type(y: pd.Series) -> Tuple[str, bool, int]:
    n_unique = y.nunique()
    is_text = (pd.api.types.is_object_dtype(y) or pd.api.types.is_string_dtype(y)
               or isinstance(y.dtype, pd.CategoricalDtype))
    if is_text or pd.api.types.is_bool_dtype(y):
        return "classification", False, n_unique
    if n_unique <= 15 and n_unique / len(y) <= 0.3:
        return "classification", True, n_unique
    return "regression", False, n_unique


# >>> [remove_rare_classes] Remove classes too small to split; optionally also the small ones
def remove_rare_classes(df: pd.DataFrame, target_col: str, drop_small: bool) -> pd.DataFrame:
    counts = df[target_col].value_counts()
    df = df[~df[target_col].isin(counts[counts < MIN_CLASS_ROWS].index)].copy()
    if drop_small:
        counts = df[target_col].value_counts()
        df = df[~df[target_col].isin(counts[counts < RARE_CLASS_WARN].index)].copy()
    if df[target_col].nunique() < 2:
        raise ValueError("Pipeline Halted: need at least 2 classes after cleaning.")
    return df


# >>> [rows_matching_any_condition] True for rows that match at least one condition
def rows_matching_any_condition(values: pd.Series, conditions: List[Tuple[str, float]]) -> pd.Series:
    mask = pd.Series(False, index=values.index)
    for op, v in conditions:
        mask |= rows_matching_condition(values, op, v)      # NaN never matches, so nulls are kept
    return mask


# >>> [outlier_mask] True for values outside the two red lines
def outlier_mask(values: pd.Series, lower: float, upper: float) -> pd.Series:
    return (values < lower) | (values > upper)


# >>> [skew_after_yeo_johnson] Skew a column would have after Yeo-Johnson
def skew_after_yeo_johnson(values: pd.Series) -> float:
    table = values.dropna().astype(float).to_frame()
    return float(pd.Series(PowerTransformer(method="yeo-johnson").fit_transform(table).ravel()).skew())


# >>> [apply_outlier_and_skew_choices] Apply every outlier / skew choice at once (website)
# choices: {column: {"rule": "<0, >100", "action": "none" | "clip" | "remove", "yj": bool}}
# on_event(kind, info) is told what happened, so a user interface can report it.
@log_pipeline_step("Apply the outlier and skew choices to the train and test tables")
def apply_outlier_and_skew_choices(
        x_train: pd.DataFrame, x_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series,
        continuous_cols: List[str], categorical_cols: List[str], choices: Dict[str, Dict[str, Any]],
        keep_all_test_rows: bool = False, on_event: Optional[Callable[..., None]] = None) -> Dict[str, Any]:
    tell = on_event or (lambda kind, info: None)
    xtc, xtcat, ytr = x_train[continuous_cols].copy(), x_train[categorical_cols].copy(), y_train
    xec, xecat, yte = x_test[continuous_cols].copy(), x_test[categorical_cols].copy(), y_test
    clip_cols: List[str] = []
    power_cols: List[str] = []
    rows_to_remove: set = set()
    removed_err = 0
    for col in continuous_cols:
        cfg = choices.get(col, {"rule": "", "action": "none", "yj": False})
        if cfg["rule"].strip():
            conditions, _ = parse_removal_conditions(cfg["rule"])
            bad_tr = rows_matching_any_condition(xtc[col], conditions)
            bad_te = rows_matching_any_condition(xec[col], conditions)
            if bad_tr.sum() + bad_te.sum() > 0:
                keep_tr, keep_te = ~bad_tr, ~bad_te
                if keep_all_test_rows:
                    keep_te = pd.Series(True, index=bad_te.index)
                removed_err += int(bad_tr.sum())
                tell("rule", {"column": col, "rule": cfg["rule"], "train": int(bad_tr.sum()), "test": int(bad_te.sum()),
                              "before": len(xtc), "index": bad_tr.index[bad_tr]})
                xtcat, ytr, xtc = xtcat[keep_tr].copy(), select_rows_by_keep_mask(ytr, keep_tr), xtc[keep_tr].copy()
                xecat, yte, xec = xecat[keep_te].copy(), select_rows_by_keep_mask(yte, keep_te), xec[keep_te].copy()
            else:
                tell("rule_no_match", {"column": col, "rule": cfg["rule"]})
        lower, upper = xtc[col].quantile(0.01), xtc[col].quantile(0.99)
        outside = outlier_mask(xtc[col], lower, upper)
        if cfg["action"] == "clip":
            clip_cols.append(col)
            tell("clip", {"column": col, "lower": lower, "upper": upper, "count": int(outside.sum())})
        elif cfg["action"] == "remove":
            rows_to_remove |= set(xtc.index[outside])
            tell("remove", {"column": col, "lower": lower, "upper": upper, "count": int(outside.sum()),
                            "index": xtc.index[outside]})
        if cfg["yj"]:
            power_cols.append(col)
            s = xtc[col].clip(lower, upper) if col in clip_cols else xtc[col]
            try:
                after = skew_after_yeo_johnson(s)
            except Exception:
                after = float("nan")
            tell("yeo_johnson", {"column": col, "before": s.skew(), "after": after})
    if rows_to_remove:
        keep = pd.Series(~xtc.index.isin(rows_to_remove), index=xtc.index)
        xtc, xtcat, ytr = xtc[keep].copy(), xtcat[keep].copy(), select_rows_by_keep_mask(ytr, keep)
    xtc, xtcat, xec, xecat, ytr, yte = reset_row_indexes_for_alignment(xtc, xtcat, xec, xecat, ytr, yte)
    return {"x_train_con": xtc, "x_train_cat": xtcat, "y_train": ytr, "x_test_con": xec, "x_test_cat": xecat,
            "y_test": yte, "clip_cols": clip_cols, "power_cols": power_cols,
            "error_rows": removed_err, "outlier_rows": len(rows_to_remove)}


# =====================================================================================
#  STAGE 1 - LOAD THE DATA, REVIEW THE COLUMNS, CREATE NEW COLUMNS
# =====================================================================================

# ------------------------------------------------------------------------------------
# FUNCTION: load_csv_dataset
# PURPOSE : Reads the user's CSV file from disk into a table (pandas DataFrame).
# MAIN TASKS:
#   1. Open the CSV at `file_path` and split it into rows and columns.
# INPUT   : file_path (str) - path of the CSV file, e.g. "mental_health_score.csv"
# OUTPUT  : pd.DataFrame    - the raw, untouched table. The LAST column is the target.
# ------------------------------------------------------------------------------------
# >>> [load_csv_dataset] Load the CSV file into a table (the last column is the target)
@log_pipeline_step("Load the CSV file into a table (the last column is the target)")
def load_csv_dataset(file_path: str, keep_as_text_cols: Optional[List[str]] = None) -> pd.DataFrame:
    df = pd.read_csv(file_path)
    keep = [c for c in (keep_as_text_cols or []) if c in df.columns]
    if keep:      # in these columns, words like NA are real answers: only empty cells stay missing
        text = pd.read_csv(file_path, usecols=keep, keep_default_na=False, na_values=[""])
        for c in keep:
            df[c] = text[c]
    return df


# >>> [find_na_words_in_file] Finds words such as NA that pandas reads as missing
def find_na_words_in_file(file_path: str) -> pd.DataFrame:
    """Which cells hold words that pandas would silently turn into missing values (not logged: it only reads)."""
    raw = pd.read_csv(file_path, dtype=str, keep_default_na=False)
    rows = []
    for c in raw.columns:
        found = raw[c][raw[c].isin(DEFAULT_NA_WORDS)].value_counts()
        rows += [{"column": c, "word": w, "rows": int(n)} for w, n in found.items()]
    return pd.DataFrame(rows, columns=["column", "word", "rows"])

# ------------------------------------------------------------------------------------
# FUNCTION: print_dataset_overview
# PURPOSE : Prints the first part of the dataset summary: file name, size and target.
# MAIN TASKS:
#   1. Print the file name, number of rows and columns, and file size in MB.
#   2. Print which column is the target (always the last column).
#   3. Print the "Column Details" heading that the column review continues under.
# INPUT   : df (pd.DataFrame)  - the table to describe
#           file_path (str)    - the CSV path (used for the name and the size on disk)
# OUTPUT  : None (prints to the screen)
# ------------------------------------------------------------------------------------
# >>> [print_dataset_overview] Print file name, size, row/column counts and the target column
@log_pipeline_step("Print file name, size, row/column counts and the target column")
def print_dataset_overview(df: pd.DataFrame, file_path: str) -> None:
    print("Dataset Summary: ")
    print()
    print("FileName: ", file_path)
    print("Rows: ", df.shape[0])
    print("Columns: ", df.shape[1])
    size_bytes = os.path.getsize(file_path)
    print(f"Memory : {size_bytes / (1024 * 1024):.2f} MB")
    print()
    print("Target: ", df.columns[-1])
    print()
    print("-"*70)
    print()
    print("Column Details: ")
    print()


# FUNCTION: convert_column_to_dtype
# PURPOSE : Changes one column to float, integer or boolean. Used on the training
#           table and again on the test table, so both get the same change.
# INPUT   : df (pd.DataFrame), col (str), dtype_name (str: float/integer/boolean/bool)
# OUTPUT  : bool - False when the type name is unknown
# >>> [convert_column_to_dtype] Convert one column to float, integer or boolean
@log_pipeline_step("Convert one column to float, integer or boolean")
def convert_column_to_dtype(df: pd.DataFrame, col: str, dtype_name: str) -> bool:
    if dtype_name == 'float':
        df[col] = pd.to_numeric(df[col], errors='coerce')
    elif dtype_name == 'integer':
        df[col] = pd.to_numeric(df[col], errors='coerce')
        if df[col].notna().all():
            df[col] = df[col].astype(int)
        else:
            print("  Column has non-numeric values, kept as float.")
    elif dtype_name == 'boolean' or dtype_name == 'bool':
        before = df[col].notna().sum()
        df[col] = (df[col].astype(str).str.strip().str.lower().map({'true': True, 'false': False, '1': True, '0': False, 'yes': True, 'no': False}))
        if df[col].notna().sum() < before:
            print(f"  Warning: {before - df[col].notna().sum()} values in '{col}' became missing.")
    else:
        print("Invalid datatype")
        return False
    return True


# FUNCTION: convert_column_dtype_interactively
# PURPOSE : Lets the user change the type of one text column and writes the
#           change into the notebook (edit_recipe) for the test table.
# INPUT   : df (pd.DataFrame), col (str), edit_recipe (Dict[str, Any])
# OUTPUT  : bool - False when the user typed an unknown type
# >>> [convert_column_dtype_interactively] Ask the user whether to convert a text column to float/integer/boolean
@log_pipeline_step("Ask the user whether to convert a text column to float/integer/boolean")
def convert_column_dtype_interactively(df: pd.DataFrame, col: str, edit_recipe: Dict[str, Any]) -> bool:
    choice = input("Want to change the datatype of the column?(y/N): ").strip().lower()
    if choice == 'y':
        temp = input("To what datatype?(float, integer, boolean): ").strip().lower()
        if not convert_column_to_dtype(df, col, temp):
            return False
        edit_recipe["dtype_conversions"][col] = temp
    return True


# FUNCTION: cut_text_column_into_parts
# PURPOSE : Cuts every text value of one column into pieces at a delimiter,
#           e.g. "A-123" with delimiter "-" gives the pieces "A" and "123".
# MAIN TASKS:
#   1. Cut each value at the delimiter (plain text, not a pattern) into at most n_parts pieces;
#      the last piece keeps whatever is left over.
#   2. Always return exactly n_parts columns (missing pieces are empty).
#   3. Remove spaces around each piece and turn empty pieces into missing values.
# INPUT   : values (pd.Series), delimiter (str), n_parts (int)
# OUTPUT  : pd.DataFrame - one column per piece (labelled 0, 1, 2, ...)

# >>> [cut_text_column_from_right] Cut a text column into pieces from the left or the right at one or several delimiters
@log_pipeline_step("Cut a text column into pieces from the left or the right at one or several delimiters")
def cut_text_column_from_right(values: pd.Series, delimiter: Union[str, List[str]], n_parts: int,
                               from_right: bool = True) -> pd.DataFrame:
    # (the name is kept so nothing else has to change). from_right=True is the original behaviour:
    # piece 1 = the LAST part. from_right=False: piece 1 = the FIRST part. In both cases the last piece keeps the rest.
    # 1. One or several delimiters -> one pattern.
    #    A run of delimiters counts as ONE separator when several delimiters are given (", ")
    #    or when the only delimiters are spaces / tabs ("A   B").
    delimiters = [delimiter] if isinstance(delimiter, str) else [d for d in delimiter if d != ""]
    only_whitespace = bool(delimiters) and all(d.isspace() for d in delimiters)
    if from_right:
        delimiters = [d[::-1] for d in delimiters]          # the text is cut on its reversed form
    alternatives = "|".join(re.escape(d) for d in sorted(set(delimiters), key=len, reverse=True))
    pattern = f"(?:{alternatives})+" if (len(delimiters) > 1 or only_whitespace) else alternatives

    # 2. Cut each value at most n_parts - 1 times; the last piece keeps the rest, untouched
    def cut_one(v: Any) -> List[str]:
        if not isinstance(v, str):
            return []
        if only_whitespace:
            v = v.strip()                                   # no empty piece from spaces at the start or the end
        if from_right:
            return [piece[::-1] for piece in re.split(pattern, v[::-1], maxsplit=n_parts - 1)]
        return re.split(pattern, v, maxsplit=n_parts - 1)

    parts_series = values.astype("string").apply(cut_one)

    # 3. Expand into a DataFrame (missing pieces become empty) with exactly n_parts columns
    parts = pd.DataFrame(parts_series.tolist(), index=values.index)
    parts = parts.reindex(columns=range(n_parts)).astype("string")

    # 4. Strip whitespace and turn empty strings into missing values
    parts = parts.apply(lambda piece: piece.str.strip())
    return parts.mask((parts == "").fillna(False))

# >>> [extract_regex_groups] Extract the capture groups of a regular expression from a text column
@log_pipeline_step("Extract the capture groups of a regular expression from a text column")
def extract_regex_groups(values: pd.Series, pattern: str) -> pd.DataFrame:
    # one column per capture group (labelled 0, 1, 2, ...); rows that do not match stay empty
    parts = values.astype("string").str.extract(pattern, expand=True)
    parts.columns = range(parts.shape[1])
    parts = parts.apply(lambda piece: piece.str.strip())
    return parts.mask((parts == "").fillna(False))


# >>> [extract_column_with_regex] Replace a text column by new columns holding the parts matched by a regular expression
@log_pipeline_step("Replace a text column by new columns holding the parts matched by a regular expression")
def extract_column_with_regex(df: pd.DataFrame, col: str, pattern: str, new_names: List[str],
                              drop_original: bool, fill_value: Optional[str] = None) -> None:
    parts = extract_regex_groups(df[col], pattern)
    position = df.columns.get_loc(col) + 1
    for i, name in enumerate(new_names):
        piece = parts[i]
        if fill_value not in (None, ""):
            piece = piece.fillna(fill_value)
        df.insert(position + i, name, piece)
    if drop_original:
        df.drop(columns=[col], inplace=True)

# FUNCTION: split_column_into_parts
# PURPOSE : Replaces one text column by several new columns. Used on the training table
#           (when the user asks) and again on a separate test table, so both match.
# MAIN TASKS:
#   1. Cut the column into n_parts pieces.
#   2. Insert the pieces as new columns right after the original column, with the given names.
#   3. Drop the original column if requested.
# INPUT   : df (pd.DataFrame, changed in place), col (str), delimiter (str), n_parts (int),
#           new_names (List[str]), drop_original (bool)
# OUTPUT  : None
# >>> [split_column_into_parts] Replace a text column by several columns, one for each piece between the delimiters
@log_pipeline_step("Replace a text column by several columns, one for each piece between the delimiters")
def split_column_into_parts(
        df: pd.DataFrame, col: str, delimiter: Union[str, List[str]], n_parts: int,
        new_names: List[str], drop_original: bool, from_right: bool = True) -> None:
    parts = cut_text_column_from_right(df[col], delimiter, n_parts, from_right)
    position = df.columns.get_loc(col) + 1
    for i, name in enumerate(new_names):
        df.insert(position + i, name, parts[i])
    if drop_original:
        df.drop(columns=[col], inplace=True)


# FUNCTION: split_column_by_delimiter_interactively
# PURPOSE : Lets the user split one text column at a delimiter in the first stage, so every
#           later step works on the new columns.
# MAIN TASKS:
#   1. Ask whether to split; ask for the delimiter and the most new columns (default 5).
#   2. Show the first 5 rows next to their pieces; stop if the delimiter never appears.
#   3. Ask for confirmation and whether to keep the original column.
#   4. Create the columns and write the split into edit_recipe (repeated on the test table).
# INPUT   : df (pd.DataFrame, changed in place), col (str), edit_recipe (Dict[str, Any])
# OUTPUT  : Tuple[List[str], bool] - (names of the new columns, True if the original was removed)
# >>> [split_column_by_delimiter_interactively] Ask the user whether to split a text column into several columns at a delimiter
@log_pipeline_step("Ask the user whether to split a text column into several columns at a delimiter")
def split_column_by_delimiter_interactively(
        df: pd.DataFrame, col: str, edit_recipe: Dict[str, Any]) -> Tuple[List[str], bool]:
    if input("Want to split this column into several columns using a delimiter?(y/N): ").strip().lower() != 'y':
        return [], False

    typed = input("Delimiter = the text between the parts (type space or tab for those; e.g.  ,  /  -  ): ")
    delimiter = {"space": " ", "tab": "\t"}.get(typed.strip().lower(), typed)
    if delimiter == "":
        print("  No delimiter given, nothing was split.")
        return [], False

    raw_max = input("Most new columns to create [default 5]: ").strip()
    max_parts = int(raw_max) if raw_max.isdigit() and int(raw_max) >= 2 else 5

    parts = cut_text_column_from_right(df[col], delimiter, max_parts)
    parts = parts.loc[:, parts.notna().any()]            # drop pieces that are empty in every row
    n_parts = parts.shape[1]
    if n_parts < 2:
        print(f"  The delimiter {delimiter!r} does not appear in the values of '{col}', nothing was split.")
        return [], False

    shown = parts.copy()
    shown.columns = [f"piece {i + 1}" for i in range(n_parts)]
    print(pd.concat([df[col].rename("original"), shown], axis=1).head(5).to_string())
    if input(f"Create {n_parts} new columns from '{col}'? (Y/n): ").strip().lower() == "n":
        return [], False
    keep_original = input(f"Keep the original column '{col}' as well? (y/N): ").strip().lower() == "y"

    new_names: List[str] = []
    for i in range(n_parts):
        name, k = f"{col}_part{i + 1}", 2
        while name in df.columns or name in new_names:
            name, k = f"{col}_part{i + 1}_{k}", k + 1
        new_names.append(name)

    split_column_into_parts(df, col, delimiter, n_parts, new_names, drop_original=not keep_original)
    edit_recipe["splits"].append({"column": col, "delimiter": delimiter, "n_parts": n_parts,
                                  "new_columns": new_names, "drop_original": not keep_original})
    print(f"  New columns: {new_names}")
    return new_names, (not keep_original)

# FUNCTION: review_columns_interactively
# PURPOSE : Goes through every column: shows type/nulls/uniques and lets the user split,
#           convert or drop it. Every edit is written into edit_recipe.
# INPUT   : df (pd.DataFrame), edit_recipe (Dict[str, Any])
# OUTPUT  : pd.DataFrame - the table after the user's edits
# >>> [review_columns_interactively] Go through each column: offer splitting, show type/nulls/uniques, offer conversion and dropping
@log_pipeline_step("Go through each column: offer splitting, show type/nulls/uniques, offer conversion and dropping")
def review_columns_interactively(df: pd.DataFrame, edit_recipe: Dict[str, Any]) -> pd.DataFrame:
    columns_to_review = list(df.columns)
    position = 0
    while position < len(columns_to_review):
        col = columns_to_review[position]
        position += 1
        if col not in df.columns:
            continue
        
        print("Column name: ", col)
        print(df[col].head(5))
        print("Data type: ", df[col].dtype)
        if pd.api.types.is_string_dtype(df[col]) and col != df.columns[-1]:
            new_columns, original_removed = split_column_by_delimiter_interactively(df, col, edit_recipe)
            columns_to_review[position:position] = new_columns      # the new columns are reviewed next
            if original_removed:
                continue
        if pd.api.types.is_string_dtype(df[col]):
            if not convert_column_dtype_interactively(df, col, edit_recipe):
                continue
        print("Null count: ", df[col].isna().sum())
        print("Unique count: ", df[col].nunique())
        temp = input("Want to Drop this column?(y/N): ").strip().lower()
        if temp == 'y' and col != df.columns[-1]:
            df.drop(columns=[col], inplace=True)
            edit_recipe["dropped_columns"].append(col)
        elif temp == 'y':
            print("Cannot drop the target column.")
    return df


# ------------------------------------------------------------------------------------
# FUNCTION: preview_data_and_choose_execution_mode
# PURPOSE : Shows the first rows of the (reviewed) table and asks how thorough the
#           model comparison should be.
# MAIN TASKS:
#   1. Print the first 5 rows.
#   2. Explain the two modes: Standard (fewer folds / single split on big data) and
#      Exhaustive (5-fold for every model).
#   3. Ask the user to choose; "s" means Standard, anything else means Exhaustive.
# INPUT   : df (pd.DataFrame) - the table after column review
# OUTPUT  : bool - True for Standard mode, False for Exhaustive mode
# ------------------------------------------------------------------------------------
# >>> [preview_data_and_choose_execution_mode] Show a data preview and ask for Standard or Exhaustive execution mode
@log_pipeline_step("Show a data preview and ask for Standard or Exhaustive execution mode")
def preview_data_and_choose_execution_mode(df: pd.DataFrame) -> bool:
    print()
    print("-"*70)
    print()
    print("Data Preview: ")
    print(df.head(5))
    print()
    print("-"*70)
    print()
    print('Standard mode uses dynamic logic for k fold cross validation:("if N(no. of rows)<10,000-> uses 5-fold, if 10,000 <= N < 50,000 -> uses 3-fold, if N >= 50,000 -> splits the data in 80,20 ratio") and Exhaustive uses 5-fold for every model irrespective of the size of the dataset.')
    temp = input("Select Execution Mode(Standard[s]/Exhaustive[e]): ")
    param = False
    if temp.strip().lower() == "s":
        param = True
    return param


# ------------------------------------------------------------------------------------
# FUNCTION: summarize_dataset_and_choose_execution_mode
# PURPOSE : Runs the whole "get to know the dataset" step before any processing.
# MAIN TASKS:
#   1. Work on a copy so the original table is never changed.
#   2. Print the dataset overview (name, size, target).
#   3. Let the user review every column (convert type / drop).
#   4. Show a preview and ask for the execution mode.
# INPUT   : df (pd.DataFrame) - the raw table from the CSV
#           file_path (str)   - the CSV path (for the overview)
# OUTPUT  : Tuple[pd.DataFrame, bool] - (table after the user's edits,
#                                        True if Standard mode was chosen)
# ------------------------------------------------------------------------------------
# >>> [summarize_dataset_and_choose_execution_mode] Summarize the dataset, let the user fix/drop columns, choose execution mode
@log_pipeline_step("Summarize the dataset, let the user fix/drop columns, choose execution mode")
def summarize_dataset_and_choose_execution_mode(
        df: pd.DataFrame, file_path: str, edit_recipe: Dict[str, Any]) -> Tuple[pd.DataFrame, bool]:
    df = df.copy()
    print_dataset_overview(df, file_path)
    df = review_columns_interactively(df, edit_recipe)
    is_standard_mode = preview_data_and_choose_execution_mode(df)
    return df, is_standard_mode

def evaluate_formula(df: pd.DataFrame, formula: str) -> Tuple[Any, List[str]]:
    names = {str(c): c for c in df.columns}
    # longest first, so 'Manufacturing lead time' is matched before 'Lead time'
    plain = [re.escape(n) for n in sorted(names, key=len, reverse=True) if n.strip() and not n.isdigit()]
    pattern = r"(?P<text>'[^']*'|\"[^\"]*\")|`(?P<quoted>[^`]+)`"
    if plain:           # not part of a longer word, and not a function call such as log(x)
        pattern += r"|(?<![\w.])(?P<plain>" + "|".join(plain) + r")(?!\w)(?!\()"
    placeholders: Dict[str, str] = {}

    def swap(match: "re.Match") -> str:
        if match.group("text"):                  # leave text inside quotes alone
            return match.group("text")
        name = match.group("quoted") or match.group("plain")
        if name not in names:
            raise ValueError(f"There is no column named '{name}'.")
        return placeholders.setdefault(name, f"__col{len(placeholders)}__")

    safe = re.sub(pattern, swap, formula)
    table = pd.DataFrame({alias: df[names[name]] for name, alias in placeholders.items()}, index=df.index)
    try:
        ast.parse(safe, mode="eval")             # must be one expression, not an assignment
        result = table.eval(safe)
    except SyntaxError:
        raise ValueError("The formula is not valid. Check the operators, brackets and column names "
                         "(names are case-sensitive).")
    except Exception as error:
        message = str(error)
        for name, alias in placeholders.items():
            message = message.replace(alias, name)
        raise ValueError(message)
    return result, [names[name] for name in placeholders]
# ------------------------------------------------------------------------------------
# FUNCTION: create_new_columns_from_formulas_interactively
# PURPOSE : Lets the user build new columns from existing ones (feature engineering).
# MAIN TASKS:
#   1. Ask whether to create a new column; if not, return the table unchanged.
#   2. For each new column: ask for its name and a formula such as x*y*z.
#   3. Work out which existing columns the formula uses and insert the new column
#      just before the target.
#   4. After all formulas are entered, drop the columns that were used as sources
#      (the target column is never dropped) and print the first 10 rows.
# INPUT   : df (pd.DataFrame) - the table (the last column is the target)
# OUTPUT  : pd.DataFrame      - the table with the new columns added
# ------------------------------------------------------------------------------------
# >>> [create_new_columns_from_formulas_interactively] Optionally create new columns from user formulas (feature engineering)
@log_pipeline_step("Optionally create new columns from user formulas (feature engineering)")
def create_new_columns_from_formulas_interactively(df: pd.DataFrame, edit_recipe: Dict[str, Any]) -> pd.DataFrame:
    if input("Do you want to construct a new column from existing columns?(y/N): ").strip().lower() != 'y':
        return df

    target = df.columns[-1]
    all_sources = set()
    while True:
        new_column = input("Enter the name of the new column: ").strip()
        formula = input("Enter the formula for the new column(ex: x*y*z): ").strip()
        try:
            values, used = evaluate_formula(df, formula)
            df.insert(len(df.columns) - 1, new_column, values)
        except Exception as error:
            print(f"  Could not create the column: {error}")
        else:
            all_sources |= set(used)
            edit_recipe["new_columns"].append((new_column, formula))
        if input("Do you want to add another column?(y/N): ").strip().lower() != 'y':
            break

    sources_to_drop = [c for c in all_sources if c in df.columns and c != target]
    edit_recipe["formula_source_columns"] = sources_to_drop
    df = df.drop(columns=sources_to_drop)
    print("The updated data is: ")
    print(df.head(10))
    return df

# FUNCTION: ask_for_separate_test_file_path
# PURPOSE : Finds out whether the user has a separate CSV file for the test data.
# INPUT   : (none)
# OUTPUT  : Optional[str] - the test file path, or None when there is no test file
# >>> [ask_for_separate_test_file_path] Ask whether the user has a separate test CSV file and where it is
@log_pipeline_step("Ask whether the user has a separate test CSV file and where it is")
def ask_for_separate_test_file_path() -> Optional[str]:
    if input("Do you have a separate CSV file for the test data? (y/N): ").strip().lower() != "y":
        return None
    while True:
        path = input("Enter the path of the test CSV file: ").strip().strip('"')
        if os.path.isfile(path):
            return path
        print("  File not found. Try again.")


# FUNCTION: apply_train_edits_to_test_table
# PURPOSE : Repeats every edit made to the training table on the test table, so
#           both tables look the same before processing starts.
# MAIN TASKS:
#   1. Repeat the type conversions.   2. Drop the same columns.
#   3. Build the same formula columns, then drop the same source columns.
#   4. Stop with a clear error if a training column is missing from the test table.
#   5. Ignore extra test columns and put the columns in the training order.
# INPUT   : test_df (pd.DataFrame)       - raw test table (must contain the target)
#           train_df (pd.DataFrame)      - training table after all edits
#           edit_recipe (Dict[str, Any]) - the notebook of edits
# OUTPUT  : pd.DataFrame - the test table, ready for the same processing as train
# >>> [apply_train_edits_to_test_table] Repeat the training-table edits (type changes, dropped columns, new columns) on the test table
@log_pipeline_step("Repeat the training-table edits (type changes, dropped columns, new columns) on the test table")
def apply_train_edits_to_test_table(
        test_df: pd.DataFrame, train_df: pd.DataFrame, edit_recipe: Dict[str, Any]) -> pd.DataFrame:
    test_df = test_df.copy()
    target = train_df.columns[-1]

    for split in edit_recipe["splits"]:
        if split["column"] in test_df.columns:
            split_column_into_parts(test_df, split["column"], split["delimiter"], split["n_parts"],
                                    split["new_columns"], split["drop_original"], split.get("from_right", True))
    for rx in edit_recipe.get("regex_extractions", []):
        if rx["column"] in test_df.columns:
            extract_column_with_regex(test_df, rx["column"], rx["pattern"], rx["new_columns"],
                                      rx["drop_original"], rx.get("fill_value"))
    for col, dtype_name in edit_recipe["dtype_conversions"].items():
        if col in test_df.columns:
            convert_column_to_dtype(test_df, col, dtype_name)

    test_df = test_df.drop(columns=[c for c in edit_recipe["dropped_columns"] if c in test_df.columns])

    for new_column, formula in edit_recipe["new_columns"]:
        try:
            test_df.insert(len(test_df.columns) - 1, new_column, evaluate_formula(test_df, formula)[0])
        except Exception as error:
            raise ValueError(f"The test file cannot build the new column '{new_column}' "
                             f"with the formula '{formula}': {error}")

    test_df = test_df.drop(columns=[c for c in edit_recipe["formula_source_columns"]
                                    if c in test_df.columns and c != target])

    missing = [c for c in train_df.columns if c!=train_df.columns[-1] and c not in test_df.columns]
    if missing:
        raise ValueError(f"The test file is missing columns that the training data has: {missing}")
    extra = [c for c in test_df.columns if c!=train_df.columns[-1] and c not in train_df.columns]
    if extra:
        print(f"Ignoring test-file columns that the training data does not have: {extra}")
    return test_df[[c for c in train_df.columns if c in test_df.columns]]

# =====================================================================================
#  STAGE 2 - DECIDE: REGRESSION OR CLASSIFICATION?
# =====================================================================================

# ------------------------------------------------------------------------------------
# FUNCTION: detect_problem_type_from_target
# PURPOSE : Decides whether the task is regression (predict a number) or classification
#           (predict a category) by looking at the target column.
# MAIN TASKS:
#   1. Take the last column as the target and count its distinct values.
#   2. Text, category or True/False targets -> "classification".
#   3. Numbers with at most 15 distinct values (and under 30% of the rows) -> ask the
#      user whether to treat them as classes ("Y" = classification, "n" = regression).
#   4. Any other numeric target -> "regression".
# INPUT   : df (pd.DataFrame) - the table (the last column is the target)
# OUTPUT  : str - "classification" or "regression"
# ------------------------------------------------------------------------------------
# >>> [detect_problem_type_from_target] Decide regression vs classification from the target column
@log_pipeline_step("Decide regression vs classification from the target column")
def detect_problem_type_from_target(df: pd.DataFrame) -> str:
    target = df.columns[-1]
    y = df[target].dropna()
    task, ambiguous, n_unique = describe_target_type(y)
    if ambiguous:
        ans = input(f"Target '{target}' is numeric with only {n_unique} distinct values. "
                    "Treat it as classification? (Y/n): ").strip().lower()
        return "regression" if ans == "n" else "classification"
    return task


# =====================================================================================
#  STAGE 3 - PREPARE THE DATA FOR MODELLING
#  3a cleaning  ->  3b split train/test  ->  3c outliers & skew  ->  3d encode categories
#  ->  3e scale & impute
# =====================================================================================

# -------------------------------------------------------------------------------------
#  3a. CLEANING (small steps used by clean_dataset_and_split_features_target)
# -------------------------------------------------------------------------------------

# ------------------------------------------------------------------------------------
# FUNCTION: drop_rows_with_missing_target
# PURPOSE : A row without a target value cannot teach or test a model, so remove it.
# MAIN TASKS:
#   1. Delete every row whose target column is empty.
# INPUT   : df (pd.DataFrame)  - the table
#           target_col (str)   - name of the target column
# OUTPUT  : pd.DataFrame       - the table without rows that have no target
# ------------------------------------------------------------------------------------
# >>> [drop_rows_with_missing_target] Remove rows whose target value is missing
@log_pipeline_step("Remove rows whose target value is missing")
def drop_rows_with_missing_target(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    return df.dropna(subset=[target_col])


# ------------------------------------------------------------------------------------
# FUNCTION: find_index_like_and_mostly_null_columns
# PURPOSE : Finds columns that carry no useful signal: row-number columns and columns
#           that are mostly empty. (Learned on the TRAIN table only.)
# MAIN TASKS:
#   1. Index column: integer, all values unique and strictly increasing or decreasing.
#   2. Mostly-empty column: more than 40% missing values.
# INPUT   : df (pd.DataFrame)  - the training table
#           target_col (str)   - target column (never listed)
# OUTPUT  : List[str]          - names of the columns to drop
# ------------------------------------------------------------------------------------
# >>> [find_index_like_and_mostly_null_columns] Find row-number (index) columns and columns with more than 40% missing values
@log_pipeline_step("Find row-number (index) columns and columns with more than 40% missing values")
def find_index_like_and_mostly_null_columns(df: pd.DataFrame, target_col: str) -> List[str]:
    feats = [c for c in get_column_names(df) if c != target_col]

    # index column: integer + all unique + increasing/decreasing (float features are kept)
    columns_to_delete = [
        c for c in feats
        if pd.api.types.is_integer_dtype(df[c])
        and df[c].nunique() == count_rows(df)
        and (df[c].is_monotonic_increasing or df[c].is_monotonic_decreasing)
    ]

    # columns with more than 40% nulls
    null_col = [c for c in feats if df[c].isnull().mean() > MISSING_COLUMN_LIMIT]

    return columns_to_delete + null_col


# ------------------------------------------------------------------------------------
# FUNCTION: drop_columns_if_present
# PURPOSE : Removes the listed columns, ignoring names that are not in the table.
# MAIN TASKS:
#   1. Keep only the names that exist in the table.
#   2. Drop those columns.
# INPUT   : df (pd.DataFrame)          - the table
#           columns_to_drop (List[str]) - names to remove
# OUTPUT  : pd.DataFrame               - the table without those columns
# ------------------------------------------------------------------------------------
# >>> [drop_columns_if_present] Drop the listed columns (names not in the table are ignored)
@log_pipeline_step("Drop the listed columns (names not in the table are ignored)")
def drop_columns_if_present(df: pd.DataFrame, columns_to_drop: List[str]) -> pd.DataFrame:
    return df.drop(columns=[c for c in columns_to_drop if c in df.columns])


# ------------------------------------------------------------------------------------
# FUNCTION: find_duplicate_columns
# PURPOSE : Finds columns that hold exactly the same values as an earlier column.
#           (Learned on the TRAIN table only and reused on test.)
# MAIN TASKS:
#   1. Compare columns pairwise; keep the first copy, list the later copies.
#   2. Never list the target column.
# INPUT   : df (pd.DataFrame)  - the training table
#           target_col (str)   - target column (never listed)
# OUTPUT  : List[str]          - names of the duplicate columns
# ------------------------------------------------------------------------------------
# >>> [find_duplicate_columns] Find columns that are exact copies of another column
@log_pipeline_step("Find columns that are exact copies of another column")
def find_duplicate_columns(df: pd.DataFrame, target_col: str) -> List[str]:
    return [c for c in df.columns[df.T.duplicated()] if c != target_col]


# ------------------------------------------------------------------------------------
# FUNCTION: remove_rows_with_over_30_percent_missing
# PURPOSE : Removes rows that are mostly empty (not worth repairing).
# MAIN TASKS:
#   1. Keep only rows where at most 30% of the columns are missing.
# INPUT   : df (pd.DataFrame) - the training table
# OUTPUT  : pd.DataFrame      - the table without those rows
# ------------------------------------------------------------------------------------
# >>> [remove_rows_with_over_30_percent_missing] Remove rows where more than 30% of the columns are missing
@log_pipeline_step("Remove rows where more than 30% of the columns are missing")
def remove_rows_with_over_30_percent_missing(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.isna().mean(axis=1) <= 0.3].copy()


# ------------------------------------------------------------------------------------
# FUNCTION: remove_rows_with_any_missing_if_under_5_percent
# PURPOSE : If only a few rows have any missing value, deleting them is simpler and
#           safer than guessing the values.
# MAIN TASKS:
#   1. Measure the share of rows with at least one missing value.
#   2. If that share is under 5%, delete those rows; otherwise keep them (they are
#      filled in later by the imputer).
# INPUT   : df (pd.DataFrame) - the training table
# OUTPUT  : pd.DataFrame      - the table, possibly without rows that had gaps
# ------------------------------------------------------------------------------------
# >>> [remove_rows_with_any_missing_if_under_5_percent] Delete rows with any missing value when they are fewer than 5% of all rows
@log_pipeline_step("Delete rows with any missing value when they are fewer than 5% of all rows")
def remove_rows_with_any_missing_if_under_5_percent(df: pd.DataFrame) -> pd.DataFrame:
    if df.isna().any(axis=1).mean() < 0.05:
        df = df.dropna()
    return df


# ------------------------------------------------------------------------------------
# FUNCTION: handle_rare_classes_in_classification_target
# PURPOSE : Classes with very few rows cannot be split into train/test or
#           cross-validated, so they are removed or the user decides.
# MAIN TASKS:
#   1. Count the rows of every class.
#   2. Classes with fewer than MIN_CLASS_ROWS rows are removed automatically.
#   3. Classes with fewer than RARE_CLASS_WARN rows: show them and let the user choose
#      to keep them (default) or drop those rows.
#   4. Stop with an error if fewer than 2 classes remain.
# INPUT   : df (pd.DataFrame)  - the training table
#           target_col (str)   - name of the class column
# OUTPUT  : pd.DataFrame       - the table after removing rare classes
# ------------------------------------------------------------------------------------
# >>> [handle_rare_classes_in_classification_target] Remove or keep classes that have too few rows (classification only)
@log_pipeline_step("Remove or keep classes that have too few rows (classification only)")
def handle_rare_classes_in_classification_target(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    y = df[target_col]
    counts = y.value_counts()

    # hard floor: a class with < 3 rows cannot be split into train/test and cross-validated
    tiny = counts[counts < MIN_CLASS_ROWS].index
    if len(tiny) > 0:
        print(f"Removing classes with fewer than {MIN_CLASS_ROWS} rows (cannot be split): {counts[tiny].to_dict()}")
        df = df[~df[target_col].isin(tiny)].copy()
        counts = df[target_col].value_counts()

    # small but workable classes: the user decides
    rare = counts[counts < RARE_CLASS_WARN].index
    if len(rare) > 0:
        print(f"Small classes (under {RARE_CLASS_WARN} rows): {counts[rare].to_dict()}")
        print("Keeping them means fewer CV folds and unstable per-class scores. "
              "Dropping them means the model can never predict them.")
        choice = input("[k]eep them / [d]rop those rows (default k): ").strip().lower()
        if choice == "d":
            df = remove_rare_classes(df, target_col, drop_small=True)

    if df[target_col].nunique() < 2:
        raise ValueError("Pipeline Halted: need at least 2 classes after cleaning.")
    return df


# ------------------------------------------------------------------------------------
# FUNCTION: expand_datetime_columns_into_parts
# PURPOSE : Models cannot read dates, so every date/time column is replaced by numbers.
# MAIN TASKS:
#   1. For each datetime column create year, month, day, hour, minute, second columns.
#   2. Drop the original datetime column.
# INPUT   : df (pd.DataFrame) - the table
# OUTPUT  : pd.DataFrame      - the table with numeric date parts instead of dates
# ------------------------------------------------------------------------------------
# >>> [expand_datetime_columns_into_parts] Replace each date/time column by year, month, day, hour, minute, second columns
@log_pipeline_step("Replace each date/time column by year, month, day, hour, minute, second columns")
def expand_datetime_columns_into_parts(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.select_dtypes(include=["datetime", "datetimetz"]).columns:
        for part in ["year", "month", "day", "hour", "minute", "second"]:
            df[f"{col}_{part}"] = getattr(df[col].dt, part)
        df = df.drop(columns=col)
    return df


# ------------------------------------------------------------------------------------
# FUNCTION: find_constant_columns
# PURPOSE : A column with a single value cannot help predict anything.
# MAIN TASKS:
#   1. List the feature columns that have at most one distinct value.
# INPUT   : df (pd.DataFrame)  - the training table
#           target_col (str)   - target column (never listed)
# OUTPUT  : List[str]          - names of the constant columns
# ------------------------------------------------------------------------------------
# >>> [find_constant_columns] Find columns that contain only one value
@log_pipeline_step("Find columns that contain only one value")
def find_constant_columns(df: pd.DataFrame, target_col: str) -> List[str]:
    feats = [c for c in get_column_names(df) if c != target_col]
    return [c for c in feats if df[c].nunique() <= 1]


# ------------------------------------------------------------------------------------
# FUNCTION: remove_duplicate_rows
# PURPOSE : Identical rows would be counted twice and can leak between train and test.
# MAIN TASKS:
#   1. Keep the first copy of every identical row and delete the rest.
# INPUT   : df (pd.DataFrame) - the table
# OUTPUT  : pd.DataFrame      - the table without repeated rows
# ------------------------------------------------------------------------------------
# >>> [remove_duplicate_rows] Remove rows that are exact duplicates
@log_pipeline_step("Remove rows that are exact duplicates")
def remove_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates()


# ------------------------------------------------------------------------------------
# FUNCTION: ensure_dataset_has_enough_rows
# PURPOSE : Stops the pipeline when there is too little data to learn from.
# MAIN TASKS:
#   1. Raise an error when fewer than 30 clean rows remain.
# INPUT   : df (pd.DataFrame) - the cleaned training table
# OUTPUT  : None (raises ValueError when the table is too small)
# ------------------------------------------------------------------------------------
# >>> [ensure_dataset_has_enough_rows] Stop with an error if fewer than 30 clean rows remain
@log_pipeline_step("Stop with an error if fewer than 30 clean rows remain")
def ensure_dataset_has_enough_rows(df: pd.DataFrame) -> None:
    if count_rows(df) < 30:
        raise ValueError("Pipeline Halted: Dataset is too small (less than 30 clean rows).")


# ------------------------------------------------------------------------------------
# FUNCTION: split_features_and_target
# PURPOSE : Separates the inputs (features) from the answer (target).
# MAIN TASKS:
#   1. Renumber the rows 0, 1, 2, ...
#   2. Take the target column as y and all other columns as x.
# INPUT   : df (pd.DataFrame)  - the cleaned table
#           target_col (str)   - name of the target column
# OUTPUT  : Tuple[pd.DataFrame, pd.Series] - (features x, target y)
# ------------------------------------------------------------------------------------
# >>> [split_features_and_target] Separate the feature columns (x) from the target column (y)
@log_pipeline_step("Separate the feature columns (x) from the target column (y)")
def split_features_and_target(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    df = df.reset_index(drop=True)
    y = df[target_col]
    x = df.drop(columns=[target_col])
    return x, y


# ------------------------------------------------------------------------------------
# FUNCTION: clean_dataset_and_split_features_target
# PURPOSE : The complete cleaning step. It is run on the TRAIN table (it learns which
#           columns to drop) and, with `drop_cols` given, on a separate TEST table
#           (it re-uses the same columns to drop).
# MAIN TASKS:
#   1. Remove rows without a target.
#   2. (train) Find row-number and mostly-empty columns; drop them.
#   3. (train) Find duplicate columns; drop them.
#   4. (train) Remove rows that are mostly empty, and rows with any gap if they are
#      fewer than 5%.
#   5. (train, classification) Deal with classes that have too few rows.
#   6. Turn date/time columns into numeric parts.
#   7. (train) Find single-value columns; drop every column on the drop list.
#   8. Remove duplicate rows.
#   9. (train) Stop if fewer than 30 rows remain.
#  10. Separate features x from the target y.
# INPUT   : df (pd.DataFrame)                - raw table (last column = target)
#           drop_cols (Optional[List[str]])  - None for the train table; for a test
#                                              table, the list learned on train
#           task (str)                       - "regression" or "classification"
# OUTPUT  : Tuple[pd.DataFrame, pd.Series, List[str]] - (x, y, columns dropped)
# ------------------------------------------------------------------------------------
# >>> [clean_dataset_and_split_features_target] Clean the table (drop useless columns/rows) and split it into features x and target y
@log_pipeline_step("Clean the table (drop useless columns/rows) and split it into features x and target y")
def clean_dataset_and_split_features_target(
        df: pd.DataFrame,
        drop_cols: Optional[List[str]] = None,
        task: str = "regression",
        keep_all_rows: bool = False) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    df = df.copy()

    # parameters
    target_col = df.columns[-1]
    is_train = drop_cols is None

    # deleting the rows having null value in the target column
    df = drop_rows_with_missing_target(df, target_col)

    # columns to drop, learned on TRAIN only and reused for test
    if is_train:
        drop_cols = find_index_like_and_mostly_null_columns(df, target_col)

    df = drop_columns_if_present(df, drop_cols)

    # Duplicate columns: learned on TRAIN only, reused on test via drop_cols
    if is_train:
        dup_cols = find_duplicate_columns(df, target_col)
        drop_cols = drop_cols + dup_cols
        df = df.drop(columns=dup_cols)

    if is_train:
        df = remove_rows_with_over_30_percent_missing(df)
        df = remove_rows_with_any_missing_if_under_5_percent(df)
        if task == "classification":
            df = handle_rare_classes_in_classification_target(df, target_col)

    df = expand_datetime_columns_into_parts(df)

    # deleting those columns having only one unique value (learned on train, reused for test)
    if is_train:
        drop_cols = drop_cols + find_constant_columns(df, target_col)

    df = drop_columns_if_present(df, drop_cols)

    if not keep_all_rows:
        df = remove_duplicate_rows(df)

    # check if dataset is too small
    if is_train:
        ensure_dataset_has_enough_rows(df)

    x, y = split_features_and_target(df, target_col)

    return x, y, drop_cols


# -------------------------------------------------------------------------------------
#  3b. SPLIT INTO TRAIN AND TEST, ENCODE THE CLASS LABELS
# -------------------------------------------------------------------------------------

# ------------------------------------------------------------------------------------
# FUNCTION: separate_continuous_and_categorical_columns
# PURPOSE : Decides which feature columns are numbers on a scale (continuous) and which
#           are categories, because they are processed differently.
# MAIN TASKS:
#   1. Categorical: text, True/False, columns with 2 or fewer distinct values, and
#      whole-number columns with at most 15 distinct values.
#   2. Continuous: every other numeric column.
#   3. Print both lists.
# INPUT   : x (pd.DataFrame)                 - the feature table
#           threshold (int)                  - most distinct whole numbers still counted
#                                              as categories (default 15)
# OUTPUT  : Tuple[List[str], List[str]]      - (continuous columns, categorical columns)
# ------------------------------------------------------------------------------------
def can_be_continuous(values: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)


@log_pipeline_step("Apply the column types confirmed by the user")
def set_column_types(x: pd.DataFrame, continuous_wanted: List[str]) -> Tuple[List[str], List[str]]:
    wrong = [c for c in continuous_wanted if c not in x.columns or not can_be_continuous(x[c])]
    if wrong:
        raise ValueError(f"These columns cannot be continuous: {wrong}")
    continuous = [c for c in x.columns if c in continuous_wanted]
    categorical = [c for c in x.columns if c not in continuous_wanted]
    return continuous, categorical


def ask_to_confirm_column_types(x: pd.DataFrame, continuous: List[str]) -> Tuple[List[str], List[str]]:
    while True:
        print(f"\nContinuous columns : {continuous}")
        print(f"Categorical columns: {[c for c in x.columns if c not in continuous]}")
        typed = input("Columns to SWITCH to the other type (comma separated, Enter = all correct): ").strip()
        if not typed:
            return set_column_types(x, continuous)
        names = [n.strip() for n in typed.split(",") if n.strip()]
        unknown = [n for n in names if n not in x.columns]
        blocked = [n for n in names if n in x.columns and not can_be_continuous(x[n])]
        if unknown or blocked:
            print(f"  Not found: {unknown}. Text or True/False columns stay categorical: {blocked}")
            continue
        continuous = [c for c in x.columns if (c in continuous) != (c in names)]
# >>> [separate_continuous_and_categorical_columns] Sort feature columns into continuous (numeric) and categorical
@log_pipeline_step("Sort feature columns into continuous (numeric) and categorical")
def separate_continuous_and_categorical_columns(x: pd.DataFrame, threshold: int = 15) -> Tuple[List[str], List[str]]:
    categorical_cols = []
    continuous_cols = []

    for col in x.columns:
        s = x[col]
        if (not pd.api.types.is_numeric_dtype(s)
                or pd.api.types.is_bool_dtype(s)
                or s.nunique() <= 2
                or (pd.api.types.is_integer_dtype(s) and s.nunique() <= threshold)):
            categorical_cols.append(col)
        else:
            continuous_cols.append(col)

    print("continuous:", continuous_cols)
    print("categorical:", categorical_cols)
    return continuous_cols, categorical_cols


# ------------------------------------------------------------------------------------
# FUNCTION: split_into_train_and_test_sets
# PURPOSE : Creates the training data (used to learn) and the test data (kept hidden
#           until the final exam).
# MAIN TASKS:
#   1. If the user supplied a separate test table: clean it with the SAME drop list as
#      train, check that it has every training column, and put the columns in the same
#      order.
#   2. Otherwise: random 80% / 20% split (same random seed every run). For
#      classification the split keeps the class proportions equal (stratified).
# INPUT   : x (pd.DataFrame)                    - cleaned training features
#           y (pd.Series)                       - cleaned training target
#           drop_cols (List[str])               - columns dropped on the train table
#           separate_test_df (Optional[pd.DataFrame]) - raw test table, or None
#           task (str)                          - "regression" or "classification"
# OUTPUT  : Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
#           (x_train, x_test, y_train, y_test)
# ------------------------------------------------------------------------------------
# >>> [split_into_train_and_test_sets] Split the data into a training set and a hidden test set (80/20 or a separate test file)
@log_pipeline_step("Clean the test set to match the training set")
def prepare_test_set(
        x: pd.DataFrame,
        y: pd.Series,
        drop_cols: List[str],
        separate_test_df: pd.DataFrame,
        task: str,
        test_has_target: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    
    x_test, y_test, _ = clean_dataset_and_split_features_target(
        separate_test_df, drop_cols, task=task, keep_all_rows=not test_has_target
    )
    missing = set(x.columns) - set(x_test.columns)
    if missing:
        raise ValueError(f"Test data is missing columns used in training: {sorted(missing)}")
    
    x_test = x_test[x.columns]
    return x, x_test, y, y_test



# ------------------------------------------------------------------------------------
# FUNCTION: encode_classification_target_labels
# PURPOSE : Turns class names (for example "Low", "High") into the numbers 0, 1, 2, ...
#           that models and metrics need. The numbering is learned from TRAIN only.
# MAIN TASKS:
#   1. Learn the class -> number mapping from the training labels.
#   2. If a separate test file was used: drop test rows whose class never appears in
#      training (and say how many).
#   3. Replace the labels of train and test by their numbers.
# INPUT   : x_test (pd.DataFrame)         - test features (rows may be dropped)
#           y_train (pd.Series)           - training class names
#           y_test (pd.Series)            - test class names
#           has_separate_test_file (bool) - True when the user supplied a test file
# OUTPUT  : Tuple[pd.DataFrame, pd.Series, pd.Series, LabelEncoder]
#           (x_test, y_train as numbers, y_test as numbers, the fitted label encoder)
# ------------------------------------------------------------------------------------
# >>> [encode_classification_target_labels] Convert class names in the target into numbers 0..k-1 (learned on train only)
@log_pipeline_step("Convert class names in the target into numbers 0..k-1 (learned on train only)")
def encode_classification_target_labels(
        x_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        has_separate_test_file: bool) -> Tuple[pd.DataFrame, pd.Series, pd.Series, LabelEncoder]:
    label_encoder = LabelEncoder().fit(y_train)
    if has_separate_test_file:
        known = y_test.isin(label_encoder.classes_)
        if (~known).any():
            print(f"Dropping {(~known).sum()} test rows whose class never appears in training.")
        x_test, y_test = x_test[known], y_test[known]
    y_train = pd.Series(label_encoder.transform(y_train), index=y_train.index, name=y_train.name)
    y_test = pd.Series(label_encoder.transform(y_test), index=y_test.index, name=y_test.name)
    return x_test, y_train, y_test, label_encoder


# -------------------------------------------------------------------------------------
#  3c. OUTLIERS AND SKEWNESS (continuous columns only)
# -------------------------------------------------------------------------------------

# ------------------------------------------------------------------------------------
# FUNCTION: plot_histogram_and_boxplot_with_percentile_bounds
# PURPOSE : Draws one column so the user can SEE its outliers and skew.
# MAIN TASKS:
#   1. Compute the 1st and 99th percentile (the "red lines") and the skewness.
#   2. Draw a histogram with the red lines and the skew value written inside.
#   3. Draw a box plot next to it.
# INPUT   : values (pd.Series) - the column to draw (training values)
#           column_name (str)  - name shown in the plot titles
#           note (str)         - text added to the titles, e.g. " (after clipping)"
# OUTPUT  : Tuple[float, float] - (lower red line, upper red line)
# ------------------------------------------------------------------------------------
# >>> [plot_histogram_and_boxplot_with_percentile_bounds] Plot a histogram and box plot of one column with its 1%/99% red lines and skewness
@log_pipeline_step("Plot a histogram and box plot of one column with its 1%/99% red lines and skewness")
def plot_histogram_and_boxplot_with_percentile_bounds(
        values: pd.Series, column_name: str, note: str = "") -> Tuple[float, float]:
    s = values
    lower = s.quantile(0.01)
    upper = s.quantile(0.99)
    skew = s.skew()

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].hist(s.dropna(), bins=40, edgecolor="black")
    ax[0].axvline(lower, color="red", ls="--", label=f"lower {lower:.2f}")
    ax[0].axvline(upper, color="red", ls="--", label=f"upper {upper:.2f}")
    ax[0].set_title(f"{column_name}: histogram{note}")
    ax[0].legend(loc="upper left")

    # skewness score inside the histogram, top-right corner
    ax[0].text(
        0.97, 0.95, f"skew = {skew:.2f}",
        transform=ax[0].transAxes,
        ha="right", va="top", fontsize=11,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    try:
        ax[1].boxplot(s.dropna(), orientation="horizontal")
    except TypeError:  # older matplotlib
        ax[1].boxplot(s.dropna(), vert=False)
    ax[1].set_title(f"{column_name}: box plot{note}")
    plt.tight_layout()
    plt.show()
    return lower, upper


# ------------------------------------------------------------------------------------
# FUNCTION: select_rows_by_keep_mask
# PURPOSE : Keeps the rows marked True in a mask, for a target that may be a pandas
#           Series or a numpy array.
# MAIN TASKS:
#   1. Series -> filter with the mask; array -> filter with the mask as numpy values.
# INPUT   : target (Union[pd.Series, np.ndarray]) - the target values
#           keep_mask (pd.Series)                 - True for rows to keep
# OUTPUT  : Union[pd.Series, np.ndarray]          - the kept target values
# ------------------------------------------------------------------------------------
# >>> [select_rows_by_keep_mask] Keep only the target values of the rows marked True in a mask
@log_pipeline_step("Keep only the target values of the rows marked True in a mask")
def select_rows_by_keep_mask(target: Union[pd.Series, np.ndarray], keep_mask: pd.Series) -> Union[pd.Series, np.ndarray]:
    return target[keep_mask] if isinstance(target, pd.Series) else target[keep_mask.to_numpy()]


# ------------------------------------------------------------------------------------
# FUNCTION: rows_matching_condition
# PURPOSE : Marks the rows whose value satisfies one comparison such as "< 0".
# MAIN TASKS:
#   1. Apply the operator (<, >, <=, >=, ==) between the column and the number.
#      Missing values never match (so they are kept).
# INPUT   : values (pd.Series)  - the column
#           operator (str)      - one of "<", ">", "<=", ">=", "=="
#           threshold_value (float) - the number to compare with
# OUTPUT  : pd.Series           - True for rows that match
# ------------------------------------------------------------------------------------
# >>> [rows_matching_condition] Mark the rows whose value satisfies a comparison like '< 0'
@log_pipeline_step("Mark the rows whose value satisfies a comparison like '< 0'")
def rows_matching_condition(values: pd.Series, operator: str, threshold_value: float) -> pd.Series:
    s, op, v = values, operator, threshold_value
    return (s < v if op == "<" else s > v if op == ">"
            else s <= v if op == "<=" else s >= v if op == ">=" else s == v)


# ------------------------------------------------------------------------------------
# FUNCTION: parse_removal_conditions
# PURPOSE : Reads the user's text such as "<0, >100" into a list of comparisons.
# MAIN TASKS:
#   1. Split the text at commas (and the word "or").
#   2. Read each piece as an operator followed by a number.
#   3. Report whether the whole text was understood.
# INPUT   : text (str) - e.g. "<0, >100"; a comma means OR
# OUTPUT  : Tuple[List[Tuple[str, float]], bool] - (list of (operator, number), True if
#           every piece was understood)
# ------------------------------------------------------------------------------------
# >>> [parse_removal_conditions] Read the user's text like '<0, >100' into a list of (operator, number) conditions
@log_pipeline_step("Read the user's text like '<0, >100' into a list of (operator, number) conditions")
def parse_removal_conditions(text: str) -> Tuple[List[Tuple[str, float]], bool]:
    conditions, valid = [], bool(text)
    for token in text.replace(" or ", ",").split(","):
        token = token.strip()
        if not token:
            continue
        for op in ("<=", ">=", "==", "<", ">"):
            if token.startswith(op):
                try:
                    conditions.append((op, float(token[len(op):])))
                except ValueError:
                    valid = False
                break
        else:
            valid = False
    return conditions, valid


# ------------------------------------------------------------------------------------
# FUNCTION: remove_out_of_range_rows_interactively
# PURPOSE : Lets the user delete rows with impossible values (for example age < 0).
# MAIN TASKS:
#   1. Ask whether to remove error / out-of-range values in this column.
#   2. Read the user's conditions (e.g. "<0, >100").
#   3. Count the matching train and test rows and show the numbers.
#   4. After confirmation delete them from every train/test table and from the target,
#      then redraw the column and recompute the red lines.
# INPUT   : col (str)                   - the column being checked
#           x_train_con, x_test_con (pd.DataFrame) - continuous columns, train / test
#           x_train_cat, x_test_cat (pd.DataFrame) - categorical columns, train / test
#           y_train, y_test (pd.Series)  - targets, train / test
#           lower, upper (float)         - current red lines of the column
# OUTPUT  : Tuple of 8 - (x_train_con, x_train_cat, y_train, x_test_con, x_test_cat,
#                         y_test, lower, upper), after any removal
# ------------------------------------------------------------------------------------
# >>> [remove_out_of_range_rows_interactively] Optionally delete rows with error / out-of-range values in one column (train and test)
@log_pipeline_step("Optionally delete rows with error / out-of-range values in one column (train and test)")
def remove_out_of_range_rows_interactively(
        col: str,
        x_train_con: pd.DataFrame, x_train_cat: pd.DataFrame, y_train: pd.Series,
        x_test_con: pd.DataFrame, x_test_cat: pd.DataFrame, y_test: pd.Series,
        lower: float, upper: float,
        keep_all_test_rows: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series,
                                                   pd.DataFrame, pd.DataFrame, pd.Series, float, float]:
    # 1) rows with error / out-of-range values
    if input(f"Remove rows with error / out-of-range values in '{col}'? [y/N]: ").strip().lower() in ("y", "yes"):
        text = input("  Values to REMOVE using <, >, <=, >=, == (e.g. '<0, >100', comma = OR): ").strip()

        conditions, valid = parse_removal_conditions(text)

        if not valid or not conditions:
            print("  could not read the condition, skipping this step.")
        else:
            bad_train = rows_matching_any_condition(x_train_con[col], conditions)
            bad_test = rows_matching_any_condition(x_test_con[col], conditions)

            print(f"  matches {bad_train.sum()} of {len(bad_train)} train rows "
                  f"({100 * bad_train.mean():.2f}%) and {bad_test.sum()} of {len(bad_test)} test rows")

            if bad_train.sum() + bad_test.sum() == 0:
                print("  nothing matches, no rows removed.")
            elif input("  Apply this removal? [y/N]: ").strip().lower() in ("y", "yes"):
                keep_tr, keep_te = ~bad_train, ~bad_test
                if keep_all_test_rows:                  # their predictions are needed, so no test row is removed
                    keep_te = pd.Series(True, index=bad_test.index)
                    print("  (test rows are kept: the test file has no answers and every row needs a prediction)")
                x_train_cat = x_train_cat[keep_tr].copy()
                y_train = select_rows_by_keep_mask(y_train, keep_tr)
                x_train_con = x_train_con[keep_tr].copy()
                x_test_cat = x_test_cat[keep_te].copy()
                y_test = select_rows_by_keep_mask(y_test, keep_te)
                x_test_con = x_test_con[keep_te].copy()
                lower, upper = plot_histogram_and_boxplot_with_percentile_bounds(
                    x_train_con[col], col, " (after removing error rows)")
    return x_train_con, x_train_cat, y_train, x_test_con, x_test_cat, y_test, lower, upper


# ------------------------------------------------------------------------------------
# FUNCTION: handle_outliers_and_skewness_interactively
# PURPOSE : For every continuous column, shows it and lets the user clean its outliers
#           and reduce its skew.
# MAIN TASKS:
#   For each continuous column: draw it, then ask the three questions one after another:
#     1. remove error / out-of-range rows (done right away),
#     2. clip / remove outlier rows / no change,
#     3. apply Yeo-Johnson or not.
#   Clipping and Yeo-Johnson are only RECORDED (they are fitted later inside the pipeline,
#   per fold); outlier-row removals are collected and applied once at the end.
# INPUT   : x_train_con, x_test_con (pd.DataFrame) - continuous columns, train / test
#           x_train_cat, x_test_cat (pd.DataFrame) - categorical columns, train / test
#           y_train, y_test (pd.Series)            - targets, train / test
#           continuous_cols (List[str])            - which columns to go through
# OUTPUT  : Tuple of 8 - (x_train_con, x_train_cat, y_train, x_test_con, x_test_cat,
#           y_test, clip_cols, power_cols)
# ------------------------------------------------------------------------------------
# >>> [handle_outliers_and_skewness_interactively] Go through every continuous column: remove errors, then choose clipping / row removal / skew reduction
@log_pipeline_step("Go through every continuous column: remove errors, then choose clipping / row removal / skew reduction")
def handle_outliers_and_skewness_interactively(
        x_train_con: pd.DataFrame, x_train_cat: pd.DataFrame, y_train: pd.Series,
        x_test_con: pd.DataFrame, x_test_cat: pd.DataFrame, y_test: pd.Series,
        continuous_cols: List[str],
        keep_all_test_rows: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series,
                                                   pd.DataFrame, pd.DataFrame, pd.Series,
                                                   List[str], List[str]]:
    clip_cols: List[str] = []
    power_cols: List[str] = []
    rows_to_remove: set = set()          # index labels of the training rows to remove (applied once, at the end)

    for col in continuous_cols:
        print("=" * 70)
        lower, upper = plot_histogram_and_boxplot_with_percentile_bounds(x_train_con[col], col, " (original)")

        # 1) error / out-of-range rows (rule-based, so they are removed right away)
        (x_train_con, x_train_cat, y_train, x_test_con, x_test_cat, y_test,
         lower, upper) = remove_out_of_range_rows_interactively(
            col, x_train_con, x_train_cat, y_train, x_test_con, x_test_cat, y_test, lower, upper,
            keep_all_test_rows)

        # 2) outliers outside the red lines: clipping is only RECORDED (it is fitted later inside the
        #    pipeline, per fold); row removal is collected and applied once at the end
        choice = input(f"Outliers outside the red lines ({lower:.2f}, {upper:.2f}) in '{col}': "
                       "[c]lip them / [r]emove those rows / [n]o change (default n): ").strip().lower()
        if choice == "c":
            clip_cols.append(col)
        elif choice == "r":
            out_mask = outlier_mask(x_train_con[col], lower, upper)
            print(f"  {out_mask.sum()} of {len(out_mask)} train rows ({100 * out_mask.mean():.2f}%) "
                  "lie outside the red lines (the test set is not touched).")
            if out_mask.sum() > 0 and input("  Remove them? [y/N]: ").strip().lower() in ("y", "yes"):
                rows_to_remove |= set(x_train_con.index[out_mask])

        # 3) Yeo-Johnson: also only RECORDED here and fitted later inside the pipeline
        s = x_train_con[col].clip(lower, upper) if col in clip_cols else x_train_con[col]
        old_skew = s.skew()
        new_skew = skew_after_yeo_johnson(s)
        print(f"  Yeo-Johnson would change the skew of '{col}': {old_skew:.2f} -> {new_skew:.2f}")
        if input(f"Apply Yeo-Johnson to '{col}'? [y/N]: ").strip().lower() in ("y", "yes"):
            power_cols.append(col)

    if rows_to_remove:
        keep = ~x_train_con.index.isin(rows_to_remove)
        keep = pd.Series(keep, index=x_train_con.index)
        x_train_con = x_train_con[keep].copy()
        x_train_cat = x_train_cat[keep].copy()
        y_train = select_rows_by_keep_mask(y_train, keep)
        print(f"Removed {len(rows_to_remove)} training rows in total.")

    return x_train_con, x_train_cat, y_train, x_test_con, x_test_cat, y_test, clip_cols, power_cols


# -------------------------------------------------------------------------------------
#  3d. ENCODE THE CATEGORICAL COLUMNS (one-hot / ordinal / target encoding)
# -------------------------------------------------------------------------------------

# ------------------------------------------------------------------------------------
# FUNCTION: reset_row_indexes_for_alignment
# PURPOSE : Renumbers the rows 0, 1, 2, ... of several tables so they line up when they
#           are put side by side.
# MAIN TASKS:
#   1. For every table/series given, reset its row numbers.
#   2. Anything that has no row numbers (for example a numpy array) is returned as is.
# INPUT   : *objects (Any) - any number of DataFrames / Series
# OUTPUT  : Tuple[Any, ...] - the same objects, in the same order, renumbered
# ------------------------------------------------------------------------------------
# >>> [reset_row_indexes_for_alignment] Renumber the rows of several tables so they stay aligned
@log_pipeline_step("Renumber the rows of several tables so they stay aligned")
def reset_row_indexes_for_alignment(*objects: Any) -> Tuple[Any, ...]:
    return tuple(obj.reset_index(drop=True) if hasattr(obj, "reset_index") else obj for obj in objects)


# ------------------------------------------------------------------------------------
# FUNCTION: ask_categorical_encoding_choice
# PURPOSE : Asks the user how the current categorical column should be turned into numbers.
# MAIN TASKS:
#   1. Show the three options and keep asking until 1, 2 or 3 is typed.
# INPUT   : (none)
# OUTPUT  : str - "1" (one-hot), "2" (ordinal) or "3" (target encoding)
# ------------------------------------------------------------------------------------
# >>> [ask_categorical_encoding_choice] Ask which encoding to use: 1 = one-hot, 2 = ordinal, 3 = target encoding
@log_pipeline_step("Ask which encoding to use: 1 = one-hot, 2 = ordinal, 3 = target encoding")
def ask_categorical_encoding_choice(allow_target_encoding: bool = True) -> str:
    allowed = ("1", "2", "3") if allow_target_encoding else ("1", "2")
    text = ("Select one: [1] for N-1 hot encoding, [2] for Ordinal encoding and [3] for Target encoding: "
            if allow_target_encoding else "Select one: [1] for N-1 hot encoding, [2] for Ordinal encoding: ")
    choice = ""
    while choice not in allowed:
        choice = input(text).strip()
    return choice


# ------------------------------------------------------------------------------------
# FUNCTION: confirm_ordinal_encoding
# PURPOSE : Warns that ordinal encoding invents an order and asks the user to confirm.
# MAIN TASKS:
#   1. Explain when ordinal encoding is appropriate and when one-hot is safer.
#   2. Warn if the column has more than 10 distinct values.
# INPUT   : col (str), n_unique (int)
# OUTPUT  : bool - True if the user wants to continue with ordinal encoding
# ------------------------------------------------------------------------------------
# >>> [confirm_ordinal_encoding] Warn that ordinal encoding invents an order and ask the user to confirm
@log_pipeline_step("Warn that ordinal encoding invents an order and ask the user to confirm")
def confirm_ordinal_encoding(col: str, n_unique: int) -> bool:
    print(f"\n  ⚠ Ordinal encoding turns the values of '{col}' into 0, 1, 2, ... in the order you type.")
    print("    Use it ONLY if the values have a real order (Low < Medium < High, grades, sizes S < M < L).")
    print("    If they are just names (city, colour, brand), the model will wrongly treat them as ranked,")
    print("    and linear models and neural networks will treat the gaps between them as meaningful.")
    print("    One-hot [1] is safer for names.")
    if n_unique > 10:
        print(f"    '{col}' has {n_unique} distinct values. That many ordered levels is unusual, "
              "so it is probably a name column.")
    return input("  Continue with ordinal encoding? (y/N): ").strip().lower() == "y"

# -------------------------------------------------------------------------------------
#  3e. COMBINE, SCALE AND FILL THE REMAINING GAPS
# -------------------------------------------------------------------------------------

# ------------------------------------------------------------------------------------
# FUNCTION: verify_all_feature_columns_are_numeric
# PURPOSE : Safety check: models can only use numbers.
# MAIN TASKS:
#   1. Find any column that is still not numeric.
#   2. Stop with an error naming those columns.
# INPUT   : x_train_combined (pd.DataFrame) - the combined training features
# OUTPUT  : None (raises ValueError if a non-numeric column remains)
# ------------------------------------------------------------------------------------
# >>> [verify_all_feature_columns_are_numeric] Check that every feature column is numeric
@log_pipeline_step("Check that every feature column is numeric")
def verify_all_feature_columns_are_numeric(x_train_combined: pd.DataFrame) -> None:
    bad = x_train_combined.select_dtypes(exclude="number").columns.tolist()
    if bad:
        raise ValueError(f"These columns are not numeric (encoding was skipped?): {bad}")


# ------------------------------------------------------------------------------------
#  PREPROCESSING BUILDING BLOCKS (they learn only from the rows they are fitted on,
#  so inside cross-validation they learn from each fold's training part only)
# ------------------------------------------------------------------------------------
MISSING_LABEL = "__MISSING__"
OTHER_LABEL = "__OTHER__"


# >>> [CategoryPreparer] Text categories, missing label, merges rare categories
class CategoryPreparer(TransformerMixin, BaseEstimator):
    """Makes categories text, shows gaps as __MISSING__, optionally merges rare categories into __OTHER__."""
    def __init__(self, rare_threshold: Optional[float] = None):
        self.rare_threshold = rare_threshold

    def _as_text(self, X: Any) -> pd.DataFrame:
        out = pd.DataFrame(X).astype("object")
        return out.where(out.notna(), MISSING_LABEL).astype(str)

    def fit(self, X: Any, y: Any = None) -> "CategoryPreparer":
        text = self._as_text(X)
        self.columns_ = list(text.columns)
        self.frequent_ = {}
        if self.rare_threshold is not None:
            for c in text.columns:
                freq = text[c].value_counts(normalize=True)
                self.frequent_[c] = set(freq[freq >= self.rare_threshold].index) | {MISSING_LABEL}
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        text = self._as_text(X)
        for c, keep in self.frequent_.items():
            text[c] = text[c].where(text[c].isin(keep), OTHER_LABEL)
        return text

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.columns_, dtype=object)


# >>> [OrderedCategoryEncoder] Ordinal encoding in the user's order
class OrderedCategoryEncoder(TransformerMixin, BaseEstimator):
    """Ordinal encoding with the order typed by the user. Gaps -> NaN, unknown values -> -1."""
    def __init__(self, orders: Optional[Dict[str, List[str]]] = None):
        self.orders = orders

    def fit(self, X: Any, y: Any = None) -> "OrderedCategoryEncoder":
        self.columns_ = list(pd.DataFrame(X).columns)
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        X = pd.DataFrame(X)
        out = pd.DataFrame(index=X.index)
        for c in self.columns_:
            position = {v: i for i, v in enumerate(self.orders[c])}
            out[c] = pd.Series([np.nan if pd.isna(v) else position.get(str(v), -1) for v in X[c]],
                               index=X.index, dtype=float)
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.columns_, dtype=object)


# >>> [ContinuousPreparer] 1%/99% clipping and Yeo-Johnson
class ContinuousPreparer(TransformerMixin, BaseEstimator):
    """Clips the chosen columns at their 1%/99% percentiles, then applies Yeo-Johnson to the chosen columns.
    The bounds and the transformers are learned in fit(), so they are stored (bounds_, power_)."""
    def __init__(self, clip_cols: Optional[List[str]] = None, power_cols: Optional[List[str]] = None):
        self.clip_cols = clip_cols
        self.power_cols = power_cols

    def fit(self, X: Any, y: Any = None) -> "ContinuousPreparer":
        X = pd.DataFrame(X).astype(float)
        self.columns_ = list(X.columns)
        self.bounds_ = {c: (X[c].quantile(0.01), X[c].quantile(0.99)) for c in (self.clip_cols or [])}
        self.power_ = {}
        for c in (self.power_cols or []):
            s = X[c].clip(*self.bounds_[c]) if c in self.bounds_ else X[c]
            self.power_[c] = PowerTransformer(method="yeo-johnson").fit(s.dropna().to_frame())
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        X = pd.DataFrame(X).astype(float)
        for c, (low, high) in self.bounds_.items():
            X[c] = X[c].clip(low, high)
        for c, transformer in self.power_.items():
            present = X[c].notna()
            X.loc[present, c] = transformer.transform(X.loc[present, [c]]).ravel()
        return X

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.columns_, dtype=object)


# >>> [ColumnDropper] Removes columns the user deleted during exploration
class ColumnDropper(TransformerMixin, BaseEstimator):
    """Removes the processed columns that the user deleted in the exploration stage."""
    def __init__(self, columns: Optional[List[str]] = None):
        self.columns = columns

    def fit(self, X: Any, y: Any = None) -> "ColumnDropper":
        gone = set(self.columns or [])
        self.kept_ = [c for c in pd.DataFrame(X).columns if c not in gone]
        return self

    def transform(self, X: Any) -> np.ndarray:
        # plain numbers: XGBoost/LightGBM reject column names with special characters
        # (one-hot names can contain them), and the samplers need numbers anyway
        return pd.DataFrame(X)[self.kept_].to_numpy(dtype=float)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(self.kept_, dtype=object)


# ------------------------------------------------------------------------------------
# FUNCTION: ask_ordinal_order_interactively
# PURPOSE : Asks the user for the order (lowest to highest) of one ordinal column.
# INPUT   : col (str), values (pd.Series) - the training values of that column
# OUTPUT  : List[str] - the values in the order typed by the user
# ------------------------------------------------------------------------------------
# >>> [ask_ordinal_order_interactively] Asks the low-to-high order of a column
def ask_ordinal_order_interactively(col: str, values: pd.Series) -> List[str]:
    present = set(values.dropna().astype(str).unique())
    while True:
        order = [v.strip() for v in input(
            "Write the values in order (lower to higher), separated by comma: ").split(",") if v.strip()]
        unlisted = present - set(order)
        if unlisted or len(set(order)) != len(order):
            print(f"  not in your list: {sorted(unlisted)}. List each value once, spelled as in the data.")
            continue
        return order


# ------------------------------------------------------------------------------------
# FUNCTION: choose_categorical_encodings_interactively
# PURPOSE : Asks, for every categorical column, which encoding to use. Nothing is encoded
#           here: the choices are only written into a plan that the pipeline uses.
# INPUT   : categorical_cols (List[str]), x_train_cat (pd.DataFrame), y_train (pd.Series),
#           task (str)
# OUTPUT  : Dict[str, Any] - {"onehot": [cols], "ordinal": {col: order}, "target": [cols]}
# ------------------------------------------------------------------------------------
# >>> [choose_categorical_encodings_interactively] Ask for every categorical column which encoding to use (one-hot / ordinal / target)
@log_pipeline_step("Ask for every categorical column which encoding to use (one-hot / ordinal / target)")
def choose_categorical_encodings_interactively(
        categorical_cols: List[str], x_train_cat: pd.DataFrame, y_train: pd.Series, task: str) -> Dict[str, Any]:
    plan: Dict[str, Any] = {"onehot": [], "ordinal": {}, "target": []}
    allow_target = task == "regression" or y_train.nunique() == 2
    if categorical_cols and not allow_target:
        print("  (Target encoding is not offered because the target has more than 2 classes.)")
    for col in categorical_cols:
        print(f"Column name: {col} total no. of unique values are: {x_train_cat[col].nunique()}")
        print("Unique values:")
        print(x_train_cat[col].unique())
        while True:
            choice = ask_categorical_encoding_choice(allow_target)
            if choice == "2" and not confirm_ordinal_encoding(col, x_train_cat[col].nunique()):
                continue
            break
        if choice == "1":
            plan["onehot"].append(col)
        elif choice == "2":
            plan["ordinal"][col] = ask_ordinal_order_interactively(col, x_train_cat[col])
        else:
            plan["target"].append(col)
    return plan


# ------------------------------------------------------------------------------------
# FUNCTION: build_preprocessing_pipeline
# PURPOSE : Builds ONE unfitted pipeline that turns the raw feature table into the
#           numeric, scaled, gap-free table: encode -> clip/Yeo-Johnson -> scale -> impute.
#           One-hot columns are not scaled (as before).
# INPUT   : continuous_cols, clip_cols, power_cols (List[str]), encoding_plan (dict),
#           task (str), has_missing_continuous (bool)
# OUTPUT  : Pipeline - unfitted; it returns a pandas table with named columns
# ------------------------------------------------------------------------------------
# >>> [build_preprocessing_pipeline] Build the preprocessing pipeline from the user's choices
@log_pipeline_step("Build the preprocessing pipeline from the user's choices")
def build_preprocessing_pipeline(
        continuous_cols: List[str], clip_cols: List[str], power_cols: List[str],
        encoding_plan: Dict[str, Any], task: str, has_missing_continuous: bool) -> Pipeline:
    branches = []
    if encoding_plan["onehot"]:
        branches.append(("onehot", make_pipeline(
            CategoryPreparer(rare_threshold=0.02),
            OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")),
            encoding_plan["onehot"]))
    if encoding_plan["ordinal"]:
        branches.append(("ordinal", make_pipeline(
            OrderedCategoryEncoder(orders=encoding_plan["ordinal"]),
            SimpleImputer(strategy="most_frequent"),
            StandardScaler()),
            list(encoding_plan["ordinal"])))
    if encoding_plan["target"]:
        branches.append(("target", make_pipeline(
            CategoryPreparer(),
            TargetEncoder(target_type="continuous" if task == "regression" else "binary",
                          smooth="auto", cv=5, shuffle=True, random_state=42),
            StandardScaler()),
            encoding_plan["target"]))
    if continuous_cols:
        branches.append(("continuous", make_pipeline(
            ContinuousPreparer(clip_cols=clip_cols, power_cols=power_cols),
            StandardScaler()),
            continuous_cols))

    columns = ColumnTransformer(branches, remainder="drop", verbose_feature_names_out=False)
    imputer = (IterativeImputer(random_state=42, max_iter=3, n_nearest_features=10)
               if has_missing_continuous else SimpleImputer(strategy="median"))
    preprocessor = Pipeline([("columns", columns), ("impute", imputer)])
    preprocessor.set_output(transform="pandas")        # keep the column names
    return preprocessor


# ------------------------------------------------------------------------------------
# FUNCTION: make_full_model_pipeline
# PURPOSE : Joins preprocessing + column dropper + (optional sampler) + a model into one
#           object that goes from RAW features to predictions. Inside cross-validation the
#           whole object is re-fitted on every fold. The sampler (undersampling /
#           oversampling / SMOTE) is used only while fitting and is skipped when predicting.
# INPUT   : preprocessor (Pipeline), dropped_columns (List[str]), model (BaseEstimator),
#           sampler (Any, optional)
# OUTPUT  : ImbPipeline - unfitted. Model settings are reached as "model__<setting>"
#           (regression: "model__regressor__<setting>")
# ------------------------------------------------------------------------------------
# >>> [make_full_model_pipeline] Joins preprocessing, dropper, sampler and model
def make_full_model_pipeline(preprocessor: Pipeline, dropped_columns: List[str],
                             model: BaseEstimator, sampler: Any = None) -> ImbPipeline:
    # imblearn's Pipeline does not accept a scikit-learn Pipeline as a step, so the steps of the
    # preprocessing pipeline are placed directly into the full pipeline (same order, same behaviour)
    steps = [(name, clone(step)) for name, step in preprocessor.steps]
    steps.append(("drop", ColumnDropper(columns=list(dropped_columns))))
    if sampler is not None:
        steps.append(("sampler", clone(sampler)))   # used only while fitting, skipped when predicting
    steps.append(("model", model))
    return ImbPipeline(steps)

# ------------------------------------------------------------------------------------
# FUNCTION: prepare_dataset_for_modeling
# PURPOSE : The complete data-preparation stage: from the table the user edited to the
#           raw train/test tables, the processed tables (for exploration only) and the
#           unfitted-for-CV preprocessing pipeline.
# MAIN TASKS:
#   1. Clean the table and split it into features x and target y.
#   2. Sort the feature columns into continuous and categorical.
#   3. Split into train and test (80/20 or a separate test table).
#   4. Classification only: turn class names into numbers 0..k-1.
#   5. Let the user handle outliers and skew of the continuous columns (choices recorded).
#   6. Ask which encoding each categorical column should use (choices recorded).
#   7. Build the preprocessing pipeline from those choices and fit it once, only to
#      produce the processed tables used by the exploration stage.
# INPUT   : df (pd.DataFrame)                  - the table after the user's edits
#           df2 (Optional[pd.DataFrame])       - optional separate test table
#           task (str)                         - "regression" or "classification"
# OUTPUT  : Tuple of 9 - (x_train_raw, x_test_raw, x_train_proc, x_test_proc, y_train,
#           y_test, label_encoder (None for regression), preprocessor, drop_cols)
# ------------------------------------------------------------------------------------
# >>> [prepare_dataset_for_modeling] Run the data preparation: clean, split, collect the user's choices, build and fit the preprocessing pipeline
@log_pipeline_step("Run the data preparation: clean, split, collect the user's choices, build and fit the preprocessing pipeline")
def prepare_dataset_for_modeling(
        df: pd.DataFrame,
        df2: Optional[pd.DataFrame] = None,
        task: str = "regression",
        test_has_target: bool = True) -> Tuple[Any, ...]:
    # split BEFORE cleaning, so test rows do not influence the cleaning
    if df2 is None:
        df, df2 = split_raw_data_before_cleaning(df, task)

    x, y, drop_cols = clean_dataset_and_split_features_target(df, task=task)
    continuous_cols, categorical_cols = separate_continuous_and_categorical_columns(x)
    continuous_cols, categorical_cols = ask_to_confirm_column_types(x, continuous_cols)
    x_train, x_test, y_train, y_test = prepare_test_set(
        x, y, drop_cols, df2, task, test_has_target)

    label_encoder = None
    if task == "classification":
        x_test, y_train, y_test, label_encoder = encode_classification_target_labels(
            x_test, y_train, y_test, has_separate_test_file=(df2 is not None))

    x_train_cat = x_train[categorical_cols].copy()
    x_test_cat = x_test[categorical_cols].copy()
    x_train_con = x_train[continuous_cols].copy()
    x_test_con = x_test[continuous_cols].copy()

    (x_train_con, x_train_cat, y_train, x_test_con, x_test_cat, y_test,
     clip_cols, power_cols) = handle_outliers_and_skewness_interactively(
        x_train_con, x_train_cat, y_train, x_test_con, x_test_cat, y_test, continuous_cols,
        keep_all_test_rows=not test_has_target)

    (x_train_con, x_train_cat, x_test_con, x_test_cat,
     y_train, y_test) = reset_row_indexes_for_alignment(
        x_train_con, x_train_cat, x_test_con, x_test_cat, y_train, y_test)

    encoding_plan = choose_categorical_encodings_interactively(categorical_cols, x_train_cat, y_train, task)

    # the RAW tables: these are what the tournament, tuning and final exam receive
    x_train_raw = pd.concat([x_train_cat, x_train_con], axis=1)
    x_test_raw = pd.concat([x_test_cat, x_test_con], axis=1)

    preprocessor = build_preprocessing_pipeline(
        continuous_cols, clip_cols, power_cols, encoding_plan, task,
        has_missing_continuous=bool(x_train_con.isna().any().any()))

    # the processed tables are used ONLY for the exploration stage (importance, correlations)
    x_train_proc = preprocessor.fit_transform(x_train_raw, y_train)
    x_test_proc = preprocessor.transform(x_test_raw)
    verify_all_feature_columns_are_numeric(x_train_proc)

    return x_train_raw, x_test_raw, x_train_proc, x_test_proc, y_train, y_test, label_encoder, preprocessor, drop_cols


# FUNCTION: prepare_data_for_regression
# PURPOSE : Data preparation for a numeric target (runs prepare_dataset_for_modeling with task="regression").
# OUTPUT  : same 9 values as prepare_dataset_for_modeling (the label encoder is None)
# >>> [prepare_data_for_regression] Prepare the data for a regression problem
@log_pipeline_step("Prepare the data for a regression problem")
def prepare_data_for_regression(df: pd.DataFrame, df2: Optional[pd.DataFrame] = None,
                                test_has_target: bool = True) -> Tuple[Any, ...]:
    return prepare_dataset_for_modeling(df, df2, task="regression", test_has_target=test_has_target)


# FUNCTION: prepare_data_for_classification
# PURPOSE : Data preparation for a category target (runs prepare_dataset_for_modeling with task="classification").
# OUTPUT  : same 9 values as prepare_dataset_for_modeling (the label encoder is returned)
# >>> [prepare_data_for_classification] Prepare the data for a classification problem
@log_pipeline_step("Prepare the data for a classification problem")
def prepare_data_for_classification(df: pd.DataFrame, df2: Optional[pd.DataFrame] = None,
                                    test_has_target: bool = True) -> Tuple[Any, ...]:
    return prepare_dataset_for_modeling(df, df2, task="classification", test_has_target=test_has_target)


# =====================================================================================
#  STAGE 4 - EXPLORE THE PROCESSED DATA
# =====================================================================================

# ------------------------------------------------------------------------------------
# FUNCTION: print_processed_data_preview
# PURPOSE : Shows what the data looks like after all the preparation.
# MAIN TASKS:
#   1. Print the first 10 rows of the training table (features + target).
#   2. Print the first 10 rows of the test table (features + target).
# INPUT   : x_train, x_test (pd.DataFrame) - processed features, train / test
#           y_train, y_test (pd.Series)    - targets, train / test
# OUTPUT  : None (prints to the screen)
# ------------------------------------------------------------------------------------
# >>> [print_processed_data_preview] Print the first rows of the processed training and test tables
@log_pipeline_step("Print the first rows of the processed training and test tables")
def print_processed_data_preview(
        x_train: pd.DataFrame, x_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series) -> None:
    print("Data Insights: ")
    print("Processed Data: ")
    print("Train Data:")
    print(pd.concat([x_train, y_train], axis=1).head(10))
    print("Test Data:")
    print(pd.concat([x_test, y_test], axis=1).head(10))
    print()
    print("-"*70)
    print()


# ------------------------------------------------------------------------------------
# FUNCTION: print_feature_importance_by_mutual_information
# PURPOSE : Ranks the features by how much they tell about the target (mutual
#           information also catches non-linear relationships).
# MAIN TASKS:
#   1. Pick the right measure: classification -> mutual_info_classif,
#      regression -> mutual_info_regression.
#   2. Compute one score per feature on the TRAIN data.
#   3. Print the features sorted from most to least informative.
# INPUT   : x_train (pd.DataFrame) - processed training features
#           y_train (pd.Series)    - training target
#           task (str)             - "regression" or "classification"
# OUTPUT  : np.ndarray - the mutual-information score of each feature (same order as the columns)
# ------------------------------------------------------------------------------------
# >>> [print_feature_importance_by_mutual_information] Rank the features by mutual information with the target
@log_pipeline_step("Rank the features by mutual information with the target")
def print_feature_importance_by_mutual_information(
        x_train: pd.DataFrame, y_train: pd.Series, task: str) -> np.ndarray:
    print("Feature Importance:")
    mi_func = mutual_info_classif if task == "classification" else mutual_info_regression
    mi_scores = mi_func(x_train, y_train, random_state=42)
    mi_df = pd.DataFrame({
        "Feature": x_train.columns,
        "MI Score": mi_scores
    }).sort_values(by="MI Score", ascending=False).reset_index(drop=True)
    print(mi_df.to_string(index=False))
    print()
    print("-"*70)
    print()
    return mi_scores


# ------------------------------------------------------------------------------------
# FUNCTION: print_feature_target_correlation_table
# PURPOSE : Puts the mutual-information score next to the correlation with the target,
#           so the user can pick columns to remove.
# MAIN TASKS:
#   1. Compute the correlation of every feature with the target.
#   2. Classification with more than 2 classes: leave the correlation empty (class
#      numbers are arbitrary, so a correlation would be meaningless).
#   3. Print the table sorted by mutual information.
# INPUT   : x_train (pd.DataFrame) - processed training features
#           y_train (pd.Series)    - training target
#           mi_scores (np.ndarray) - scores from print_feature_importance_by_mutual_information
#           task (str)             - "regression" or "classification"
# OUTPUT  : None (prints to the screen)
# ------------------------------------------------------------------------------------
# >>> [print_feature_target_correlation_table] Print mutual information and correlation with the target for every feature
@log_pipeline_step("Print mutual information and correlation with the target for every feature")
def print_feature_target_correlation_table(
        x_train: pd.DataFrame, y_train: pd.Series, mi_scores: np.ndarray, task: str) -> None:
    print("Feature Selection and Target Correlations")
    train_combined = x_train.copy()
    train_combined["target"] = y_train
    correlations = train_combined.corr()["target"].drop("target")
    if task == "classification" and y_train.nunique() > 2:
        correlations = pd.Series(np.nan, index=x_train.columns)
    summary_df = pd.DataFrame({
        "Feature": x_train.columns,
        "Mutual Info Score": mi_scores,
        "Correlation with Target": correlations.values
    }).sort_values(by="Mutual Info Score", ascending=False).reset_index(drop=True)
    print(summary_df.to_string(index=False))
    print()
    print("-"*70)
    print()


# ------------------------------------------------------------------------------------
# FUNCTION: plot_training_correlation_heatmap
# PURPOSE : Draws every pairwise correlation (features and target) as a coloured grid,
#           which makes duplicated or strongly related features easy to spot.
# MAIN TASKS:
#   1. Compute the correlation matrix of the training features plus the target.
#   2. Draw it as an annotated heat map (blue = negative, red = positive, -1 to 1).
# INPUT   : x_train (pd.DataFrame) - processed training features
#           y_train (pd.Series)    - training target
# OUTPUT  : None (shows a plot)
# ------------------------------------------------------------------------------------
# >>> [plot_training_correlation_heatmap] Draw the correlation heat map of the training features and the target
@log_pipeline_step("Draw the correlation heat map of the training features and the target")
def plot_training_correlation_heatmap(x_train: pd.DataFrame, y_train: pd.Series) -> None:
    print("Correlation heat map: ")
    train_data = x_train.copy()
    train_data["target"] = y_train

    corr_matrix = train_data.corr()

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        corr_matrix,
        annot=True,          # Show the actual numerical correlation values inside the cells
        cmap="coolwarm",     # Color scheme (blue = negative, red = positive)
        fmt=".2f",           # Format numbers to 2 decimal places
        linewidths=0.5,      # Add thin white lines between cells for clarity
        vmin=-1, vmax=1      # Fix the color scale range from -1 to 1
    )

    plt.title("Training Data Correlation Heatmap", fontsize=14)
    plt.show()


# ------------------------------------------------------------------------------------
# FUNCTION: ask_columns_to_drop_interactively
# PURPOSE : After seeing the analysis, lets the user name features to remove.
# MAIN TASKS:
#   1. Ask whether any column should be deleted.
#   2. If yes: read the comma-separated column names.
# INPUT   : (none)
# OUTPUT  : List[str] - the names typed by the user (empty list when the answer is no)
# ------------------------------------------------------------------------------------
# >>> [ask_columns_to_drop_interactively] Ask the user which feature columns (if any) to delete after the analysis
@log_pipeline_step("Ask the user which feature columns (if any) to delete after the analysis")
def ask_columns_to_drop_interactively() -> List[str]:
    choice = input("Want to delete any column from above analysis?(y/N): ").strip().lower()
    if choice == 'y':
        cols_to_drop = input("Enter the columns to drop(comma separated): ").split(",")
        return [col.strip() for col in cols_to_drop]
    return []


# ------------------------------------------------------------------------------------
# FUNCTION: explore_data_and_drop_columns_interactively
# PURPOSE : The complete exploration step; repeats until the user is happy with the
#           set of features.
# MAIN TASKS:
#   1. Preview the processed train and test tables.
#   2. Rank the features by mutual information.
#   3. Show mutual information next to the correlation with the target.
#   4. Draw the correlation heat map.
#   5. Ask which columns to delete (unknown names are rejected); if any, delete them from
#      the processed tables and repeat the exploration. The names are collected so that
#      the pipeline's ColumnDropper removes them inside every fold later.
# INPUT   : x_train, x_test (pd.DataFrame) - processed features, train / test
#           y_train, y_test (pd.Series)    - targets, train / test
#           task (str)                     - "regression" (default) or "classification"
# OUTPUT  : Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str]]
#           (x_train, x_test, y_train, y_test, names of the dropped columns)
# ------------------------------------------------------------------------------------
# >>> [explore_data_and_drop_columns_interactively] Explore the processed data (importance, correlations, heat map) and drop columns on request
@log_pipeline_step("Explore the processed data (importance, correlations, heat map) and drop columns on request")
def explore_data_and_drop_columns_interactively(
        x_train: pd.DataFrame, x_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series,
        task: str = "regression") -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, List[str]]:
    dropped: List[str] = []
    while True:
        print_processed_data_preview(x_train, x_test, y_train, y_test)
        mi_scores = print_feature_importance_by_mutual_information(x_train, y_train, task)
        print_feature_target_correlation_table(x_train, y_train, mi_scores, task)
        plot_training_correlation_heatmap(x_train, y_train)
        cols_to_drop = ask_columns_to_drop_interactively()
        if not cols_to_drop:
            break
        unknown = [c for c in cols_to_drop if c not in x_train.columns]
        if unknown:
            print(f"  These columns do not exist: {unknown}. Nothing was dropped, try again.")
            continue
        x_train = x_train.drop(columns=cols_to_drop)
        x_test = x_test.drop(columns=cols_to_drop)
        dropped += cols_to_drop
    return x_train, x_test, y_train, y_test, dropped      # `dropped` is applied inside the pipeline later


# =====================================================================================
#  STAGE 5 (REGRESSION) - THE MODEL TOURNAMENT
# =====================================================================================

# ------------------------------------------------------------------------------------
# FUNCTION: build_linear_models_with_cross_validated_regularization
# PURPOSE : Creates the linear regression models whose regularisation strength (alpha)
#           is chosen automatically by cross-validation inside each fold.
# MAIN TASKS:
#   1. Use fewer inner folds (3) when there are fewer than 200 rows.
#   2. Ridge: tries 50 alphas from 0.001 to 10000.
#   3. Lasso and Elastic Net: let scikit-learn build the alpha grid from the data.
#   4. Polynomial (degree 2) + Ridge: tries stronger alphas (0.01 to 100000).
# INPUT   : n_samples (int) - number of training rows
# OUTPUT  : Dict[str, BaseEstimator] - model name -> unfitted model
# ------------------------------------------------------------------------------------
# >>> [build_linear_models_with_cross_validated_regularization] Create Ridge, Lasso, Elastic Net and Polynomial models that tune their own alpha
@log_pipeline_step("Create Ridge, Lasso, Elastic Net and Polynomial models that tune their own alpha")
def build_linear_models_with_cross_validated_regularization(n_samples: int) -> Dict[str, BaseEstimator]:
    # inner CV folds: fewer for small data so each fold stays meaningful
    inner_cv = 5 if n_samples >= 200 else 3

    ridge_alphas = np.logspace(-3, 4, 50)          # 0.001 ... 10000
    poly_alphas = np.logspace(-2, 5, 50)           # polynomial needs stronger shrinkage

    return {
        "Ridge Regression": RidgeCV(alphas=ridge_alphas),   # uses fast efficient leave-one-out
        "Lasso Regression": LassoCV(
            alphas=100, eps=1e-4, cv=inner_cv,
            max_iter=20000, random_state=42, n_jobs=1
        ),
        "Elastic Net": ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 1.0],
            alphas=100, eps=1e-4, cv=inner_cv,
            max_iter=20000, random_state=42, n_jobs=1
        ),
        "Polynomial Regression (Degree 2)": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            RidgeCV(alphas=poly_alphas)
        ),
    }


# ------------------------------------------------------------------------------------
# FUNCTION: build_regression_model_registry
# PURPOSE : Creates all candidate regression models for the tournament.
# MAIN TASKS:
#   1. Collect OLS, the four alpha-tuned linear models, Decision Tree, Random Forest,
#      Gradient Boosting, Neural Network (MLP), XGBoost.
#   2. Wrap each in TransformedTargetRegressor: the model learns on a Yeo-Johnson
#      transformed target but predicts on the ORIGINAL scale, so every score is
#      comparable with the final test score.
# INPUT   : n_samples (int) - number of training rows
# OUTPUT  : Dict[str, TransformedTargetRegressor] - model name -> unfitted model
# ------------------------------------------------------------------------------------
# >>> [build_regression_model_registry] Create the list of candidate regression models (each wrapped to predict on the original scale)
@log_pipeline_step("Create the list of candidate regression models (each wrapped to predict on the original scale)")
def build_regression_model_registry(n_samples: int) -> Dict[str, TransformedTargetRegressor]:
    base = {"OLS Linear Regression": LinearRegression()}
    base.update(build_linear_models_with_cross_validated_regularization(n_samples))
    base.update({
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(random_state=42, n_estimators=100),
        "Gradient Boosting (GBM)": GradientBoostingRegressor(random_state=42),
        "Neural Network (MLP)": MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3,
            early_stopping=n_samples >= 1000, n_iter_no_change=15,
            max_iter=500, random_state=42),
        "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
                                colsample_bytree=0.8, min_child_weight=1, random_state=42, n_jobs=1),
    })
    # every model learns on the Yeo-Johnson target but predicts on the ORIGINAL scale
    return {
        name: TransformedTargetRegressor(
            regressor=model,
            transformer=PowerTransformer(method="yeo-johnson")
        )
        for name, model in base.items()
    }


# ------------------------------------------------------------------------------------
# FUNCTION: choose_regression_evaluation_strategy
# PURPOSE : Decides how every regression model will be scored (more rows -> cheaper test).
# MAIN TASKS:
#   1. Standard mode: up to 10,000 rows -> 5-fold CV; up to 50,000 -> 3-fold CV;
#      above that -> one 80/20 split.
#   2. Exhaustive mode: always 5-fold CV.
# INPUT   : n_samples (int) - number of training rows
#           standard (bool) - True for Standard mode, False for Exhaustive mode
# OUTPUT  : Tuple[str, Optional[KFold]] - (name of the strategy, the fold splitter or
#           None for the single split)
# ------------------------------------------------------------------------------------
# >>> [choose_regression_evaluation_strategy] Choose 5-fold, 3-fold or a single split for scoring the regression models
@log_pipeline_step("Choose 5-fold, 3-fold or a single split for scoring the regression models")
def choose_regression_evaluation_strategy(
        n_samples: int, standard: bool) -> Tuple[str, Optional[Union[KFold, RepeatedKFold]]]:
    if n_samples < SMALL_DATASET_ROWS:       # small data: repeat the 5-fold split to steady the score
        return (f"repeated 5-fold x{CV_REPEATS_SMALL_DATA}",
                RepeatedKFold(n_splits=5, n_repeats=CV_REPEATS_SMALL_DATA, random_state=42))
    eval_strategy = "5-fold"
    if standard:
        if n_samples <= 10000:
            eval_strategy = "5-fold"
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
        elif 10000 < n_samples <= 50000:
            eval_strategy = "3-fold"
            kf = KFold(n_splits=3, shuffle=True, random_state=42)
        else:
            eval_strategy = "single-split"
            kf = None
    else:
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
    return eval_strategy, kf


# ------------------------------------------------------------------------------------
# FUNCTION: report_failed_models_and_check_any_succeeded
# PURPOSE : Makes model failures visible instead of letting them silently sink.
# MAIN TASKS:
#   1. Print every model that failed in the tournament, with the reason.
#   2. Stop with an error if no model succeeded.
# INPUT   : failed (Dict[str, str]) - model name -> reason, n_succeeded (int)
# OUTPUT  : None (prints; raises RuntimeError when every model failed)
# ------------------------------------------------------------------------------------
# >>> [report_failed_models_and_check_any_succeeded] Print the models that failed and stop if none of them worked
@log_pipeline_step("Print the models that failed and stop if none of them worked")
def report_failed_models_and_check_any_succeeded(failed: Dict[str, str], n_succeeded: int) -> None:
    if failed:
        print("\n⚠ These models FAILED and are NOT in the leaderboard:")
        for name, reason in failed.items():
            print(f"  - {name}: {reason}")
    if n_succeeded == 0:
        raise RuntimeError("Pipeline Halted: every candidate model failed (see the reasons above).")    

# >>> [score_regression_models] Score every regression model with cross-validation and rank by R-squared
@log_pipeline_step("Score every regression model and rank by R-squared")
def score_regression_models(
        x_train: pd.DataFrame, y_train: pd.Series, standard: bool, preprocessor: Pipeline,
        dropped_columns: Optional[List[str]] = None, on_progress: Optional[Callable[..., None]] = None
        ) -> Tuple[pd.DataFrame, Dict[str, BaseEstimator], Dict[str, str], str]:
    n_samples = len(x_train)
    strategy, kf = choose_regression_evaluation_strategy(n_samples, standard)
    models = {name: make_full_model_pipeline(preprocessor, dropped_columns or [], model)
              for name, model in build_regression_model_registry(n_samples).items()}
    if strategy == "single-split":
        X_tr, X_val, y_tr, y_val = train_test_split(x_train, y_train, test_size=0.20, random_state=42)

    rows, failed = [], {}
    for i, (name, model) in enumerate(models.items()):
        if on_progress:
            on_progress(i, len(models), name)
        started = time.time()
        try:
            if strategy == "single-split":
                fitted = clone(model).fit(X_tr, y_tr)
                mean_r2, std_r2 = r2_score(y_val, fitted.predict(X_val)), 0.0
            else:
                scores = cross_val_score(model, x_train, y_train, cv=kf, scoring="r2",
                                         n_jobs=-1, error_score="raise")
                mean_r2, std_r2 = scores.mean(), scores.std()
            if not np.isfinite(mean_r2):
                raise ValueError(f"the score is {mean_r2}")
        except Exception as error:
            failed[name] = f"{type(error).__name__}: {str(error)[:200]}"
            continue
        rows.append({"model": name, "cv_r2_mean": mean_r2, "cv_r2_std": std_r2,
                     "seconds": round(time.time() - started, 1)})

    report_failed_models_and_check_any_succeeded(failed, len(rows))
    leaderboard = pd.DataFrame(rows).sort_values("cv_r2_mean", ascending=False).reset_index(drop=True)
    return leaderboard, models, failed, strategy


# ------------------------------------------------------------------------------------
# FUNCTION: rank_regression_models_by_cross_validation
# PURPOSE : The regression "tournament": scores every candidate model on the training
#           data only and picks the winner by R-squared.
# MAIN TASKS:
#   1. Choose the scoring strategy (k-fold or a single split).
#   2. Create the candidate models, each inside the full pipeline (preprocessing is
#      re-fitted in every fold, so there is no leakage).
#   3. Score every model: mean and spread of R-squared over the folds; failed models
#      are reported, not hidden.
#   4. Sort the results into a leaderboard and print it.
#   5. Return the leaderboard and the (still unfitted) best model.
# INPUT   : x_train (pd.DataFrame) - RAW training features
#           y_train (pd.Series)    - training target
#           standard (bool)        - True for Standard mode, False for Exhaustive mode
#           preprocessor (Pipeline), dropped_columns (List[str])
# OUTPUT  : Tuple[pd.DataFrame, BaseEstimator, str]
#           (leaderboard, best unfitted model, best model's name)
# ------------------------------------------------------------------------------------
# >>> [rank_regression_models_by_cross_validation] Tournament: score every regression model with cross-validation and pick the best R-squared
@log_pipeline_step("Tournament: score every regression model with cross-validation and pick the best R-squared")
def rank_regression_models_by_cross_validation(
        x_train: pd.DataFrame, y_train: pd.Series,
        standard: bool = False, preprocessor: Optional[Pipeline] = None,
        dropped_columns: Optional[List[str]] = None) -> Tuple[pd.DataFrame, BaseEstimator, str]:
    leaderboard, models, _failed, _strategy = score_regression_models(
        x_train, y_train, standard, preprocessor, dropped_columns)
    leaderboard = leaderboard.drop(columns="seconds")

    best_model_name = leaderboard.loc[0, "model"]
    best_model_instance = models[best_model_name]

    print("\n" + "="*60)
    print("🏆 TOURNAMENT RESULTS 🏆")
    print("="*60)
    print(leaderboard.to_string())

    return leaderboard, best_model_instance, best_model_name


# =====================================================================================
#  STAGE 6 - OPTIONAL HYPERPARAMETER TUNING (the user types the values)
# =====================================================================================

# ------------------------------------------------------------------------------------
# FUNCTION: make_integer_parser
# PURPOSE : Builds a checker that turns typed text into a whole number >= a minimum.
# MAIN TASKS:
#   1. Optionally accept the word "none" (meaning no limit).
#   2. Otherwise read an integer and reject values below the minimum.
# INPUT   : minimum (int)      - smallest accepted value
#           allow_none (bool)  - True if the word "none" is accepted
# OUTPUT  : Callable[[str], Optional[int]] - the checker (raises ValueError on bad text)
# ------------------------------------------------------------------------------------
# >>> [make_integer_parser] Validates a typed whole number
def make_integer_parser(minimum: int, allow_none: bool = False) -> Callable[[str], Optional[int]]:
    def parse(s: str) -> Optional[int]:
        if allow_none and s.lower() == "none":
            return None
        v = int(s)
        if v < minimum:
            raise ValueError(f"must be an integer >= {minimum}")
        return v
    return parse


# ------------------------------------------------------------------------------------
# FUNCTION: make_float_parser
# PURPOSE : Builds a checker that turns typed text into a decimal number in a range.
# MAIN TASKS:
#   1. Read a decimal number.
#   2. Reject it unless  minimum < value <= maximum.
# INPUT   : minimum (float) - the value must be greater than this
#           maximum (float) - the value must be at most this
# OUTPUT  : Callable[[str], float] - the checker (raises ValueError on bad text)
# ------------------------------------------------------------------------------------
# >>> [make_float_parser] Validates a typed decimal
def make_float_parser(minimum: float, maximum: float) -> Callable[[str], float]:
    def parse(s: str) -> float:
        v = float(s)
        if not (minimum < v <= maximum):
            raise ValueError(f"must be in ({minimum}, {maximum}]")
        return v
    return parse


# ------------------------------------------------------------------------------------
# FUNCTION: parse_max_features_text
# PURPOSE : Reads the "max_features" setting of tree models from typed text.
# MAIN TASKS:
#   1. "sqrt" / "log2" are kept as words; "none" means all features.
#   2. A decimal such as 0.5 means a fraction of the features (must be in (0, 1]).
#   3. A whole number means that many features (must be >= 1).
# INPUT   : s (str) - the typed text
# OUTPUT  : Union[str, float, int, None] - the setting, ready for scikit-learn
# ------------------------------------------------------------------------------------
# >>> [parse_max_features_text] Reads max_features
def parse_max_features_text(s: str) -> Union[str, float, int, None]:
    s = s.lower()
    if s in ("sqrt", "log2"):
        return s
    if s == "none":
        return None
    if "." in s:                                # decimal = fraction of features
        v = float(s)
        if not (0 < v <= 1):
            raise ValueError("a fraction must be in (0, 1]")
        return v
    v = int(s)                                  # whole number = number of features
    if v < 1:
        raise ValueError("must be >= 1")
    return v


# ------------------------------------------------------------------------------------
# FUNCTION: parse_hidden_layers_text
# PURPOSE : Reads the neural network's hidden layer sizes from typed text such as "64,32".
# INPUT   : s (str) - the typed text; one number per hidden layer
# OUTPUT  : tuple   - the layer sizes (raises ValueError on bad text)
# ------------------------------------------------------------------------------------
# >>> [parse_hidden_layers_text] Reads neural network layer sizes
def parse_hidden_layers_text(s: str) -> tuple:
    sizes = tuple(int(p) for p in s.replace(" ", "").split(",") if p)
    if not sizes or any(v < 1 for v in sizes):
        raise ValueError("type sizes like 64,32")
    return sizes


# ------------------------------------------------------------------------------------
# FUNCTION: make_choice_parser
# PURPOSE : Builds a checker that accepts only one of a fixed set of words (for example
#           the activation function or the solver of the neural network).
# INPUT   : options (tuple) - the accepted words
# OUTPUT  : Callable[[str], str] - the checker (raises ValueError on a word not in the set)
# ------------------------------------------------------------------------------------
# >>> [make_choice_parser] Validates a typed option
def make_choice_parser(options: tuple) -> Callable[[str], str]:
    def parse(s: str) -> str:
        s = s.strip().lower()
        if s not in options:
            raise ValueError(f"choose one of: {', '.join(options)}")
        return s
    return parse

# ------------------------------------------------------------------------------------
# FUNCTION: build_tunable_hyperparameter_table
# PURPOSE : Lists, for each tunable model, which settings the user may change, how typed
#           text is checked, and a hint shown in the question.
# MAIN TASKS:
#   1. Decision Tree: max_depth, min_samples_leaf, min_samples_split.
#   2. Random Forest: n_estimators, max_depth, min_samples_leaf, max_features.
#   3. Gradient Boosting, XGBoost: their main boosting settings.
#   4. Neural Network (MLP): hidden layers, activation, solver, alpha, learning rate,
#      batch size, max_iter.
# INPUT   : (none)
# OUTPUT  : Dict[str, List[Tuple[str, Callable, Any, str]]]
#           model name -> list of (setting name, checker, default, hint). The model's
#           real default is read from the model itself when asking.
# ------------------------------------------------------------------------------------
# >>> [build_tunable_hyperparameter_table] Build the table of hyperparameters the user is allowed to tune for each model
@log_pipeline_step("Build the table of hyperparameters the user is allowed to tune for each model")
def build_tunable_hyperparameter_table() -> Dict[str, List[Tuple[str, Callable[[str], Any], Any, str]]]:
    return {
        "Decision Tree": [
            ("max_depth", make_integer_parser(1, True), None, "integer >= 1 or None"),
            ("min_samples_leaf", make_integer_parser(1), 1, "integer >= 1"),
            ("min_samples_split", make_integer_parser(2), 2, "integer >= 2"),
        ],
        "Random Forest": [
            ("n_estimators", make_integer_parser(10), 100, "number of trees, integer >= 10"),
            ("max_depth", make_integer_parser(1, True), None, "integer >= 1 or None"),
            ("min_samples_leaf", make_integer_parser(1), 1, "integer >= 1"),
            ("max_features", parse_max_features_text, 1.0, "fraction like 0.5, integer, sqrt, log2 or None"),
        ],
        "Gradient Boosting (GBM)": [
            ("n_estimators", make_integer_parser(10), 100, "number of trees, integer >= 10"),
            ("learning_rate", make_float_parser(0, 1), 0.1, "between 0 and 1, smaller needs more trees"),
            ("max_depth", make_integer_parser(1), 3, "integer >= 1"),
            ("subsample", make_float_parser(0, 1), 1.0, "fraction of rows per tree, (0, 1]"),
            ("min_samples_leaf", make_integer_parser(1), 1, "integer >= 1"),
        ],
        "Neural Network (MLP)": [
            ("hidden_layer_sizes", parse_hidden_layers_text, (100,),
             "one number per hidden layer, e.g. 64,32 = 2 layers; 128 = 1 layer"),
            ("activation", make_choice_parser(("relu", "tanh", "logistic", "identity")), "relu",
             "relu, tanh, logistic or identity"),
            ("solver", make_choice_parser(("adam", "sgd", "lbfgs")), "adam",
             "adam, sgd or lbfgs (lbfgs ignores batch_size and learning_rate_init)"),
            ("alpha", make_float_parser(0, 10), 1e-4, "L2 penalty, (0, 10]"),
            ("learning_rate_init", make_float_parser(0, 1), 1e-3, "(0, 1]"),
            ("batch_size", make_integer_parser(1), 200, "rows per update, integer >= 1"),
            ("max_iter", make_integer_parser(50), 200, "integer >= 50"),
        ],
        "XGBoost": [
            ("n_estimators", make_integer_parser(10), 300, "number of trees, integer >= 10"),
            ("learning_rate", make_float_parser(0, 1), 0.05, "between 0 and 1"),
            ("max_depth", make_integer_parser(1), 6, "integer >= 1"),
            ("subsample", make_float_parser(0, 1), 0.8, "fraction of rows per tree, (0, 1]"),
            ("colsample_bytree", make_float_parser(0, 1), 0.8, "fraction of columns per tree, (0, 1]"),
            ("min_child_weight", make_float_parser(0, 1000), 1, "number > 0"),
        ],
    }


# ------------------------------------------------------------------------------------
# FUNCTION: ask_for_hyperparameter_value
# PURPOSE : Asks the user for ONE setting value, repeating until the answer is valid.
# MAIN TASKS:
#   1. Show the question with the default value.
#   2. Empty answer -> keep the default.
#   3. Otherwise check the typed text with the parser; on error explain and ask again.
# INPUT   : prompt (str)                  - the question text (name and hint of the setting)
#           parser (Callable[[str], Any]) - checks and converts the typed text
#           default (Any)                 - value used when the user presses Enter
# OUTPUT  : Any - the chosen value
# ------------------------------------------------------------------------------------
# >>> [ask_for_hyperparameter_value] Ask the user for one hyperparameter value (Enter keeps the default)
@log_pipeline_step("Ask the user for one hyperparameter value (Enter keeps the default)")
def ask_for_hyperparameter_value(prompt: str, parser: Callable[[str], Any], default: Any) -> Any:
    while True:
        raw = input(f"  {prompt} [default {default}]: ").strip()
        if raw == "":
            return default
        try:
            return parser(raw)
        except ValueError as e:
            print(f"    invalid input ({e}). Try again.")


# ------------------------------------------------------------------------------------
# FUNCTION: score_model_with_cross_validation
# PURPOSE : Measures how good a model is on the training data only.
# MAIN TASKS:
#   1. Run cross-validation with the given splitter and metric.
#   2. Return the average score and its spread across folds.
# INPUT   : model (BaseEstimator)     - the (unfitted) model
#           x_train (pd.DataFrame)    - training features
#           y_train (pd.Series)       - training target
#           splitter (Union[KFold, StratifiedKFold]) - how to cut the data into folds
#           scoring (str)             - "r2" (regression) or "f1_macro" (classification)
# OUTPUT  : Tuple[float, float] - (mean score, standard deviation of the score)
# ------------------------------------------------------------------------------------
# >>> [score_model_with_cross_validation] Score one model with cross-validation on the training data
@log_pipeline_step("Score one model with cross-validation on the training data")
def score_model_with_cross_validation(
        model: BaseEstimator, x_train: pd.DataFrame, y_train: pd.Series,
        splitter: Union[KFold, StratifiedKFold, RepeatedKFold, RepeatedStratifiedKFold],
        scoring: str) -> Tuple[float, float]:
    s = cross_val_score(model, x_train, y_train, cv=splitter, scoring=scoring,
                        n_jobs=-1, error_score="raise")
    return s.mean(), s.std()


# ------------------------------------------------------------------------------------
# FUNCTION: build_random_search_spaces
# PURPOSE : Defines, for every tunable model, the ranges the automatic randomized search
#           draws from (hidden layers, activation, learning rate, depth, ...).
# INPUT   : (none)
# OUTPUT  : Dict[str, Dict[str, Any]] - model name -> {setting: list of values or distribution}
# ------------------------------------------------------------------------------------
# >>> [build_random_search_spaces] Search spaces for the automatic randomized search
@log_pipeline_step("Search spaces for the automatic randomized search")
def build_random_search_spaces() -> Dict[str, Dict[str, Any]]:
    forest = {"n_estimators": randint(100, 500), "max_depth": [None, 5, 10, 20, 30],
              "min_samples_leaf": randint(1, 15), "max_features": ["sqrt", "log2", 0.3, 0.5, 0.8, 1.0]}
    return {
        "Decision Tree": {"max_depth": randint(2, 30), "min_samples_leaf": randint(1, 30),
                          "min_samples_split": randint(2, 40)},
        "Random Forest": dict(forest),
        "Gradient Boosting (GBM)": {"n_estimators": randint(100, 400), "learning_rate": loguniform(0.01, 0.3),
                                    "max_depth": randint(2, 6), "subsample": uniform(0.6, 0.4),
                                    "min_samples_leaf": randint(1, 20)},
        "XGBoost": {"n_estimators": randint(100, 600), "learning_rate": loguniform(0.01, 0.3),
                    "max_depth": randint(3, 10), "subsample": uniform(0.6, 0.4),
                    "colsample_bytree": uniform(0.5, 0.5), "min_child_weight": randint(1, 10),
                    "reg_lambda": loguniform(0.1, 10)},
        "Neural Network (MLP)": {
            "hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (128, 64), (64, 64), (128, 64, 32), (64, 32, 16)],
            "activation": ["relu", "tanh", "logistic"], "alpha": loguniform(1e-5, 1e-1),
            "learning_rate_init": loguniform(1e-4, 1e-2), "batch_size": [32, 64, 128, 256]},
    }


# ------------------------------------------------------------------------------------
# FUNCTION: search_hyperparameters_automatically
# PURPOSE : Tries random combinations of a model's settings and returns the best one,
#           scored by cross-validation on the TRAINING data only.
# MAIN TASKS:
#   1. Add the pipeline prefix to every setting name; cap n_iter for a pure grid.
#   2. Run RandomizedSearchCV (failed combinations score NaN instead of crashing).
#   3. If every combination failed, keep the defaults.
# INPUT   : model, space, x_train, y_train, splitter, scoring, prefix, n_iter
# OUTPUT  : Tuple[BaseEstimator, Any, float, float]
#           (best unfitted model, its settings, mean score, std of the score)
# ------------------------------------------------------------------------------------
# >>> [search_hyperparameters_automatically] Randomized search over a model's hyperparameters (cross-validated on the training data)
@log_pipeline_step("Randomized search over a model's hyperparameters (cross-validated on the training data)")
def search_hyperparameters_automatically(
        model: BaseEstimator, space: Dict[str, Any], x_train: pd.DataFrame, y_train: pd.Series,
        splitter: Any, scoring: Any, prefix: str, n_iter: int) -> Tuple[BaseEstimator, Any, float, float]:
    space = {prefix + k: v for k, v in space.items()}
    if all(isinstance(v, list) for v in space.values()):        # a pure grid: more tries than combinations is an error
        n_iter = min(n_iter, int(np.prod([len(v) for v in space.values()])))
    search = RandomizedSearchCV(model, space, n_iter=n_iter, cv=splitter, scoring=scoring,
                                n_jobs=-1, random_state=42, refit=False, error_score=np.nan)
    search.fit(x_train, y_train)
    if np.isnan(search.best_score_):
        print("  Every combination failed to run, keeping the default settings.")
        return clone(model), "defaults", -np.inf, 0.0
    best_params = {k[len(prefix):]: v for k, v in search.best_params_.items()}
    std = float(search.cv_results_["std_test_score"][search.best_index_])
    return clone(model).set_params(**search.best_params_), best_params, float(search.best_score_), std

# >>> [choose_tuning_setup] Metric, folds and parameter prefix used while tuning
def choose_tuning_setup(task: str, y_train: pd.Series) -> Tuple[Any, str, Any, str]:
    y = pd.Series(y_train)
    prefix = "model__regressor__" if task == "regression" else "model__"
    if task == "regression":
        scoring, label = "r2", "R2"
    elif y.nunique() == 2:
        minority = int(y.value_counts().idxmin())
        scoring = make_scorer(average_precision_score, response_method="predict_proba", pos_label=minority)
        label = "PR-AUC"
    else:
        scoring, label = "f1_macro", "macro-F1"
    n = len(y)
    folds = 5 if n <= 10000 else 3
    if task == "regression":
        kf = KFold(n_splits=folds, shuffle=True, random_state=42)
    else:
        folds = min(folds, int(y.value_counts().min()))
        kf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    if n < SMALL_DATASET_ROWS:
        kf = (RepeatedKFold(n_splits=folds, n_repeats=CV_REPEATS_SMALL_DATA, random_state=42)
              if task == "regression" else
              RepeatedStratifiedKFold(n_splits=folds, n_repeats=CV_REPEATS_SMALL_DATA, random_state=42))
    return scoring, label, kf, prefix


# ------------------------------------------------------------------------------------
# FUNCTION: tune_model_hyperparameters_interactively
# PURPOSE : Optionally lets the user tune the chosen model: an automatic randomized
#           search and/or the user's own typed values. Keeps the best-scoring settings.
# MAIN TASKS:
#   1. Do nothing for models that have no manual settings (linear models already tune
#      their own alpha) or when the user answers "no".
#   2. Score the model with default settings (cross-validation on TRAIN only; the test
#      set is never used here). Classification with two classes is scored by PR-AUC.
#   3. Ask: [a] automatic randomized search or [m] type own values.
#   4. Repeat the manual step as often as the user wants; keep a combination only if it
#      beats the best so far.
#   5. Print the chosen settings and their score; return the best (unfitted) model.
# INPUT   : model_name (str)        - name of the chosen model
#           model (BaseEstimator)   - the chosen model (unfitted, inside the full pipeline)
#           x_train (pd.DataFrame)  - RAW training features
#           y_train (pd.Series)     - training target
#           task (str)              - "regression" or "classification"
# OUTPUT  : BaseEstimator - the model with the best settings found (the original model
#           if the user did not tune)
# ------------------------------------------------------------------------------------
# >>> [tune_model_hyperparameters_interactively] Optionally tune the chosen model: automatic randomized search and/or the user's own values
@log_pipeline_step("Optionally tune the chosen model: automatic randomized search and/or the user's own values")
def tune_model_hyperparameters_interactively(
        model_name: str, model: BaseEstimator,
        x_train: pd.DataFrame, y_train: pd.Series,
        task: str = "regression") -> BaseEstimator:
    tunable = build_tunable_hyperparameter_table()
    spaces = build_random_search_spaces()
    if model_name not in tunable:
        print(f"\n{model_name} has no manual hyperparameters here (it is already tuned by cross-validation, or has none).")
        return model
    if input(f"\nDo you want to tune {model_name}? (y/N): ").strip().lower() != "y":
        return model

    scoring, label, kf, prefix = choose_tuning_setup(task, y_train)

    current = model.get_params()
    best_model, best_params = clone(model), "defaults"
    best_mean, best_std = score_model_with_cross_validation(best_model, x_train, y_train, kf, scoring)
    print(f"Default settings: CV {label} = {best_mean:.4f} (+/- {best_std:.4f})")

    mode = ""
    while mode not in ("a", "m"):
        mode = input("\nHow do you want to tune?\n"
                     "  [a] automatic randomized search\n"
                     "  [m] I will type my own values\n"
                     "Select a or m: ").strip().lower()
    try_manual = mode == "m"
    if mode == "a":
        raw = input("How many random combinations should be tried? [default 20]: ").strip()
        n_iter = int(raw) if raw.isdigit() and int(raw) >= 1 else 20
        print(f"  This trains about {n_iter * kf.get_n_splits()} models; large data can take long.")
        cand, cand_params, mean, std = search_hyperparameters_automatically(
            model, spaces[model_name], x_train, y_train, kf, scoring, prefix, n_iter)
        if mean > best_mean:
            best_model, best_params, best_mean, best_std = cand, cand_params, mean, std
            print(f"Automatic search found better settings: {best_params}")
            print(f"  CV {label} = {best_mean:.4f} (+/- {best_std:.4f})")
        else:
            print(f"Automatic search did not beat the default ({best_mean:.4f}).")
        try_manual = input("Do you also want to type your own values? (y/N): ").strip().lower() == "y"

    while try_manual:
        print(f"\nEnter values for {model_name} (press Enter to keep the default):")
        params = {prefix + p: ask_for_hyperparameter_value(f"{p} - {hint}", parser, current[prefix + p])
                  for p, parser, _default, hint in tunable[model_name]}
        candidate = clone(model).set_params(**params)
        try:
            mean, std = score_model_with_cross_validation(candidate, x_train, y_train, kf, scoring)
            print(f"Your values: CV {label} = {mean:.4f} (+/- {std:.4f})")
            if mean > best_mean:
                best_model, best_mean, best_std = candidate, mean, std
                best_params = {k[len(prefix):]: v for k, v in params.items()}
                print("  -> better than the best so far, kept.")
            else:
                print(f"  -> not better than the best so far ({best_mean:.4f}), discarded.")
        except Exception as e:
            print(f"These values failed to run: {e}")
        if input("Try another set of values? (y/N): ").strip().lower() != "y":
            break

    print(f"\nChosen settings: {best_params}")
    print(f"Chosen CV {label} (training data only): {best_mean:.4f}")
    return best_model


# =====================================================================================
#  STAGE 5 (CLASSIFICATION) - THE MODEL TOURNAMENT
# =====================================================================================

# ------------------------------------------------------------------------------------
# FUNCTION: build_classification_model_registry
# PURPOSE : Creates all candidate classification models for the tournament.
# MAIN TASKS:
#   1. Logistic Regression: its regularisation strength C is tuned by cross-validation
#      inside each fold (like alpha for Ridge/Lasso).
#   2. Add Gaussian Naive Bayes, Decision Tree, Random Forest, Gradient
#      Boosting, XGBoost and the Neural Network (MLP).
#   3. Technique "cost" (cost-sensitive learning): class weights are applied, and the
#      models that cannot take class weights are left out of the tournament.
#   4. Technique "ensemble": Balanced Random Forest and Easy Ensemble are added.
# INPUT   : n_samples (int)   - number of training rows
#           technique (str)   - the chosen imbalance technique ("none", "threshold",
#                               "under", "over", "smote", "ensemble" or "cost")
#           counts (Optional[pd.Series]) - number of training rows of each class
# OUTPUT  : Dict[str, BaseEstimator] - model name -> unfitted model
# ------------------------------------------------------------------------------------
# >>> [build_classification_model_registry] Create the list of candidate classification models
@log_pipeline_step("Create the list of candidate classification models")
def build_classification_model_registry(n_samples: int, technique: str = "none",
                                        counts: Optional[pd.Series] = None) -> Dict[str, BaseEstimator]:
    cost = technique == "cost"
    cw = "balanced" if cost else None
    n_classes = 2 if counts is None else len(counts)
    spw = 1.0                                   # XGBoost weight of class 1 (two classes only)
    if cost and n_classes == 2:
        spw = float(counts.get(0, 1)) / float(counts.get(1, 1))
    inner_cv = 5 if n_samples >= 200 else 3

    models: Dict[str, BaseEstimator] = {
        "Logistic Regression": LogisticRegressionCV(
            Cs=np.logspace(-4, 4, 20), cv=inner_cv, scoring=make_scorer(f1_score, average="macro"),
            max_iter=5000, class_weight=cw, n_jobs=1),
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight=cw),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100, class_weight=cw),
        "Gradient Boosting (GBM)": GradientBoostingClassifier(random_state=42),
        "XGBoost": XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=1, scale_pos_weight=spw,
                                 random_state=42, n_jobs=1),
        "Neural Network (MLP)": MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=1e-3,
            early_stopping=n_samples >= 1000, n_iter_no_change=15, max_iter=500, random_state=42),
    }
    if cost:
        # these cannot take class weights through a plain pipeline, so comparing them would be unfair
        for name in ("Gaussian Naive Bayes", "Gradient Boosting (GBM)", "Neural Network (MLP)"):
            models.pop(name)
        if n_classes > 2:                       # scale_pos_weight exists for two classes only
            models.pop("XGBoost")
        print("Cost-sensitive learning: models without class-weight support were left out of the tournament.")
    elif technique == "ensemble":
        models.update(build_imbalance_ensemble_models())
    return models


# ------------------------------------------------------------------------------------
# FUNCTION: choose_classification_evaluation_strategy
# PURPOSE : Decides how every classifier will be scored.
# MAIN TASKS:
#   1. Standard mode: up to 10,000 rows -> 5-fold; up to 50,000 -> 3-fold; above ->
#      one stratified 80/20 split. Exhaustive mode: always 5-fold.
#   2. Never use more folds than the size of the smallest class.
#   3. Stop with an error if the smallest class is too small for cross-validation.
# INPUT   : n_samples (int)       - number of training rows
#           standard (bool)       - True for Standard mode
#           counts (pd.Series)    - number of training rows of each class
# OUTPUT  : Tuple[str, Optional[StratifiedKFold]] - (strategy name, the stratified fold
#           splitter, or None for the single split)
# ------------------------------------------------------------------------------------
# >>> [choose_classification_evaluation_strategy] Choose 5-fold, 3-fold or a single split for scoring the classifiers
@log_pipeline_step("Choose 5-fold, 3-fold or a single split for scoring the classifiers")
def choose_classification_evaluation_strategy(
        n_samples: int, standard: bool,
        counts: pd.Series) -> Tuple[str, Optional[Union[StratifiedKFold, RepeatedStratifiedKFold]]]:
    if n_samples < SMALL_DATASET_ROWS:       # small data: repeat the stratified split to steady the score
        k = min(5, int(counts.min()))
        if k < 2:
            raise ValueError("Not enough rows in the smallest class for cross-validation.")
        return (f"repeated {k}-fold x{CV_REPEATS_SMALL_DATA}",
                RepeatedStratifiedKFold(n_splits=k, n_repeats=CV_REPEATS_SMALL_DATA, random_state=42))
    if standard and n_samples > 50000:
        strategy, k = "single-split", None
    elif standard and n_samples > 10000:
        strategy, k = "3-fold", 3
    else:
        strategy, k = "5-fold", 5
    kf = None
    if k is not None:
        k = min(k, int(counts.min()))
        if k < 2:
            raise ValueError("Not enough rows in the smallest class for cross-validation.")
        kf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    return strategy, kf


# ------------------------------------------------------------------------------------
# FUNCTION: print_class_balance
# PURPOSE : Shows how the classes are distributed and warns about imbalance.
# MAIN TASKS:
#   1. Print the share of training rows in each class.
#   2. If imbalanced, say that the user will choose an imbalance technique next, and that
#      two-class problems are ranked by PR-AUC, the others by macro-F1.
# INPUT   : counts (pd.Series)  - number of training rows of each class
#           imbalanced (bool)   - True when the biggest class is at least 3x the smallest
# OUTPUT  : None (prints to the screen)
# ------------------------------------------------------------------------------------
# >>> [print_class_balance] Print the share of each class and warn when the classes are imbalanced
@log_pipeline_step("Print the share of each class and warn when the classes are imbalanced")
def print_class_balance(counts: pd.Series, imbalanced: bool) -> None:
    print("\nClass balance (share of training rows per class):")
    print((counts / counts.sum()).round(3).to_string())
    if imbalanced:
        print("Imbalanced classes: you will choose a technique for them next. "
              "Two-class problems are ranked by PR-AUC, others by macro-F1.")


# >>> [collect_validation_scores_from_fold_models] Validation scores for the PR curves
def collect_validation_scores_from_fold_models(
        estimators: List[BaseEstimator], splitter: Any, x_train: pd.DataFrame,
        y_train: pd.Series, minority: int) -> Tuple[np.ndarray, np.ndarray]:
    y_all = np.asarray(y_train)
    per_repeat = splitter.n_splits if hasattr(splitter, "n_splits") else splitter.cvargs["n_splits"]
    y_parts: List[np.ndarray] = []
    score_parts: List[np.ndarray] = []
    for fold_number, ((_, val_idx), est) in enumerate(zip(splitter.split(x_train, y_all), estimators)):
        if fold_number >= per_repeat:
            break
        column = list(est.classes_).index(minority)
        score_parts.append(est.predict_proba(x_train.iloc[val_idx])[:, column])
        y_parts.append((y_all[val_idx] == minority).astype(int))
    return np.concatenate(y_parts), np.concatenate(score_parts)


# >>> [plot_model_precision_recall_curves_with_roc_auc] Draw the precision-recall curves of all models, with each model's ROC-AUC in the corner
@log_pipeline_step("Draw the precision-recall curves of all models, with each model's ROC-AUC in the corner")
def plot_model_precision_recall_curves_with_roc_auc(
        curve_data: Dict[str, Tuple[np.ndarray, np.ndarray]], order: List[str], pos_name: str) -> None:
    fig, ax = plt.subplots(figsize=(13, 7))
    roc_lines: List[str] = []
    prevalence = None
    for name in order:
        if name not in curve_data:
            continue
        y_bin, score = curve_data[name]
        prevalence = float(y_bin.mean())
        prec, rec, _ = precision_recall_curve(y_bin, score)
        ap = average_precision_score(y_bin, score)
        auc = roc_auc_score(y_bin, score)
        ax.plot(rec, prec, lw=1.8, label=f"{name} (PR-AUC {ap:.3f})")
        roc_lines.append(f"{name[:26]:<26} {auc:.3f}")
    if prevalence is not None:
        ax.axhline(prevalence, ls="--", color="grey", label=f"no-skill = {prevalence:.4f}")
    ax.text(0.015, 0.02, "ROC-AUC of each model\n" + "\n".join(roc_lines),
            transform=ax.transAxes, fontsize=8.5, family="monospace", va="bottom", ha="left",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))
    ax.set(xlabel="Recall (share of the real positives that are caught)",
           ylabel="Precision (share of the alerts that are real)",
           xlim=(0, 1.01), ylim=(0, 1.02),
           title=f"Precision-recall curves of all models - positive class: '{pos_name}'\n"
                 "(validation data of the tournament; choose the model that is best at the recall you need)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    plt.tight_layout()
    plt.show()

# >>> [score_classification_models] Score every classifier (PR-AUC for 2 classes, macro-F1 otherwise)
@log_pipeline_step("Score every classifier and rank them")
def score_classification_models(
        x_train: pd.DataFrame, y_train: pd.Series, standard: bool, preprocessor: Pipeline,
        dropped_columns: Optional[List[str]] = None, technique: str = "none", sampler: Any = None,
        on_progress: Optional[Callable[..., None]] = None) -> Tuple[Any, ...]:
    n_samples = len(x_train)
    counts = pd.Series(y_train).value_counts()
    strategy, kf = choose_classification_evaluation_strategy(n_samples, standard, counts)
    models = {name: make_full_model_pipeline(preprocessor, dropped_columns or [], model, sampler)
              for name, model in build_classification_model_registry(n_samples, technique, counts).items()}
    is_binary = len(counts) == 2
    minority = int(counts.idxmin())
    scoring: Dict[str, Any] = {"f1_macro": "f1_macro", "accuracy": "accuracy"}
    if is_binary:       # threshold-independent score of the minority class
        scoring["pr_auc"] = make_scorer(average_precision_score, response_method="predict_proba",
                                        pos_label=minority)
    if strategy == "single-split":
        X_tr, X_val, y_tr, y_val = train_test_split(
            x_train, y_train, test_size=0.20, stratify=y_train, random_state=42)

    rows: List[Dict[str, Any]] = []
    failed: Dict[str, str] = {}
    curve_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}    # model name -> (minority flags, minority scores)
    for i, (name, model) in enumerate(models.items()):
        if on_progress:
            on_progress(i, len(models), name)
        started = time.time()
        try:
            if strategy == "single-split":
                m = clone(model).fit(X_tr, y_tr)
                pred = m.predict(X_val)
                f1, std = f1_score(y_val, pred, average="macro"), 0.0
                acc = accuracy_score(y_val, pred)
                if is_binary:
                    col = list(m.classes_).index(minority)
                    val_score = m.predict_proba(X_val)[:, col]
                    val_flags = (np.asarray(y_val) == minority).astype(int)
                    pr = average_precision_score(val_flags, val_score)
                    curve_data[name] = (val_flags, val_score)
            else:
                s = cross_validate(model, x_train, y_train, cv=kf, scoring=scoring,
                                   n_jobs=-1, error_score="raise", return_estimator=is_binary)
                f1, std = s["test_f1_macro"].mean(), s["test_f1_macro"].std()
                acc = s["test_accuracy"].mean()
                if is_binary:
                    pr = s["test_pr_auc"].mean()
                    curve_data[name] = collect_validation_scores_from_fold_models(
                        s["estimator"], kf, x_train, y_train, minority)
            if not np.isfinite(f1):
                raise ValueError(f"the score is {f1}")
        except Exception as error:
            failed[name] = f"{type(error).__name__}: {str(error)[:200]}"
            continue
        row = {"model": name, "cv_f1_macro_mean": f1, "cv_f1_macro_std": std, "cv_accuracy_mean": acc}
        if is_binary:
            row["cv_pr_auc_mean"] = pr
        row["seconds"] = round(time.time() - started, 1)
        rows.append(row)

    report_failed_models_and_check_any_succeeded(failed, len(rows))
    rank_column = "cv_pr_auc_mean" if is_binary else "cv_f1_macro_mean"
    leaderboard = pd.DataFrame(rows).sort_values(by=rank_column, ascending=False).reset_index(drop=True)
    return leaderboard, models, curve_data, failed, strategy, rank_column


# ------------------------------------------------------------------------------------
# FUNCTION: rank_classification_models_by_cross_validation
# PURPOSE : The classification "tournament": scores every candidate on the training data
#           only. Two-class problems are ranked by PR-AUC of the minority class (it does
#           not depend on the threshold); other problems by macro-F1.
# MAIN TASKS:
#   1. Count the classes and detect imbalance.
#   2. Choose the scoring strategy (stratified k-fold or one stratified split).
#   3. Create the candidate models, each inside the full pipeline (preprocessing and the
#      optional sampler are re-fitted in every fold, so there is no leakage).
#   4. Score every model: macro-F1 (mean and spread), accuracy and (two classes) PR-AUC;
#      failed models are reported, not hidden.
#   5. Sort into a leaderboard, print it, let the user keep the top model or pick another,
#      and return it with the (unfitted) chosen model.
# INPUT   : x_train (pd.DataFrame) - RAW training features
#           y_train (pd.Series)    - training classes as numbers 0..k-1
#           standard (bool)        - True for Standard mode, False for Exhaustive mode
#           preprocessor (Pipeline), dropped_columns (List[str])
#           technique (str)        - the chosen imbalance technique
#           sampler (Any)          - the under/over/SMOTE sampler, or None
# OUTPUT  : Tuple[pd.DataFrame, BaseEstimator, str]
#           (leaderboard, chosen unfitted model, chosen model's name)
# ------------------------------------------------------------------------------------
# >>> [rank_classification_models_by_cross_validation] Tournament: score every classifier with cross-validation and pick the best macro-F1
@log_pipeline_step("Tournament: score every classifier with cross-validation and pick the best macro-F1")
def rank_classification_models_by_cross_validation(
        x_train: pd.DataFrame, y_train: pd.Series,
        standard: bool = False, preprocessor: Optional[Pipeline] = None,
        dropped_columns: Optional[List[str]] = None, technique: str = "none",
        sampler: Any = None) -> Tuple[pd.DataFrame, BaseEstimator, str]:
    counts = pd.Series(y_train).value_counts()
    print_class_balance(counts, counts.max() / counts.min() >= 3)

    leaderboard, models, curve_data, _failed, _strategy, _rank = score_classification_models(
        x_train, y_train, standard, preprocessor, dropped_columns, technique, sampler)
    leaderboard = leaderboard.drop(columns="seconds")
    is_binary = len(counts) == 2
    minority = int(counts.idxmin())
    print(f"\nModels are ranked by {'PR-AUC of the minority class (independent of the threshold)' if is_binary else 'macro-F1'}.")
    best_model_name = leaderboard.loc[0, "model"]

    print("\n" + "=" * 60)
    print("🏆 TOURNAMENT RESULTS (classification) 🏆")
    print("=" * 60)
    print(leaderboard.to_string())
    if is_binary and curve_data:
        print("\nShowing the precision-recall curves of all models (close the window to continue)...")
        plot_model_precision_recall_curves_with_roc_auc(
            curve_data, list(leaderboard["model"]), str(minority))
    choice = input("Use the top model in the leaderboard? (Y/n): ").strip().lower()
    if choice != "n":
        return leaderboard, models[best_model_name], best_model_name

    while True:
        raw = input(f"Enter the index (0-{len(leaderboard) - 1}) of the model you want to use: ").strip()
        if raw.isdigit() and int(raw) < len(leaderboard):
            best_model_name = leaderboard.loc[int(raw), "model"]
            return leaderboard, models[best_model_name], best_model_name
        print("Invalid index. Try again.")


# =====================================================================================
#  STAGE 7 - CONFUSION MATRIX, ROC / PRECISION-RECALL CURVES, DECISION THRESHOLD
# =====================================================================================

# ------------------------------------------------------------------------------------
# FUNCTION: ask_for_fraction_between_0_and_1
# PURPOSE : Asks for a number greater than 0 and at most 1, repeating until it is valid.
# MAIN TASKS:
#   1. Show the question and read the answer.
#   2. If it is not a number in (0, 1], explain and ask again.
# INPUT   : prompt (str) - the question text
# OUTPUT  : float        - the valid number
# ------------------------------------------------------------------------------------
# >>> [ask_for_fraction_between_0_and_1] Ask the user for a number between 0 and 1
@log_pipeline_step("Ask the user for a number between 0 and 1")
def ask_for_fraction_between_0_and_1(prompt: str) -> float:
    while True:
        try:
            v = float(input(prompt).strip())
            if 0 < v <= 1:
                return v
        except ValueError:
            pass
        print("  Enter a number between 0 and 1.")


# ------------------------------------------------------------------------------------
# FUNCTION: print_confusion_matrix_and_precision_recall_report
# PURPOSE : Shows exactly where the classifier is right and wrong.
# MAIN TASKS:
#   1. Print the confusion matrix (rows = true class, columns = predicted class).
#   2. Print precision, recall, F1 and number of cases for every class, plus the average.
#   3. Two classes: print TP, FP, FN, TN for the positive class with the precision,
#      recall and false-alarm-rate formulas.
#   4. Draw three confusion matrices: counts, row-normalised (diagonal = recall) and
#      column-normalised (diagonal = precision).
# INPUT   : y_true (np.ndarray) - true classes as numbers
#           pred (np.ndarray)   - predicted classes as numbers
#           labels (np.ndarray) - all class numbers, e.g. [0, 1, 2]
#           names (List[str])   - class names in the order of `labels`
#           pos (Optional[int]) - number of the positive class (two classes only)
#           title (str)         - text used in headings, e.g. "test set"
# OUTPUT  : None (prints and shows a plot)
# ------------------------------------------------------------------------------------
# >>> [print_confusion_matrix_and_precision_recall_report] Print the confusion matrix with precision and recall and draw the matrix plots
@log_pipeline_step("Print the confusion matrix with precision and recall and draw the matrix plots")
def print_confusion_matrix_and_precision_recall_report(
        y_true: np.ndarray, pred: np.ndarray, labels: np.ndarray, names: List[str],
        pos: Optional[int] = None, title: str = "test set") -> None:
    cm = confusion_matrix(y_true, pred, labels=labels)
    print(f"\nConfusion matrix ({title}) - rows: true class, columns: predicted class")
    print(pd.DataFrame(cm, index=[f"true {n}" for n in names],
                       columns=[f"pred {n}" for n in names]).to_string())

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, pred, labels=labels, zero_division=0)
    table = pd.DataFrame({"precision": prec, "recall": rec, "f1": f1, "support": support}, index=names)
    table.loc["macro avg"] = [prec.mean(), rec.mean(), f1.mean(), support.sum()]
    print("\nPrecision / recall per class:")
    print(table.round(4).to_string())

    if pos is not None:                                   # two classes: spell out the four cells
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[1 - pos, pos]).ravel()
        print(f"\nPositive class = '{names[pos]}':  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
        print(f"  Precision = TP/(TP+FP) = {tp / max(tp + fp, 1):.4f}  (of the cases flagged positive, how many really are)")
        print(f"  Recall    = TP/(TP+FN) = {tp / max(tp + fn, 1):.4f}  (of the real positives, how many were caught)")
        print(f"  False alarm rate = FP/(FP+TN) = {fp / max(fp + tn, 1):.4f}")

    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    panels = [(None, "d", "Counts"),
              ("true", ".2f", "Row-normalised (diagonal = recall)"),
              ("pred", ".2f", "Column-normalised (diagonal = precision)")]
    for a, (norm, fmt, ttl) in zip(ax, panels):
        ConfusionMatrixDisplay.from_predictions(
            y_true, pred, labels=labels, display_labels=names, normalize=norm,
            values_format=fmt, xticks_rotation=45, colorbar=False, ax=a)
        a.set_title(ttl)
    plt.suptitle(f"Confusion matrices ({title})")
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------------------------------
# FUNCTION: plot_roc_precision_recall_and_threshold_curves
# PURPOSE : Draws the three standard views of a two-class classifier side by side.
# MAIN TASKS:
#   1. ROC curve with its AUC (how well positives are ranked above negatives).
#   2. Precision-recall curve with its average precision and the "no-skill" level
#      (the share of positives).
#   3. Precision, recall and F1 against the threshold.
#   4. If a threshold is given, mark it in red on all three.
# INPUT   : y_bin (np.ndarray)  - 1 for the real positives, 0 for the others
#           score (np.ndarray)  - the model's probability of the positive class
#           pos_name (str)      - name of the positive class (for titles)
#           title (str)         - heading text, e.g. "Test set"
#           thr (Optional[float]) - threshold to mark in red
# OUTPUT  : None (shows a plot)
# ------------------------------------------------------------------------------------
# >>> [plot_roc_precision_recall_and_threshold_curves] Draw the ROC curve, the precision-recall curve and precision/recall/F1 versus threshold
@log_pipeline_step("Draw the ROC curve, the precision-recall curve and precision/recall/F1 versus threshold")
def plot_roc_precision_recall_and_threshold_curves(
        y_bin: np.ndarray, score: np.ndarray, pos_name: str, title: str,
        thr: Optional[float] = None) -> None:
    fpr, tpr, _ = roc_curve(y_bin, score)
    prec, rec, thr_pr = precision_recall_curve(y_bin, score)
    auc = roc_auc_score(y_bin, score)
    ap = average_precision_score(y_bin, score)
    prevalence = y_bin.mean()
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)

    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    ax[0].plot(fpr, tpr)
    ax[0].plot([0, 1], [0, 1], "--", color="grey", label="random guessing")
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)",
              title=f"ROC curve (AUC = {auc:.3f})")

    ax[1].plot(rec, prec)
    ax[1].axhline(prevalence, ls="--", color="grey", label=f"no-skill = {prevalence:.3f}")
    ax[1].set(xlabel="Recall", ylabel="Precision", title=f"Precision-recall curve (AP = {ap:.3f})")

    ax[2].plot(thr_pr, prec[:-1], label="precision")
    ax[2].plot(thr_pr, rec[:-1], label="recall")
    ax[2].plot(thr_pr, f1[:-1], ":", label="F1")
    ax[2].set(xlabel=f"Threshold on P('{pos_name}')", title="Precision, recall and F1 vs threshold")

    if thr is not None:                                    # mark the chosen operating point
        flagged = score >= thr
        tp = int((flagged & (y_bin == 1)).sum())
        p_t = tp / max(int(flagged.sum()), 1)
        r_t = tp / max(int((y_bin == 1).sum()), 1)
        fpr_t = int((flagged & (y_bin == 0)).sum()) / max(int((y_bin == 0).sum()), 1)
        ax[0].scatter([fpr_t], [r_t], color="red", zorder=5, label=f"threshold {thr:.3f}")
        ax[1].scatter([r_t], [p_t], color="red", zorder=5, label=f"threshold {thr:.3f}")
        ax[2].axvline(thr, color="red", ls="--", label=f"threshold {thr:.3f}")

    for a in ax:
        a.legend(loc="best")
        a.grid(alpha=0.3)
    plt.suptitle(f"{title} - positive class: '{pos_name}'")
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------------------------------
# FUNCTION: plot_interactive_precision_recall_curve_with_hover
# PURPOSE : Draws the precision-recall curve so the user can read the threshold of any
#           point by moving the mouse over the curve.
# MAIN TASKS:
#   1. Draw the precision-recall curve with the "no-skill" line and a box showing the
#      ROC-AUC and the PR-AUC (average precision).
#   2. If a threshold is given, mark it with a red dot.
#   3. While the mouse moves: find the nearest curve point (in screen pixels) and show
#      its threshold, precision, recall, F1 and number of flagged cases.
#   4. Show the window (the program waits until it is closed).
# INPUT   : y_bin (np.ndarray)  - 1 for the real positives, 0 for the others
#           score (np.ndarray)  - the model's probability of the positive class
#           pos_name (str)      - name of the positive class (for the title)
#           title (str)         - heading text
#           thr (Optional[float]) - threshold to mark in red
# OUTPUT  : None (shows an interactive plot)
# ------------------------------------------------------------------------------------
# >>> [plot_interactive_precision_recall_curve_with_hover] Draw the precision-recall curve with ROC-AUC; hovering shows the threshold of each point
@log_pipeline_step("Draw the precision-recall curve with ROC-AUC; hovering shows the threshold of each point")
def plot_interactive_precision_recall_curve_with_hover(
        y_bin: np.ndarray, score: np.ndarray, pos_name: str, title: str,
        thr: Optional[float] = None) -> None:
    prec, rec, thr_pr = precision_recall_curve(y_bin, score)
    roc_auc = roc_auc_score(y_bin, score)
    ap = average_precision_score(y_bin, score)
    prevalence = y_bin.mean()
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)

    # the last point of the curve (recall 0, precision 1) has no threshold, so drop it
    px, py = rec[:-1], prec[:-1]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(rec, prec, lw=2, label="precision-recall curve")
    ax.axhline(prevalence, ls="--", color="grey", label=f"no-skill level = {prevalence:.3f}")
    ax.text(0.03, 0.05, f"ROC-AUC = {roc_auc:.3f}\nPR-AUC (average precision) = {ap:.3f}",
            transform=ax.transAxes, fontsize=11,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.9))

    if thr is not None:                                   # the threshold the user chose
        flagged = score >= thr
        tp = int((flagged & (y_bin == 1)).sum())
        p_t = tp / max(int(flagged.sum()), 1)
        r_t = tp / max(int((y_bin == 1).sum()), 1)
        ax.scatter([r_t], [p_t], color="red", s=90, zorder=7, label=f"chosen threshold {thr:.3f}")

    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.02), ylim=(0, 1.02),
           title=f"{title} - positive class: '{pos_name}'\nHover over the curve to read the threshold")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")

    hover_dot, = ax.plot([], [], "o", color="orange", mec="black", ms=10, zorder=6)
    note = ax.annotate("", xy=(0, 0), xytext=(20, -70), textcoords="offset points",
                       bbox=dict(boxstyle="round", fc="lightyellow", ec="black"),
                       arrowprops=dict(arrowstyle="->"))
    note.set_visible(False)

    # runs every time the mouse moves over the figure (not logged: it would flood the log)
    def on_move(event: Any) -> None:
        if event.inaxes != ax:
            if note.get_visible():
                note.set_visible(False)
                hover_dot.set_data([], [])
                fig.canvas.draw_idle()
            return
        # distance from the mouse to every curve point, measured in screen pixels
        pts = ax.transData.transform(np.column_stack([px, py]))
        dist = np.hypot(pts[:, 0] - event.x, pts[:, 1] - event.y)
        i = int(np.argmin(dist))
        if dist[i] > 20:                                  # mouse is not near the curve
            if note.get_visible():
                note.set_visible(False)
                hover_dot.set_data([], [])
                fig.canvas.draw_idle()
            return
        n_flagged = int((score >= thr_pr[i]).sum())
        note.xy = (px[i], py[i])
        note.set_text(f"threshold = {thr_pr[i]:.4f}\n"
                      f"precision = {py[i]:.3f}\n"
                      f"recall    = {px[i]:.3f}\n"
                      f"F1        = {f1[i]:.3f}\n"
                      f"flagged   = {n_flagged} cases")
        note.set_visible(True)
        hover_dot.set_data([px[i]], [py[i]])
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_move)
    plt.tight_layout()
    plt.show()


# ------------------------------------------------------------------------------------
# FUNCTION: plot_one_vs_rest_curves_for_multiclass
# PURPOSE : For problems with more than 2 classes, shows how well each class can be told
#           apart from all the others.
# MAIN TASKS:
#   1. Skip (with a message) when there are more than 8 classes.
#   2. For each class: ROC curve and precision-recall curve of "this class vs the rest",
#      with its AUC / average precision in the legend.
# INPUT   : y_true (np.ndarray) - true classes as numbers
#           proba (np.ndarray)  - predicted probability of every class, one column per class
#           names (List[str])   - class names in column order
# OUTPUT  : None (shows a plot)
# ------------------------------------------------------------------------------------
# >>> [plot_one_vs_rest_curves_for_multiclass] Draw one-vs-rest ROC and precision-recall curves for each class (multiclass)
@log_pipeline_step("Draw one-vs-rest ROC and precision-recall curves for each class (multiclass)")
def plot_one_vs_rest_curves_for_multiclass(y_true: np.ndarray, proba: np.ndarray, names: List[str]) -> None:
    if len(names) > 8:
        print("More than 8 classes: per-class curves skipped (they would be unreadable).")
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for k, n in enumerate(names):
        yk = (y_true == k).astype(int)
        if yk.sum() == 0 or yk.sum() == len(yk):
            continue
        fpr, tpr, _ = roc_curve(yk, proba[:, k])
        ax[0].plot(fpr, tpr, label=f"{n} (AUC {roc_auc_score(yk, proba[:, k]):.2f})")
        p, r, _ = precision_recall_curve(yk, proba[:, k])
        ax[1].plot(r, p, label=f"{n} (AP {average_precision_score(yk, proba[:, k]):.2f})")
    ax[0].plot([0, 1], [0, 1], "--", color="grey")
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (one class vs the rest)")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (one class vs the rest)")
    for a in ax:
        a.legend(loc="best")
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


# >>> [threshold_for_rule] The maths behind each threshold choice. Returns (threshold, message_if_not_reachable)
# rule: "default" (0.5), "f1", "precision", "recall" (value = the minimum wanted) or "typed" (value = threshold)
def threshold_for_rule(rule: str, y_bin: np.ndarray, score: np.ndarray,
                       value: float = 0.0) -> Tuple[Optional[float], str]:
    prec, rec, thr = precision_recall_curve(y_bin, score)
    prec, rec = prec[:-1], rec[:-1]
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    n_pos = int((y_bin == 1).sum())
    # ignore thresholds that flag only a handful of cases: their precision is unreliable
    n_flagged = len(score) - np.searchsorted(np.sort(score), thr, side="left")
    stable = n_flagged >= max(5, int(0.01 * n_pos))
    if not stable.any():
        stable = np.ones_like(stable)
    if rule == "default":
        return 0.5, ""
    if rule == "f1":
        return float(thr[np.argmax(f1)]), ""
    if rule == "precision":
        ok = (prec >= value) & stable
        if not ok.any():
            return None, f"Not reachable. The best precision with a reliable number of flagged cases is {prec[stable].max():.3f}."
        return float(thr[np.argmax(np.where(ok, rec, -1))]), ""      # highest recall that still meets it
    if rule == "recall":
        ok = rec >= value
        if not ok.any():
            return None, f"Not reachable. The best recall is {rec.max():.3f}."
        return float(thr[np.argmax(np.where(ok, prec, -1))]), ""     # highest precision that still meets it
    return float(value), ""


# ------------------------------------------------------------------------------------
# FUNCTION: choose_decision_threshold_from_menu
# PURPOSE : Lets the user pick the probability threshold above which a case is flagged
#           as positive, trading precision against recall. Works on TRAINING
#           (out-of-fold) predictions only, so the test set stays untouched.
# MAIN TASKS:
#   1. Compute precision and recall for every possible threshold and ignore thresholds
#      that flag only a handful of cases (their precision is unreliable).
#   2. Explain when to favour recall and when to favour precision.
#   3. Offer a menu: [1] 0.5, [2] best F1, [3] guarantee a minimum precision (highest
#      recall that still meets it), [4] guarantee a minimum recall (highest precision
#      that still meets it), [5] type a threshold.
#   4. Show the resulting precision, recall, false alarms and missed positives and draw
#      the curve with the choice marked; repeat until the user confirms.
# INPUT   : y_bin (np.ndarray)  - 1 for the real positives, 0 for the others (training)
#           score (np.ndarray)  - out-of-fold probability of the positive class
#           pos_name (str)      - name of the positive class
# OUTPUT  : float - the confirmed threshold
# ------------------------------------------------------------------------------------
# >>> [choose_decision_threshold_from_menu] Let the user choose the decision threshold: best F1, minimum precision, minimum recall or typed value
@log_pipeline_step("Let the user choose the decision threshold: best F1, minimum precision, minimum recall or typed value")
def choose_decision_threshold_from_menu(y_bin: np.ndarray, score: np.ndarray, pos_name: str) -> float:
    n_pos = int((y_bin == 1).sum())

    print("\nHow to choose the threshold:")
    print(" - A missed real positive is costly (disease screening, fraud you can review later)")
    print("   -> favour RECALL: lower threshold, you catch more but get more false alarms.")
    print(" - A false alarm is costly (automatic blocking, expensive follow-up)")
    print("   -> favour PRECISION: higher threshold, alerts are more trustworthy but you miss more.")
    print(" - No strong preference -> maximise F1, which balances the two.")
    print("These curves use out-of-fold predictions on the TRAINING data, so the test set stays untouched.")

    while True:
        print("\n[1] default 0.5   [2] maximise F1   [3] guarantee a minimum PRECISION   "
              "[4] guarantee a minimum RECALL   [5] type a threshold")
        choice = input("Select one: ").strip()
        value = 0.0
        if choice == "1":
            rule = "default"
        elif choice == "2":
            rule = "f1"
        elif choice == "3":
            rule = "precision"
            value = ask_for_fraction_between_0_and_1("  Minimum precision you need (e.g. 0.90): ")
        elif choice == "4":
            rule = "recall"
            value = ask_for_fraction_between_0_and_1("  Minimum recall you need (e.g. 0.90): ")
        elif choice == "5":
            rule = "typed"
            value = ask_for_fraction_between_0_and_1("  Threshold between 0 and 1 (cases with P(positive) >= it are flagged): ")
        else:
            print("  Please enter 1, 2, 3, 4 or 5.")
            continue
        t, message = threshold_for_rule(rule, y_bin, score, value)
        if t is None:
            print(f"  {message}")
            continue

        flagged = score >= t
        tp = int((flagged & (y_bin == 1)).sum())
        fp, fn = int(flagged.sum()) - tp, n_pos - tp
        print(f"\nThreshold {t:.4f}: precision {tp / max(tp + fp, 1):.3f}, recall {tp / max(n_pos, 1):.3f} "
              f"({fp} false alarms, {fn} of {n_pos} positives missed; training out-of-fold)")
        plot_interactive_precision_recall_curve_with_hover(
            y_bin, score, pos_name, "Chosen threshold (training, out-of-fold)", thr=t)
        if input("Use this threshold? (Y/n): ").strip().lower() != "n":
            return t


# ------------------------------------------------------------------------------------
# FUNCTION: select_positive_class_and_decision_threshold
# PURPOSE : For two-class problems: shows how well the model separates the classes on
#           the training data and lets the user choose the decision threshold.
# MAIN TASKS:
#   1. Ask which class is the POSITIVE one (the one to catch); default = the smaller class.
#   2. Get out-of-fold probabilities on the training data with cross-validation.
#   3. Print ROC-AUC and PR-AUC and draw the interactive precision-recall curve BEFORE
#      asking anything about the threshold; warn when the AUC is low or classes are
#      imbalanced.
#   4. Ask whether the user wants to choose the threshold (skipped when the user already
#      chose the "change the threshold" imbalance technique: ask_first=False); if yes,
#      run the menu.
# INPUT   : model (BaseEstimator)         - the (unfitted) model to evaluate
#           x_train (pd.DataFrame)        - RAW training features
#           y_train (pd.Series)           - training classes as numbers 0 / 1
#           label_encoder (LabelEncoder)  - gives the class names
#           ask_first (bool)              - False = go straight to the threshold menu
# OUTPUT  : Tuple[Optional[float], Optional[int]] - (chosen threshold or None for the
#           default, number of the positive class)
# ------------------------------------------------------------------------------------
# >>> [select_positive_class_and_decision_threshold] Pick the positive class, show training ROC-AUC / PR curve, optionally choose the threshold
@log_pipeline_step("Pick the positive class, show training ROC-AUC / PR curve, optionally choose the threshold")
def select_positive_class_and_decision_threshold(
        model: BaseEstimator, x_train: pd.DataFrame, y_train: pd.Series,
        label_encoder: LabelEncoder, ask_first: bool = True) -> Tuple[Optional[float], Optional[int]]:
    names = [str(c) for c in label_encoder.classes_]
    counts = pd.Series(y_train).value_counts()
    minority = int(counts.idxmin())

    print(f"\nThe two classes are: 0 = '{names[0]}', 1 = '{names[1]}'.")
    typed = input(f"Which class is the POSITIVE class (the one you want to catch)? "
                  f"[Enter = smaller class '{names[minority]}']: ").strip()
    pos = minority
    if typed:
        match = [i for i, n in enumerate(names) if n.lower() == typed.lower()]
        if match:
            pos = match[0]
        else:
            print("  Not recognised, using the smaller class.")

    y_bin = (np.asarray(y_train) == pos).astype(int)
    if y_bin.sum() < 30:
        print(f"Only {y_bin.sum()} positive rows in the training data: the threshold will be noisy.")

    skf = StratifiedKFold(n_splits=min(5, int(counts.min())), shuffle=True, random_state=42)
    proba = cross_val_predict(model, x_train, y_train, cv=skf, method="predict_proba", n_jobs=-1)
    score = proba[:, pos]

    # show the numbers and curves BEFORE asking anything about the threshold
    auc = roc_auc_score(y_bin, score)
    ap = average_precision_score(y_bin, score)
    print(f"\nTraining (out-of-fold) ROC-AUC: {auc:.3f}")
    print(f"Training (out-of-fold) PR-AUC:  {ap:.3f}   (no-skill level = {y_bin.mean():.3f})")
    plot_interactive_precision_recall_curve_with_hover(y_bin, score, names[pos], "Training data (out-of-fold)")

    if auc < 0.6:
        print("The ROC-AUC is low: the model barely separates the classes, so no threshold will fix it. "
              "Improving the data or features will help more.")
    if counts.max() / counts.min() >= 3:
        print("The classes are imbalanced, so the default 0.5 threshold is often not the best choice.")

    if ask_first and input("Do you want to choose the decision threshold yourself? (y/N): ").strip().lower() != "y":
        return None, pos
    return choose_decision_threshold_from_menu(y_bin, score, names[pos]), pos


# =====================================================================================
#  STAGE 8 (CLASSIFICATION) - FINAL EXAM ON THE TEST SET
# =====================================================================================

# ------------------------------------------------------------------------------------
# FUNCTION: predict_classes_with_optional_threshold
# PURPOSE : Turns the trained model into class predictions for the test rows.
# MAIN TASKS:
#   1. Two classes with a chosen threshold: flag a case as positive when its probability
#      of the positive class reaches the threshold (and say so).
#   2. Otherwise: use the model's normal prediction (the most probable class).
# INPUT   : model (BaseEstimator)        - the fitted model
#           x_test (pd.DataFrame)        - test features
#           proba (Optional[np.ndarray]) - predicted probabilities, or None
#           binary (bool)                - True when there are exactly 2 classes
#           threshold (Optional[float])  - the chosen threshold, or None
#           pos (Optional[int])          - number of the positive class
#           names (List[str])            - class names
# OUTPUT  : np.ndarray - predicted class numbers
# ------------------------------------------------------------------------------------
# >>> [predict_classes_with_optional_threshold] Predict the test classes, applying the chosen threshold for two-class problems
@log_pipeline_step("Predict the test classes, applying the chosen threshold for two-class problems")
def predict_classes_with_optional_threshold(
        model: BaseEstimator, x_test: pd.DataFrame, proba: Optional[np.ndarray], binary: bool,
        threshold: Optional[float], pos: Optional[int], names: List[str]) -> np.ndarray:
    if binary and threshold is not None and proba is not None:
        pred = np.where(proba[:, pos] >= threshold, pos, 1 - pos)
        print(f"Decision threshold {threshold:.4f} for positive class '{names[pos]}' "
              "(chosen on training data only).")
    else:
        pred = model.predict(x_test)
    return pred


# ------------------------------------------------------------------------------------
# FUNCTION: print_overall_classification_scores
# PURPOSE : Prints the headline scores of the final exam.
# MAIN TASKS:
#   1. Accuracy: share of correct predictions.
#   2. Balanced accuracy: average recall over the classes.
#   3. Macro-F1: average F1 over the classes (every class counts equally).
# INPUT   : y_true (np.ndarray) - true classes as numbers
#           pred (np.ndarray)   - predicted classes as numbers
# OUTPUT  : float - the macro-F1 (used later for the verdict)
# ------------------------------------------------------------------------------------
# >>> [print_overall_classification_scores] Print accuracy, balanced accuracy and macro-F1 on the test set
@log_pipeline_step("Print accuracy, balanced accuracy and macro-F1 on the test set")
def print_overall_classification_scores(y_true: np.ndarray, pred: np.ndarray) -> float:
    acc = accuracy_score(y_true, pred)
    bal = balanced_accuracy_score(y_true, pred)
    f1 = f1_score(y_true, pred, average="macro")
    print(f"Final Accuracy:          {acc:.4f}")
    print(f"Final Balanced Accuracy: {bal:.4f}")
    print(f"Final Macro-F1:          {f1:.4f}")
    return f1


# ------------------------------------------------------------------------------------
# FUNCTION: print_roc_auc_for_classifier
# PURPOSE : Prints the ROC-AUC of the final model on the test set.
# MAIN TASKS:
#   1. Two classes: AUC of the second class's probability.
#   2. More classes: one-vs-rest AUC averaged over the classes.
#   3. If it cannot be computed (for example a class is missing in the test set),
#      print why instead of stopping.
# INPUT   : model (BaseEstimator)        - the fitted model
#           proba (Optional[np.ndarray]) - predicted probabilities, or None
#           y_true (np.ndarray)          - true classes as numbers
#           binary (bool)                - True when there are exactly 2 classes
# OUTPUT  : None (prints to the screen)
# ------------------------------------------------------------------------------------
# >>> [print_roc_auc_for_classifier] Print the ROC-AUC of the final model on the test set
@log_pipeline_step("Print the ROC-AUC of the final model on the test set")
def print_roc_auc_for_classifier(
        model: BaseEstimator, proba: Optional[np.ndarray], y_true: np.ndarray, binary: bool) -> None:
    if proba is not None:
        try:
            if binary:
                auc = roc_auc_score(y_true, proba[:, 1])
            else:
                auc = roc_auc_score(y_true, proba, multi_class="ovr",
                                    average="macro", labels=model.classes_)
            print(f"Final ROC-AUC:           {auc:.4f}")
        except ValueError as e:
            print(f"ROC-AUC not computed ({e})")


# ------------------------------------------------------------------------------------
# FUNCTION: draw_test_set_curves
# PURPOSE : Draws the ROC / precision-recall curves of the final model on the test set.
# MAIN TASKS:
#   1. Two classes: ROC curve, precision-recall curve and metric-vs-threshold plot, with
#      the used threshold marked (0.5 when the user chose none).
#   2. More classes: one-vs-rest curves for each class.
#   3. If the curves cannot be drawn, print why instead of stopping.
#   4. Remind that threshold tuning exists for two-class problems only.
# INPUT   : y_true (np.ndarray)          - true classes as numbers
#           proba (Optional[np.ndarray]) - predicted probabilities, or None
#           names (List[str])            - class names
#           binary (bool)                - True when there are exactly 2 classes
#           pos (Optional[int])          - number of the positive class
#           threshold (Optional[float])  - the chosen threshold, or None
# OUTPUT  : None (shows plots)
# ------------------------------------------------------------------------------------
# >>> [draw_test_set_curves] Draw the test-set ROC and precision-recall curves
@log_pipeline_step("Draw the test-set ROC and precision-recall curves")
def draw_test_set_curves(
        y_true: np.ndarray, proba: Optional[np.ndarray], names: List[str], binary: bool,
        pos: Optional[int], threshold: Optional[float]) -> None:
    if proba is not None:
        try:
            if binary:
                plot_roc_precision_recall_and_threshold_curves(
                    (y_true == pos).astype(int), proba[:, pos], names[pos],
                    "Test set", thr=threshold if threshold is not None else 0.5)
            else:
                plot_one_vs_rest_curves_for_multiclass(y_true, proba, names)
        except ValueError as e:
            print(f"Curves not drawn ({e})")
    if not binary:
        print("Threshold tuning is offered for 2-class problems only. With more classes, "
              "use the per-class precision/recall table above.")


# ------------------------------------------------------------------------------------
# FUNCTION: compare_with_majority_baseline_and_print_verdict
# PURPOSE : Puts the score in context: is the model clearly better than doing nothing smart?
# MAIN TASKS:
#   1. Build a baseline that always predicts the biggest class (it ignores the features,
#      so it gets a placeholder column); print its accuracy and macro-F1, and the
#      tournament's cross-validated macro-F1 for comparison.
#   2. Verdict from the gain in macro-F1 over the baseline: 0.20 or more = SUCCESS,
#      0.05 or more = MODEST, otherwise WARNING.
# INPUT   : x_train (pd.DataFrame)   - training features
#           y_train (pd.Series)      - training classes
#           x_test (pd.DataFrame)    - test features
#           y_true (np.ndarray)      - true test classes as numbers
#           f1 (float)               - the final model's test macro-F1
#           leader_board (pd.DataFrame) - the tournament leaderboard
# OUTPUT  : None (prints to the screen)
# ------------------------------------------------------------------------------------
# >>> [compare_with_majority_baseline_and_print_verdict] Compare with an always-predict-the-biggest-class baseline and print the verdict
@log_pipeline_step("Compare with an always-predict-the-biggest-class baseline and print the verdict")
def compare_with_majority_baseline_and_print_verdict(
        x_train: pd.DataFrame, y_train: pd.Series, x_test: pd.DataFrame, y_true: np.ndarray,
        f1: float, leader_board: pd.DataFrame) -> None:
    baseline = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_train), 1)), y_train)
    base_pred = baseline.predict(np.zeros((len(x_test), 1)))
    base_acc = accuracy_score(y_true, base_pred)
    base_f1 = f1_score(y_true, base_pred, average="macro", zero_division=0)
    print(f"\nBaseline Accuracy (always predict the biggest class): {base_acc:.4f}")
    print(f"Baseline Macro-F1:                                   {base_f1:.4f}")
    print(f"Tournament CV Macro-F1 (default settings): {leader_board.loc[0, 'cv_f1_macro_mean']:.4f}")

    verdict = classification_verdict(f1 - base_f1)[1]
    print(f"\nVerdict: {verdict}")


# >>> [regression_verdict_level] / [classification_verdict] The pass marks of the final exam
def regression_verdict_level(r2: float) -> str:
    return "success" if r2 > 0.70 else "warning"


def classification_verdict(gain: float) -> Tuple[str, str]:
    if gain >= 0.20:
        return "success", "SUCCESS. The model is clearly better than the baseline on unseen data."
    if gain >= 0.05:
        return "info", "MODEST. The model beats the baseline, but not by a lot. Check the per-class report."
    return "warning", "WARNING. The model is barely better than the baseline. The data may lack signal."


# >>> [compute_test_results] Train on all training rows, predict the test rows once, return every number
# The model passed in is fitted in place.
@log_pipeline_step("Train the final model and compute all test-set results")
def compute_test_results(
        model: BaseEstimator, x_train: pd.DataFrame, y_train: pd.Series, x_test: pd.DataFrame, y_test: pd.Series,
        task: str, leader_board: pd.DataFrame, label_encoder: Optional[LabelEncoder] = None,
        threshold: Optional[float] = None, pos: Optional[int] = None) -> Dict[str, Any]:
    model.fit(x_train, y_train)
    y = np.asarray(y_test)
    res: Dict[str, Any] = {"task": task, "y": y}
    if task == "regression":
        pred = model.predict(x_test)                       # already on the original scale
        res.update(pred=pred, r2=r2_score(y, pred), rmse=float(np.sqrt(mean_squared_error(y, pred))),
                   mae=mean_absolute_error(y, pred),
                   mape=100 * mean_absolute_percentage_error(y, pred) if np.min(np.abs(y)) > 1e-8 else None)
        base = DummyRegressor(strategy="mean").fit(np.zeros((len(y_train), 1)), y_train)
        res["base_r2"] = r2_score(y, base.predict(np.zeros((len(x_test), 1))))
        res["cv"] = leader_board.loc[0, "cv_r2_mean"]
        res["verdict_level"] = regression_verdict_level(res["r2"])
        return res

    names = [str(c) for c in label_encoder.classes_]
    binary = len(names) == 2
    labels = np.arange(len(names))
    proba = model.predict_proba(x_test) if hasattr(model, "predict_proba") else None
    if binary and pos is None:
        pos = int(pd.Series(y_train).value_counts().idxmin())      # default positive = smaller class
    pred = predict_classes_with_optional_threshold(model, x_test, proba, binary, threshold, pos, names)
    res.update(names=names, binary=binary, pos=pos, pred=pred, proba=proba, threshold=threshold,
               acc=accuracy_score(y, pred), bal=balanced_accuracy_score(y, pred),
               f1=f1_score(y, pred, average="macro"),
               mcc=matthews_corrcoef(y, pred), kappa=cohen_kappa_score(y, pred))
    if proba is not None:
        try:
            res["auc"] = (roc_auc_score(y, proba[:, 1]) if binary else
                          roc_auc_score(y, proba, multi_class="ovr", average="macro", labels=model.classes_))
            res["logloss"] = log_loss(y, proba, labels=labels)
            if binary:
                res["prauc"] = average_precision_score((y == pos).astype(int), proba[:, pos])
        except ValueError:
            pass
    res["report"] = pd.DataFrame(classification_report(y, pred, labels=labels, target_names=names, digits=4,
                                                       zero_division=0, output_dict=True)).T
    res["cm"] = confusion_matrix(y, pred, labels=labels)
    base = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_train), 1)), y_train)
    base_pred = base.predict(np.zeros((len(x_test), 1)))
    res["base_acc"] = accuracy_score(y, base_pred)
    res["base_f1"] = f1_score(y, base_pred, average="macro", zero_division=0)
    res["cv"] = leader_board.loc[0, "cv_f1_macro_mean"]
    res["verdict"] = classification_verdict(res["f1"] - res["base_f1"])
    return res


# ------------------------------------------------------------------------------------
# FUNCTION: evaluate_classifier_on_test_set
# PURPOSE : The final exam for classification: the model is trained on all training rows
#           and judged ONCE on the test rows it has never seen.
# MAIN TASKS:
#   1. Train the final model on the full training set and get test probabilities.
#   2. Predict the test classes (applying the chosen threshold for two classes).
#   3. Print accuracy, balanced accuracy, macro-F1, ROC-AUC, MCC, Cohen's kappa, log loss,
#      PR-AUC and the scikit-learn classification report.
#   4. Print the confusion matrix with precision and recall and draw the matrices.
#   5. Draw the ROC / precision-recall curves.
#   6. Compare with the "always predict the biggest class" baseline and print a verdict.
# INPUT   : model (BaseEstimator)        - the chosen (tuned) model, unfitted or fitted
#           x_train, x_test (pd.DataFrame) - RAW features, train / test
#           y_train, y_test (pd.Series)  - classes as numbers, train / test
#           label_encoder (LabelEncoder) - gives the class names
#           leader_board (pd.DataFrame)  - the tournament leaderboard
#           threshold (Optional[float])  - the chosen threshold, or None
#           pos (Optional[int])          - number of the positive class (two classes)
# OUTPUT  : None (prints and shows plots)
# ------------------------------------------------------------------------------------
# >>> [evaluate_classifier_on_test_set] Final exam (classification): train on all training rows, judge once on the test rows
@log_pipeline_step("Final exam (classification): train on all training rows, judge once on the test rows")
def evaluate_classifier_on_test_set(
        model: BaseEstimator, x_train: pd.DataFrame, y_train: pd.Series,
        x_test: pd.DataFrame, y_test: pd.Series, label_encoder: LabelEncoder,
        leader_board: pd.DataFrame, threshold: Optional[float] = None,
        pos: Optional[int] = None) -> None:
    res = compute_test_results(model, x_train, y_train, x_test, y_test, "classification", leader_board,
                               label_encoder, threshold, pos)
    y_true, pred, proba = res["y"], res["pred"], res["proba"]
    names, binary, pos = res["names"], res["binary"], res["pos"]
    labels = np.arange(len(names))

    f1 = print_overall_classification_scores(y_true, pred)
    print_roc_auc_for_classifier(model, proba, y_true, binary)
    print_extra_classification_metrics(y_true, pred, proba, names, binary, pos)

    print_confusion_matrix_and_precision_recall_report(y_true, pred, labels, names, pos if binary else None)

    draw_test_set_curves(y_true, proba, names, binary, pos, threshold)

    compare_with_majority_baseline_and_print_verdict(x_train, y_train, x_test, y_true, f1, leader_board)


# =====================================================================================
#  STAGE 8 (REGRESSION) - FINAL EXAM ON THE TEST SET
# =====================================================================================

# ------------------------------------------------------------------------------------
# FUNCTION: print_final_exam_header
# PURPOSE : Prints the banner that announces the final exam of the chosen model.
# MAIN TASKS:
#   1. Print a framed line with the model's name.
# INPUT   : model_name (str) - name of the model being tested
# OUTPUT  : None (prints to the screen)
# ------------------------------------------------------------------------------------
# >>> [print_final_exam_header] Print the banner of the final exam
@log_pipeline_step("Print the banner of the final exam")
def print_final_exam_header(model_name: str) -> None:
    print(f"{'='*60}")
    print(f"🚀 THE FINAL EXAM: Evaluating {model_name} on the Vault Data 🚀")
    print(f"{'='*60}")


# ------------------------------------------------------------------------------------
# FUNCTION: evaluate_regressor_on_test_set
# PURPOSE : The final exam for regression: the model is trained on all training rows and
#           judged ONCE on the test rows it has never seen.
# MAIN TASKS:
#   1. Train the final model on the full training set.
#   2. Predict the test rows (already on the original scale of the target).
#   3. Print R-squared, RMSE, MAE, MAPE and draw the diagnostic plots.
#   4. Compare with a baseline that always predicts the average target, and with the
#      tournament's cross-validated R-squared.
#   5. Print a verdict (R-squared above 0.70 = SUCCESS, otherwise WARNING).
# INPUT   : model (BaseEstimator)        - the chosen (tuned) model
#           x_train, x_test (pd.DataFrame) - RAW features, train / test
#           y_train, y_test (pd.Series)  - targets, train / test
#           leader_board (pd.DataFrame)  - the tournament leaderboard
# OUTPUT  : None (prints to the screen)
# ------------------------------------------------------------------------------------
# >>> [evaluate_regressor_on_test_set] Final exam (regression): train on all training rows, judge once on the test rows
@log_pipeline_step("Final exam (regression): train on all training rows, judge once on the test rows")
def evaluate_regressor_on_test_set(
        model: BaseEstimator, x_train: pd.DataFrame, y_train: pd.Series,
        x_test: pd.DataFrame, y_test: pd.Series, leader_board: pd.DataFrame) -> None:
    res = compute_test_results(model, x_train, y_train, x_test, y_test, "regression", leader_board)
    final_r2 = res["r2"]
    print(f"Final Real-World R-Squared: {final_r2:.4f}")
    print(f"Final Real-World RMSE:      {res['rmse']:.4f}")
    print_extra_regression_metrics_and_plots(res["y"], res["pred"])
    print(f"Baseline R2 (always predict mean): {res['base_r2']:.4f}")
    print(f"Tournament CV R2 (default settings, original scale): {res['cv']:.4f}")

    if regression_verdict_level(final_r2) == "success":
        verdict = "SUCCESS. The model generalizes beautifully to unseen data. It is ready for deployment!"
    else:
        verdict = "WARNING. The model struggled on unseen data. It may be overfitting or the data lacks strong signals."
    print(f"\nVerdict: {verdict}")

# FUNCTION: predict_target_for_unlabeled_test_table
# PURPOSE : The test file has no target column, so there is nothing to score. The final
#           model predicts the target for every test row and the predictions are saved
#           next to the original test rows.
# MAIN TASKS:
#   1. Check that the processed test table has one row per row of the original test file.
#   2. Train the final model on all training rows.
#   3. Regression: predict numbers. Classification: predict classes (with the chosen
#      threshold for two classes), turn them back into class names, add probability columns.
#   4. Add the predictions to a copy of the ORIGINAL test rows (column named like the
#      target) and save to a CSV file.
# INPUT   : model, x_train, y_train, x_test, raw_test_rows (original test file), task,
#           label_encoder, threshold, pos, output_path ("predictions.csv" by default)
# OUTPUT  : pd.DataFrame - the original test rows plus the predictions
# >>> [predict_target_for_unlabeled_test_table] Predict the target for a test table that has no answers and save the predictions to a CSV file
@log_pipeline_step("Predict the target for a test table that has no answers and save the predictions to a CSV file")
def predict_target_for_unlabeled_test_table(
        model: BaseEstimator, x_train: pd.DataFrame, y_train: pd.Series, x_test: pd.DataFrame,
        raw_test_rows: pd.DataFrame, task: str, label_encoder: Optional[LabelEncoder] = None,
        threshold: Optional[float] = None, pos: Optional[int] = None,
        output_path: str = "predictions.csv") -> pd.DataFrame:
    if len(x_test) != len(raw_test_rows):
        raise ValueError(f"Row mismatch: {len(x_test)} processed test rows but {len(raw_test_rows)} rows "
                         "in the test file, so the predictions cannot be matched to the rows.")
    target_name = y_train.name
    model.fit(x_train, y_train)
    result = raw_test_rows.reset_index(drop=True).copy()

    if task == "classification":
        names = [str(c) for c in label_encoder.classes_]
        binary = len(names) == 2
        proba = model.predict_proba(x_test) if hasattr(model, "predict_proba") else None
        if binary and pos is None:
            pos = int(pd.Series(y_train).value_counts().idxmin())      # default positive = smaller class
        pred = predict_classes_with_optional_threshold(model, x_test, proba, binary, threshold, pos, names)
        result[target_name] = label_encoder.inverse_transform(pred)
        if proba is not None:
            for k, name in enumerate(names):
                result[f"probability_{name}"] = proba[:, k]
    else:
        result[target_name] = model.predict(x_test)

    result.to_csv(output_path, index=False)
    print(f"\nPredictions for {len(result)} test rows were saved to: {output_path}")
    print(result.head(10).to_string())
    print("\nThe test file has no answers, so no final score can be computed. "
          "The cross-validated score of the tournament is the best guide to how good these predictions are.")
    return result

# ------------------------------------------------------------------------------------
# FUNCTION: build_model_registry_for_task
# PURPOSE : Returns the model registry that matches the task (used when the user picks a
#           model other than the tournament winner).
# INPUT   : task (str), y_train (pd.Series), technique (str)
# OUTPUT  : Dict[str, BaseEstimator] - model name -> unfitted model
# ------------------------------------------------------------------------------------
# >>> [build_model_registry_for_task] Picks the regression or classification model list
def build_model_registry_for_task(task: str, y_train: pd.Series, technique: str = "none") -> Dict[str, BaseEstimator]:
    if task == "regression":
        return build_regression_model_registry(len(y_train))
    return build_classification_model_registry(len(y_train), technique, pd.Series(y_train).value_counts())


# ------------------------------------------------------------------------------------
# FUNCTION: ask_whether_to_tune_a_different_model
# PURPOSE : Lets the user tune another tunable model from the leaderboard instead of the
#           tournament winner (for example the neural network, which rarely wins).
# MAIN TASKS:
#   1. List the other tunable models that are in the leaderboard.
#   2. If the user picks one, build it inside the same full pipeline (with the sampler).
# INPUT   : best_model_name, best_model, leaderboard, x_train, y_train, preprocessor,
#           dropped_columns, task, technique, sampler
# OUTPUT  : Tuple[str, BaseEstimator] - (name, unfitted model) to continue with
# ------------------------------------------------------------------------------------
# >>> [ask_whether_to_tune_a_different_model] Offer to tune a different tunable model than the tournament winner
@log_pipeline_step("Offer to tune a different tunable model than the tournament winner")
def ask_whether_to_tune_a_different_model(
        best_model_name: str, best_model: BaseEstimator, leaderboard: pd.DataFrame,
        x_train: pd.DataFrame, y_train: pd.Series, preprocessor: Pipeline, dropped_columns: List[str],
        task: str = "regression", technique: str = "none", sampler: Any = None) -> Tuple[str, BaseEstimator]:
    tunable = build_tunable_hyperparameter_table()
    options = [m for m in leaderboard["model"] if m in tunable and m != best_model_name]
    if not options:
        return best_model_name, best_model
    print(f"\nThe tournament winner is {best_model_name}. Other models you can tune instead:")
    for i, m in enumerate(options, 1):
        print(f"  [{i}] {m}")
    raw = input("Type a number to tune one of them instead (Enter = keep the winner): ").strip()
    if not (raw.isdigit() and 1 <= int(raw) <= len(options)):
        return best_model_name, best_model
    name = options[int(raw) - 1]
    registry = build_model_registry_for_task(task, y_train, technique)
    return name, make_full_model_pipeline(preprocessor, dropped_columns, registry[name], sampler)

# =====================================================================================
#  THE TWO WORKFLOWS AND THE ENTRY POINT
# =====================================================================================

# ------------------------------------------------------------------------------------
# FUNCTION: run_regression_workflow
# PURPOSE : Runs the complete pipeline for a numeric target.
# MAIN TASKS:
#   1. Prepare the data (clean, split, collect the user's choices, build the pipeline).
#   2. Explore the processed data and let the user drop columns.
#   3. Tournament: rank the regression models by cross-validated R-squared.
#   4. Optionally let the user pick and tune a model.
#   5. Final exam on the untouched test set (or predictions for an unlabeled test file).
#   6. Optionally save the trained model for later predictions.
# INPUT   : df (pd.DataFrame)  - the table after the user's edits (last column = target)
#           is_standard (bool) - True for Standard mode, False for Exhaustive mode
#           test_df, test_has_target, raw_test_rows, edit_recipe - see main()
# OUTPUT  : None (prints and shows plots)
# ------------------------------------------------------------------------------------
# >>> [run_regression_workflow] Run the whole regression pipeline from prepared data to the final exam
@log_pipeline_step("Run the whole regression pipeline from prepared data to the final exam")
def run_regression_workflow(df: pd.DataFrame, is_standard: bool, test_df: Optional[pd.DataFrame] = None,
                            test_has_target: bool = True, raw_test_rows: Optional[pd.DataFrame] = None,
                            edit_recipe: Optional[Dict[str, Any]] = None) -> None:
    (x_train_raw, x_test_raw, x_train_proc, x_test_proc, y_train, y_test,
     _le, preprocessor, drop_cols) = prepare_data_for_regression(df, test_df, test_has_target)
    x_train_proc, x_test_proc, y_train, y_test, dropped_cols = explore_data_and_drop_columns_interactively(
        x_train_proc, x_test_proc, y_train, y_test)

    leader_board, best_model, best_model_name = rank_regression_models_by_cross_validation(
        x_train_raw, y_train, standard=is_standard, preprocessor=preprocessor, dropped_columns=dropped_cols)

    best_model_name, best_model = ask_whether_to_tune_a_different_model(
        best_model_name, best_model, leader_board, x_train_raw, y_train, preprocessor, dropped_cols,
        task="regression")
    best_model = tune_model_hyperparameters_interactively(best_model_name, best_model, x_train_raw, y_train)

    if test_has_target:
        print_final_exam_header(best_model_name)
        evaluate_regressor_on_test_set(best_model, x_train_raw, y_train, x_test_raw, y_test, leader_board)
    else:
        predict_target_for_unlabeled_test_table(
            best_model, x_train_raw, y_train, x_test_raw, raw_test_rows, task="regression")

    target = df.columns[-1]
    save_trained_model_bundle(best_model, "regression", None, None, None, best_model_name,
                              edit_recipe or {}, drop_cols, list(df.columns), list(x_train_raw.columns),
                              target, df[target].dropna().iloc[0])


# ------------------------------------------------------------------------------------
# FUNCTION: choose_imbalance_technique_interactively
# PURPOSE : When the classes are imbalanced (biggest >= 3x smallest), asks the user which
#           of the 6 techniques to use. Balanced data -> no question.
# MAIN TASKS:
#   1. Measure the imbalance ratio; skip the question when it is below 3.
#   2. Explain the 6 techniques (threshold, undersampling, oversampling, SMOTE, ensemble,
#      cost-sensitive) and keep asking until a valid number is typed.
#   3. Refuse the threshold technique when there are more than 2 classes.
# INPUT   : y_train (pd.Series) - training classes as numbers
# OUTPUT  : str - "none", "threshold", "under", "over", "smote", "ensemble" or "cost"
# ------------------------------------------------------------------------------------
# >>> [choose_imbalance_technique_interactively] Ask the user which class-imbalance technique to use
@log_pipeline_step("Ask the user which class-imbalance technique to use")
def choose_imbalance_technique_interactively(y_train: pd.Series) -> str:
    counts = pd.Series(y_train).value_counts()
    ratio = counts.max() / counts.min()
    if ratio < 3:
        print(f"\nThe classes are balanced enough (biggest/smallest = {ratio:.1f}). No imbalance technique is needed.")
        return "none"
    binary = len(counts) == 2
    keys = {"0": "none", "1": "threshold", "2": "under", "3": "over",
            "4": "smote", "5": "ensemble", "6": "cost"}
    print(f"\nImbalanced classes: the biggest class is {ratio:.1f}x the smallest.")
    print("Choose a technique:")
    print("  [1] Change the decision threshold  - model unchanged; you pick the threshold from the precision-recall curve"
          + ("" if binary else "  (NOT available: more than 2 classes)"))
    print("  [2] Undersampling   - randomly remove rows of the bigger classes (fast, but throws data away)")
    print("  [3] Oversampling    - randomly duplicate rows of the smaller classes (keeps all data, can overfit copies)")
    print("  [4] SMOTE           - create synthetic rows of the smaller classes (one-hot columns get fractional values)")
    print("  [5] Ensemble method - adds Balanced Random Forest and Easy Ensemble to the tournament")
    print("  [6] Cost-sensitive  - class weights; models that cannot use weights are left out")
    print("  [0] None")
    print("[2], [3] and [4] are applied INSIDE every cross-validation fold, on training rows only; the test set is never resampled.")
    default = "1" if binary else "6"
    while True:
        choice = input(f"Select 0-6 [Enter = {default}]: ").strip() or default
        if choice not in keys:
            print("  Please type a number from 0 to 6.")
        elif choice == "1" and not binary:
            print("  Threshold tuning works for two classes only. Choose another technique.")
        else:
            return keys[choice]


# ------------------------------------------------------------------------------------
# FUNCTION: build_resampler
# PURPOSE : Creates the sampler for under / over / SMOTE (None for the other techniques).
#           SMOTE's k_neighbors is kept below the smallest class's rows in a training fold.
# INPUT   : technique (str), y_train (pd.Series)
# OUTPUT  : Optional[Any] - the sampler, or None
# ------------------------------------------------------------------------------------
# >>> [build_resampler] Build the sampler (undersampling / oversampling / SMOTE) used inside every fold
@log_pipeline_step("Build the sampler (undersampling / oversampling / SMOTE) used inside every fold")
def build_resampler(technique: str, y_train: pd.Series) -> Optional[Any]:
    if technique == "under":
        return RandomUnderSampler(random_state=42)
    if technique == "over":
        return RandomOverSampler(random_state=42)
    if technique == "smote":
        smallest = int(pd.Series(y_train).value_counts().min())
        k = max(1, min(5, int(smallest * 0.6) - 1))     # a CV training fold holds only part of the rows
        return SMOTE(k_neighbors=k, random_state=42)
    return None


# ------------------------------------------------------------------------------------
# FUNCTION: build_imbalance_ensemble_models
# PURPOSE : Creates the imbalance-aware ensemble models added to the tournament when the
#           user chooses the "ensemble" technique.
# INPUT   : (none)
# OUTPUT  : Dict[str, BaseEstimator] - model name -> unfitted model
# ------------------------------------------------------------------------------------
# >>> [build_imbalance_ensemble_models] Create the imbalance-aware ensemble models (Balanced Random Forest, Easy Ensemble)
@log_pipeline_step("Create the imbalance-aware ensemble models (Balanced Random Forest, Easy Ensemble)")
def build_imbalance_ensemble_models() -> Dict[str, BaseEstimator]:
    return {
        "Balanced Random Forest": BalancedRandomForestClassifier(
            n_estimators=200, sampling_strategy="all", replacement=True, bootstrap=False,
            random_state=42, n_jobs=1),
        "Easy Ensemble (AdaBoost bags)": EasyEnsembleClassifier(n_estimators=10, random_state=42, n_jobs=1),
    }


# ------------------------------------------------------------------------------------
# FUNCTION: run_classification_workflow
# PURPOSE : Runs the complete pipeline for a category target.
# MAIN TASKS:
#   1. Prepare the data (clean, rare classes, stratified split, class numbers, outliers,
#      encodings, preprocessing pipeline).
#   2. Explore the processed data and let the user drop columns.
#   3. Imbalanced classes: ask which of the 6 techniques to use and build the sampler.
#   4. Tournament: rank the classifiers (PR-AUC for two classes, macro-F1 otherwise).
#   5. Optionally let the user pick and tune a model.
#   6. Two classes only: choose the decision threshold on training data.
#   7. Final exam on the untouched test set (or predictions for an unlabeled test file).
#   8. Optionally save the trained model for later predictions.
# INPUT   : df (pd.DataFrame)  - the table after the user's edits (last column = target)
#           is_standard (bool) - True for Standard mode, False for Exhaustive mode
#           test_df, test_has_target, raw_test_rows, edit_recipe - see main()
# OUTPUT  : None (prints and shows plots)
# ------------------------------------------------------------------------------------
# >>> [run_classification_workflow] Run the whole classification pipeline from prepared data to the final exam
@log_pipeline_step("Run the whole classification pipeline from prepared data to the final exam")
def run_classification_workflow(df: pd.DataFrame, is_standard: bool, test_df: Optional[pd.DataFrame] = None,
                                test_has_target: bool = True, raw_test_rows: Optional[pd.DataFrame] = None,
                                edit_recipe: Optional[Dict[str, Any]] = None) -> None:
    (x_train_raw, x_test_raw, x_train_proc, x_test_proc, y_train, y_test,
     le, preprocessor, drop_cols) = prepare_data_for_classification(df, test_df, test_has_target)
    x_train_proc, x_test_proc, y_train, y_test, dropped_cols = explore_data_and_drop_columns_interactively(
        x_train_proc, x_test_proc, y_train, y_test, task="classification")

    technique = choose_imbalance_technique_interactively(y_train)
    sampler = build_resampler(technique, y_train)

    leader_board, best_model, best_model_name = rank_classification_models_by_cross_validation(
        x_train_raw, y_train, standard=is_standard, preprocessor=preprocessor,
        dropped_columns=dropped_cols, technique=technique, sampler=sampler)

    best_model_name, best_model = ask_whether_to_tune_a_different_model(
        best_model_name, best_model, leader_board, x_train_raw, y_train, preprocessor, dropped_cols,
        task="classification", technique=technique, sampler=sampler)
    best_model = tune_model_hyperparameters_interactively(
        best_model_name, best_model, x_train_raw, y_train, task="classification")

    threshold, pos = None, None
    if len(le.classes_) == 2:
        threshold, pos = select_positive_class_and_decision_threshold(
            best_model, x_train_raw, y_train, le, ask_first=(technique != "threshold"))

    if test_has_target:
        print_final_exam_header(best_model_name)
        evaluate_classifier_on_test_set(best_model, x_train_raw, y_train, x_test_raw, y_test, le,
                                        leader_board, threshold, pos)
    else:
        predict_target_for_unlabeled_test_table(
            best_model, x_train_raw, y_train, x_test_raw, raw_test_rows, task="classification",
            label_encoder=le, threshold=threshold, pos=pos)

    target = df.columns[-1]
    save_trained_model_bundle(best_model, "classification", le, threshold, pos, best_model_name,
                              edit_recipe or {}, drop_cols, list(df.columns), list(x_train_raw.columns),
                              target, df[target].dropna().iloc[0])

# ------------------------------------------------------------------------------------
# FUNCTION: save_trained_model_bundle
# PURPOSE : Saves the trained full pipeline together with everything needed to predict on
#           a new raw CSV file later (label encoder, threshold, edit recipe, columns).
# MAIN TASKS:
#   1. Ask whether to save and under which file name.
#   2. Write one joblib file holding the model and all the information above.
# INPUT   : model, task, label_encoder, threshold, pos, model_name, edit_recipe, drop_cols,
#           train_columns, raw_feature_columns, target_name, target_placeholder
# OUTPUT  : Optional[str] - the file path, or None when the user declined
# ------------------------------------------------------------------------------------
# >>> [save_trained_model_bundle] Save the trained model and everything needed to predict on new files
@log_pipeline_step("Save the trained model and everything needed to predict on new files")
def save_trained_model_bundle(
        model: BaseEstimator, task: str, label_encoder: Optional[LabelEncoder],
        threshold: Optional[float], pos: Optional[int], model_name: str,
        edit_recipe: Dict[str, Any], drop_cols: List[str], train_columns: List[str],
        raw_feature_columns: List[str], target_name: str, target_placeholder: Any) -> Optional[str]:
    if input("\nSave the trained model for later predictions? (Y/n): ").strip().lower() == "n":
        return None
    path = input("File name [default model.joblib]: ").strip() or "model.joblib"
    bundle = {"model": model, "model_name": model_name, "task": task, "label_encoder": label_encoder,
              "threshold": threshold, "pos": pos, "edit_recipe": edit_recipe, "drop_cols": drop_cols,
              "train_columns": train_columns, "raw_feature_columns": raw_feature_columns,
              "target_name": target_name, "target_placeholder": target_placeholder,
              "sklearn_version": sklearn.__version__, "pandas_version": pd.__version__}
    joblib.dump(bundle, path, compress=3)
    print(f"Saved to {path}. Predict later with:  python <this_file>.py predict {path} new_data.csv")
    return path


# ------------------------------------------------------------------------------------
# FUNCTION: predict_with_saved_model
# PURPOSE : Loads a saved model and predicts the target for a new CSV file.
# MAIN TASKS:
#   1. Load the bundle (only open files that YOU created: joblib files can run code).
#   2. Repeat the training-table edits and the cleaning on the new rows.
#   3. Predict (classification: apply the saved threshold, add class names and probabilities).
#   4. Save the original rows plus the predictions to a CSV file.
# INPUT   : model_path (str), new_csv_path (str), output_path (str)
# OUTPUT  : pd.DataFrame - the original rows plus the predictions
# ------------------------------------------------------------------------------------
# >>> [predict_with_saved_model] Load a saved model and predict the target for a new CSV file
@log_pipeline_step("Load a saved model and predict the target for a new CSV file")
def predict_with_saved_model(model_path: str, new_csv_path: str,
                             output_path: str = "new_predictions.csv") -> pd.DataFrame:
    bundle = joblib.load(model_path)        # only load files YOU created: joblib files can run code
    if bundle["sklearn_version"] != sklearn.__version__:
        print(f"Warning: the model was saved with scikit-learn {bundle['sklearn_version']}, "
              f"you have {sklearn.__version__}. Results may differ or loading may fail.")
    target = bundle["target_name"]
    original_rows = load_csv_dataset(new_csv_path, bundle.get("keep_as_text_cols"))

    raw = original_rows.drop(columns=[target], errors="ignore").copy()
    raw[target] = bundle["target_placeholder"]                  # placeholder, never used for predicting
    edited = apply_train_edits_to_test_table(raw, pd.DataFrame(columns=bundle["train_columns"]),
                                             bundle["edit_recipe"])
    x_new, _, _ = clean_dataset_and_split_features_target(
        edited, bundle["drop_cols"], task=bundle["task"], keep_all_rows=True)
    missing = [c for c in bundle["raw_feature_columns"] if c not in x_new.columns]
    if missing:
        raise ValueError(f"The new file is missing columns the model needs: {missing}")
    x_new = x_new[bundle["raw_feature_columns"]]
    if len(x_new) != len(original_rows):
        raise ValueError("Row count changed during preparation, so predictions cannot be matched to rows.")

    model, result = bundle["model"], original_rows.copy()
    if bundle["task"] == "classification":
        le = bundle["label_encoder"]
        names = [str(c) for c in le.classes_]
        binary = len(names) == 2
        proba = model.predict_proba(x_new)
        pred = predict_classes_with_optional_threshold(
            model, x_new, proba, binary, bundle["threshold"], bundle["pos"], names)
        result[f"predicted_{target}"] = le.inverse_transform(pred)
        for k, name in enumerate(names):
            result[f"probability_{name}"] = proba[:, k]
    else:
        result[f"predicted_{target}"] = model.predict(x_new)

    result.to_csv(output_path, index=False)
    print(f"Predictions for {len(result)} rows saved to {output_path}")
    return result

# ------------------------------------------------------------------------------------
# FUNCTION: main
# PURPOSE : The entry point: runs the whole pipeline on one CSV file.
# MAIN TASKS:
#   1. Load the CSV file.
#   2. Summarise the dataset, let the user fix/drop columns, choose the execution mode.
#   3. Optionally create new columns from formulas.
#   4. Decide regression or classification from the target column.
#   5. Run the matching workflow.
#   (The log of every step is available afterwards from get_call_log() or
#    format_call_log_as_text().)
# INPUT   : file_path (str) - path of the CSV file (the last column is the target)
# OUTPUT  : None
# ------------------------------------------------------------------------------------
# >>> [main] Entry point: runs all stages in order
def main(file_path: str,
         test_file_path: Optional[str] = None,
         ask_about_test_file: bool = True) -> None:
    # everything the user changes in the training table is written here, so the same
    # changes can be repeated on the test table
    edit_recipe: Dict[str, Any] = {"splits": [], "dtype_conversions": {}, "dropped_columns": [],
                                   "new_columns": [], "formula_source_columns": []}

    data = load_csv_dataset(file_path)
    if test_file_path is None and ask_about_test_file:
        test_file_path = ask_for_separate_test_file_path()
    raw_test_data = load_csv_dataset(test_file_path) if test_file_path else None

    df, is_standard = summarize_dataset_and_choose_execution_mode(data, file_path, edit_recipe)
    df = create_new_columns_from_formulas_interactively(df, edit_recipe)

    test_df = None
    test_has_target = True
    raw_test_rows = None
    if raw_test_data is not None:
        target_name = df.columns[-1]
        test_has_target = target_name in raw_test_data.columns
        raw_test_rows = raw_test_data.copy()          # the original test file, kept for saving predictions
        if not test_has_target:
            print(f"\nThe test file has no '{target_name}' column, so the program will PREDICT it. "
                  "A temporary placeholder value is used inside the pipeline (ignore it in the previews).")
            raw_test_data[target_name] = df[target_name].dropna().iloc[0]    # placeholder only, never scored
        test_df = apply_train_edits_to_test_table(raw_test_data, df, edit_recipe)

    task = detect_problem_type_from_target(df)
    print(f"\nDetected task: {task}")
    if task == "classification":
        run_classification_workflow(df, is_standard, test_df, test_has_target, raw_test_rows, edit_recipe)
    else:
        run_regression_workflow(df, is_standard, test_df, test_has_target, raw_test_rows, edit_recipe)


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == "predict":        # python pipeline.py predict model.joblib new.csv
        predict_with_saved_model(sys.argv[2], sys.argv[3])
    else:                                                      # python pipeline.py [train.csv]
        main(sys.argv[1] if len(sys.argv) > 1 else "creditcard.csv")