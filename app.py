"""
Model Brawl - a Streamlit website around your `automl_pipeline.py`
=====================================================================
HOW THE TWO FILES WORK TOGETHER
  automl_pipeline.py  = YOUR code, unchanged (save it with exactly this name, next to this file).
  app.py              = this file: the web pages. It CALLS your functions, so whenever you improve a
                        function in automl_pipeline.py the website uses the improved version.
  The ML decisions (splitting, cleaning, outliers, model scoring, tuning setup, threshold, final test)
  live in automl_pipeline.py. This file collects choices and draws results. It still does some
  display-only calculations for previews and charts.

RUN IT:   streamlit run app.py
"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")      # your pipeline imports matplotlib: never open desktop windows
import re
import ast
import functools
import html as _html
import io
import tempfile
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, cohen_kappa_score, confusion_matrix, f1_score,
                             log_loss, make_scorer, matthews_corrcoef, mean_absolute_error,
                             mean_absolute_percentage_error, mean_squared_error,
                             precision_recall_curve, precision_recall_fscore_support, r2_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, cross_validate, train_test_split
from sklearn.model_selection import KFold, RepeatedKFold, RepeatedStratifiedKFold
from sklearn.preprocessing import PowerTransformer

import automl_pipeline as ap                    # <- YOUR pipeline file

try:                                             # drag-and-drop lists (pip install streamlit-sortables)
    from streamlit_sortables import sort_items
    HAS_SORT = True
except Exception:
    HAS_SORT = False

st.set_page_config(page_title="Model Brawl", page_icon="🥊", layout="wide")
ap.PRINT_CALL_LOG_TO_CONSOLE = False            # the call log is shown on the "Call log" page instead
S = st.session_state


# =====================================================================================
#  SMALL UTILITIES
# =====================================================================================
def plot(fig: go.Figure) -> None:
    """Show a plotly figure full width (works on old and new Streamlit versions)."""
    _rec("CHART", describe_fig(fig))
    try:
        st.plotly_chart(fig, width="stretch")
    except Exception:
        st.plotly_chart(fig, use_container_width=True)

def seeded(key: str, initial: Any) -> None:
    """Give a widget its starting value through session state, ONCE.
    Never pass a changing value=/index=/default= to a widget: that changes the widget's identity and Streamlit
    then swallows the next click (the 'I have to click twice' bug)."""
    if key not in S:
        S[key] = initial

def table(df: pd.DataFrame, **kw: Any) -> None:
    record_table(df)
    try:
        st.dataframe(df, width="stretch", **kw)
    except Exception:
        st.dataframe(df, use_container_width=True, **kw)

def show_html(html: str, height: Any = 0, fallback_height: int = 320, scrolling: bool = False) -> None:
    """Embed an HTML snippet. Uses st.iframe (new Streamlit) and falls back to the old function on older versions."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=height)
    else:
        import streamlit.components.v1 as components
        components.html(html, height=height if isinstance(height, int) else fallback_height, scrolling=scrolling)

@contextmanager
def quiet_log():
    """Run previews without filling the call log (the log should show real actions only)."""
    n = len(ap.CALL_LOG)
    try:
        yield
    finally:
        del ap.CALL_LOG[n:]


def tick(fn):
    """Put one of this app's own functions into the call log, exactly like your pipeline functions."""
    return ap.log_pipeline_step(fn.__doc__.strip().splitlines()[0])(fn)


# ---- which session values belong to which step (so changing an early step clears the later ones) ----
STAGES = ["data", "columns", "split", "outliers", "encoding", "explore", "tournament", "tune", "threshold", "final"]
OUT = {
    "data": ["raw_df", "raw_test", "target_name"],
    "columns": ["df", "edit_recipe", "is_standard", "test_df", "test_has_target", "raw_test_rows", "late_drops"],
    "split": ["task", "x_train", "x_test", "y_train", "y_test", "drop_cols", "continuous_cols",
              "categorical_cols", "label_encoder", "clean_info", "type_pick"],
    "outliers": ["xo_train_con", "xo_train_cat", "xo_test_con", "xo_test_cat", "yo_train", "yo_test",
                 "clip_cols", "power_cols", "outlier_info"],
    "encoding": ["enc_plan", "preprocessor", "x_train_raw", "x_test_raw", "x_train_proc", "x_test_proc"],
    "explore": ["dropped_cols"],
    "tournament": ["leaderboard", "models", "curve_data", "failed", "technique", "sampler", "rank_info"],
    "tune": ["final_model", "model_name", "tuned_info"],
    "threshold": ["threshold", "pos"],
    "final": ["fitted_model", "final_results", "unlabeled_result", "perm_importance"],
}
DRAFT = {"columns": ["ops"], "outliers": ["oc"], "encoding": ["enc"], "explore": ["drop_sel", "mi_cache"],
         "tune": ["tune", "picked_model"], "threshold": ["oof"]}


def reset_after(stage: str, include_self: bool = True) -> None:
    i = STAGES.index(stage)
    for j, s in enumerate(STAGES):
        if j > i or (j == i and include_self):
            for k in OUT.get(s, []):
                S.pop(k, None)
        if j > i:
            for k in DRAFT.get(s, []):
                S.pop(k, None)


PAGES = ["1 · Data", "2 · Columns", "3 · Task & Split", "4 · Outliers & Skew", "5 · Encoding",
         "6 · Explore", "7 · Tournament", "8 · Tune", "9 · Threshold", "10 · Final Exam",
         "Data changes", "Predict new data", "Call log"]


def goto(page: str) -> None:
    S["_goto"] = page
    st.rerun()


def require(key: str, message: str = "Please finish the previous step first.") -> None:
    if key not in S:
        st.warning(message)
        st.stop()


def is_binary() -> bool:
    return S.get("task") == "classification" and S["label_encoder"] is not None and len(S["label_encoder"].classes_) == 2


# =====================================================================================
#  REPLACEMENT FOR ONE input() QUESTION INSIDE YOUR CLEANING FUNCTION
#  (rare classes: the decision is taken from the radio button on page 3)
# =====================================================================================
@ap.log_pipeline_step("Remove or keep classes that have too few rows (decision taken on the website)")
def _rare_classes_from_app(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    drop_small = str(S.get("rare_choice", "")).startswith("Drop")
    out = ap.remove_rare_classes(df, target_col, drop_small)
    before, after = df[target_col].value_counts(), out[target_col].value_counts()
    removed = [k for k in before.index if k not in after.index]
    kept_small = after[after < ap.RARE_CLASS_WARN]
    if len(kept_small):
        audit("Small classes kept (your choice)", f"Classes under {ap.RARE_CLASS_WARN} rows were kept; their scores will be less stable.",
              items=[f"class '{k}': {int(v)} rows" for k, v in kept_small.items()])
    if removed:
        audit("Rare classes removed", "Too few rows to split into train/test or to cross-validate.",
              rows=(len(df), len(out)), items=[f"class '{k}': {int(before[k])} rows" for k in removed],
              removed=df.loc[~df.index.isin(out.index)])
    return out


ap.handle_rare_classes_in_classification_target = _rare_classes_from_app


# =====================================================================================
#  DATA-CHANGE AUDIT TRAIL: a plain-language record of everything done to the data
#  (what changed, why, how many rows/columns, and the removed rows themselves)
# =====================================================================================
def audit(action: str, detail: str = "", rows: Optional[Tuple[int, int]] = None, cols: Optional[Tuple[int, int]] = None,
          items: Optional[List[str]] = None, removed: Optional[pd.DataFrame] = None) -> None:
    gone = removed if removed is not None and len(removed) else None
    S.setdefault("audit", []).append({
        "page": S.get("_audit_page", PAGES[0]), "scope": S.get("_audit_ctx", "Training data"),
        "action": action, "detail": detail, "rows": rows, "cols": cols, "items": list(items or []),
        "removed": None if gone is None else gone.head(300).copy(), "removed_n": 0 if gone is None else len(gone)})


def audit_clear_from(page: str) -> None:
    i = PAGES.index(page)
    S["audit"] = [e for e in S.get("audit", []) if PAGES.index(e["page"]) < i]


def _install(name: str, make: Any) -> None:
    orig = getattr(ap, name)
    if getattr(orig, "_audited", False):          # the app script re-runs often: wrap only once
        return
    wrapped = make(orig)
    wrapped._audited = True
    setattr(ap, name, wrapped)


def _rows_removed(title: str, why: str, kept: str):
    def make(orig):
        @functools.wraps(orig)
        def w(df, *a, **k):
            out = orig(df, *a, **k)
            gone = df.loc[~df.index.isin(out.index)]
            audit(title, why if len(gone) else kept, rows=(len(df), len(out)), cols=(df.shape[1], out.shape[1]), removed=gone)
            return out
        return w
    return make


_install("drop_rows_with_missing_target", _rows_removed(
    "Rows without a target value removed", "A row with no answer cannot teach or test a model.", "Checked: every row has a target value."))
_install("remove_rows_with_over_30_percent_missing", _rows_removed(
    "Mostly-empty rows removed (more than 30 % of the columns missing)", "Not worth repairing.", "Checked: no row is mostly empty."))
_install("remove_rows_with_any_missing_if_under_5_percent", _rows_removed(
    "Rows with any missing value removed", "Fewer than 5 % of the rows had a gap, so deleting them is safer than guessing.",
    "Kept: there are no gaps, or 5 % or more of the rows have gaps, so the imputer fills them later."))
_install("remove_duplicate_rows", _rows_removed(
    "Duplicate rows removed", "Identical rows would be counted twice and can leak between train and test.", "Checked: no duplicate rows."))


def _make_expand_datetime(orig):
    @functools.wraps(orig)
    def w(df):
        out = orig(df)
        new = [c for c in out.columns if c not in df.columns]
        old = [c for c in df.columns if c not in out.columns]
        audit("Date/time columns turned into numbers", "Models cannot read dates: each date became year, month, day, hour, minute, second.",
              cols=(df.shape[1], out.shape[1]), items=[f"removed: {c}" for c in old] + [f"new: {c}" for c in new]) if old else \
            audit("Date/time columns", "Checked: there are no date/time columns.")
        return out
    return w


_install("expand_datetime_columns_into_parts", _make_expand_datetime)


def _make_drop_columns(orig):
    @functools.wraps(orig)
    def w(df, columns_to_drop):
        out = orig(df, columns_to_drop)
        if S.get("_audit_ctx") != "Training data":          # on training data the 'find_...' steps below explain each drop
            gone = [c for c in df.columns if c not in out.columns]
            audit("Same columns dropped as in the training data", cols=(df.shape[1], out.shape[1]), items=gone)
        return out
    return w


_install("drop_columns_if_present", _make_drop_columns)


def _make_find_index_null(orig):
    @functools.wraps(orig)
    def w(df, target_col):
        out = orig(df, target_col)
        items = []
        for c in out:
            miss = df[c].isna().mean()
            items.append(f"{c} - " + (f"{miss:.0%} of the values are missing (limit {ap.MISSING_COLUMN_LIMIT:.0%})"
                                      if miss > ap.MISSING_COLUMN_LIMIT
                                      else "row-number column (unique whole numbers that only go up or down)"))
        audit("Columns dropped: row numbers / mostly empty", "No useful signal for a model." if out else "Checked: no row-number or mostly-empty columns.",
              cols=(df.shape[1] - 1, df.shape[1] - 1 - len(out)), items=items)
        return out
    return w


def _make_find_duplicate(orig):
    @functools.wraps(orig)
    def w(df, target_col):
        out = orig(df, target_col)
        items = []
        for c in out:
            twin = next((o for o in df.columns if o != c and df[o].equals(df[c])), "an earlier column")
            items.append(f"{c} - exact copy of '{twin}'")
        audit("Columns dropped: exact copies of another column", "" if out else "Checked: no duplicate columns.",
              cols=(df.shape[1] - 1, df.shape[1] - 1 - len(out)), items=items)
        return out
    return w


def _make_find_constant(orig):
    @functools.wraps(orig)
    def w(df, target_col):
        out = orig(df, target_col)
        items = [f"{c} - always the same value ({df[c].dropna().iloc[0] if df[c].notna().any() else 'empty'})" for c in out]
        audit("Columns dropped: only one value", "A column that never changes cannot help predict anything." if out else "Checked: no constant columns.",
              cols=(df.shape[1] - 1, df.shape[1] - 1 - len(out)), items=items)
        return out
    return w


def _make_separate(orig):
    @functools.wraps(orig)
    def w(x, threshold=15):
        cont, cat = orig(x, threshold)
        items = [f"{c}: continuous (numbers on a scale)" for c in cont]
        for c in cat:
            s = x[c]
            why = ("text" if not pd.api.types.is_numeric_dtype(s) else "True/False" if pd.api.types.is_bool_dtype(s)
                   else "2 or fewer distinct values" if s.nunique() <= 2 else f"whole numbers with at most {threshold} distinct values")
            items.append(f"{c}: categorical ({why})")
        audit("Feature columns sorted: continuous vs categorical", "Continuous columns get outlier/skew handling and scaling; categorical ones get encoded.", items=items)
        return cont, cat
    return w


_install("find_index_like_and_mostly_null_columns", _make_find_index_null)
_install("find_duplicate_columns", _make_find_duplicate)
_install("find_constant_columns", _make_find_constant)
_install("separate_continuous_and_categorical_columns", _make_separate)


def show_audit(page: Optional[str] = None, title: str = "📝 What the pipeline changed in your data") -> None:
    entries = [e for e in S.get("audit", []) if page is None or e["page"] == page]
    if not entries:
        return
    st.subheader(title)
    for e in entries:
        shrink = (e["rows"] and e["rows"][1] < e["rows"][0]) or (e["cols"] and e["cols"][1] < e["cols"][0])
        grow = e["cols"] and e["cols"][1] > e["cols"][0]
        icon = "🗑" if shrink else ("➕" if grow else "✔")
        bits = []
        if e["rows"]:
            bits.append(f"rows {e['rows'][0]:,} → {e['rows'][1]:,}")
        if e["cols"]:
            bits.append(f"columns {e['cols'][0]} → {e['cols'][1]}")
        st.markdown(f"{icon} **{e['action']}**" + (f"  ·  *{e['scope']}*" if e["scope"] != "Training data" else "")
                    + ("  ·  " + " · ".join(bits) if bits else ""))
        if e["detail"]:
            st.caption(e["detail"])
        if e["items"]:
            st.markdown("\n".join(f"- {x}" for x in e["items"][:40]) + (f"\n- … and {len(e['items']) - 40} more" if len(e["items"]) > 40 else ""))
        if e["removed"] is not None:
            with st.expander(f"Show the {e['removed_n']:,} removed rows" + (" (first 300)" if e["removed_n"] > 300 else "")):
                table(e["removed"])


# =====================================================================================
#  PLOT BUILDERS (plotly = hover, zoom, download as image)
# =====================================================================================
def downsample_index(n: int, limit: int = 1500) -> np.ndarray:
    return np.unique(np.linspace(0, n - 1, min(n, limit)).astype(int))


def pr_curve_fig(y_bin: np.ndarray, score: np.ndarray, pos_name: str, title: str,
                 thr: Optional[float] = None) -> go.Figure:
    prec, rec, thr_pr = precision_recall_curve(y_bin, score)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    n_flag = len(score) - np.searchsorted(np.sort(score), thr_pr, side="left")
    idx = downsample_index(len(thr_pr))
    fig = go.Figure()
    fig.add_scatter(x=rec[:-1][idx], y=prec[:-1][idx], mode="lines", name="precision-recall curve",
                    customdata=np.column_stack([thr_pr[idx], f1[:-1][idx], n_flag[idx]]),
                    hovertemplate=("threshold %{customdata[0]:.4f}<br>precision %{y:.3f}<br>recall %{x:.3f}"
                                   "<br>F1 %{customdata[1]:.3f}<br>flagged cases %{customdata[2]}<extra></extra>"))
    fig.add_hline(y=float(y_bin.mean()), line_dash="dash", line_color="grey",
                  annotation_text=f"no-skill = {y_bin.mean():.3f}")
    if thr is not None:
        flagged = score >= thr
        tp = int((flagged & (y_bin == 1)).sum())
        fig.add_scatter(x=[tp / max(int((y_bin == 1).sum()), 1)], y=[tp / max(int(flagged.sum()), 1)],
                        mode="markers", marker=dict(color="red", size=13), name=f"chosen threshold {thr:.3f}")
    fig.update_layout(title=f"{title} - positive class '{pos_name}'<br><sup>ROC-AUC {roc_auc_score(y_bin, score):.3f} · "
                            f"PR-AUC {average_precision_score(y_bin, score):.3f} · hover to read each threshold</sup>",
                      xaxis_title="Recall (real positives caught)", yaxis_title="Precision (alerts that are real)",
                      xaxis_range=[0, 1.02], yaxis_range=[0, 1.02], height=470)
    return fig


def metrics_vs_threshold_fig(y_bin: np.ndarray, score: np.ndarray, thr: Optional[float]) -> go.Figure:
    prec, rec, thr_pr = precision_recall_curve(y_bin, score)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    idx = downsample_index(len(thr_pr))
    fig = go.Figure()
    for name, v in (("precision", prec[:-1]), ("recall", rec[:-1]), ("F1", f1[:-1])):
        fig.add_scatter(x=thr_pr[idx], y=v[idx], mode="lines", name=name)
    if thr is not None:
        fig.add_vline(x=thr, line_dash="dash", line_color="red", annotation_text=f"{thr:.3f}")
    fig.update_layout(title="Precision, recall and F1 for every possible threshold", xaxis_title="Threshold",
                      yaxis_title="Score", height=400, hovermode="x unified")
    return fig


def roc_fig(y_bin: np.ndarray, score: np.ndarray) -> go.Figure:
    fpr, tpr, _ = roc_curve(y_bin, score)
    idx = downsample_index(len(fpr))
    fig = go.Figure()
    fig.add_scatter(x=fpr[idx], y=tpr[idx], mode="lines", name="model")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="random guessing")
    fig.update_layout(title=f"ROC curve (AUC = {roc_auc_score(y_bin, score):.3f})", xaxis_title="False positive rate",
                      yaxis_title="True positive rate (recall)", height=400)
    return fig


def confusion_fig(cm: np.ndarray, names: List[str], fmt: str, title: str) -> go.Figure:
    fig = px.imshow(cm, x=[f"pred {n}" for n in names], y=[f"true {n}" for n in names], text_auto=fmt,
                    color_continuous_scale="Blues", aspect="auto")
    fig.update_layout(title=title, height=420, coloraxis_showscale=False)
    return fig


def ovr_curves_fig(y_true: np.ndarray, proba: np.ndarray, names: List[str]) -> go.Figure:
    fig = make_subplots(rows=1, cols=2, subplot_titles=("ROC (one class vs the rest)", "Precision-recall (one class vs the rest)"))
    for k, n in enumerate(names):
        yk = (y_true == k).astype(int)
        if yk.sum() == 0 or yk.sum() == len(yk):
            continue
        fpr, tpr, _ = roc_curve(yk, proba[:, k])
        p, r, _ = precision_recall_curve(yk, proba[:, k])
        fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{n} (AUC {roc_auc_score(yk, proba[:, k]):.2f})", row=1, col=1)
        fig.add_scatter(x=r, y=p, mode="lines", name=f"{n} (AP {average_precision_score(yk, proba[:, k]):.2f})", row=1, col=2)
    fig.update_layout(height=430)
    return fig


def corr_heatmap(corr: pd.DataFrame) -> go.Figure:
    fig = px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto",
                    text_auto=".2f" if corr.shape[0] <= 20 else False)
    fig.update_layout(height=max(450, 22 * corr.shape[0]), title="Correlation heat map (red = positive, blue = negative)")
    return fig


def leaderboard_fig(lb: pd.DataFrame, mean_col: str, std_col: Optional[str], label: str) -> go.Figure:
    d = lb.sort_values(mean_col)
    fig = px.bar(d, x=mean_col, y="model", orientation="h", error_x=d[std_col] if std_col else None,
                 color=mean_col, color_continuous_scale="Viridis", text=d[mean_col].round(3))
    fig.update_layout(title=f"Tournament: {label} (higher is better; bars = mean over folds, whiskers = spread)",
                      height=max(350, 38 * len(d)), coloraxis_showscale=False, yaxis_title=None)
    return fig


def model_pr_curves_fig(curve_data: Dict[str, Tuple[np.ndarray, np.ndarray]], order: List[str]) -> go.Figure:
    fig = go.Figure()
    prevalence = None
    for name in order:
        if name not in curve_data:
            continue
        y_bin, score = curve_data[name]
        prevalence = float(y_bin.mean())
        p, r, _ = precision_recall_curve(y_bin, score)
        idx = downsample_index(len(p))
        fig.add_scatter(x=r[idx], y=p[idx], mode="lines",
                        name=f"{name} (PR-AUC {average_precision_score(y_bin, score):.3f} · ROC-AUC {roc_auc_score(y_bin, score):.3f})")
    if prevalence is not None:
        fig.add_hline(y=prevalence, line_dash="dash", line_color="grey", annotation_text=f"no-skill = {prevalence:.4f}")
    fig.update_layout(title="Precision-recall curves of all models (validation folds of the tournament)",
                      xaxis_title="Recall", yaxis_title="Precision", height=520, xaxis_range=[0, 1.01], yaxis_range=[0, 1.02])
    return fig


def profile(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str), "nulls": df.isna().sum(), "null %": (df.isna().mean() * 100).round(1),
        "unique": df.nunique(),
        "example": df.apply(lambda s: str(s.dropna().iloc[0]) if s.notna().any() else "")})


def load_csv_upload(f: Any, keep: Optional[List[str]] = None) -> Tuple[pd.DataFrame, str]:
    path = os.path.join(tempfile.gettempdir(), "automl_upload_" + os.path.basename(f.name))
    with open(path, "wb") as fh:
        fh.write(f.getvalue())
    return ap.load_csv_dataset(path, keep), path           # your loader (so it is in the call log)


# =====================================================================================
#  PAGE 1 - DATA
# =====================================================================================
def page_data() -> None:
    st.header("1 · Load your data")
    st.caption("Upload a CSV. By default the LAST column is the target (what you want to predict); you can change it below.")
    c1, c2 = st.columns(2)
    train_file = c1.file_uploader("Training CSV", type=["csv"], key="up_train")
    has_test = c2.checkbox("I also have a separate test CSV (otherwise 80 % / 20 % split)")
    test_file = c2.file_uploader("Test CSV (may be without the target column → predictions only)",
                                 type=["csv"], key="up_test") if has_test else None
    keep_cols = list(S.get("na_keep_cols", S.get("na_keep", [])))      # columns where NA-like words are real answers
    if train_file is None:
        if "loaded_df" not in S:
            st.info("Upload a CSV file to begin.")
            return
        sig = S["data_sig"] if len(S["data_sig"]) >= 5 else tuple(S["data_sig"]) + ((),)
        if tuple(keep_cols) != sig[4]:
            reset_after("data")
            S.pop("audit", None)
            S["loaded_df"] = ap.load_csv_dataset(S["train_path"], keep_cols)
            S["loaded_test"] = ap.load_csv_dataset(S["test_path"], keep_cols) if S.get("test_path") else None
            S["data_sig"] = sig = sig[:4] + (tuple(keep_cols),)
        st.success(f"Using the file you uploaded earlier: **{sig[0]}**" + (f" and test file **{sig[2]}**" if sig[2] else "")
                   + ". Upload a different file above to replace it (this restarts the pipeline).")
        file_size = sig[1]
    else:
        sig = (train_file.name, train_file.size, test_file.name if test_file else None,
               test_file.size if test_file else None, tuple(keep_cols))
        if S.get("data_sig") != sig:
            reset_after("data")
            S.pop("audit", None)
            try:
                S["loaded_df"], S["train_path"] = load_csv_upload(train_file, keep_cols)
                S["loaded_test"], S["test_path"] = load_csv_upload(test_file, keep_cols) if test_file else (None, None)
            except Exception as e:
                st.error(f"Could not read the file: {e}")
                return
            S["data_sig"] = sig
        file_size = train_file.size
    df, test_df = S["loaded_df"], S["loaded_test"]

    m = st.columns(5)
    m[0].metric("Rows", f"{len(df):,}")
    m[1].metric("Columns", df.shape[1])
    m[2].metric("File size", f"{file_size / 1024 / 1024:.2f} MB")
    m[3].metric("Missing cells", f"{100 * df.isna().mean().mean():.1f} %")
    m[4].metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
    if S.get("na_report_sig") != sig[:4]:
        S["na_report"], S["na_report_sig"] = ap.find_na_words_in_file(S["train_path"]), sig[:4]
    report = S["na_report"]
    if len(report):
        with st.expander("⚠ Some cells contain words that are normally treated as missing (NA, N/A, null, ...)", expanded=True):
            st.write("A word like `NA` can mean 'unknown' **or** 'does not apply' (for example 'no garage'). "
                     "Select the columns where it is a real answer: those cells are then kept as the text value instead of "
                     "becoming missing. Empty cells always stay missing.")
            table(report, hide_index=True)
            with_words = list(dict.fromkeys(report["column"]))
            seeded("na_keep_cols", [c for c in S.get("na_keep", []) if c in with_words])
            S["na_keep"] = st.multiselect("Columns where these words are real answers", with_words, key="na_keep_cols")
            st.caption("Tip: this suits category-like columns. In a numeric column, keeping the word turns the whole "
                       "column into text, so leave numeric columns as missing unless you have a reason.")

    target = st.selectbox("Target column (what the model should predict)", list(df.columns),
                          index=list(df.columns).index(S["target_name"]) if S.get("target_name") in df.columns else df.shape[1] - 1,
                          key=f"target_{hash(sig[:4])}")
    t1, t2 = st.tabs(["Preview", "Column profile"])
    with t1:
        table(df.head(10))
    with t2:
        prof = profile(df)
        table(prof)
        miss = prof[prof["null %"] > 0].reset_index().rename(columns={"index": "column"})
        if len(miss):
            plot(px.bar(miss, x="null %", y="column", orientation="h", title="Columns with missing values"))

    st.subheader("Target at a glance")
    y = df[target].dropna()
    if pd.api.types.is_numeric_dtype(y) and y.nunique() > 15:
        plot(px.histogram(y, nbins=40, title=f"Distribution of '{target}' (skew {y.skew():.2f})"))
    else:
        vc = y.value_counts().reset_index()
        vc.columns = [target, "rows"]
        plot(px.bar(vc, x=target, y="rows", title=f"Rows per value of '{target}'"))

    if test_df is not None:
        st.success(f"Separate test file loaded: {len(test_df):,} rows. "
                   + ("It contains the target, so it will be SCORED." if target in test_df.columns
                      else "It has no target column, so the app will PREDICT it."))
    if st.button("Continue → Columns", type="primary"):
        reset_after("data")
        S.pop("audit", None)
        S["raw_df"] = df[[c for c in df.columns if c != target] + [target]].copy()
        S["raw_test"] = None
        if test_df is not None:
            S["raw_test"] = test_df[[c for c in test_df.columns if c != target]
                                    + ([target] if target in test_df.columns else [])].copy()
        S["target_name"] = target
        goto(PAGES[1])


# =====================================================================================
#  PAGE 2 - COLUMNS (split / convert / drop / formulas) + execution mode
# =====================================================================================
def make_recipe(ops: List[dict]) -> Dict[str, Any]:
    r: Dict[str, Any] = {"splits": [], "regex_extractions": [], "dtype_conversions": {}, "dropped_columns": [],
                         "new_columns": [], "formula_source_columns": []}   
    for op in ops:
        k = op["kind"]
        if k == "split":
            r["splits"].append({key: op[key] for key in ("column", "delimiter", "n_parts", "new_columns", "drop_original", "from_right")})
        elif k == "regex":
            r["regex_extractions"].append({key: op[key] for key in
                                           ("column", "pattern", "new_columns", "drop_original", "fill_value")})
        elif k == "dtype":
            r["dtype_conversions"][op["column"]] = op["dtype"]
        elif k == "drop":
            r["dropped_columns"].append(op["column"])
        elif k == "formula":
            r["new_columns"].append((op["name"], op["formula"]))
    return r


def edit_pipeline(raw: pd.DataFrame, ops: List[dict], target: str):
    """Apply the user's edits in the same fixed order that your apply_train_edits_to_test_table uses
    (splits → type changes → drops → formulas → drop formula sources), so train and test always match."""
    r = make_recipe(ops)
    df = raw.copy()
    for s in r["splits"]:
        if s["column"] in df.columns:
            ap.split_column_into_parts(df, s["column"], s["delimiter"], s["n_parts"], s["new_columns"], s["drop_original"], s["from_right"])
    for rx in r["regex_extractions"]:
        if rx["column"] in df.columns:
            ap.extract_column_with_regex(df, rx["column"], rx["pattern"], rx["new_columns"],
                                         rx["drop_original"], rx["fill_value"])
    for col, dt in r["dtype_conversions"].items():
        if col in df.columns:
            ap.convert_column_to_dtype(df, col, dt)
    df = df.drop(columns=[c for c in r["dropped_columns"] if c in df.columns])
    df_pre = df.copy()
    used_by_formula = {}
    for name, f in r["new_columns"]:
        values, used_by_formula[name] = ap.evaluate_formula(df, f)
        df.insert(len(df.columns) - 1, name, values)
    names: set = set()
    for op in ops:                                              # only formulas whose sources should be removed
        if op["kind"] == "formula" and not op.get("keep_sources", False):
            names |= set(used_by_formula[op["name"]])
    created = {name for name, _ in r["new_columns"]}            # never remove a column that a formula created
    r["formula_source_columns"] = [c for c in names if c in df.columns and c != target and c not in created]
    df = df.drop(columns=r["formula_source_columns"])
    return df, r, df_pre


def edits_changed() -> None:
    reset_after("columns")
    audit_clear_from(PAGES[1])


def audit_column_edits(raw: pd.DataFrame, df: pd.DataFrame, raw_test: Optional[pd.DataFrame], test_df: Optional[pd.DataFrame],
                       recipe: Dict[str, Any]) -> None:
    for s in recipe["splits"]:
        audit(f"Column '{s['column']}' split into {s['n_parts']} columns",
              f"Cut at the delimiter {s['delimiter']!r} (counting from the {'right' if s['from_right'] else 'left'}). "
              + ("The original column was removed." if s["drop_original"] else "The original column was kept."),
              items=[f"new column: {c}" for c in s["new_columns"]])
    for rx in recipe["regex_extractions"]:
        audit(f"Column '{rx['column']}' split with a regular expression",
              f"Pattern {rx['pattern']!r}. Rows that do not match "
              + (f"were filled with '{rx['fill_value']}'." if rx["fill_value"] else "stay missing.")
              + (" The original column was removed." if rx["drop_original"] else " The original column was kept."),
              items=[f"new column: {c}" for c in rx["new_columns"]])
    for col, dt in recipe["dtype_conversions"].items():
        audit(f"Column '{col}' converted to {dt}", "Values that cannot be converted become empty (missing).")
    if recipe["dropped_columns"]:
        audit("Columns dropped by you", items=recipe["dropped_columns"])
    for name, f in recipe["new_columns"]:
        audit(f"New column '{name}' created", f"Formula: {f}")
    if recipe["formula_source_columns"]:
        audit("Formula source columns removed", "The columns used inside the formulas were removed afterwards.",
              items=recipe["formula_source_columns"])
    audit("Table after your edits", "Nothing changed." if not (recipe["splits"] or recipe["dtype_conversions"] or recipe["dropped_columns"]
                                                          or recipe["new_columns"]) else "",
          rows=(len(raw), len(df)), cols=(raw.shape[1], df.shape[1]))
    if test_df is not None and raw_test is not None:
        S["_audit_ctx"] = "Test file"
        audit("Same edits repeated on the test file", cols=(raw_test.shape[1], test_df.shape[1]), rows=(len(raw_test), len(test_df)))
        S["_audit_ctx"] = "Training data"
SPLIT_KEYS = ["split_col", "split_delims", "split_custom", "split_max", "split_dir", "split_keep"]
DTYPE_KEYS = ["dt_col", "dt_kind"]
DROP_KEYS = ["drop_pick", "quick_drop"]
FORMULA_KEYS = ["f_name", "f_formula", "f_keep"]
REGEX_KEYS = ["rx_col", "rx_pattern", "rx_names", "rx_keep", "rx_fill"]
ALL_EDIT_KEYS = SPLIT_KEYS + DTYPE_KEYS + DROP_KEYS + FORMULA_KEYS + REGEX_KEYS
AUTO_MAX_PARTS = 50      # upper limit used when the number of new columns is detected automatically
SPLIT_KEYS = ["split_col", "split_delims", "split_custom", "split_max_txt", "split_dir", "split_keep"]


def commit_op(op: dict, reset_keys: Optional[List[str]] = None) -> None:
    """Button callback: runs BEFORE the page re-runs, so the edit is stored and the tab's inputs are cleared first."""
    S["ops"].append(op)
    for k in (reset_keys or []):
        S.pop(k, None)                      # old selections may refer to columns that no longer exist
    S["_edit_flash"] = f"Done: {op['kind']} applied."
    edits_changed()


def commit_drop(cols: List[str]) -> None:
    """Button callback for the Drop tab."""
    for c in cols:
        S["ops"].append({"kind": "drop", "column": c})
    for k in DROP_KEYS:
        S.pop(k, None)
    S["_edit_flash"] = f"Dropped: {', '.join(cols)}"
    edits_changed()


def undo_last_edit() -> None:
    if S.get("ops"):
        S["ops"].pop()
    for k in ALL_EDIT_KEYS:
        S.pop(k, None)
    edits_changed()


def reset_all_edits() -> None:
    S.get("ops", []).clear()
    for k in ALL_EDIT_KEYS:
        S.pop(k, None)
    edits_changed()

COMMON_DELIMS = {"comma ( , )": ",", "space": " ", "hyphen ( - )": "-", "underscore ( _ )": "_", "slash ( / )": "/",
                 "backslash ( \\ )": "\\", "semicolon ( ; )": ";", "colon ( : )": ":", "pipe ( | )": "|",
                 "dot ( . )": ".", "tab": "\t"}

def unique_values_table(s: pd.Series) -> pd.DataFrame:
    """The distinct values of a column, most frequent first. A value with a space at the start or the end is shown in quotes."""
    values = s.value_counts(dropna=False).index
    shown = []
    for v in values:
        if pd.isna(v):
            shown.append("(missing)")
        else:
            text = str(v)
            shown.append(repr(text) if text != text.strip() else text)
    return pd.DataFrame({"value": shown})


def show_unique_values(df_pre: pd.DataFrame, target: str) -> None:
    """Panel on the Columns page: the distinct values of any text column, so the user can see them before editing."""
    text_cols = [c for c in df_pre.columns if pd.api.types.is_string_dtype(df_pre[c])]
    if not text_cols:
        return
    with st.expander("🔍 Look at the values of a text column", expanded=True):
        if S.get("inspect_col") not in text_cols:          # the column may have been split or dropped meanwhile
            S.pop("inspect_col", None)
        col = st.selectbox("Text column to inspect", text_cols, key="inspect_col",
                           format_func=lambda c: c + ("  (target)" if c == target else ""))
        tbl = unique_values_table(df_pre[col])
        st.write(f"**{len(tbl):,}** unique value(s)" + (" (showing the first 300)" if len(tbl) > 300 else ""))
        table(tbl.head(300), hide_index=True, height=min(35 * len(tbl.head(300)) + 38, 300))

def describe_op(o: dict) -> str:
    """One readable sentence for an edit (the stored recipe itself is not changed)."""
    names = {" ": "space", "\t": "tab", ",": "comma", "-": "hyphen", "_": "underscore", "/": "slash",
             "\\": "backslash", ";": "semicolon", ":": "colon", "|": "pipe", ".": "dot"}
    if o["kind"] == "split":
        d = o["delimiter"] if isinstance(o["delimiter"], list) else [o["delimiter"]]
        delims = ", ".join(names.get(x, repr(x)) for x in d)
        return (f"Split '{o['column']}' at {delims} (from the {'right' if o['from_right'] else 'left'}) into "
                f"{', '.join(o['new_columns'])}; original {'removed' if o['drop_original'] else 'kept'}")
    if o["kind"] == "regex":
        return (f"Extract from '{o['column']}' with regex {o['pattern']} into {', '.join(o['new_columns'])}; "
                f"original {'removed' if o['drop_original'] else 'kept'}")
    if o["kind"] == "dtype":
        return f"Convert '{o['column']}' to {o['dtype']}"
    if o["kind"] == "drop":
        return f"Drop '{o['column']}'"
    return (f"New column '{o['name']}' = {o['formula']}; source columns "
            f"{'kept' if o.get('keep_sources') else 'removed'}")

def page_columns() -> None:
    require("raw_df")
    st.header("2 · Review and edit columns")
    st.caption("Everything you do here is recorded as a 'recipe' and is repeated automatically on the test file and on any new data you predict later.")
    raw, target = S["raw_df"], S["target_name"]
    ops: List[dict] = S.setdefault("ops", [])
    try:
        with quiet_log():
            df_final, recipe, df_pre = edit_pipeline(raw, ops, target)
    except Exception as e:
        st.error(f"The last edit could not be applied: {e}")
        st.button("Undo last edit", key="undo_err", on_click=undo_last_edit)
        st.stop()

    st.caption(f"Edits recorded so far: {len(ops)}")
    if "_edit_flash" in S:
        st.success(S.pop("_edit_flash"))
    show_unique_values(df_pre, target)
    EDIT_SECTIONS = ["✂ Split a text column", "🔎 Extract with regex", "🔁 Change data type",
                     "🗑 Drop columns", "➕ New columns (formulas)"]
    section = st.radio("What do you want to do?", EDIT_SECTIONS, horizontal=True, key="edit_section",
                       label_visibility="collapsed")
    if section == EDIT_SECTIONS[0]:
        text_cols = [c for c in df_pre.columns if c != target and pd.api.types.is_string_dtype(df_pre[c])]
        if not text_cols:
            st.info("No text columns to split.")
        else:
            col = st.selectbox("Text column", text_cols, key="split_col")
            picked = st.multiselect("Delimiters (pick one or several)", list(COMMON_DELIMS), key="split_delims")
            custom = st.text_input("Other delimiters (optional), separated by commas, e.g.  ->, #, ::", key="split_custom")
            delimiters = [COMMON_DELIMS[p] for p in picked] + [{"space": " ", "tab": "\t"}.get(c.strip().lower(), c.strip())
                                                                for c in custom.split(",") if c.strip()]
            delimiters = list(dict.fromkeys(delimiters))          # remove repeats, keep the order
            raw_max = st.text_input("Most new columns (optional)", key="split_max_txt",
                                    placeholder="leave empty to detect automatically",
                                    help="Leave this empty and the app creates as many columns as the longest value needs "
                                         "(the highest number of delimiters in any row + 1). Type a number only if you want to "
                                         "limit it: the last column then keeps all the remaining text.").strip()
            auto = raw_max == ""
            max_parts: Optional[int] = AUTO_MAX_PARTS
            if not auto:
                if raw_max.isdigit() and int(raw_max) >= 2:
                    max_parts = int(raw_max)
                else:
                    max_parts = None
                    st.error("Type a whole number of 2 or more, or leave the box empty.")
            direction = st.radio("Start cutting from", ["Left", "Right"], horizontal=True, key="split_dir",
                                 help="Left: piece 1 is the FIRST part (the surname in 'Braund, Mr. Owen'). "
                                      "Right: piece 1 is the LAST part and the leftover text goes in the last piece.")
            from_right = direction == "Right"
            keep = st.checkbox("Keep the original column as well", key="split_keep")
            if delimiters and max_parts:
                delimiter = delimiters if len(delimiters) > 1 else delimiters[0]
                with quiet_log():
                    parts = ap.cut_text_column_from_right(df_pre[col], delimiter, max_parts, from_right)
                parts = parts.loc[:, parts.notna().any()]
                n = parts.shape[1]
                if n < 2:
                    st.warning(f"The delimiter {delimiter!r} does not appear in '{col}', nothing to split.")
                else:
                    if auto:
                        st.caption(f"Detected {n} pieces in the longest value, so {n} new columns will be created.")
                        if n > 15:
                            st.warning(f"{n} columns is a lot. The chosen delimiter may be cutting free text into many words; "
                                       "check the preview below, or type a number above to limit it.")
                    shown = parts.copy()
                    shown.columns = [f"piece {i + 1}" for i in range(n)]
                    table(pd.concat([df_pre[col].rename("original"), shown], axis=1).head(8))
                    new_names: List[str] = []
                    for i in range(n):
                        name, k = f"{col}_part{i + 1}", 2
                        while name in df_pre.columns or name in new_names:
                            name, k = f"{col}_part{i + 1}_{k}", k + 1
                        new_names.append(name)
                    st.button(f"Create {n} new columns from '{col}'", key="split_create", on_click=commit_op,
                              args=({"kind": "split", "column": col, "delimiter": delimiter, "n_parts": n,
                                     "new_columns": new_names, "drop_original": not keep, "from_right": from_right},
                                    SPLIT_KEYS))
    elif section == EDIT_SECTIONS[2]:
        str_cols = [c for c in df_pre.columns if c != target and pd.api.types.is_string_dtype(df_pre[c])]
        if not str_cols:
            st.info("No text columns to convert.")
        else:
            col = st.selectbox("Text column to convert", str_cols, key="dt_col")
            dt = st.radio("Convert to", ["float", "integer", "boolean"], horizontal=True, key="dt_kind")
            tmp = df_pre[[col]].copy()
            with quiet_log():
                ap.convert_column_to_dtype(tmp, col, dt)
            st.write(f"Nulls before: **{int(df_pre[col].isna().sum())}** → after: **{int(tmp[col].isna().sum())}** "
                     "(values that cannot be converted become empty)")
            table(pd.concat([df_pre[col].rename("before"), tmp[col].rename("after")], axis=1).head(8))
            st.button("Apply conversion", key="dt_apply", on_click=commit_op,
                      args=({"kind": "dtype", "column": col, "dtype": dt}, DTYPE_KEYS))
    elif section == EDIT_SECTIONS[3]:
        picks = st.multiselect("Columns to drop (the target can never be dropped)",
                               [c for c in df_pre.columns if c != target], key="drop_pick")
        if picks:
            st.button("Drop selected columns", key="drop_apply", on_click=commit_drop, args=(list(picks),))
    elif section == EDIT_SECTIONS[4]:
        st.write("Build a new column from existing ones, e.g. `weight / (height*height)`.")
        fname = st.text_input("Name of the new column", key="f_name")
        formula = st.text_input("Formula (use column names exactly as written)", key="f_formula")
        keep_src = st.checkbox("Keep the columns used in the formula in the table", key="f_keep",
                               help="Unticked (default): the columns used in the formula are removed after the new column is "
                                    "created. Ticked: they stay in the table next to the new column.")
        if fname and formula:
            try:
                with quiet_log():
                     preview, used = ap.evaluate_formula(df_pre, formula)
                used = [c for c in used if c != target]
                if fname in df_pre.columns:
                    st.error("A column with this name already exists.")
                else:
                    if used:
                        st.caption(("These columns stay in the table: " if keep_src else "These columns will be removed: ")
                                   + ", ".join(used))
                    table(pd.DataFrame({fname: preview}).head(8))
                    st.button("Add this new column", key="f_apply", on_click=commit_op,
                              args=({"kind": "formula", "name": fname, "formula": formula, "keep_sources": keep_src},
                                    FORMULA_KEYS))
            except Exception as e:
                st.error(f"Formula problem: {e}")

    elif section == EDIT_SECTIONS[1]:
        rx_cols = [c for c in df_pre.columns if c != target and pd.api.types.is_string_dtype(df_pre[c])]
        if not rx_cols:
            st.info("No text columns to extract from.")
        else:
            st.write(r"Pull parts out of a text column with a regular expression. Every **capture group** `( ... )` becomes "
                     r"one new column. Example for names like `Braund, Mr. Owen Harris`: `,\s*([^.]+)\.` gives the title (`Mr`). "
                     "Add `(?i)` at the start to ignore upper/lower case.")
            col = st.selectbox("Text column", rx_cols, key="rx_col")
            pattern = st.text_input("Regular expression (with at least one capture group)", key="rx_pattern",
                                    placeholder=r",\s*([^.]+)\.")
            names_txt = st.text_input("Names of the new columns (optional, separated by commas)", key="rx_names",
                                      placeholder="leave empty for automatic names (named groups (?P<Title>...) keep their name)")
            fill = st.text_input("Value for rows that do not match (optional)", key="rx_fill",
                                 placeholder="leave empty to keep them missing, or type e.g. Unknown").strip()
            keep = st.checkbox("Keep the original column as well", key="rx_keep")
            if pattern:
                compiled, n_groups = None, 0
                try:
                    compiled = re.compile(pattern)
                    n_groups = compiled.groups
                except re.error as e:
                    st.error(f"This is not a valid regular expression: {e}")
                if compiled is not None and n_groups == 0:
                    st.warning("The expression needs at least one capture group: put the part you want to keep inside ( ).")
                if n_groups:
                    by_index = {i - 1: n for n, i in compiled.groupindex.items()}
                    defaults = [by_index.get(i, f"{col}_extract" if n_groups == 1 else f"{col}_extract{i + 1}")
                                for i in range(n_groups)]
                    typed = [x.strip() for x in names_txt.split(",") if x.strip()]
                    names: Optional[List[str]] = typed or defaults
                    if len(names) != n_groups:
                        st.error(f"The expression has {n_groups} capture group(s), so type exactly {n_groups} name(s) or leave the box empty.")
                        names = None
                    elif len(set(names)) != len(names) or any(nm in df_pre.columns for nm in names):
                        st.error("Every new column needs a name that is different from the others and from the existing columns.")
                        names = None
                    if names:
                        with quiet_log():
                            parts = ap.extract_regex_groups(df_pre[col], pattern)
                        hit = parts.notna().any(axis=1)
                        total, matched = len(parts), int(hit.sum())
                        st.write(f"**{matched:,}** of {total:,} rows match ({100 * matched / max(total, 1):.1f} %); "
                                 f"**{total - matched:,}** do not" + (f" and get '{fill}'." if fill else " and stay missing."))
                        shown = parts.copy()
                        shown.columns = names
                        if fill:
                            shown = shown.fillna(fill)
                        table(pd.concat([df_pre[col].rename("original"), shown], axis=1).head(8))
                        if total - matched:
                            with st.expander(f"Show rows that do not match (first 50 of {total - matched:,})"):
                                table(df_pre.loc[~hit, [col]].head(50))
                        if matched == 0:
                            st.warning("No row matches, so nothing would be created. Check the expression.")
                        else:
                            st.button(f"Create {n_groups} new column(s) from '{col}'", key="rx_create", on_click=commit_op,
                                      args=({"kind": "regex", "column": col, "pattern": pattern, "new_columns": names,
                                             "drop_original": not keep, "fill_value": fill or None}, REGEX_KEYS))
    st.subheader("Your edits so far")
    if ops:
        nice = {"split": "Split", "dtype": "Convert type", "drop": "Drop", "formula": "New column", "regex": "Regex extract"}
        table(pd.DataFrame([{"#": i + 1, "action": nice[o["kind"]], "what happened": describe_op(o)}
                            for i, o in enumerate(ops)]), hide_index=True)
        b1, b2 = st.columns(2)
        b1.button("↶ Undo last edit", key="undo_btn", on_click=undo_last_edit)
        b2.button("Reset all edits", key="reset_btn", on_click=reset_all_edits)
    else:
        st.caption("No edits yet - that is fine.")

    st.subheader("Table after your edits")
    table(profile(df_final))
    table(df_final.head(8))

    st.subheader("Execution mode")
    seeded("exec_mode", "Standard" if S.get("is_standard", True) else "Exhaustive")
    mode = st.radio("How thorough should the model comparison be?",
                    ["Standard", "Exhaustive"], horizontal=True, key="exec_mode",
                    help="Standard: fewer than 10,000 rows → 5-fold, 10,000-50,000 → 3-fold, above → one 80/20 split. "
                         "Exhaustive: 5-fold for every model whatever the size. (Tables under 300 rows are always scored with repeated cross-validation.)")
    if st.button("Confirm columns → continue", type="primary"):
        df, recipe, _ = edit_pipeline(raw, ops, target)           # logged run
        test_df, has_target, raw_test_rows = None, True, None
        if S["raw_test"] is not None:
            raw_test = S["raw_test"]
            has_target = target in raw_test.columns
            raw_test_rows = raw_test.copy()
            work = raw_test.copy()
            if not has_target:
                work[target] = df[target].dropna().iloc[0]            # placeholder only, never scored
            try:
                test_df = ap.apply_train_edits_to_test_table(work, df, recipe)
            except Exception as e:
                st.error(f"The test file does not fit the training file: {e}")
                st.stop()
        edits_changed()
        S.update(df=df, edit_recipe=recipe, is_standard=(mode == "Standard"), test_df=test_df,
                 test_has_target=has_target, raw_test_rows=raw_test_rows)
        audit_column_edits(raw, df, S["raw_test"], test_df, recipe)

    if "edit_recipe" in S:
        st.success("Columns confirmed.")
        show_audit(PAGES[1])
        if st.button("Continue → Task & Split", type="primary"):
            goto(PAGES[2])


# =====================================================================================
#  PAGE 3 - TASK DETECTION, CLEANING, SPLIT
# =====================================================================================
def detect_task(df: pd.DataFrame) -> Tuple[str, bool, int]:
    return ap.describe_target_type(df[df.columns[-1]].dropna())


def page_split() -> None:
    require("df")
    st.header("3 · Task, cleaning and train/test split")
    df: pd.DataFrame = S["df"]
    target = df.columns[-1]
    task, ambiguous, n_unique = detect_task(df)
    if ambiguous:
        ans = st.radio(f"Target '{target}' is numeric with only {n_unique} distinct values. Treat it as classification?",
                       ["Yes - classification", "No - regression"], horizontal=True)
        task = "classification" if ans.startswith("Yes") else "regression"
    st.info(f"Detected task: **{task}** " + ("(predict a category)" if task == "classification" else "(predict a number)"))

    if task == "classification":
        counts = df[target].dropna().value_counts()
        train_counts = counts
        if S["test_df"] is None:
            try:
                with quiet_log():
                    train_counts = ap.split_raw_data_before_cleaning(df, task)[0][target].value_counts()
            except ValueError:
                pass                       # too little data to split: the button below shows the error
        cdf = counts.reset_index()
        cdf.columns = ["class", "rows"]
        plot(px.bar(cdf, x="class", y="rows", title="Rows per class", log_y=counts.max() / max(counts.min(), 1) > 50))
        tiny = counts[counts < ap.MIN_CLASS_ROWS]
        rare = train_counts[(train_counts >= ap.MIN_CLASS_ROWS) & (train_counts < ap.RARE_CLASS_WARN)]
        if len(tiny):
            st.warning(f"Classes with fewer than {ap.MIN_CLASS_ROWS} rows cannot be split and are removed automatically: {tiny.to_dict()}")
        if len(rare):
            st.warning(f"Small classes (under {ap.RARE_CLASS_WARN} training rows): {rare.to_dict()}. Keeping them means fewer CV folds and unstable per-class scores; "
                       "dropping them means the model can never predict them.")
            st.radio("What should happen to the small classes?", ["Keep them", "Drop those rows"], horizontal=True, key="rare_choice")
    else:
        y = df[target].dropna()
        plot(px.histogram(y, nbins=40, title=f"Target distribution (skew {y.skew():.2f}) - the models learn on a Yeo-Johnson transformed target automatically"))

    feature_cols = [c for c in df.columns if c != target]
    miss_tbl = (df[feature_cols].isna().mean() * 100).round(1)
    miss_tbl = miss_tbl[miss_tbl > 0].sort_values(ascending=False)
    if len(miss_tbl):
        with st.expander(f"Missing values per column ({len(miss_tbl)} column(s) have gaps)"):
            table(miss_tbl.rename("% missing").reset_index().rename(columns={"index": "column"}), hide_index=True)
    seeded("miss_limit", S.get("miss_limit_saved", 40))
    S["miss_limit_saved"] = st.slider("Drop feature columns with more than this share of missing values (%)", 10, 100, step=5,
                                      key="miss_limit",
                                      help="40 is a common rule of thumb, not a law. Lower it when gaps cannot be filled "
                                           "reliably; raise it when 'missing' itself carries meaning or you have many rows.")
    ap.MISSING_COLUMN_LIMIT = S["miss_limit_saved"] / 100
    if st.button("Run cleaning & split", type="primary"):
        audit_clear_from(PAGES[2])
        S["_audit_ctx"] = "Training data"
        try:
            with st.status("Cleaning and splitting…", expanded=True) as status:
                train_df, test_df = df, S["test_df"]
                if test_df is None:
                    st.write("Setting the hidden test rows aside BEFORE any cleaning…")
                    train_df, test_df = ap.split_raw_data_before_cleaning(df, task)
                    gone = df.loc[~df.index.isin(train_df.index.union(test_df.index))]
                    audit("Test rows set aside before cleaning",
                          "Also removed rows with no target, exact duplicates, and classes too small to split.",
                          rows=(len(df), len(train_df) + len(test_df)), removed=gone)
                st.write("Removing useless rows/columns (row numbers, mostly-empty, duplicates, constants, dates → numbers)…")
                x, y, drop_cols = ap.clean_dataset_and_split_features_target(train_df, task=task)
                continuous_cols, categorical_cols = ap.separate_continuous_and_categorical_columns(x)
                st.write("Preparing training and hidden test data…")
                S["_audit_ctx"] = "Test file" if S["test_df"] is not None else "Test data"
                x_train, x_test, y_train, y_test = ap.prepare_test_set(
                    x, y, drop_cols, test_df, task, S["test_has_target"])
                S["_audit_ctx"] = "Training data"
                late = S.get("late_drops", [])
                x, x_train, x_test = (t.drop(columns=late, errors="ignore") for t in (x, x_train, x_test))
                drop_cols = drop_cols + late
                continuous_cols = [c for c in continuous_cols if c not in late]
                categorical_cols = [c for c in categorical_cols if c not in late]
                n_test_before = len(x_test)
                le = None
                if task == "classification":
                    x_test, y_train, y_test, le = ap.encode_classification_target_labels(
                        x_test, y_train, y_test, has_separate_test_file=True)
                audit("Train / test split",
                      ("Your separate test file was cleaned with the same drop list as the training data." if S["test_df"] is not None
                       else "Random 80 % / 20 % split (same seed every run)" + (", keeping the class proportions equal (stratified)." if task == "classification" else ".")),
                      items=[f"training rows: {len(x_train):,}", f"test rows (hidden until the final exam): {len(x_test):,}", f"features: {x.shape[1]}"])
                if le is not None:
                    audit("Class names turned into numbers", "Learned on the training rows only." + (
                        f" {n_test_before - len(x_test)} test rows with a class never seen in training were dropped." if n_test_before != len(x_test) else ""),
                        items=[f"'{c}' → {i}" for i, c in enumerate(le.classes_)])
                status.update(label="Done", state="complete")
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
            st.stop()
        reset_after("split")
        S.update(task=task, x_train=x_train, x_test=x_test, y_train=y_train, y_test=y_test, drop_cols=drop_cols,
                 continuous_cols=continuous_cols, categorical_cols=categorical_cols, label_encoder=le,
                 clean_info={"rows_in": len(train_df), "rows_clean": len(x)})

    if "x_train" not in S:
        return
    info = S["clean_info"]
    m = st.columns(4)
    m[0].metric("Training rows before → after cleaning", f"{info['rows_in']:,} → {info['rows_clean']:,}")
    m[1].metric("Training rows", f"{len(S['x_train']):,}")
    m[2].metric("Test rows", f"{len(S['x_test']):,}")
    m[3].metric("Features", S["x_train"].shape[1])
    c1, c2 = st.columns(2)
    c1.write("**Columns removed automatically**")
    c1.write(", ".join(S["drop_cols"]) if S["drop_cols"] else "none")
    c2.write("**Continuous columns** → outlier/skew step")
    c2.write(", ".join(S["continuous_cols"]) or "none")
    c2.write("**Categorical columns** → encoding step")
    c2.write(", ".join(S["categorical_cols"]) or "none")
    if S["task"] == "classification":
        names = [str(c) for c in S["label_encoder"].classes_]
        both = pd.DataFrame({"train": pd.Series(S["y_train"]).value_counts(normalize=True).sort_index(),
                             "test": pd.Series(S["y_test"]).value_counts(normalize=True).sort_index()})
        both.index = [names[i] for i in both.index]
        plot(px.bar(both.reset_index().melt("index"), x="index", y="value", color="variable", barmode="group",
                    labels={"index": "class", "value": "share of rows"}, title="Class shares: train vs test (should look alike)"))
    show_audit(PAGES[2])

    st.subheader("Check the categorical columns")
    st.caption("Remove a column from the box below if it is really a number (a quantity) and should be continuous.")
    x = S["x_train"]
    rows = []
    for c in S["categorical_cols"]:
        values = x[c].dropna().unique()
        if pd.api.types.is_numeric_dtype(x[c]):
            values = np.sort(values)
        rows.append({"column": c, "unique count": len(values),
                     "unique values": ", ".join(map(str, values[:30])) + (" …" if len(values) > 30 else "")})
    if rows:
        table(pd.DataFrame(rows), hide_index=True)
    seeded("type_pick", list(S["categorical_cols"]))
    picked = st.multiselect("Categorical columns", list(x.columns), key="type_pick")
    continuous = [c for c in x.columns if c not in picked]
    blocked = [c for c in continuous if not ap.can_be_continuous(x[c])]
    if blocked:
        st.error(f"These contain text or True/False, so they must stay categorical: {', '.join(blocked)}. Add them back.")
    if st.button("Confirm types → Outliers & Skew", type="primary", disabled=bool(blocked)):
        continuous, categorical = ap.set_column_types(x, continuous)
        if continuous != [c for c in x.columns if c in S["continuous_cols"]]:
            reset_after("split", include_self=False)          # later steps used the old types
            audit_clear_from(PAGES[3])
            S["continuous_cols"], S["categorical_cols"] = continuous, categorical
            audit("Column types changed by you", items=[f"continuous: {', '.join(continuous) or 'none'}",
                                                        f"categorical: {', '.join(categorical) or 'none'}"])
        goto(PAGES[3])


# =====================================================================================
#  PAGE 4 - OUTLIERS AND SKEW
# =====================================================================================
ACTIONS = ["No change", "Clip to the red lines", "Remove rows outside the red lines"]


def bounds_after_rule(s: pd.DataFrame, rule: str):
    """Preview helper: which rows does the rule hit, and what are the 1%/99% lines afterwards?"""
    conds, valid = ap.parse_removal_conditions(rule) if rule.strip() else ([], True)
    bad = pd.Series(False, index=s.index)
    for op, v in conds:
        bad |= ap.rows_matching_condition(s, op, v)
    kept = s[~bad]
    return conds, valid, bad, kept, kept.quantile(0.01), kept.quantile(0.99)


@tick
def apply_outlier_choices(oc: Dict[str, dict]) -> None:
    """Apply the outlier / skew choices made on the website (same order of work as your pipeline)"""
    audit_clear_from(PAGES[3])
    S["_audit_ctx"] = "Training data"
    keep_all_test = not S["test_has_target"]

    def report(kind: str, e: Dict[str, Any]) -> None:
        col = e["column"]
        if kind == "rule":
            audit(f"'{col}': impossible values removed ({e['rule']})",
                  f"{e['train']} training rows" + ("" if keep_all_test else f" and {e['test']} test rows") + " deleted."
                  + (" Test rows are kept because the test file has no answers and every row needs a prediction." if keep_all_test else ""),
                  rows=(e["before"], e["before"] - e["train"]), removed=S["x_train"].loc[e["index"]])
        elif kind == "rule_no_match":
            audit(f"'{col}': impossible-values rule ({e['rule']})", "Checked: no row matches, nothing removed.")
        elif kind == "clip":
            audit(f"'{col}': outliers clipped", f"Values below {e['lower']:.4g} are raised to it and values above {e['upper']:.4g} are lowered to it "
                  f"({e['count']} training values affected). The bounds are learned inside every cross-validation fold; test values use the training bounds.")
        elif kind == "remove":
            audit(f"'{col}': outlier rows removed", f"{e['count']} training rows lie outside [{e['lower']:.4g}, {e['upper']:.4g}]. The test set is not touched.",
                  removed=S["x_train"].loc[e["index"]])
        else:
            audit(f"'{col}': Yeo-Johnson applied", f"Reduces skew: {e['before']:.2f} → {e['after']:.2f}. Fitted inside every cross-validation fold.")

    action_codes = dict(zip(ACTIONS, ["none", "clip", "remove"]))
    choices = {col: {**cfg, "action": action_codes[cfg["action"]]} for col, cfg in oc.items()}
    r = ap.apply_outlier_and_skew_choices(S["x_train"], S["x_test"], S["y_train"], S["y_test"],
                                          S["continuous_cols"], S["categorical_cols"], choices, keep_all_test, report)
    n_train0, n_test0 = len(S["x_train"]), len(S["x_test"])
    n_train, n_test = len(r["x_train_con"]), len(r["x_test_con"])
    audit("Outlier step finished", "Nothing was removed or changed in the rows." if (n_train0, n_test0) == (n_train, n_test) else "",
          rows=(n_train0, n_train), items=[f"training rows: {n_train0:,} → {n_train:,}", f"test rows: {n_test0:,} → {n_test:,}",
                                            f"clipped: {', '.join(r['clip_cols']) or 'none'}", f"Yeo-Johnson: {', '.join(r['power_cols']) or 'none'}"])
    reset_after("outliers")
    S.update(xo_train_con=r["x_train_con"], xo_train_cat=r["x_train_cat"], xo_test_con=r["x_test_con"],
             xo_test_cat=r["x_test_cat"], yo_train=r["y_train"], yo_test=r["y_test"],
             clip_cols=r["clip_cols"], power_cols=r["power_cols"],
             outlier_info={"error_rows": r["error_rows"], "outlier_rows": r["outlier_rows"]})

def page_outliers() -> None:
    require("x_train")
    st.header("4 · Outliers and skew (continuous columns)")
    st.caption("Red dashed lines = 1st and 99th percentile. Nothing is changed until you press the button at the bottom; "
               "clipping and Yeo-Johnson are learned inside every cross-validation fold later, so there is no leakage.")
    cont: List[str] = S["continuous_cols"]
    oc: Dict[str, dict] = S.setdefault("oc", {})
    if cont:
        col = st.selectbox("Column to inspect", cont, key="oc_col",
                           format_func=lambda c: c + ("  ✔ configured" if c in oc and (oc[c]["rule"] or oc[c]["action"] != ACTIONS[0] or oc[c]["yj"]) else ""))
        cfg = oc.setdefault(col, {"rule": "", "action": ACTIONS[0], "yj": False})
        s = S["x_train"][col]
        left, right = st.columns([1, 2])
        with left:
            seeded(f"oc_rule_{col}", cfg["rule"])
            cfg["rule"] = st.text_input("① Remove impossible values (e.g. `<0, >100`, comma = OR)", key=f"oc_rule_{col}")
            with quiet_log():
                conds, valid, bad, kept, lower, upper = bounds_after_rule(s, cfg["rule"])
                test_bad = pd.Series(False, index=S["x_test"].index)
                for op, v in conds:
                    test_bad |= ap.rows_matching_condition(S["x_test"][col], op, v)
            if cfg["rule"].strip() and not valid:
                st.error("Could not read the rule. Use things like `<0, >100`.")
            elif conds:
                st.caption(f"Matches {int(bad.sum())} of {len(bad)} train rows and {int(test_bad.sum())} test rows.")
            seeded(f"oc_act_{col}", cfg["action"])
            cfg["action"] = st.radio("② Outliers outside the red lines", ACTIONS, key=f"oc_act_{col}")
            out_n = int(((kept < lower) | (kept > upper)).sum())
            st.caption(f"{out_n} train rows ({100 * out_n / max(len(kept), 1):.2f} %) lie outside the red lines.")
            seeded(f"oc_yj_{col}", cfg["yj"])
            cfg["yj"] = st.checkbox("③ Apply Yeo-Johnson (reduces skew)", key=f"oc_yj_{col}")
        v = kept.dropna().astype(float)
        after = v.clip(lower, upper) if cfg["action"] == ACTIONS[1] else (v[(v >= lower) & (v <= upper)] if cfg["action"] == ACTIONS[2] else v)
        skew_before, skew_after = v.skew(), after.skew()
        if cfg["yj"] and len(after) > 2:
            try:
                after = pd.Series(PowerTransformer(method="yeo-johnson").fit_transform(after.to_frame()).ravel())
                skew_after = after.skew()
            except Exception as e:
                st.warning(f"Yeo-Johnson could not be previewed: {e}")
        with right:
            fig = make_subplots(rows=1, cols=3, subplot_titles=(f"Original (skew {skew_before:.2f})", "Box plot", f"After your choices (skew {skew_after:.2f})"))
            fig.add_histogram(x=s.dropna(), nbinsx=40, row=1, col=1, showlegend=False)
            fig.add_vline(x=lower, line_dash="dash", line_color="red", row=1, col=1)
            fig.add_vline(x=upper, line_dash="dash", line_color="red", row=1, col=1)
            fig.add_box(x=s.dropna(), name=col, row=1, col=2, showlegend=False)
            fig.add_histogram(x=after, nbinsx=40, row=1, col=3, showlegend=False)
            fig.update_layout(height=360)
            plot(fig)
        summary = pd.DataFrame([{"column": c, "error rule": oc[c]["rule"] or "-", "outliers": oc[c]["action"],
                                 "Yeo-Johnson": "yes" if oc[c]["yj"] else "no"} for c in cont if c in oc])
        st.write("**Choices so far** (columns you have not opened keep 'no change'):")
        table(summary)
    else:
        st.info("There are no continuous columns, so there is nothing to do here.")

    with quiet_log():
        bad_rules = [c for c in cont if c in oc and oc[c]["rule"].strip() and not ap.parse_removal_conditions(oc[c]["rule"])[1]]
    if bad_rules:
        st.error(f"Fix the rule of: {bad_rules}")
    if st.button("Apply choices", type="primary", disabled=bool(bad_rules)):
        apply_outlier_choices(oc)
    if "xo_train_con" in S:
        info = S["outlier_info"]
        st.success(f"Applied: {info['error_rows']} error rows and {info['outlier_rows']} outlier rows removed from the training data. "
                   "(Press 'Apply choices' again if you change anything above.)")
        show_audit(PAGES[3])
        if st.button("Continue → Encoding", type="primary"):
            goto(PAGES[4])


# =====================================================================================
#  PAGE 5 - ENCODING + BUILD THE PREPROCESSING PIPELINE
# =====================================================================================
ENC_OPTIONS = ["One-hot (N-1)", "Ordinal", "Target encoding"]


@tick
def build_and_fit_preprocessing(plan: Dict[str, Any]) -> None:
    """Build the preprocessing pipeline from the encoding choices and fit it once for the exploration step"""
    audit_clear_from(PAGES[4])
    S["_audit_ctx"] = "Training data"
    x_train_raw = pd.concat([S["xo_train_cat"], S["xo_train_con"]], axis=1)
    x_test_raw = pd.concat([S["xo_test_cat"], S["xo_test_con"]], axis=1)
    pre = ap.build_preprocessing_pipeline(
        S["continuous_cols"], S["clip_cols"], S["power_cols"], plan, S["task"],
        has_missing_continuous=bool(S["xo_train_con"].isna().any().any()))
    xp = pre.fit_transform(x_train_raw, S["yo_train"])
    xt = pre.transform(x_test_raw)
    ap.verify_all_feature_columns_are_numeric(xp)
    items = []
    for col in plan["onehot"]:
        new = [c for c in xp.columns if c.startswith(col + "_")]
        items.append(f"{col}: one-hot (N-1) → {', '.join(new) or 'no column left'} (categories under 2 % of the rows are merged into '__OTHER__', gaps become '__MISSING__')")
    for col, order in plan["ordinal"].items():
        items.append(f"{col}: ordinal {' < '.join(order)}, then scaled")
    for col in plan["target"]:
        items.append(f"{col}: target-encoded (average target per category, 5-fold) then scaled")
    if items:
        audit("Categorical columns encoded", items=items)
    audit("Continuous columns prepared", items=[
        f"{c}: " + ", ".join((["clipped at the 1 % / 99 % bounds"] if c in S["clip_cols"] else [])
                             + (["Yeo-Johnson"] if c in S["power_cols"] else []) + ["scaled to mean 0, std 1"]) for c in S["continuous_cols"]])
    nulls = x_train_raw.isna().sum()
    nulls = nulls[nulls > 0]
    audit("Missing values filled" if len(nulls) else "Missing values", 
          (f"Imputer: {'IterativeImputer (predicts each gap from the other columns)' if S['xo_train_con'].isna().any().any() else 'median (SimpleImputer)'}; "
           "learned on training rows only (inside every fold later)." if len(nulls) else "Checked: no missing values left to fill."),
          items=[f"{c}: {int(n)} missing training values" for c, n in nulls.items()])
    audit("Feature table ready for the models", cols=(x_train_raw.shape[1], xp.shape[1]),
          detail="raw features → numeric model inputs (one-hot creates extra columns)")
    reset_after("encoding")
    S.update(enc_plan=plan, preprocessor=pre, x_train_raw=x_train_raw, x_test_raw=x_test_raw,
             x_train_proc=xp, x_test_proc=xt)


KNOWN_SCALES = [
    ["very low", "low", "medium", "moderate", "high", "very high"], ["small", "medium", "large", "extra large"],
    ["xs", "s", "m", "l", "xl", "xxl"], ["poor", "fair", "average", "good", "very good", "excellent"],
    ["never", "rarely", "sometimes", "often", "always"], ["strongly disagree", "disagree", "neutral", "agree", "strongly agree"],
    ["none", "mild", "moderate", "severe"], ["no", "yes"]]
ENC_HELP = {
    "One-hot (N-1)": "🔘 For names with NO order (city, colour, brand). One 0/1 column per category except the first. "
                     "Categories under 2 % of the rows are merged into '__OTHER__'; gaps become '__MISSING__'.",
    "Ordinal": "🔢 ONLY when the values have a real order (Low < Medium < High, grades, sizes). Drag the values into order below.",
    "Target encoding": "🎯 Replaces each category by the average target of that category (good for many categories). "
                       "Learned with 5-fold inside the training data only, so there is no leakage.",
}


def guess_order(present: List[str]) -> List[str]:
    """A sensible starting order for the drag-and-drop list (known scales, then numbers, then A-Z)."""
    low = {v: v.strip().lower() for v in present}
    for scale in KNOWN_SCALES:
        if all(low[v] in scale for v in present):
            return sorted(present, key=lambda v: scale.index(low[v]))
    try:
        return sorted(present, key=lambda v: float(v))
    except ValueError:
        return sorted(present)


def suggest_encoding(n_unique: int, looks_ordered: bool, allow_target: bool) -> str:
    if looks_ordered:
        return "Ordinal"
    if n_unique > 15 and allow_target:
        return "Target encoding"
    return "One-hot (N-1)"


def onehot_preview(values: pd.Series, col: str) -> Tuple[List[str], str, int]:
    """Which columns one-hot encoding will create (same rules as your CategoryPreparer + OneHotEncoder(drop='first'))."""
    text = values.astype("object").where(values.notna(), ap.MISSING_LABEL).astype(str)
    freq = text.value_counts(normalize=True)
    frequent = set(freq[freq >= 0.02].index) | {ap.MISSING_LABEL}
    merged = text.where(text.isin(frequent), ap.OTHER_LABEL)
    cats = sorted(merged.unique())
    return [f"{col}_{c}" for c in cats[1:]], cats[0], int((~freq.index.isin(frequent)).sum())


def target_mean_fig(values: pd.Series, y: pd.Series, col: str, task: str) -> go.Figure:
    d = pd.DataFrame({col: values.astype(str).values, "t": np.asarray(y)})
    g = d.groupby(col)["t"].agg(mean="mean", rows="count").sort_values("rows", ascending=False).head(15).sort_values("mean")
    what = "average target" if task == "regression" else "share of the 2nd class"
    fig = px.bar(g.reset_index(), x="mean", y=col, orientation="h", hover_data=["rows"], title=f"{what} per value (helps you decide the order)")
    fig.update_layout(height=max(260, 28 * len(g)))
    return fig


def page_encoding() -> None:
    require("xo_train_cat")
    st.header("5 · Encode categorical columns")
    task, ytr = S["task"], S["yo_train"]
    cat = S["categorical_cols"]
    allow_target = task == "regression" or pd.Series(ytr).nunique() == 2
    options = ENC_OPTIONS if allow_target else ENC_OPTIONS[:2]
    if cat and not allow_target:
        st.caption("Target encoding is not offered because the target has more than 2 classes.")
    if not cat:
        st.info("There are no categorical columns, so just build the pipeline.")
    enc: Dict[str, dict] = S.setdefault("enc", {})
    problems: List[str] = []
    for col in cat:
        values = S["xo_train_cat"][col]
        present = sorted(values.dropna().astype(str).unique())
        n_u, n_miss = len(present), int(values.isna().sum())
        cfg = enc.setdefault(col, {"method": options[0], "order": None, "items_in": None, "confirmed": False})
        if cfg["method"] not in options:
            cfg["method"] = options[0]
        looks_ordered = guess_order(present) != sorted(present) or all(v.strip().lower() in sum(KNOWN_SCALES, []) for v in present)
        suggestion = suggest_encoding(n_u, looks_ordered, allow_target)
        with st.expander(f"{col}  ·  {n_u} distinct values  ·  {n_miss} missing  ·  chosen: {cfg['method']}", expanded=False):
            left, right = st.columns([2, 3])
            with left:
                vc = values.astype(str).value_counts().head(15).reset_index()
                vc.columns = [col, "rows"]
                plot(px.bar(vc, x="rows", y=col, orientation="h", title="Most frequent values", height=max(260, 26 * len(vc))))
            with right:
                seeded(f"enc_{col}", cfg["method"])
                cfg["method"] = st.radio("Encoding", options, horizontal=True, key=f"enc_{col}")
                st.caption(ENC_HELP[cfg["method"]])
                if cfg["method"] != suggestion:
                    st.caption(f"💡 Suggestion for this column: **{suggestion}**")
                if cfg["method"] == "One-hot (N-1)":
                    names, first, n_rare = onehot_preview(values, col)
                    st.write(f"Creates **{len(names)}** columns (the first category '{first}' is the reference and gets no column)"
                             + (f"; {n_rare} rare categories are merged into '__OTHER__'." if n_rare else "."))
                    st.write(", ".join(names[:12]) + (f" … (+{len(names) - 12} more)" if len(names) > 12 else ""))
                    if len(names) > 30:
                        st.warning("That is a lot of columns. Target encoding (or ordinal, if the values are ordered) keeps the table smaller.")
                elif cfg["method"] == "Ordinal":
                    st.warning("Ordinal encoding invents an order. Linear models and neural networks also treat the gaps between values as equal."
                               + (f" '{col}' has {n_u} distinct values, which is unusual for ordered levels." if n_u > 10 else ""))
                    st.markdown("**Drag the values into order - top = lowest, bottom = highest**")
                    start = cfg["order"] if cfg.get("order") and set(cfg["order"]) == set(present) else guess_order(present)
                    if HAS_SORT:
                        key = f"sort_{col}"
                        if key not in S or not cfg.get("items_in") or set(cfg["items_in"]) != set(present):
                            cfg["items_in"] = list(start)           # the list the component starts from during this visit
                        order = sort_items(cfg["items_in"], direction="vertical", key=key) or cfg["items_in"]
                    else:
                        st.info("Drag and drop needs one extra package:  `pip install streamlit-sortables`  (then restart the app). "
                                "Until then, type a rank number for each value.")
                        base = pd.DataFrame({"value": guess_order(present), "rank (low → high)": range(1, n_u + 1)})
                        edited = st.data_editor(base, disabled=["value"], hide_index=True, key=f"ord_{col}")
                        order = list(edited.sort_values("rank (low → high)")["value"])
                        if edited["rank (low → high)"].nunique() != len(edited):
                            problems.append(f"{col}: every value needs a different rank")
                    cfg["order"] = [str(v) for v in order]
                    st.success("Order: " + "  <  ".join(cfg["order"]))
                    seeded(f"ordok_{col}", cfg["confirmed"])
                    cfg["confirmed"] = st.checkbox("I confirm these values have a real order", key=f"ordok_{col}")
                    if not cfg["confirmed"]:
                        problems.append(f"{col}: confirm the ordinal order")
                else:
                    if values.isna().any():
                        st.caption("Gaps are treated as their own category '__MISSING__' before encoding.")
            if cfg["method"] in ("Ordinal", "Target encoding") and allow_target:
                with left:
                    plot(target_mean_fig(values, ytr, col, task))

    if cat:
        st.subheader("Summary of your choices")
        table(pd.DataFrame([{"column": c, "distinct values": S["xo_train_cat"][c].nunique(), "encoding": enc[c]["method"],
                             "order (ordinal only)": " < ".join(enc[c]["order"] or []) if enc[c]["method"] == "Ordinal" else ""} for c in cat]))
    if problems:
        st.error("Before continuing:\n\n" + "\n".join(f"- {p}" for p in problems))
    if st.button("Build preprocessing pipeline", type="primary", disabled=bool(problems)):
        plan: Dict[str, Any] = {"onehot": [], "ordinal": {}, "target": []}
        for col in cat:
            m = enc[col]["method"]
            if m == ENC_OPTIONS[0]:
                plan["onehot"].append(col)
            elif m == "Ordinal":
                plan["ordinal"][col] = list(enc[col]["order"])
            else:
                plan["target"].append(col)
        try:
            with st.spinner("Fitting the preprocessing pipeline…"):
                build_and_fit_preprocessing(plan)
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
            st.stop()

    if "preprocessor" in S:
        st.success(f"Preprocessing ready: {S['x_train_raw'].shape[1]} raw features → {S['x_train_proc'].shape[1]} model inputs.")
        try:
            from sklearn.utils import estimator_html_repr
            show_html(estimator_html_repr(S["preprocessor"]), height="content", fallback_height=320, scrolling=True)
        except Exception:
            st.code(str(S["preprocessor"]))
        table(S["x_train_proc"].head(8))
        show_audit(PAGES[4])
        if st.button("Continue → Explore", type="primary"):
            goto(PAGES[5])


# =====================================================================================
#  PAGE 6 - EXPLORE THE PROCESSED DATA
# =====================================================================================
def page_explore() -> None:
    require("preprocessor")
    st.header("6 · Explore the processed data")
    st.caption("These are the numbers the models will really see (encoded, scaled, gap-free). "
               "Delete columns here and every table and chart updates immediately.")
    xp, xt, y, task = S["x_train_proc"], S["x_test_proc"], S["yo_train"], S["task"]
    seeded("drop_ms", [c for c in S.get("drop_sel", []) if c in xp.columns])
    drop_sel = st.multiselect("Columns to delete (optional)", list(xp.columns), key="drop_ms")
    S["drop_sel"] = drop_sel
    xv = xp.drop(columns=drop_sel)
    if xv.shape[1] == 0:
        st.error("You cannot delete every column.")
        st.stop()

    cache = S.setdefault("mi_cache", {})
    key = tuple(sorted(drop_sel))
    if key not in cache:
        with st.spinner("Computing mutual information…"):
            cache[key] = ap.print_feature_importance_by_mutual_information(xv, y, task)
    mi = cache[key]

    train_combined = xv.copy()
    train_combined["target"] = y
    corr = train_combined.corr()["target"].drop("target")
    if task == "classification" and pd.Series(y).nunique() > 2:
        corr = pd.Series(np.nan, index=xv.columns)
    summary = pd.DataFrame({"Feature": xv.columns, "Mutual info": mi, "Correlation with target": corr.values}) \
        .sort_values("Mutual info", ascending=False).reset_index(drop=True)

    t1, t2, t3, t4 = st.tabs(["Importance", "Correlation with target", "Heat map", "Data preview"])
    with t1:
        fig = px.bar(summary.sort_values("Mutual info"), x="Mutual info", y="Feature", orientation="h",
                     title="Mutual information with the target (also catches non-linear relationships)")
        fig.update_layout(height=max(350, 28 * len(summary)))
        plot(fig)
        st.caption("Reading it: a high bar means knowing this feature tells you a lot about the target. "
                   "A bar near zero means little signal on its own (it can still help in combination).")
    with t2:
        table(summary)
        st.caption("Large mutual information with a correlation near 0 suggests a non-linear (curved) relationship; "
                   "tree-based models usually catch it, plain linear models do not.")
    with t3:
        full = train_combined.corr()
        plot(corr_heatmap(full))
        feats = full.drop(index="target", columns="target").abs()
        upper = feats.where(np.triu(np.ones(feats.shape), k=1).astype(bool)).stack()
        pairs = upper[upper >= 0.85].sort_values(ascending=False)
        if len(pairs):
            st.warning("Strongly related feature pairs (|r| ≥ 0.85). You may want to delete one of each pair:")
            table(pd.DataFrame([{"feature A": a, "feature B": b, "|correlation|": round(v, 3)} for (a, b), v in pairs.items()]))
    with t4:
        st.write("Training data (features + target)")
        table(pd.concat([xv, y], axis=1).head(10))
        st.write("Test data (features + target)")
        table(pd.concat([xt.drop(columns=drop_sel), S["yo_test"]], axis=1).head(10))

    if st.button("Continue → Tournament", type="primary"):
        audit_clear_from(PAGES[5])
        audit("Columns deleted after the analysis" if drop_sel else "No columns deleted after the analysis",
              "Removed inside every cross-validation fold from now on." if drop_sel else "",
              cols=(xp.shape[1], xv.shape[1]), items=list(drop_sel))
        reset_after("explore")
        S["dropped_cols"] = list(drop_sel)
        goto(PAGES[6])


# =====================================================================================
#  PAGE 7 - THE TOURNAMENT
# =====================================================================================
TECHNIQUES = {
    "none": "None",
    "threshold": "Change the decision threshold - model unchanged; you pick the threshold from the precision-recall curve (2 classes only)",
    "under": "Undersampling - randomly remove rows of the bigger classes (fast, throws data away)",
    "over": "Oversampling - randomly duplicate rows of the smaller classes (keeps all data, can overfit copies)",
    "smote": "SMOTE - create synthetic rows of the smaller classes",
    "ensemble": "Ensemble method - adds Balanced Random Forest and Easy Ensemble to the tournament",
    "cost": "Cost-sensitive - class weights; models that cannot use weights are left out",
}


@tick
def run_regression_tournament() -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, str], str]:
    """Run the pipeline's regression comparison and show a progress bar"""
    bar = st.progress(0.0)
    out = ap.score_regression_models(
        S["x_train_raw"], S["yo_train"], S["is_standard"], S["preprocessor"], S["dropped_cols"],
        on_progress=lambda i, n, name: bar.progress(i / n, text=f"Scoring {name} ({i + 1}/{n})"))
    bar.progress(1.0, text="Done")
    return out


@tick
def run_classification_tournament(technique: str, sampler: Any):
    """Run the pipeline's classifier comparison and show a progress bar"""
    bar = st.progress(0.0)
    out = ap.score_classification_models(
        S["x_train_raw"], S["yo_train"], S["is_standard"], S["preprocessor"], S["dropped_cols"], technique, sampler,
        on_progress=lambda i, n, name: bar.progress(i / n, text=f"Scoring {name} ({i + 1}/{n})"))
    bar.progress(1.0, text="Done")
    return out


def page_tournament() -> None:
    require("preprocessor")
    require("dropped_cols", "Please finish the Explore step first.")
    st.header("7 · The model tournament")
    task, y = S["task"], S["yo_train"]
    n = len(S["x_train_raw"])
    technique, sampler = "none", None

    if task == "regression":
        with quiet_log():
            strategy, _ = ap.choose_regression_evaluation_strategy(n, S["is_standard"])
        st.info(f"{n:,} training rows → scoring strategy: **{strategy}**. Every model learns on a Yeo-Johnson transformed target "
                "but is scored on the ORIGINAL scale, inside the full pipeline (preprocessing is re-fitted on every fold: no leakage).")
    else:
        counts = pd.Series(y).value_counts()
        names = [str(c) for c in S["label_encoder"].classes_]
        ratio = counts.max() / counts.min()
        share = (counts / counts.sum()).sort_index()
        plot(px.bar(x=[names[i] for i in share.index], y=share.values, labels={"x": "class", "y": "share of training rows"},
                    title=f"Class balance (biggest / smallest = {ratio:.1f}×)"))
        binary = len(counts) == 2
        if ratio < 3:
            st.success("The classes are balanced enough: no imbalance technique is needed.")
        else:
            st.warning(f"Imbalanced classes (biggest is {ratio:.1f}× the smallest). "
                       + ("Two-class problems are ranked by PR-AUC of the minority class, which does not depend on the threshold." if binary
                          else "Multi-class problems are ranked by macro-F1."))
            opts = [k for k in TECHNIQUES if not (k == "threshold" and not binary)]
            default = S.get("technique", "threshold" if binary else "cost")
            if S.get("tech_sel") not in opts:
                S["tech_sel"] = default if default in opts else opts[0]
            technique = st.radio("Imbalance technique", opts, key="tech_sel", format_func=lambda k: TECHNIQUES[k])
            st.caption("Under/over-sampling and SMOTE are applied INSIDE every cross-validation fold on training rows only; the test set is never resampled.")
        if technique in ("under", "over", "smote"):
            sampler = ap.build_resampler(technique, y)

    if st.button("🏁 Start the tournament", type="primary"):
        audit_clear_from(PAGES[6])
        try:
            if task == "regression":
                lb, models, failed, strategy = run_regression_tournament()
                curve, rank_col = {}, "cv_r2_mean"
            else:
                lb, models, curve, failed, strategy, rank_col = run_classification_tournament(technique, sampler)
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
            st.stop()
        reset_after("tournament")
        S.update(leaderboard=lb, models=models, curve_data=curve, failed=failed, technique=technique, sampler=sampler,
                 rank_info={"strategy": strategy, "rank_col": rank_col})
        audit("Models compared", f"{len(lb)} models scored on the training data only with {strategy}; winner: {lb.loc[0, 'model']}.",
              items=([f"imbalance technique: {TECHNIQUES[technique]}"] if task == "classification" else [])
                    + [f"failed (left out): {k}" for k in failed])

    if "leaderboard" not in S:
        return
    lb, info = S["leaderboard"], S["rank_info"]
    st.subheader("🏆 Leaderboard")
    st.caption(f"Scoring strategy: {info['strategy']} · ranked by {info['rank_col']}")
    for name, reason in S["failed"].items():
        st.warning(f"{name} failed and is not in the leaderboard: {reason}")
    table(lb.round(4))
    if task == "regression":
        plot(leaderboard_fig(lb, "cv_r2_mean", "cv_r2_std", "cross-validated R²"))
    else:
        plot(leaderboard_fig(lb, info["rank_col"], "cv_f1_macro_std" if info["rank_col"] == "cv_f1_macro_mean" else None,
                             "PR-AUC" if info["rank_col"] == "cv_pr_auc_mean" else "macro-F1"))
        if S["curve_data"]:
            plot(model_pr_curves_fig(S["curve_data"], list(lb["model"])))
            st.caption("Choose the model that is best at the recall you need, not only the one with the best average.")
    show_audit(PAGES[6])
    pick = st.selectbox("Model to continue with (default = the winner)", list(lb["model"]), index=0)
    if st.button("Continue → Tune", type="primary"):
        reset_after("tournament", include_self=False)
        S["picked_model"] = pick
        goto(PAGES[7])


# =====================================================================================
#  PAGE 8 - OPTIONAL TUNING
# =====================================================================================
def fmt_default(v: Any) -> str:
    if isinstance(v, tuple):
        return ",".join(str(i) for i in v)
    return "None" if v is None else str(v)


@tick
def start_tuning(name: str, model: Any) -> Dict[str, Any]:
    """Start tuning: score the model with its default settings (training data only)"""
    x, y = S["x_train_raw"], S["yo_train"]
    scoring, label, kf, prefix = ap.choose_tuning_setup(S["task"], y)
    mean, std = ap.score_model_with_cross_validation(clone(model), x, y, kf, scoring)
    return {"name": name, "base": model, "prefix": prefix, "scoring": scoring, "label": label, "kf": kf,
            "best_model": clone(model), "best_params": "defaults", "best_mean": mean, "best_std": std,
            "history": [{"attempt": "default settings", "how": "-", "score": mean, "kept": True}]}


def record_try(t: Dict[str, Any], how: str, cand: Any, params: Any, mean: float, std: float) -> None:
    better = mean > t["best_mean"]
    if better:
        t.update(best_model=cand, best_params=params, best_mean=mean, best_std=std)
    t["history"].append({"attempt": f"try {len(t['history'])}", "how": how, "score": mean, "kept": better})


def finish_tuning(name: str, model: Any, info: Dict[str, Any]) -> None:
    audit_clear_from(PAGES[7])
    audit(f"Model carried forward: {name}", ("Tuned: " + str(info.get("params")) + f" (CV {info.get('label')} {info.get('cv', 0):.4f})") if info.get("tuned")
          else "Default settings (not tuned).")
    reset_after("tune")
    S.update(final_model=model, model_name=name, tuned_info=info)
    if is_binary():
        goto(PAGES[8])
    S["threshold"], S["pos"] = None, None
    goto(PAGES[9])


def page_tune() -> None:
    require("leaderboard")
    st.header("8 · Tune the chosen model (optional)")
    lb = S["leaderboard"]
    options = list(lb["model"])
    pick = S.get("picked_model", options[0])
    name = st.selectbox("Model to carry forward", options, index=options.index(pick) if pick in options else 0,
                        help="Defaults to your choice from the tournament. Pick another model here if you would rather tune it.")
    model = S["models"][name]
    with quiet_log():
        tunable = ap.build_tunable_hyperparameter_table()
        spaces = ap.build_random_search_spaces()
    if S.get("tune") and S["tune"]["name"] != name:
        S.pop("tune")
    if name not in tunable:
        st.info(f"{name} has no manual hyperparameters here (it already tunes itself by cross-validation, or has none).")
        if st.button("Continue with this model", type="primary"):
            finish_tuning(name, model, {"tuned": False})
        return
    seeded("tune_on", "tune" in S)
    if not st.toggle(f"Tune {name}", key="tune_on"):
        if st.button("Continue without tuning", type="primary"):
            finish_tuning(name, model, {"tuned": False})
        return

    if "tune" not in S:
        st.caption("Tuning scores settings by cross-validation on the TRAINING data only; the test set is never touched.")
        if st.button("Score the default settings and start"):
            with st.spinner("Scoring the default settings…"):
                S["tune"] = start_tuning(name, model)
            st.rerun()
        return
    t = S["tune"]
    st.metric(f"Best CV {t['label']} so far", f"{t['best_mean']:.4f}", help=f"± {t['best_std']:.4f} across folds")
    st.write("Best settings so far:", t["best_params"])
    tab_a, tab_m = st.tabs(["🎲 Automatic randomized search", "✍ Type my own values"])
    with tab_a:
        n_iter = int(st.number_input("Random combinations to try", 1, 500, 20))
        st.caption(f"This trains about {n_iter * t['kf'].get_n_splits()} models; large data can take long.")
        if st.button("Run automatic search"):
            with st.spinner("Searching…"):
                cand, params, mean, std = ap.search_hyperparameters_automatically(
                    t["base"], spaces[name], S["x_train_raw"], S["yo_train"], t["kf"], t["scoring"], t["prefix"], n_iter)
            record_try(t, f"automatic search ({n_iter} combinations)", cand, params, mean, std)
            st.rerun()
    with tab_m:
        current = t["base"].get_params()
        vals, errors = {}, []
        cols = st.columns(2)
        for i, (p, parser, _d, hint) in enumerate(tunable[name]):
            default = current[t["prefix"] + p]
            raw = cols[i % 2].text_input(f"{p}", value=fmt_default(default), help=hint, key=f"hp_{name}_{p}").strip()
            if raw == "":
                vals[t["prefix"] + p] = default
                continue
            try:
                vals[t["prefix"] + p] = parser(raw)
            except ValueError as e:
                errors.append(f"{p}: {e}")
        for e in errors:
            st.error(e)
        if st.button("Score these values", disabled=bool(errors)):
            cand = clone(t["base"]).set_params(**vals)
            try:
                with st.spinner("Scoring…"):
                    mean, std = ap.score_model_with_cross_validation(cand, S["x_train_raw"], S["yo_train"], t["kf"], t["scoring"])
                record_try(t, "typed values", cand, {k[len(t["prefix"]):]: v for k, v in vals.items()}, mean, std)
            except Exception as e:
                st.error(f"These values failed to run: {e}")
            else:
                st.rerun()
    hist = pd.DataFrame(t["history"])
    if len(hist) > 1:
        plot(px.bar(hist, x="attempt", y="score", color="kept", title=f"CV {t['label']} of every attempt (kept = new best)"))
    table(hist)
    if st.button("Use the best settings → continue", type="primary"):
        finish_tuning(name, t["best_model"], {"tuned": True, "params": t["best_params"], "cv": t["best_mean"], "label": t["label"]})


# =====================================================================================
#  PAGE 9 - DECISION THRESHOLD (two-class problems)
# =====================================================================================
def threshold_from_rule(rule: str, y_bin: np.ndarray, score: np.ndarray, value: float) -> Tuple[Optional[float], str]:
    """Same maths as your choose_decision_threshold_from_menu, with sliders instead of typing."""
    return ap.threshold_for_rule(rule, y_bin, score, value)


def page_threshold() -> None:
    require("final_model")
    st.header("9 · Decision threshold")
    if not is_binary():
        st.info("Threshold tuning is offered for 2-class problems only. With more classes use the per-class table on the final page.")
        if st.button("Continue → Final exam", type="primary"):
            S["threshold"], S["pos"] = None, None
            goto(PAGES[9])
        return
    le, y, x = S["label_encoder"], S["yo_train"], S["x_train_raw"]
    names = [str(c) for c in le.classes_]
    counts = pd.Series(y).value_counts()
    minority = int(counts.idxmin())
    pos_name = st.selectbox("Which class is POSITIVE (the one you want to catch)?", names, index=minority)
    pos = names.index(pos_name)
    st.caption("The curves below use out-of-fold predictions on the TRAINING data, so the test set stays untouched.")

    if "oof" not in S:
        if st.button("Compute out-of-fold predictions (trains the model on several folds)", type="primary"):
            with st.spinner("Cross-validating…"):
                skf = StratifiedKFold(n_splits=min(5, int(counts.min())), shuffle=True, random_state=42)
                S["oof"] = cross_val_predict(S["final_model"], x, y, cv=skf, method="predict_proba", n_jobs=-1)
            st.rerun()
        return
    proba = S["oof"]
    score = proba[:, pos]
    y_bin = (np.asarray(y) == pos).astype(int)
    if y_bin.sum() < 30:
        st.warning(f"Only {y_bin.sum()} positive rows in the training data: the threshold will be noisy.")
    auc, ap_score = roc_auc_score(y_bin, score), average_precision_score(y_bin, score)
    m = st.columns(3)
    m[0].metric("ROC-AUC (training, out-of-fold)", f"{auc:.3f}")
    m[1].metric("PR-AUC", f"{ap_score:.3f}")
    m[2].metric("No-skill PR level", f"{y_bin.mean():.3f}")
    if auc < 0.6:
        st.warning("The ROC-AUC is low: the model barely separates the classes, so no threshold will fix it. Better data or features will help more.")
    if counts.max() / counts.min() >= 3:
        st.info("The classes are imbalanced, so the default 0.5 threshold is often not the best choice.")

    force = S.get("technique") == "threshold"
    modes = {"default": "Keep the model's default (most probable class)", "half": "0.5", "f1": "Maximise F1",
             "precision": "Guarantee a minimum PRECISION", "recall": "Guarantee a minimum RECALL", "typed": "Choose the threshold myself"}
    if force:
        modes.pop("default")
    st.markdown("**Favour RECALL** when a missed positive is costly (disease screening, reviewable fraud) · **favour PRECISION** when a false alarm is costly "
                "(automatic blocking) · **maximise F1** if you have no strong preference.")
    mode = st.radio("How to choose?", list(modes), format_func=lambda k: modes[k], horizontal=True)
    thr: Optional[float] = None
    if mode == "half":
        thr = 0.5
    elif mode in ("f1",):
        thr, _ = threshold_from_rule("f1", y_bin, score, 0)
    elif mode in ("precision", "recall"):
        target = st.slider(f"Minimum {mode} you need", 0.05, 1.0, 0.90, 0.01)
        thr, msg = threshold_from_rule(mode, y_bin, score, target)
        if thr is None:
            st.error(msg)
    elif mode == "typed":
        thr = st.slider("Cases with P(positive) ≥ this are flagged", 0.01, 1.0, 0.5, 0.01)

    if thr is not None:
        flagged = score >= thr
        tp = int((flagged & (y_bin == 1)).sum())
        fp, fn = int(flagged.sum()) - tp, int(y_bin.sum()) - tp
        p_, r_ = tp / max(tp + fp, 1), tp / max(int(y_bin.sum()), 1)
        mm = st.columns(5)
        mm[0].metric("Threshold", f"{thr:.4f}")
        mm[1].metric("Precision", f"{p_:.3f}")
        mm[2].metric("Recall", f"{r_:.3f}")
        mm[3].metric("False alarms", fp)
        mm[4].metric("Positives missed", f"{fn} of {int(y_bin.sum())}")
    left, right = st.columns(2)
    with left:
        plot(pr_curve_fig(y_bin, score, pos_name, "Training data (out-of-fold)", thr))
    with right:
        plot(metrics_vs_threshold_fig(y_bin, score, thr))
    if st.button("Use this → Final exam", type="primary", disabled=(mode != "default" and thr is None)):
        audit_clear_from(PAGES[8])
        audit("Decision threshold chosen", (f"Cases with P('{pos_name}') ≥ {thr:.4f} are flagged positive (chosen on training out-of-fold data only)."
                                             if mode != "default" else "Default: the most probable class is predicted."))
        reset_after("threshold")
        S["threshold"] = None if mode == "default" else thr
        S["pos"] = pos
        goto(PAGES[9])


# =====================================================================================
#  PAGE 10 - FINAL EXAM
# =====================================================================================
@tick
def run_final_exam() -> None:
    """Final exam: the pipeline trains and scores; this only records and stores the result"""
    audit_clear_from(PAGES[9])
    model = clone(S["final_model"])
    res = ap.compute_test_results(model, S["x_train_raw"], S["yo_train"], S["x_test_raw"], S["yo_test"], S["task"],
                                  S["leaderboard"], S["label_encoder"], S["threshold"], S["pos"])
    if S["task"] == "regression":
        level = res["verdict_level"]
        res["verdict"] = (level, "SUCCESS. The model generalizes well to unseen data." if level == "success" else
                          "WARNING. The model struggled on unseen data. It may be overfitting or the data lacks strong signals.")
    audit("Final exam", "The model was trained on ALL training rows and tested once on rows it has never seen.",
          items=[f"training rows: {len(S['x_train_raw']):,}", f"test rows: {len(S['x_test_raw']):,}"])
    reset_after("final")
    S["fitted_model"], S["final_results"] = model, res


def build_bundle() -> Dict[str, Any]:
    df = S["df"]
    target = df.columns[-1]
    return {"model": S["fitted_model"], "model_name": S["model_name"], "task": S["task"], "label_encoder": S["label_encoder"],
            "threshold": S["threshold"], "pos": S["pos"], "edit_recipe": S["edit_recipe"], "drop_cols": S["drop_cols"],
            "train_columns": list(df.columns), "raw_feature_columns": list(S["x_train_raw"].columns),
            "target_name": target, "target_placeholder": df[target].dropna().iloc[0],
            "sklearn_version": sklearn.__version__, "pandas_version": pd.__version__,
            "keep_as_text_cols": list(S.get("na_keep", []))}


def show_verdict(res: Dict[str, Any]) -> None:
    kind, text = res["verdict"]
    {"success": st.success, "warning": st.warning, "info": st.info}[kind](text)


def render_regression(res: Dict[str, Any]) -> None:
    m = st.columns(4)
    m[0].metric("R²", f"{res['r2']:.4f}")
    m[1].metric("RMSE", f"{res['rmse']:.4f}")
    m[2].metric("MAE", f"{res['mae']:.4f}")
    m[3].metric("MAPE", f"{res['mape']:.2f} %" if res["mape"] is not None else "n/a (target has zeros)")
    show_verdict(res)
    cmp_df = pd.DataFrame({"what": ["Baseline (always the mean)", "Tournament CV R² (defaults)", "FINAL test R²"],
                           "R²": [res["base_r2"], res["cv"], res["r2"]]})
    plot(px.bar(cmp_df, x="R²", y="what", orientation="h", text=cmp_df["R²"].round(3), title="Is the model better than doing nothing smart?"))
    y, pred = res["y"], res["pred"]
    resid = y - pred
    a, b, c = st.tabs(["Predicted vs actual", "Residuals vs predicted", "Residual distribution"])
    with a:
        fig = px.scatter(x=pred, y=y, opacity=0.5, labels={"x": "Predicted", "y": "Actual"})
        lims = [min(pred.min(), y.min()), max(pred.max(), y.max())]
        fig.add_scatter(x=lims, y=lims, mode="lines", line=dict(dash="dash", color="red"), name="perfect")
        plot(fig)
        st.caption("Points on the red line = perfect predictions.")
    with b:
        fig = px.scatter(x=pred, y=resid, opacity=0.5, labels={"x": "Predicted", "y": "Residual (actual - predicted)"})
        fig.add_hline(y=0, line_dash="dash", line_color="red")
        plot(fig)
        st.caption("A random cloud around 0 is good. A curve or a funnel means the model misses a pattern or the error grows with size.")
    with c:
        plot(px.histogram(resid, nbins=40, labels={"value": "Residual"}))


def render_classification(res: Dict[str, Any]) -> None:
    names, y, pred, proba, binary, pos = res["names"], res["y"], res["pred"], res["proba"], res["binary"], res["pos"]
    m = st.columns(5)
    m[0].metric("Accuracy", f"{res['acc']:.4f}")
    m[1].metric("Balanced accuracy", f"{res['bal']:.4f}")
    m[2].metric("Macro-F1", f"{res['f1']:.4f}")
    m[3].metric("ROC-AUC", f"{res['auc']:.4f}" if "auc" in res else "n/a")
    m[4].metric("MCC", f"{res['mcc']:.4f}")
    m2 = st.columns(3)
    m2[0].metric("Cohen's kappa", f"{res['kappa']:.4f}")
    m2[1].metric("Log loss", f"{res['logloss']:.4f}" if "logloss" in res else "n/a")
    m2[2].metric("PR-AUC", f"{res['prauc']:.4f}" if "prauc" in res else "n/a")
    if binary and res["threshold"] is not None:
        st.caption(f"Decision threshold {res['threshold']:.4f} for positive class '{names[pos]}' (chosen on training data only).")
    show_verdict(res)
    cmp_df = pd.DataFrame({"what": ["Baseline (always the biggest class)", "Tournament CV macro-F1 (defaults)", "FINAL test macro-F1"],
                           "macro-F1": [res["base_f1"], res["cv"], res["f1"]]})
    plot(px.bar(cmp_df, x="macro-F1", y="what", orientation="h", text=cmp_df["macro-F1"].round(3), title="Is the model better than doing nothing smart?"))
    t1, t2, t3 = st.tabs(["Confusion matrices", "Curves", "Per-class report"])
    cm = res["cm"]
    with t1:
        a, b, c = st.columns(3)
        with a:
            plot(confusion_fig(cm, names, "d", "Counts"))
        with b:
            plot(confusion_fig(cm / np.maximum(cm.sum(axis=1, keepdims=True), 1), names, ".2f", "Row-normalised (diagonal = recall)"))
        with c:
            plot(confusion_fig(cm / np.maximum(cm.sum(axis=0, keepdims=True), 1), names, ".2f", "Column-normalised (diagonal = precision)"))
        if binary:
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[1 - pos, pos]).ravel()
            st.write(f"Positive class **'{names[pos]}'**: TP={tp} · FP={fp} · FN={fn} · TN={tn}")
            st.write(f"Precision = TP/(TP+FP) = **{tp / max(tp + fp, 1):.4f}** · Recall = TP/(TP+FN) = **{tp / max(tp + fn, 1):.4f}** · "
                     f"False-alarm rate = FP/(FP+TN) = **{fp / max(fp + tn, 1):.4f}**")
    with t2:
        if proba is None:
            st.info("This model does not give probabilities, so no curves can be drawn.")
        elif binary:
            yb, sc = (y == pos).astype(int), proba[:, pos]
            thr = res["threshold"] if res["threshold"] is not None else 0.5
            l, r = st.columns(2)
            with l:
                plot(roc_fig(yb, sc))
            with r:
                plot(pr_curve_fig(yb, sc, names[pos], "Test set", thr))
            plot(metrics_vs_threshold_fig(yb, sc, thr))
        elif len(names) <= 8:
            plot(ovr_curves_fig(y, proba, names))
        else:
            st.info("More than 8 classes: per-class curves skipped (they would be unreadable).")
    with t3:
        table(res["report"].round(4))


def page_final() -> None:
    require("final_model")
    require("pos", "Please finish the previous step first.")
    st.header("10 · Final exam on the hidden test data")
    st.write(f"Model: **{S['model_name']}** " + ("(tuned)" if S["tuned_info"].get("tuned") else "(default settings)"))
    if st.button("🚀 Run the final exam" if S["test_has_target"] else "🚀 Predict the test file", type="primary"):
        try:
            with st.spinner("Training on all training rows and testing…"):
                if S["test_has_target"]:
                    run_final_exam()
                else:
                    model = clone(S["final_model"])
                    out = os.path.join(tempfile.gettempdir(), "automl_predictions.csv")
                    result = ap.predict_target_for_unlabeled_test_table(
                        model, S["x_train_raw"], S["yo_train"], S["x_test_raw"], S["raw_test_rows"], task=S["task"],
                        label_encoder=S["label_encoder"], threshold=S["threshold"], pos=S["pos"], output_path=out)
                    audit_clear_from(PAGES[9])
                    audit("Predictions made for the test file", "It has no answers, so the target was predicted for every row.",
                          items=[f"rows predicted: {len(result):,}"])
                    reset_after("final")
                    S["fitted_model"], S["unlabeled_result"] = model, result
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
            st.stop()

    if "unlabeled_result" in S:
        st.success("The test file has no answers, so there is no final score. The cross-validated score of the tournament is the best guide.")
        table(S["unlabeled_result"])
        st.download_button("⬇ Download predictions (CSV)", S["unlabeled_result"].to_csv(index=False).encode(), "predictions.csv", "text/csv")
    if "final_results" in S:
        res = S["final_results"]
        render_regression(res) if res["task"] == "regression" else render_classification(res)

        st.subheader("Which raw columns matter most? (permutation importance on the test set)")
        st.caption("Each column is shuffled in turn; the bigger the score drops, the more the model relies on it.")
        if st.button("Compute permutation importance"):
            with st.spinner("Shuffling columns…"):
                r = permutation_importance(S["fitted_model"], S["x_test_raw"], S["yo_test"],
                                           scoring="r2" if res["task"] == "regression" else "f1_macro",
                                           n_repeats=5, random_state=42, n_jobs=1)
            S["perm_importance"] = pd.DataFrame({"column": S["x_test_raw"].columns, "drop in score": r.importances_mean,
                                                 "± std": r.importances_std}).sort_values("drop in score")
        if "perm_importance" in S:
            d = S["perm_importance"]
            plot(px.bar(d, x="drop in score", y="column", orientation="h", error_x="± std", height=max(320, 28 * len(d))))

    if "fitted_model" in S:
        st.subheader("Save the trained model")
        buf = io.BytesIO()
        joblib.dump(build_bundle(), buf, compress=3)
        st.download_button("⬇ Download model.joblib", buf.getvalue(), "model.joblib")
        st.caption("Use it later on the 'Predict new data' page. Only open .joblib files that YOU created: they can run code.")


# =====================================================================================
#  PAGE 11 - DATA CHANGES (the full audit trail)
# =====================================================================================
def page_changes() -> None:
    st.header("Data changes - everything the pipeline did to your data")
    st.caption("A plain-language record, step by step: what changed, why, how many rows and columns, and the rows that were removed. "
               "🗑 = something was removed · ➕ = columns were added · ✔ = checked or changed in place.")
    entries = S.get("audit", [])
    if not entries:
        st.info("Nothing has been changed yet. Work through the steps and this page fills up.")
        return
    journey = [{"step": f"{i + 1}. {e['action'][:45]}", "training rows": e["rows"][1]}
               for i, e in enumerate(entries) if e["rows"] and e["scope"] == "Training data"]
    if len(journey) > 1:
        plot(px.line(pd.DataFrame(journey), x="step", y="training rows", markers=True, title="Training rows after each step that touched rows"))
    for pg in PAGES:
        show_audit(pg, title=pg)
    report = pd.DataFrame([{"step": e["page"], "scope": e["scope"], "what happened": e["action"], "why / details": e["detail"],
                            "rows before": e["rows"][0] if e["rows"] else None, "rows after": e["rows"][1] if e["rows"] else None,
                            "columns before": e["cols"][0] if e["cols"] else None, "columns after": e["cols"][1] if e["cols"] else None,
                            "items": " | ".join(e["items"])} for e in entries])
    st.download_button("⬇ Download this report (CSV)", report.to_csv(index=False).encode(), "data_changes_report.csv", "text/csv")


# =====================================================================================
#  PAGE 12 - PREDICT NEW DATA WITH A SAVED MODEL
# =====================================================================================
def page_predict() -> None:
    st.header("Predict new data")
    sources = ["Upload a saved model (.joblib)"] + (["Use the model trained in this session"] if "fitted_model" in S else [])
    src = st.radio("Model", sources, horizontal=True)
    model_file = st.file_uploader("Saved model", type=["joblib"]) if src == sources[0] else None
    csv_file = st.file_uploader("New data (CSV, same columns as the training file; the target column is optional)", type=["csv"], key="up_new")
    if csv_file is None or (src == sources[0] and model_file is None):
        st.info("Provide the model and the new data.")
        return
    if st.button("Predict", type="primary"):
        tmp = tempfile.gettempdir()
        model_path, csv_path, out_path = (os.path.join(tmp, n) for n in ("automl_model.joblib", "automl_new.csv", "automl_new_predictions.csv"))
        if src == sources[0]:
            with open(model_path, "wb") as fh:
                fh.write(model_file.getvalue())
        else:
            joblib.dump(build_bundle(), model_path, compress=3)
        with open(csv_path, "wb") as fh:
            fh.write(csv_file.getvalue())
        try:
            with st.spinner("Predicting…"):
                S["new_predictions"] = ap.predict_with_saved_model(model_path, csv_path, out_path)
        except Exception as e:
            st.error(f"{type(e).__name__}: {e}")
            st.stop()
    if "new_predictions" in S:
        table(S["new_predictions"])
        st.download_button("⬇ Download predictions (CSV)", S["new_predictions"].to_csv(index=False).encode(), "new_predictions.csv", "text/csv")


# =====================================================================================
#  PAGE 13 - CALL LOG (what happened to the data, step by step)
# =====================================================================================
def page_log() -> None:
    st.header("Call log")
    st.caption("Every pipeline function that ran, in order (indented = called by the function above it). "
               "Note: the log is shared by everyone using this running app, so it is meant for single-user/local use.")
    log = ap.get_call_log()
    if not log:
        st.info("Nothing has run yet.")
        return
    df = pd.DataFrame(log)
    df["function"] = ["　" * d + f for d, f in zip(df["depth"], df["function"])]
    table(df[["step", "function", "description", "arguments", "result", "status", "seconds"]])
    top = pd.DataFrame(log).query("depth <= 1").nlargest(15, "seconds")
    if len(top):
        plot(px.bar(top, x="seconds", y="function", orientation="h", hover_data=["description"], title="Slowest steps"))
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Download log (text)", ap.format_call_log_as_text().encode(), "call_log.txt")
    if c2.button("Clear the log"):
        ap.CALL_LOG.clear()
        st.rerun()


# =====================================================================================
#  FLOATING CHATBOT  (bottom-right corner, stays on every page for the whole session)
#  It can see: the page you are on, every page you opened (as last shown), the data-change
#  log, the pipeline state and the call log. It only READS: it cannot click or change anything.
# =====================================================================================
# ---------------------------- YOUR SETTINGS (edit these) -----------------------------
def _cfg(name: str, default: str = "") -> str:
    """Setting from an environment variable first, then .streamlit/secrets.toml, then the default (so no key is ever stored in the code)."""
    v = os.environ.get(name, "")
    if not v:
        try:
            v = str(st.secrets.get(name, ""))
        except Exception:
            v = ""
    return v.strip() or default


CHATBOT_API_KEY: str = _cfg("AUTOML_CHAT_API_KEY")        # keep it OUT of the code: use .streamlit/secrets.toml or an environment variable
CHATBOT_PROVIDER: str = _cfg("AUTOML_CHAT_PROVIDER", "openai")   # "openai" = OpenAI or any OpenAI-compatible gateway (OmniRoute, Groq, Ollama...); "anthropic" = Anthropic
CHATBOT_MODEL: str = _cfg("AUTOML_CHAT_MODEL")             # leave EMPTY to pick from the list your service offers
CHATBOT_BASE_URL: str = _cfg("AUTOML_CHAT_BASE_URL")      # required for gateways such as OmniRoute, e.g. http://localhost:20128/v1
CHATBOT_MAX_TOKENS: int = 1500             # longest answer
CHATBOT_CONTEXT_CHARS: int = 45000         # how much of the app's content is sent along with each question
CHATBOT_CAPTURE_SCREEN: bool = True        # records the text/metrics/tables/charts of each page. Set False if the app ever misbehaves
# --------------------------------------------------------------------------------------

CHECKS = [("Data", "raw_df"), ("Columns", "df"), ("Split", "x_train"), ("Outliers", "xo_train_con"), ("Encoding", "preprocessor"),
          ("Explore", "dropped_cols"), ("Tournament", "leaderboard"), ("Tune", "final_model"), ("Threshold", "pos"),
          ("Final exam", "fitted_model")]

PAGE_GUIDE = """
1 · Data - upload the training CSV (and optionally a separate test CSV, with or without the target column); pick the target column (default = last); see size, missing cells, duplicates, column profile, target distribution.
2 · Columns - edit columns: split a text column at a delimiter, convert text to float/integer/boolean, drop columns, create new columns from formulas; choose execution mode Standard (5-fold under 10,000 rows, 3-fold up to 50,000, single 80/20 split above) or Exhaustive (always 5-fold). Edits are recorded as a recipe and repeated on the test file and on future data.
3 · Task & Split - detects regression vs classification from the target; handles rare classes (under 3 rows removed automatically, under 30 rows keep/drop choice); cleaning (rows without target, row-number columns, columns over 40% missing, duplicate columns, rows over 30% missing, rows with any gap if under 5% of rows, dates into parts, constant columns, duplicate rows); then 80/20 stratified split (or the user's test file) and class names to numbers.
4 · Outliers & Skew - per continuous column: remove impossible values with a rule like <0, >100; clip to the 1%/99% percentile lines or remove those rows; optional Yeo-Johnson to reduce skew. Clipping and Yeo-Johnson are fitted later inside each cross-validation fold (no leakage).
5 · Encoding - per categorical column choose One-hot (N-1), Ordinal (drag values into order) or Target encoding (only for regression or 2-class targets); builds the preprocessing pipeline: encode, clip/Yeo-Johnson, scale, impute.
6 · Explore - processed data preview, mutual-information importance, correlation with target, heat map, strongly correlated pairs; the user may delete columns (they are dropped inside every fold later).
7 · Tournament - cross-validated comparison of all candidate models inside the full pipeline. Regression ranked by R-squared; two-class ranked by PR-AUC of the minority class; multi-class by macro-F1. Imbalance techniques for classification: threshold, undersampling, oversampling, SMOTE, ensemble, cost-sensitive.
8 · Tune - optional hyperparameter tuning (automatic randomized search and/or typed values), scored by cross-validation on training data only.
9 · Threshold - two-class problems only: choose the positive class and the decision threshold (0.5, best F1, minimum precision, minimum recall, or typed) using out-of-fold training predictions.
10 · Final Exam - train on all training rows, judge once on the hidden test rows; metrics, baseline comparison, plots, verdict, permutation importance, model download. If the test file has no target, predictions are made and downloadable.
Data changes - plain-language audit trail of every change made to the data (rows/columns before and after, reasons, removed rows).
Predict new data - use a saved model (.joblib) on a new CSV.
Call log - every pipeline function that ran, in order, with timing.
"""

PIPELINE_FACTS = """
- Regression candidates: OLS, Ridge, Lasso, Elastic Net, Polynomial(2)+Ridge, Decision Tree, Random Forest, Gradient Boosting, MLP, XGBoost, Extra Trees, HistGradientBoosting, LightGBM. Each learns on a Yeo-Johnson transformed target but is scored on the original scale.
- Classification candidates: Logistic Regression (C tuned by CV), Gaussian Naive Bayes, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM, MLP (+ Balanced Random Forest and Easy Ensemble with the ensemble technique; cost-sensitive learning leaves out models without class weights).
- Tables under 300 training rows are scored with REPEATED cross-validation (10 repeats).
- Every preprocessing step is inside the pipeline, so it is re-fitted on each fold's training part only: no data leakage. The test set is only used in the final exam.
- Final-exam verdicts: regression R-squared above 0.70 = SUCCESS; classification gain in macro-F1 over the majority-class baseline: 0.20+ SUCCESS, 0.05+ MODEST, otherwise WARNING.
"""

SYSTEM_PREFIX = """You are the built-in assistant of "Model Brawl", a Streamlit website that wraps the user's own automated machine-learning pipeline (regression and classification).
The user is probably NOT a developer: explain simply, define jargon in a few words, and use the exact numbers, column names and results from the context below.
You can see the current page, every page the user has opened (as it was last shown), a log of every change made to the dataset, and the pipeline state. You can only READ: you cannot click buttons or change data, so when an action is needed, tell the user which page and control to use.
Answer every question: questions about this app, the data, the results and what happened (use the context); and general machine-learning, statistics, Python or data questions (use your own knowledge fully).
If something is not in the context (for example a page not opened yet), say so instead of guessing. Never invent numbers. Be concise: short paragraphs, bullets for steps, no filler."""


# ------------------------------- screen capture -------------------------------------
def _rec(kind: str, text: Any, sample: bool = False) -> None:
    try:
        if not S.get("_cap_on"):
            return
        t = str(text).strip()
        t = t[:1800] if sample else t[:700]
        if not t:
            return
        lst = S.setdefault("_screen_cur", [])
        if len(lst) >= 600 or any(x == t for _, x, _s in lst[-3:]):
            return
        lst.append((kind, t, sample))
    except Exception:
        pass


def describe_fig(fig: go.Figure) -> str:
    try:
        title = str(fig.layout.title.text or "").replace("<br>", " - ").replace("<sup>", "").replace("</sup>", "")
        out = [f"title: {title}"] if title else []
        for tr in list(fig.data)[:6]:
            xs, ys = getattr(tr, "x", None), getattr(tr, "y", None)
            n = len(xs) if xs is not None else (len(ys) if ys is not None else 0)
            d = f"{tr.type}" + (f" '{tr.name}'" if getattr(tr, "name", None) else "") + f" ({n} points)"
            if tr.type == "bar" and xs is not None and ys is not None and 0 < n <= 25:
                horiz = getattr(tr, "orientation", None) == "h"
                labels, vals = (ys, xs) if horiz else (xs, ys)
                d += ": " + ", ".join(f"{a}={float(b):.4g}" if isinstance(b, (int, float, np.integer, np.floating)) else f"{a}={b}"
                                      for a, b in zip(labels, vals))
            elif tr.type in ("scatter", "scattergl", "histogram", "box") and (ys is not None or xs is not None):
                try:
                    arr = np.asarray(ys if ys is not None else xs, dtype=float)
                    d += f": values from {np.nanmin(arr):.4g} to {np.nanmax(arr):.4g}"
                except Exception:
                    pass
            elif tr.type == "heatmap":
                d += " (matrix)"
            out.append(d)
        return " | ".join(out) or "chart"
    except Exception:
        return "chart"


def record_table(df: Any) -> None:
    if isinstance(df, pd.DataFrame):
        _rec("TABLE", f"{df.shape[0]} rows x {df.shape[1]} columns; columns: {list(df.columns)[:40]}")
        _rec("TABLE-SAMPLE", df.head(8).to_csv(index=False), sample=True)


_TEXTY = ("title", "header", "subheader", "markdown", "caption", "write", "info", "success", "warning", "error", "code", "text", "toast")
_INPUTS = ("radio", "selectbox", "multiselect", "checkbox", "toggle", "text_input", "text_area", "number_input", "slider", "file_uploader")


def _capture(name: str, args: tuple, kw: dict, out: Any) -> None:
    if not S.get("_cap_on"):
        return
    if name in _TEXTY:
        parts = [str(a) for a in args if isinstance(a, (str, int, float))] or ([str(kw["body"])] if "body" in kw else [])
        if parts:
            _rec(name.upper(), " ".join(parts))
    elif name == "metric":
        label = args[0] if args else kw.get("label")
        value = args[1] if len(args) > 1 else kw.get("value")
        delta = args[2] if len(args) > 2 else kw.get("delta")
        _rec("METRIC", f"{label}: {value}" + (f" (delta {delta})" if delta is not None else ""))
    elif name in _INPUTS:
        label = args[0] if args else kw.get("label", "")
        extra = ""
        if name in ("radio", "selectbox", "multiselect"):
            opts = list(args[1] if len(args) > 1 else kw.get("options", []))
            extra = f"  (options: {opts[:10]}{'…' if len(opts) > 10 else ''})"
        _rec(f"INPUT-{name}", f"{label} = {getattr(out, 'name', out)!r}{extra}")
    elif name in ("button", "download_button"):
        label = args[0] if args else kw.get("label", "")
        _rec("BUTTON", f"{label}" + (" (the user just clicked it)" if out is True else ""))
    elif name == "expander":
        _rec("SECTION", args[0] if args else kw.get("label", ""))
    elif name == "tabs":
        _rec("TABS", " | ".join(str(t) for t in (args[0] if args else kw.get("tabs", []))))
    elif name == "data_editor":
        data = args[0] if args else kw.get("data")
        _rec("EDITOR", f"editable table, columns: {list(getattr(data, 'columns', []))}")


def _install_capture() -> None:
    """Wrap Streamlit's display functions once, so every page records what it shows."""
    try:
        from streamlit.delta_generator import DeltaGenerator
    except Exception:
        DeltaGenerator = None
    for name in _TEXTY + _INPUTS + ("metric", "button", "download_button", "expander", "tabs", "data_editor"):
        f = getattr(st, name, None)
        if f is not None and not getattr(f, "_cap", False):
            def make(name=name, f=f):
                @functools.wraps(f)
                def w(*a, **k):
                    out = f(*a, **k)
                    try:
                        _capture(name, a, k, out)
                    except Exception:
                        pass
                    return out
                w._cap = True
                return w
            setattr(st, name, make())
        g = getattr(DeltaGenerator, name, None) if DeltaGenerator is not None else None
        if g is not None and callable(g) and not getattr(g, "_cap", False):
            def make_m(name=name, g=g):
                @functools.wraps(g)
                def w(self, *a, **k):
                    out = g(self, *a, **k)
                    try:
                        _capture(name, a, k, out)
                    except Exception:
                        pass
                    return out
                w._cap = True
                return w
            setattr(DeltaGenerator, name, make_m())


if CHATBOT_CAPTURE_SCREEN:
    try:
        _install_capture()
    except Exception:
        pass


# ------------------------------- what the assistant is told -------------------------
def screen_digest(page: str, samples: bool) -> str:
    lines = S.get("screens", {}).get(page)
    if lines is None:
        return "(this page has not been opened yet in this session)"
    return "\n".join(f"[{k}] {t}" for k, t, s in lines if samples or not s)


def audit_digest(samples: bool) -> str:
    out = []
    for i, e in enumerate(S.get("audit", []), 1):
        s = f"{i}. [{e['page']}] ({e['scope']}) {e['action']}"
        if e["detail"]:
            s += f" - {e['detail']}"
        if e["rows"]:
            s += f" | rows {e['rows'][0]} -> {e['rows'][1]}"
        if e["cols"]:
            s += f" | columns {e['cols'][0]} -> {e['cols'][1]}"
        if e["items"]:
            s += " | " + "; ".join(e["items"][:12]) + ("…" if len(e["items"]) > 12 else "")
        if e["removed_n"]:
            s += f" | {e['removed_n']} rows were removed"
            if samples and e["removed"] is not None:
                s += " (sample: " + e["removed"].head(3).to_csv(index=False).replace("\n", " / ") + ")"
        out.append(s)
    return "\n".join(out) or "(no data changes recorded yet)"


def state_digest(samples: bool) -> str:
    L: List[str] = []

    def sec(title: str, fn: Any) -> None:
        try:
            out = fn()
            if out:
                L.append(f"## {title}\n{out}")
        except Exception as e:
            L.append(f"## {title}\n(could not be read: {e})")

    sec("Progress", lambda: "\n".join(f"- {n}: {'done' if k in S else 'not done yet'}" for n, k in CHECKS))
    sec("Files and target", lambda: f"files (train name, size, test name, size): {S.get('data_sig')}\n"
        + (f"loaded training table: {S['loaded_df'].shape[0]} rows x {S['loaded_df'].shape[1]} columns\n" if "loaded_df" in S else "")
        + f"target: {S.get('target_name')}")
    sec("Column edits (recipe)", lambda: str(S["edit_recipe"])[:2500] if "edit_recipe" in S else "")
    sec("Table after edits", lambda: f"{S['df'].shape[0]} rows x {S['df'].shape[1]} columns: {list(S['df'].columns)[:60]}; "
        f"execution mode: {'Standard' if S.get('is_standard') else 'Exhaustive'}" if "df" in S else "")
    sec("Task and split", lambda: f"task: {S['task']}; cleaning: {S.get('clean_info')}; train {S['x_train'].shape}, test {S['x_test'].shape}\n"
        f"columns removed automatically: {S['drop_cols']}\ncontinuous: {S['continuous_cols']}\ncategorical: {S['categorical_cols']}\n"
        + (f"classes: {list(S['label_encoder'].classes_)}" if S.get("label_encoder") is not None else "") if "task" in S else "")
    sec("Outliers and skew", lambda: f"clipped: {S['clip_cols']}; Yeo-Johnson: {S['power_cols']}; removed: {S['outlier_info']}" if "clip_cols" in S else "")
    sec("Encoding", lambda: f"plan: {S['enc_plan']}\nraw features {S['x_train_raw'].shape[1]} -> model inputs {S['x_train_proc'].shape[1]}: "
        f"{list(S['x_train_proc'].columns)[:80]}" if "enc_plan" in S else "")
    sec("Explore", lambda: f"columns deleted after analysis: {S['dropped_cols']}" if "dropped_cols" in S else "")
    sec("Tournament", lambda: f"technique: {S['technique']}; {S['rank_info']}\n{S['leaderboard'].round(4).to_string()}\nfailed: {S['failed']}"
        if "leaderboard" in S else "")
    sec("Tuning", lambda: (f"chosen model: {S['model_name']}; {S['tuned_info']}" if "model_name" in S else "")
        + (f"\ntuning history: {S['tune']['history']}" if S.get("tune") else ""))
    sec("Threshold", lambda: f"threshold: {S['threshold']}; positive class index: {S['pos']}" if "pos" in S else "")

    def final() -> str:
        if "final_results" not in S:
            return ""
        res = S["final_results"]
        scal = {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v) for k, v in res.items()
                if isinstance(v, (int, float, str, np.floating, type(None)))}
        txt = f"{scal}\nverdict: {res.get('verdict')}"
        if "perm_importance" in S:
            txt += "\npermutation importance (largest drops): " + S["perm_importance"].tail(10).round(4).to_dict("records").__str__()
        return txt
    sec("Final exam", final)
    sec("Recent pipeline calls (call log, newest last)", lambda: "\n".join(
        f"#{e['step']} {'  ' * e['depth']}{e['function']} [{e['status']}, {e['seconds']}s] -> {e['result']}" for e in ap.get_call_log()[-25:]))
    return "\n\n".join(L)


def build_context(samples: bool) -> str:
    page = S.get("nav", PAGES[0])
    screens = S.get("screens", {})
    parts = [f"# THE PAGE THE USER IS ON RIGHT NOW: {page}\n(the user's current selections and what is displayed)\n" + screen_digest(page, samples)[:14000],
             "# DATA-CHANGE AUDIT TRAIL (everything done to the dataset so far, by the user and by the pipeline)\n" + audit_digest(samples)[:9000],
             "# PIPELINE AND SESSION STATE\n" + state_digest(samples)[:9000]]
    others = [f"## {pg}\n" + screen_digest(pg, samples)[:2500] for pg in PAGES if pg != page and pg in screens]
    parts.append("# OTHER PAGES AS LAST SHOWN\n" + ("\n\n".join(others) if others else "(none opened yet)"))
    parts.append("Pages not opened yet: " + (", ".join(pg for pg in PAGES if pg not in screens) or "none"))
    return "\n\n".join(parts)[:CHATBOT_CONTEXT_CHARS]


def build_system_prompt(samples: bool) -> str:
    return (SYSTEM_PREFIX + "\n\n# WHAT EACH PAGE DOES\n" + PAGE_GUIDE + "\n# PIPELINE FACTS\n" + PIPELINE_FACTS
            + "\n\n" + build_context(samples))


# ------------------------------- calling the model ----------------------------------
def _api_key() -> str:
    key = CHATBOT_API_KEY or os.environ.get("AUTOML_CHAT_API_KEY", "")
    if not key:
        try:
            key = str(st.secrets.get("AUTOML_CHAT_API_KEY", ""))
        except Exception:
            key = ""
    return key.strip()


def current_model() -> str:
    if CHATBOT_MODEL:
        return CHATBOT_MODEL
    if CHATBOT_PROVIDER == "anthropic":
        return "claude-sonnet-5-5"
    return str(S.get("chat_model_sel") or S.get("chat_model_typed") or "").strip()


def list_models() -> List[str]:
    from openai import OpenAI
    client = OpenAI(api_key=_api_key(), base_url=CHATBOT_BASE_URL or None)
    return sorted(m.id for m in client.models.list().data)


def stream_answer(system: str, history: List[Dict[str, str]]):
    key = _api_key()
    if not key:
        raise RuntimeError("No API key yet. Paste it into CHATBOT_API_KEY near the top of the chatbot section of app.py, then restart the app.")
    model = current_model()
    if not model:
        raise RuntimeError("No model selected yet: pick or type one in the chat panel (above the question box).")
    if CHATBOT_PROVIDER == "anthropic":
        import anthropic                                  # pip install anthropic
        client = anthropic.Anthropic(api_key=key)
        with client.messages.stream(model=model, max_tokens=CHATBOT_MAX_TOKENS, system=system, messages=history) as stream:
            for text in stream.text_stream:
                yield text
    else:
        from openai import OpenAI                         # pip install openai
        client = OpenAI(api_key=key, base_url=CHATBOT_BASE_URL or None)
        stream = client.chat.completions.create(model=model, max_tokens=CHATBOT_MAX_TOKENS, stream=True,
                                                messages=[{"role": "system", "content": system}] + history)
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


def trim_history(chat: List[Dict[str, str]], n: int = 12) -> List[Dict[str, str]]:
    h = [{"role": m["role"], "content": m["content"]} for m in chat][-n:]
    while h and h[0]["role"] != "user":
        h.pop(0)
    return h


# ------------------------------- the floating window --------------------------------
CHAT_CSS = '''<style>
.st-key-chat_fab { position: fixed; bottom: 1.2rem; right: 1.2rem; z-index: 1000000; width: auto !important; }
.st-key-chat_fab button { border-radius: 999px; padding: 0.55rem 1.1rem; font-weight: 600; box-shadow: 0 4px 14px rgba(0,0,0,0.30); }
div[data-testid="stPopoverBody"] { width: min(460px, 94vw); max-height: 80vh; overflow-y: auto; }
</style>'''


@st.fragment
def chat_panel() -> None:
    S.setdefault("chat", [])
    st.markdown("**🤖 AutoML assistant**")
    st.caption("Sees the page you are on, every page you opened, the data-change log and the pipeline state. It only reads: it cannot click or change anything.")
    if CHATBOT_PROVIDER != "anthropic" and not CHATBOT_MODEL:
        if "chat_models" not in S and _api_key():
            try:
                S["chat_models"] = list_models()
                S.pop("chat_models_error", None)
            except Exception as e:
                S["chat_models"], S["chat_models_error"] = [], f"{type(e).__name__}: {e}"
        if S.get("chat_models"):
            show_all = st.checkbox("Show every model (including image / audio / embedding ones)", key="chat_show_all")
            skip = ("image", "imagen", "dall", "flux", "diffusion", "sdxl", "aihorde", "midjourney", "whisper", "tts", "speech",
                    "audio", "transcri", "embed", "rerank", "moderation", "video", "sora", "veo")
            shown = S["chat_models"] if show_all else [m for m in S["chat_models"] if not any(w in m.lower() for w in skip)]
            shown = sorted(shown or S["chat_models"], key=lambda m: (m != "auto", m))       # "auto" first
            if S.get("chat_model_sel") not in shown:
                S.pop("chat_model_sel", None)
            st.selectbox("Chat model (offered by your service)", shown, key="chat_model_sel")
        else:
            if S.get("chat_models_error"):
                st.warning("Could not list the models: " + S["chat_models_error"])
            st.text_input("Model name", key="chat_model_typed", placeholder="a model name from your gateway's dashboard")
        if st.button("↻ Refresh model list"):
            S.pop("chat_models", None)
            try:
                st.rerun(scope="fragment")
            except Exception:
                st.rerun()
    quick = None
    c1, c2, c3 = st.columns(3)
    if c1.button("Explain this page"):
        quick = "Explain what I am looking at on this page in simple words, using the actual numbers shown, and tell me what I should decide or do next."
    if c2.button("What changed?"):
        quick = "Summarise everything that has been done to my dataset so far, step by step, using the data-change log. Mention row and column counts."
    if c3.button("Any problems?"):
        quick = "Look at my data, choices and results so far. Are there any risks, mistakes or warnings I should know about?"
    box = st.container(height=340)
    with st.form("chat_form", clear_on_submit=True):
        text = st.text_area("Ask anything", height=70, label_visibility="collapsed",
                            placeholder="Ask about this page, your data, a result, or any machine-learning question…")
        sent = st.form_submit_button("Send ➤")
    d1, d2 = st.columns(2)
    share = d1.checkbox("Share sample rows with the assistant", value=True, key="chat_share",
                        help="When ticked, small previews of your tables (first rows, removed rows) are sent to the AI service. Untick to send only names, counts and results.")
    if d2.button("Clear chat"):
        S["chat"] = []
        try:
            st.rerun(scope="fragment")
        except Exception:
            st.rerun()
    question = quick or (text.strip() if sent and text.strip() else None)
    with box:
        for m in S["chat"]:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
        if question:
            S["chat"].append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                try:
                    answer = st.write_stream(stream_answer(build_system_prompt(bool(share)), trim_history(S["chat"])))
                    S["chat"].append({"role": "assistant", "content": answer if isinstance(answer, str) else "".join(map(str, answer))})
                except Exception as e:
                    S["chat"].pop()
                    st.error(f"{type(e).__name__}: {e}")
                    if "chat/completions" in str(e) or "image" in str(e).lower():
                        st.info("That model cannot chat. Choose another one in the 'Chat model' box at the top of this panel (try 'auto').")
    with st.expander("🔍 What the assistant can see right now"):
        st.code(build_context(bool(share))[:6000], language="text")


def render_chatbot() -> None:
    st.markdown(CHAT_CSS, unsafe_allow_html=True)
    try:
        holder = st.container(key="chat_fab")
    except TypeError:                                     # very old Streamlit: no keyed containers (the button just sits at the bottom)
        holder = st.container()
    with holder:
        with st.popover("💬 Ask the assistant"):
            chat_panel()


# =====================================================================================
#  BACK BUTTON ON EVERY PAGE: go to the previous step, optionally undoing this step's work
# =====================================================================================
STAGE_LABEL = {"columns": "Columns", "split": "Task & Split", "outliers": "Outliers & Skew", "encoding": "Encoding",
               "explore": "Explore", "tournament": "Tournament", "tune": "Tune", "threshold": "Threshold", "final": "Final Exam"}
STAGE_UNDO_TEXT = {
    "columns": "your column edits (splits, type changes, drops, formulas) and the execution mode",
    "split": "the cleaning and the train/test split",
    "outliers": "your outlier and skew choices and their effect on the data",
    "encoding": "your encoding choices and the preprocessing pipeline",
    "explore": "the columns you deleted after the analysis",
    "tournament": "the tournament results and the imbalance technique",
    "tune": "your tuning work and the chosen model",
    "threshold": "the chosen decision threshold",
    "final": "the final-exam results and test predictions"}


def prev_page_name(idx: int) -> str:
    if idx == 9 and not is_binary():              # the threshold page only exists for two-class problems
        return PAGES[7]
    return PAGES[idx - 1]


def _draft_has_content(key: str) -> bool:
    v = S.get(key)
    if key == "oc":
        return any(c["rule"] or c["action"] != ACTIONS[0] or c["yj"] for c in (v or {}).values())
    if key == "enc":
        return any(c["method"] != ENC_OPTIONS[0] for c in (v or {}).values())
    if key in ("mi_cache", "picked_model", "oof"):        # caches / selections, not real work
        return False
    return bool(v)


def stage_has_work(idx: int) -> bool:
    stage = STAGES[idx]
    return (any(k in S for k in OUT.get(stage, [])) or any(_draft_has_content(k) for k in DRAFT.get(stage, []))
            or any(e["page"] == PAGES[idx] for e in S.get("audit", [])))


def undo_stage(idx: int) -> None:
    """Throw away this step's results and choices, and the results of every later step."""
    stage = STAGES[idx]
    reset_after(stage)
    for k in DRAFT.get(stage, []):
        S.pop(k, None)
    audit_clear_from(PAGES[idx])


def back_bar(page: str) -> None:
    idx = PAGES.index(page)
    if idx == 0:
        return
    if idx >= 10:                                          # Data changes / Predict / Call log: just return to the pipeline
        last = S.get("_last_pipe", PAGES[0])
        if st.button(f"← Back to {last}", key="back_pipe"):
            goto(last)
        return
    S["_last_pipe"] = page
    prev, stage = prev_page_name(idx), STAGES[idx]
    if S.get("_back_ask") != page:
        S.pop("_back_ask", None)
    if st.button("← Back", key="back_btn", help=f"Go back to '{prev}'"):
        if stage_has_work(idx):
            S["_back_ask"] = page
            st.rerun()
        goto(prev)
    if S.get("_back_ask") == page:
        later = [STAGE_LABEL[s] for s in STAGES[idx + 1:] if s in STAGE_LABEL and any(k in S for k in OUT.get(s, []))]
        done_here = [e["action"] for e in S.get("audit", []) if e["page"] == page][:6]
        with st.container(border=True):
            st.markdown(f"**Go back to '{prev}'?**")
            st.markdown("**Undo** removes " + STAGE_UNDO_TEXT[stage]
                        + (f", and also clears the results of later steps ({', '.join(later)})." if later else "."))
            if done_here:
                st.caption("Recorded on this page: " + "; ".join(done_here))
            b1, b2, b3 = st.columns(3)
            if b1.button("↶ Undo this step and go back", type="primary", key="back_undo"):
                S.pop("_back_ask", None)
                undo_stage(idx)
                goto(prev)
            if b2.button("Keep my changes, just go back", key="back_keep"):
                S.pop("_back_ask", None)
                goto(prev)
            if b3.button("Cancel", key="back_cancel"):
                S.pop("_back_ask", None)
                st.rerun()


# =====================================================================================
#  HEADER SHOWN ON EVERY PAGE: website name + the dataset being worked on
# =====================================================================================
HEADER_CSS = (
    "<style>"
    ".mb-header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:.6rem 1.5rem;"
    "padding:.85rem 1.25rem;margin:0 0 1rem 0;border-radius:14px;border:1px solid rgba(128,128,128,.35);"
    "background:linear-gradient(90deg,rgba(255,75,75,.17),rgba(76,120,168,.17));}"
    ".mb-brand{font-size:1.6rem;font-weight:800;letter-spacing:.07em;line-height:1.1;}"
    ".mb-brand small{display:block;font-size:.72rem;font-weight:500;letter-spacing:.05em;opacity:.75;}"
    ".mb-ds{text-align:right;}"
    ".mb-ds-label{font-size:.68rem;letter-spacing:.1em;text-transform:uppercase;opacity:.65;}"
    ".mb-ds-name{font-size:1.05rem;font-weight:700;word-break:break-all;}"
    ".mb-ds-meta{font-size:.8rem;opacity:.8;}"
    "</style>")


def render_header() -> None:
    sig = S.get("data_sig")
    if sig:
        bits = []
        df = S.get("loaded_df")
        if df is not None:
            bits.append(f"{df.shape[0]:,} rows × {df.shape[1]} columns")
        if S.get("target_name"):
            bits.append(f"target: <b>{_html.escape(str(S['target_name']))}</b>")
        if S.get("task"):
            bits.append(_html.escape(str(S["task"])))
        if sig[2]:
            bits.append(f"test file: {_html.escape(str(sig[2]))}")
        name, meta = _html.escape(str(sig[0])), " · ".join(bits)
    else:
        name, meta = "No dataset loaded yet", "Upload a CSV in step 1"
    st.markdown(HEADER_CSS + '<div class="mb-header"><div class="mb-brand">🥊 MODEL BRAWL<small>Let the models fight. May the best one win.</small></div>'
                f'<div class="mb-ds"><div class="mb-ds-label">Dataset</div><div class="mb-ds-name">📂 {name}</div>'
                f'<div class="mb-ds-meta">{meta}</div></div></div>', unsafe_allow_html=True)


# =====================================================================================
#  SIDEBAR PROGRESS STEPPER (drawn at the END of every run, so it is never one click behind)
# =====================================================================================
STEPS = [("Data", "raw_df"), ("Columns", "df"), ("Split", "x_train"), ("Outliers", "xo_train_con"), ("Encoding", "preprocessor"),
         ("Explore", "dropped_cols"), ("Tournament", "leaderboard"), ("Tune", "final_model"), ("Threshold", "pos"),
         ("Final exam", "fitted_model")]          # step i is shown on page PAGES[i]
STEP_CSS = (
    "<style>"
    ".mb-steps{margin:.2rem 0 .8rem 0;padding:.7rem .8rem;border:1px solid rgba(128,128,128,.3);border-radius:12px;}"
    ".mb-steps-title{font-size:.7rem;letter-spacing:.1em;text-transform:uppercase;opacity:.65;margin-bottom:.35rem;}"
    ".mb-bar{height:6px;border-radius:6px;background:rgba(128,128,128,.25);overflow:hidden;}"
    ".mb-bar>div{height:100%;background:linear-gradient(90deg,#21a366,#4C78A8);}"
    ".mb-bar-txt{font-size:.72rem;opacity:.75;margin:.3rem 0 .5rem 0;}"
    ".mb-step{display:flex;align-items:center;gap:.55rem;padding:.28rem .4rem;border-radius:8px;font-size:.88rem;}"
    ".mb-dot{width:1.35rem;height:1.35rem;border-radius:50%;display:inline-flex;align-items:center;justify-content:center;"
    "font-size:.72rem;font-weight:700;border:1.5px solid rgba(128,128,128,.55);flex:none;}"
    ".mb-step.done .mb-dot{background:#21a366;border-color:#21a366;color:#fff;}"
    ".mb-step.cur{background:rgba(76,120,168,.22);font-weight:700;}"
    ".mb-step.cur .mb-dot{background:#4C78A8;border-color:#4C78A8;color:#fff;}"
    ".mb-step.todo{opacity:.6;}"
    ".mb-step.na{opacity:.4;font-style:italic;}"
    ".mb-note{margin-left:auto;font-size:.68rem;opacity:.8;font-weight:500;}"
    ".mb-foot{margin-top:.5rem;font-size:.76rem;opacity:.85;line-height:1.5;}"
    "</style>")


def render_progress(slot: Any, page: str) -> None:
    """Green ✓ = finished and left behind · blue = the step you are on now · grey = still to do · 'not needed' = skipped."""
    cur = PAGES.index(page) if PAGES.index(page) <= 9 else None
    rows, done, total = [], 0, 0
    for i, (label, key) in enumerate(STEPS):
        if i == 8 and S.get("task") and not is_binary():
            status = "na"                                    # the threshold step exists for two-class problems only
        elif i == cur:
            status = "cur"                                   # going back to a step makes it 'current' again, not 'done'
        elif key in S:
            status = "done"
        else:
            status = "todo"
        total += status != "na"
        done += status == "done"
        mark = {"done": "✓", "na": "–"}.get(status, str(i + 1))
        note = {"cur": "you are here", "na": "not needed"}.get(status)
        rows.append(f'<div class="mb-step {status}"><span class="mb-dot">{mark}</span><span>{label}</span>'
                    + (f'<span class="mb-note">{note}</span>' if note else "") + "</div>")
    foot = []
    if S.get("task"):
        foot.append(f"Task: <b>{_html.escape(str(S['task']))}</b>")
    if S.get("model_name"):
        foot.append(f"Model: <b>{_html.escape(str(S['model_name']))}</b>")
    if S.get("audit"):
        foot.append(f"📝 {len(S['audit'])} data changes recorded")
    slot.markdown(STEP_CSS + '<div class="mb-steps"><div class="mb-steps-title">Progress</div>'
                  f'<div class="mb-bar"><div style="width:{int(100 * done / max(total, 1))}%"></div></div>'
                  f'<div class="mb-bar-txt">{done} of {total} steps done</div>' + "".join(rows)
                  + (f'<div class="mb-foot">{"<br>".join(foot)}</div>' if foot else "") + "</div>", unsafe_allow_html=True)


def scroll_to_top_if_page_changed(page: str) -> None:
    """Streamlit keeps the old scroll position when a new page is drawn. When the page has changed,
    run a tiny script that scrolls the main area back to the top."""
    if S.get("_shown_page") == page:
        return
    S["_shown_page"] = page
    S["_scroll_n"] = S.get("_scroll_n", 0) + 1          # makes the script different each time, so it always runs
    js = f"""<script>/* {S['_scroll_n']} */
    function up() {{
      try {{
        const d = window.parent.document;
        ['[data-testid="stMain"]', 'section.main', '[data-testid="stAppViewContainer"]', '.main'].forEach(function (s) {{
          const e = d.querySelector(s);
          if (e) e.scrollTop = 0;
        }});
        window.parent.scrollTo(0, 0);
      }} catch (e) {{}}
    }}
    up();
    [60, 200, 500, 1000].forEach(function (t) {{ setTimeout(up, t); }});   // again once the page content has loaded
    </script>"""
    try:
        show_html(js, height=1)
    except Exception:
        pass

def feature_columns_now() -> List[str]:
    """The columns that can be dropped at the current stage."""
    if "x_train" in S:
        return list(S["x_train"].columns)
    if "df" in S:
        return list(S["df"].columns[:-1])
    with quiet_log():
        current = edit_pipeline(S["raw_df"], S.get("ops", []), S["target_name"])[0]
    return [c for c in current.columns if c != S["target_name"]]


def drop_in_place(cols: List[str]) -> None:
    """Button callback: remove the columns from the work done so far, staying on the same page."""
    for k in ("quick_drop", "oc_col", "type_pick"):
        S.pop(k, None)
    if "df" not in S:                       # columns not confirmed yet: record a normal edit
        S.setdefault("ops", [])
        commit_drop(cols)
        return

    S["df"] = S["df"].drop(columns=cols, errors="ignore")
    if S.get("test_df") is not None:
        S["test_df"] = S["test_df"].drop(columns=cols, errors="ignore")
    S["late_drops"] = S.get("late_drops", []) + cols        # remembered if cleaning is run again
    if "x_train" not in S:
        reset_after("split")
        return

    S["drop_cols"] = S["drop_cols"] + cols                  # also removed from new data at prediction time
    for key in ("x_train", "x_test", "xo_train_con", "xo_train_cat", "xo_test_con", "xo_test_cat"):
        if key in S:
            S[key] = S[key].drop(columns=cols, errors="ignore")
    for key in ("continuous_cols", "categorical_cols", "clip_cols", "power_cols"):
        if key in S:
            S[key] = [c for c in S[key] if c not in cols]
    for draft in ("oc", "enc"):
        for c in cols:
            S.get(draft, {}).pop(c, None)

    plan, explored = S.get("enc_plan"), S.get("dropped_cols")
    reset_after("encoding")                 # preprocessing and every model result are now out of date
    audit_clear_from(PAGES[4])
    if plan is not None:                    # rebuild the preprocessing with the same choices
        build_and_fit_preprocessing({
            "onehot": [c for c in plan["onehot"] if c not in cols],
            "ordinal": {c: v for c, v in plan["ordinal"].items() if c not in cols},
            "target": [c for c in plan["target"] if c not in cols]})
        if explored is not None:            # keep the Explore page's choice for columns that still exist
            S["dropped_cols"] = [c for c in explored if c in S["x_train_proc"].columns]


def quick_drop_box(page: str) -> None:
    """Small 'Drop columns' section for the pages that do not have one."""
    if "raw_df" not in S or page in (PAGES[1], PAGES[11], PAGES[12]):
        return
    columns = feature_columns_now()
    with st.expander("🗑 Drop columns"):
        cols = st.multiselect("Columns to drop", columns, key="quick_drop")
        st.caption("Models already trained used these columns, so you will need to run them again.")
        too_many = bool(cols) and len(cols) >= len(columns)
        if too_many:
            st.warning("Keep at least one column.")
        st.button("Drop selected", key="quick_drop_btn", disabled=not cols or too_many,
                  on_click=drop_in_place, args=(cols,))

# =====================================================================================
#  MAIN: sidebar + page router
# =====================================================================================
def main() -> None:
    if "_goto" in S:
        S["nav"] = S.pop("_goto")
    S.setdefault("nav", PAGES[0])
    st.sidebar.title("🥊 Model Brawl")
    page = st.sidebar.radio("Pipeline steps", PAGES, key="nav")
    S["_audit_page"] = page
    progress_slot = st.sidebar.empty()      # filled at the end of the run (see render_progress)
    if st.sidebar.button("↺ Start over"):
        S.clear()
        st.rerun()
    render_chatbot()                       # floating assistant, bottom-right, on every page
    pages = {PAGES[0]: page_data, PAGES[1]: page_columns, PAGES[2]: page_split, PAGES[3]: page_outliers, PAGES[4]: page_encoding,
             PAGES[5]: page_explore, PAGES[6]: page_tournament, PAGES[7]: page_tune, PAGES[8]: page_threshold,
             PAGES[9]: page_final, PAGES[10]: page_changes, PAGES[11]: page_predict, PAGES[12]: page_log}
    render_header()                        # site name + dataset name on every page
    back_bar(page)                         # "← Back" (with optional undo) at the top of every page
    quick_drop_box(page)
    S["_screen_cur"] = []
    S["_cap_on"] = True                    # from here on, everything the page shows is recorded for the assistant
    try:
        pages[page]()
    finally:                               # also runs when a page stops early (st.stop) or jumps to another page
        S["_cap_on"] = False
        S.setdefault("screens", {})[page] = list(S["_screen_cur"])
        render_progress(progress_slot, page)
        scroll_to_top_if_page_changed(page)
     


main()