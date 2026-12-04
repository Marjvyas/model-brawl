<div align="center">

# 🥊 Model Brawl

### Throw your dataset into the ring and let the models fight.

**A no-code, leakage-proof AutoML workbench that shows you _every_ change it makes to your data.**<br>
Upload a CSV → clean, engineer and encode it interactively → watch 10–13 models compete → get an honest verdict.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-supported-189ABF)
![LightGBM](https://img.shields.io/badge/LightGBM-supported-9ACD32)
![License](https://img.shields.io/badge/License-MIT-green)

[Why it's different](#-what-makes-it-different) · [Features](#-features-in-detail) · [How it works](#-how-it-works) · [Engineering highlights](#-engineering-highlights) · [Quick start](#-quick-start) · [Try it in 3 minutes](#-try-it-in-3-minutes)

</div>

---

## 🎯 The 30-second pitch

Most AutoML tools are black boxes: upload a file, get a score, no idea what happened in between.
**Model Brawl is the opposite.** It is a guided, 10-step workbench where _you_ make the decisions
(and see their effect instantly) while the engine handles the hard, easy-to-get-wrong parts:
preventing data leakage, scoring models fairly, handling imbalanced classes and choosing decision thresholds.

|                                 |                                                                                                                 |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| 🧭 **Guided workflow**          | 10 interactive steps from raw CSV to a verdict on unseen data, with a progress tracker                          |
| 🤖 **Model tournament**         | 13 regression / 10 classification models (+2 imbalance-aware ensembles) ranked by cross-validation              |
| 🛡️ **Leakage-proof by design**  | Every preprocessing step is re-fitted inside each CV fold, so the test set is never peeked at                   |
| 📝 **Full transparency**        | A plain-language **audit trail** of every row and column the pipeline touched, with the removed rows themselves |
| ↩️ **Safe to explore**          | A Back button on every step that can **undo** that step's work                                                  |
| 💬 **Context-aware AI copilot** | A floating chatbot that can _see_ the page you're on, your data changes and your results                        |

---

## ✨ What makes it different

1. **Glass-box, not black-box.** Every automatic decision (dropped column, removed row, imputed gap, encoded feature) is logged with _what, why, and how many_, in a dedicated **Data changes** page you can export.
2. **Leakage-proof by construction.** Outlier clipping, Yeo-Johnson, encoders, scalers, imputers, samplers and column drops all live _inside_ one pipeline that is cloned and re-fitted on every fold.
3. **Honest evaluation.** Models are compared on training data only; the hidden test set is used **once**, in the final exam, against a naive baseline, ending in a plain-English verdict.
4. **Built for imbalanced data.** Two-class problems are ranked by **PR-AUC** (not misleading accuracy); six imbalance techniques are one click away; a **Threshold Lab** lets you pick the operating point, for example "at least 90 % recall".
5. **A copilot that actually knows your session.** The assistant receives the on-screen content of every page you opened, the change log and the pipeline state, so its answers are about _your_ data, not generic advice.
6. **Designed for non-programmers, built like software.** Clean separation between the UI layer and a reusable, decorated engine, with a built-in call log.

---

## 🖼️ Screenshots

> _Add your screenshots to `docs/screenshots/` and uncomment this block (see the table below for suggested shots)._

|                                                                                                   |                                                                                 |
| ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| ![Dashboard](docs/screenshots/01-header-progress.png) <br> **Guided workflow + progress tracker** | ![Outliers](docs/screenshots/02-outliers.png) <br> **Outlier & skew studio**    |
| ![Encoding](docs/screenshots/03-encoding-drag-drop.png) <br> **Drag-and-drop ordinal encoding**   | ![Tournament](docs/screenshots/04-tournament.png) <br> **Model tournament**     |
| ![Threshold](docs/screenshots/05-threshold-lab.png) <br> **Threshold lab**                        | ![Audit](docs/screenshots/06-data-changes.png) <br> **Data-change audit trail** |
| ![Chatbot](docs/screenshots/07-chatbot.png) <br> **Context-aware AI copilot**                     | ![Final](docs/screenshots/08-final-exam.png) <br> **Final exam & verdict**      |

---

## 🧭 How it works

```mermaid
flowchart LR
    A["📂 1 · Upload CSV"] --> B["✂️ 2 · Edit columns"]
    B --> C["🧹 3 · Clean + split"]
    C --> D["📉 4 · Outliers + skew"]
    D --> E["🔤 5 · Encode"]
    E --> F["🔍 6 · Explore"]
    F --> G["🏁 7 · Tournament"]
    G --> H["🎛️ 8 · Tune"]
    H --> I["🎚️ 9 · Threshold"]
    I --> J["🎓 10 · Final exam"]
    J --> K["💾 Export model + predict new data"]
```

```mermaid
flowchart TB
    subgraph UI["🖥️ Streamlit front-end (app.py)"]
        W["Wizard pages + Back/Undo"]
        S[("Session state<br/>stage-aware invalidation")]
        AU["Audit trail"]
        CB["AI copilot"]
        W --- S
        W --- AU
        W --- CB
    end
    subgraph EN["⚙️ AutoML engine (automl_pipeline.py)"]
        CL["Cleaning rules"] --> PP["Preprocessing pipeline"] --> TM["Cross-validated tournament"] --> FE["Final exam"]
    end
    UI -->|"calls (reuses the engine's functions)"| EN
    EN -->|"call log + results"| UI
    CB -->|"page content + state"| LLM["Any chat model<br/>(OpenAI-compatible or Anthropic)"]
```

The UI **imports and calls** the engine, so improving a function in `automl_pipeline.py` improves the website automatically.
Only the parts that used terminal `input()` prompts were rebuilt as widgets.

---

## 🔬 Features in detail

<details>
<summary><b>📂 1 · Data intake</b></summary>

- Upload a training CSV and, optionally, a **separate test CSV**, with or without the target column (without it, the app _predicts_ the test file instead of scoring it).
- Instant profile: rows, columns, size, missing-cell %, duplicate rows, per-column dtype/nulls/uniques, missing-value chart and target distribution.
- Choose any column as the target (default: last).
</details>

<details>
<summary><b>✂️ 2 · Column editor with a replayable "recipe"</b></summary>

- **Split** a text column at any delimiter into several columns (live preview, keep/drop the original).
- **Convert** text to float / integer / boolean with a before/after null count.
- **Drop** columns; **create new features** from formulas (e.g. `area_sqft / bedrooms`).
- Every edit is stored as a _recipe_ that is replayed identically on the test file and on any future data, with undo / reset.
- **Execution mode:** _Standard_ (5-fold under 10 k rows, 3-fold up to 50 k, single split above) or _Exhaustive_ (always 5-fold).
</details>

<details>
<summary><b>🧹 3 · Task detection, automatic cleaning, split</b></summary>

- Detects **regression vs classification** from the target (asks only when a numeric target looks categorical).
- Rare-class handling (auto-drop under 3 rows; you decide for under 30).
- Auto-cleaning: rows without a target, row-number columns, columns >40 % missing, duplicate columns, rows >30 % empty, rows with any gap when they are <5 % of the data, date/time → numeric parts, constant columns, duplicate rows.
- Stratified 80/20 split (or your own test file) and class-label encoding learned on training data only.
</details>

<details>
<summary><b>📉 4 · Outlier & skew studio</b></summary>

- Per continuous column: histogram + box plot with the 1 %/99 % bounds, skew value, and a live **before/after** preview.
- Remove impossible values with a rule such as `<0, >100`; **clip** or **remove** outliers; optional **Yeo-Johnson** to reduce skew.
- Clipping and Yeo-Johnson are _recorded_ and fitted later inside each CV fold, so no leakage.
</details>

<details>
<summary><b>🔤 5 · Encoding with guidance</b></summary>

- Per categorical column: **One-hot (N-1)**, **Ordinal** or **Target encoding** (regression / 2-class only), each with a plain-language explanation and a suggested choice.
- **Drag-and-drop ordering** for ordinal values (smart starting order for scales like low/medium/high), plus an "average target per value" chart to help you decide.
- One-hot preview shows exactly which columns will be created and how many rare categories get merged.
- Builds the full preprocessing pipeline and displays it as an interactive scikit-learn diagram.
</details>

<details>
<summary><b>🔍 6 · Explore the processed data</b></summary>

- Mutual-information importance (catches non-linear signal), correlation with the target, an interactive heat map, and auto-flagged highly-correlated pairs.
- Delete features and watch every chart update instantly.
</details>

<details>
<summary><b>🏁 7 · The model tournament</b></summary>

- **Regression (13):** OLS, Ridge, Lasso, Elastic Net, Polynomial(2)+Ridge, Decision Tree, Random Forest, Gradient Boosting, MLP, XGBoost, Extra Trees, HistGradientBoosting, LightGBM. Models learn on a Yeo-Johnson target but are scored on the **original scale**.
- **Classification (10 + 2):** Logistic Regression (C tuned by CV), Naive Bayes, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM, MLP, plus Balanced Random Forest and Easy Ensemble.
- Ranked by **R²** (regression), **PR-AUC of the minority class** (2-class) or **macro-F1** (multi-class). Small tables (<300 rows) use _repeated_ CV to steady the score.
- **Imbalance toolkit:** threshold shifting, undersampling, oversampling, SMOTE, ensembles, cost-sensitive learning, all applied inside each fold.
- Live progress bar, per-model timing, leaderboard chart with error bars, combined precision-recall curves, and failed models reported (never silently dropped).
</details>

<details>
<summary><b>🎛️ 8 · Tuning</b></summary>

- Automatic **randomized search** and/or **hand-typed** hyperparameters (validated inputs), scored by CV on training data only.
- A history chart shows every attempt and which one became the new best.
</details>

<details>
<summary><b>🎚️ 9 · Threshold lab (two-class problems)</b></summary>

- Out-of-fold predictions on the training set → hover-able PR curve and precision/recall/F1-vs-threshold plot.
- Pick the threshold by **0.5, best F1, guaranteed minimum precision, guaranteed minimum recall**, or a slider, with live false-alarm / missed-positive counts.
</details>

<details>
<summary><b>🎓 10 · Final exam & export</b></summary>

- Trained on all training rows, judged **once** on the hidden test rows.
- Classification: accuracy, balanced accuracy, macro-F1, ROC-AUC, PR-AUC, MCC, Cohen's κ, log loss, per-class report, three confusion matrices, ROC/PR curves. Regression: R², RMSE, MAE, MAPE, predicted-vs-actual and residual diagnostics.
- Compared against a **naive baseline** and the tournament score, ending in a **verdict** (SUCCESS / MODEST / WARNING).
- **Permutation importance** on raw columns; downloadable `model.joblib`; a **Predict new data** page that replays your edits on fresh CSVs.
</details>

<details>
<summary><b>📝 Data-change audit trail</b> &nbsp;·&nbsp; <b>↩️ Back & Undo</b> &nbsp;·&nbsp; <b>🧾 Call log</b></summary>

- **Data changes page:** every step in plain language with rows/columns before → after, the reason, and the removed rows (downloadable report).
- **Back button on every step:** go back and choose _Undo this step_ (clears that step, later steps and their log entries) or _Keep my changes_. The sidebar tracker updates accordingly.
- **Call log:** every engine function that ran, nested by caller, with timings and a "slowest steps" chart.
</details>

<details>
<summary><b>💬 Context-aware AI copilot</b></summary>

- A floating button (bottom-right) stays on every page for the whole session.
- It is given: the **current page's on-screen content and your selections**, the last view of **every page you opened**, the **data-change log**, the pipeline state (choices, leaderboard, metrics) and the recent call log.
- Works with **any OpenAI-compatible service** (OpenAI, gateways like OmniRoute, Groq, Ollama…) or Anthropic; lists available chat models for you; streams answers.
- **Privacy switch:** untick "Share sample rows" to send only names, counts and results. It is read-only: it cannot change your data.
</details>

---

## 🛠️ Engineering highlights

| Problem                                          | How Model Brawl solves it                                                                                                                                                            |
| ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Data leakage** from preprocessing before CV    | One `imblearn` pipeline holds encoders, clipping, Yeo-Johnson, scaling, imputation, samplers and column drops; it is cloned and re-fitted per fold. Samplers run only while fitting. |
| **Unfair model comparison**                      | Same folds and pipeline for every model; target-transformed regressors still scored on the original scale; failures are reported, not hidden.                                        |
| **Misleading metrics on imbalanced data**        | Rank by PR-AUC, report ROC-AUC alongside, and choose a decision threshold from _out-of-fold_ training predictions.                                                                   |
| **Train/test mismatch after manual edits**       | User edits are stored as a recipe and replayed in a fixed order on test data and new files.                                                                                          |
| **Unstable scores on tiny datasets**             | Repeated (stratified) CV when there are fewer than 300 rows; folds capped by the smallest class.                                                                                     |
| **"What did the tool do to my data?"**           | Engine functions are wrapped to emit audit entries (rows before/after, reasons, removed-row samples) without changing their logic.                                                   |
| **Stale results after changing an earlier step** | A stage map clears exactly the downstream outputs and drafts when a step is redone or undone.                                                                                        |
| **An AI helper that isn't generic**              | The app records what every page renders and feeds that, plus the audit trail and state, to the model on each question.                                                               |
| **Reusability**                                  | UI and engine are separate modules; the engine's functions carry a `@log_pipeline_step` decorator that powers the call log.                                                          |

---

## 🧰 Tech stack

| Layer        | Tools                                                                   |
| ------------ | ----------------------------------------------------------------------- |
| UI           | Streamlit, Plotly, streamlit-sortables (drag-and-drop)                  |
| ML           | scikit-learn, imbalanced-learn, XGBoost, LightGBM, SciPy                |
| Data         | pandas, NumPy                                                           |
| Persistence  | joblib (model bundle with the edit recipe, label encoder and threshold) |
| AI assistant | OpenAI-compatible API or Anthropic SDK (configurable)                   |

---

## 📁 Project structure

```text
model-brawl/
├── app.py                     # Streamlit front-end: pages, plots, audit trail, back/undo, AI copilot
├── automl_pipeline.py         # The AutoML engine (cleaning, preprocessing, tournament, tuning, thresholds)
├── requirements.txt
├── sample_data/
│   ├── customer_churn.csv     # demo classification data (imbalanced, deliberately messy)
│   ├── house_prices.csv       # demo regression data
│   └── make_sample_data.py    # regenerates both files
├── docs/screenshots/          # images used in this README
├── .streamlit/
│   ├── config.toml
│   └── secrets.toml.example   # template for the AI assistant settings
├── LICENSE
└── README.md
```

---

## 🚀 Quick start

```bash
# 1. Clone
git clone https://github.com/Marjvyas/model-brawl.git
cd model-brawl

# 2. Create an environment (Python 3.10+ recommended)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install
pip install -r requirements.txt

# 4. Run
streamlit run app.py
```

### 💬 Enable the AI copilot (optional)

The app works fully without it. To turn it on, copy the template and fill it in:

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml     # Windows: copy ...
```

```toml
AUTOML_CHAT_API_KEY  = "your-key"
AUTOML_CHAT_PROVIDER = "openai"                      # or "anthropic"
AUTOML_CHAT_BASE_URL = "http://localhost:20128/v1"   # only for gateways such as OmniRoute
AUTOML_CHAT_MODEL    = ""                            # empty = pick a chat model inside the panel
```

`secrets.toml` is git-ignored, so your key is never committed. Environment variables with the same names also work.

---

## ⏱️ Try it in 3 minutes

Two demo datasets are included in [`sample_data/`](sample_data).

**Classification: `customer_churn.csv`** (about 6 % of customers churn, so it is imbalanced and a bit messy on purpose)

1. **Data:** upload it; the target `churned` is the last column.
2. **Columns:** split `device_code` at `-` into platform and year pieces.
3. **Outliers:** for `tenure_months` enter the rule `<0` to remove impossible values; clip `monthly_usage_hours`.
4. **Encoding:** order `plan` as Basic < Standard < Premium by dragging; one-hot `region`.
5. **Tournament:** keep the suggested imbalance technique, then compare models by PR-AUC.
6. **Threshold:** choose "guarantee at least 80 % recall" and read the precision you pay for it.
7. Open **Data changes** to see everything that was done, then ask the copilot _"Why was this model chosen?"_

**Regression: `house_prices.csv`**: try a formula such as `area_sqft / bedrooms` on the Columns page, then check the new feature's bar on the Explore page.

---

## ⚠️ Notes & limitations

- Built for **single-user / local use**: the call log is shared by everyone connected to one running instance.
- The AI copilot sends page content to the chat service you configure. Use the **privacy switch** (or leave it unconfigured) for sensitive data.
- Only open `.joblib` model files that you created yourself; they can execute code when loaded.
- Tabular CSV data only (no time-series-specific validation yet).

## 🗺️ Roadmap

- [ ] SHAP-based per-prediction explanations
- [ ] Time-series aware splitting
- [ ] Automated tests and CI
- [ ] Docker image and one-click cloud deploy
- [ ] Exportable HTML/PDF "model card" report

---

## 👤 Author

**\Marj Vyas** · [LinkedIn](https://www.linkedin.com/in/marj-vyas-13809031a/) · [GitHub](https://github.com/Marjvyas) · vyasmarj@gmail.com

If this project helped or inspired you, a ⭐ on the repo is much appreciated.
