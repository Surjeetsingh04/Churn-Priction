# 📡 ChurnIQ — Customer Churn Prediction & Retention Intelligence Platform

A full, end-to-end, production-style data science project: an ETL pipeline, a SHAP-explainable
machine learning model, a SQL database layer, customer segmentation, CLV scoring, an automated
weekly alert system, and an interactive Streamlit business intelligence dashboard.

Built for a Telecom Customer Churn dataset (Kaggle-schema compatible).

---

## ✨ Features

| Feature | Status |
|---|---|
| ETL Pipeline (Extract → Transform → Load) | ✅ |
| Missing value treatment & data cleaning | ✅ |
| Feature engineering (12+ engineered features) | ✅ |
| Customer segmentation (KMeans + business personas) | ✅ |
| Churn prediction model (XGBoost, ROC-AUC ≈ 0.84) | ✅ |
| SHAP explainability (global + per-customer) | ✅ |
| SQL database (SQLite / PostgreSQL / MySQL via SQLAlchemy) | ✅ |
| **User accounts — sign up, log in, "Sign in with Google"** | ✅ |
| **Manually add a customer and get an instant prediction + insights** | ✅ |
| **Bulk CSV upload — score hundreds of customers at once** | ✅ |
| **What-If Simulator — drag sliders, see churn risk update live** | ✅ |
| **Interactive gauge charts for churn probability** | ✅ |
| **Fast static snapshot mode — instant, server-free HTML report** | ✅ |
| **Fragment-optimized reruns — sliders only re-render themselves, not the whole app** | ✅ |
| **Custom top bar (refresh + status) in place of the hidden dev toolbar** | ✅ |
| Interactive Streamlit dashboard (9 pages, modern UI) | ✅ |
| Downloadable reports (CSV + Excel) | ✅ |
| **Why is THIS customer predicted to churn?** (per-customer SHAP) | ✅ |
| Automated weekly prediction job (scheduler + cron-ready) | ✅ |
| Customer Lifetime Value (CLV) estimation | ✅ |
| Rule-based retention recommendations | ✅ |
| Email alerts for high-risk customers | ✅ |
| Git-ready project structure | ✅ |

---

## 🗂️ Project Structure

```
ChurnIQ/
├── app.py                      # Streamlit dashboard (main entry point)
├── generate_snapshot.py        # Fast, server-free static HTML report generator
├── train_pipeline.py           # Master pipeline: run this first
├── scheduler.py                # Automated weekly prediction + email alert job
├── requirements.txt
├── .env.example                # Copy to .env and configure (DB / SMTP)
├── sql/
│   └── schema.sql              # Database schema
├── src/
│   ├── data_generator.py       # Synthetic Telco-schema dataset generator
│   ├── etl.py                  # ETL pipeline (extract, clean, load)
│   ├── feature_engineering.py  # Feature creation
│   ├── segmentation.py         # KMeans customer segmentation
│   ├── model.py                # Model training & scoring (XGBoost)
│   ├── explainability.py       # SHAP global + per-customer explanations
│   ├── clv.py                  # Customer Lifetime Value calculation
│   ├── recommendations.py      # Retention recommendation engine
│   ├── email_alerts.py         # SMTP email alert system
│   ├── database.py             # SQLAlchemy database layer
│   ├── auth.py                 # Accounts: signup/login + Google OAuth
│   ├── auth_ui.py              # Login/signup page UI
│   ├── user_data.py            # Per-user local data store
│   ├── single_predict.py       # Scores one manually-entered customer (with/without SHAP)
│   └── batch_predict.py        # Scores a bulk-uploaded CSV of customers
├── data/
│   ├── raw/                    # Raw input CSV
│   ├── processed/              # Cleaned data, predictions, SQLite DB
│   └── users/                  # Per-user accounts + manually added customers
├── models/                     # Trained model + metrics (.pkl, .json)
└── logs/                       # Email alert / pipeline logs
```

---

## 📊 About the Dataset

This project uses the **Telco Customer Churn** schema popularized by the
[Kaggle dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
(21 columns: demographics, account info, services subscribed, charges, and churn label).

> **Note:** Because this environment can't authenticate with Kaggle to download the file directly,
> `src/data_generator.py` generates a **statistically realistic synthetic dataset** with the exact
> same columns and realistic churn-driving relationships (month-to-month contracts, fiber optic
> internet, electronic check payments, and low tenure all increase churn risk — exactly like the
> real data). The overall churn rate (~26-27%) matches the real dataset.
>
> **To use the real Kaggle data instead:** download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from
> Kaggle, rename it to `telco_churn.csv`, and place it in `data/raw/`. Then just run the pipeline —
> everything downstream works identically since the schema matches.

---

## 🚀 Installation & Setup

> ⚠️ **Use a dedicated virtual environment for this project — don't reuse one from another
> project (e.g. a `venv` folder from a different app).** A shared venv accumulates mismatched
> package versions over time, which is the cause of nearly every "it worked before but now it
> crashes" issue people hit with this kind of project (version conflicts between XGBoost/SHAP,
> or between Streamlit/Starlette, are both examples of this). Creating a fresh `venv` per
> project takes 30 seconds and avoids this entire category of bugs.

### 1. Prerequisites
- Python 3.9 or higher
- pip

### 2. Clone / unzip the project
```bash
cd ChurnIQ
```

### 3. Create a virtual environment (recommended)
```bash
python -m venv venv

# Activate it:
# macOS/Linux:
source venv/bin/activate
# Windows:
venv\Scripts\activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. (Optional) Configure environment variables
```bash
cp .env.example .env
# Edit .env to set up PostgreSQL/MySQL or SMTP email alerts
# Skip this step to run everything with sensible local defaults (SQLite, no email)
```

---

## ▶️ How to Run

ChurnIQ has **two ways to view your results**, for two different needs:

| | 🖥️ Full Interactive App | ⚡ Fast Static Snapshot |
|---|---|---|
| **Best for** | Daily use — accounts, adding customers, bulk upload, live what-if simulation | Quickly checking the numbers, or sharing a read-only view with someone |
| **Requires login** | Yes | No |
| **Load time** | A few seconds (Python server + model load) | Instant — plain HTML, opens like any web page |
| **Interactive?** | Yes — forms, sliders, uploads | Read-only charts (still zoomable/hoverable via Plotly) |
| **Run with** | `streamlit run app.py` | `python generate_snapshot.py` |

Both read from the same underlying data, so pick whichever fits what you're doing right now.

### Step 1 — Run the full ML pipeline (required for both modes)
This generates the dataset (if missing), cleans it, engineers features, segments customers,
trains the churn model, computes SHAP explanations, calculates CLV, generates recommendations,
and saves everything to the SQL database.

```bash
python train_pipeline.py
```

Expected output ends with:
```
✅ Pipeline complete!
   Total customers scored: 7043
   High-risk customers: ~1,000+
   Total CLV at risk (Med+High): $XXX,XXX
👉 Next step: run `streamlit run app.py` to launch the dashboard.
```

This takes ~30–60 seconds on a typical laptop.

### Step 2a — Launch the full interactive app
```bash
streamlit run app.py
```
Open the URL shown in your terminal (usually `http://localhost:8501`). Sign up / log in, then use
any of the 9 pages — add customers, run the What-If Simulator, upload a CSV, etc.

**If it feels slow:** the What-If Simulator's sliders are already optimized with `st.fragment` so
dragging them only re-renders that one panel, not the whole app. The rest of the app's slowness is
usually the very first page load (loading the model + building the SHAP explainer, a few seconds,
one-time per session) — every page after that should feel fast. If it's still sluggish on your
machine, see the ⚡ Fast Static Snapshot mode below, or the tips in Troubleshooting.

### Step 2b — Or generate the fast static snapshot instead
```bash
python generate_snapshot.py
```
This writes a single self-contained file, `churniq_snapshot.html`, with the key KPIs and charts —
no Python server, no login, no waiting. Just open it:

```bash
# macOS
open churniq_snapshot.html
# Windows
start churniq_snapshot.html
# Linux
xdg-open churniq_snapshot.html
```

Or serve it (useful if you want to share it over your local network):
```bash
python -m http.server 8000
# then visit http://localhost:8000/churniq_snapshot.html
```

Re-run `python generate_snapshot.py` any time you want the snapshot to reflect the latest scored
data (e.g. after re-running the pipeline or the weekly scheduler).

### Step 3 (optional) — Run the automated weekly prediction job
```bash
# Run once immediately (good for testing, or for use with cron):
python scheduler.py --once

# Or run the built-in always-on scheduler (executes every Monday at 08:00):
python scheduler.py
```

To schedule it for real with cron (Linux/macOS), add to `crontab -e`:
```
0 8 * * 1 cd /path/to/ChurnIQ && /path/to/venv/bin/python scheduler.py --once
```

---

## 🖥️ Dashboard Walkthrough

The Streamlit app has 9 pages (sidebar navigation):

1. **🏠 Executive Overview** — KPIs, risk distribution, churn by contract type, CLV at risk, top SHAP drivers
2. **➕ Add Customer & Predict** — manually enter one customer's details and get an instant prediction, gauge chart, SHAP explanation, and retention recommendation
3. **📤 Bulk Upload & Predict** — upload a CSV of many customers and score them all at once
4. **🎛️ What-If Simulator** — drag sliders and watch churn risk update live, with no save/commit step
5. **🔍 Customer Explorer** — a guided, plain-language walkthrough for looking up any customer's risk
6. **🧩 Segmentation** — KMeans-based customer personas (e.g. "High-Value Loyalists", "New & At-Risk")
7. **📈 Model Performance** — ROC-AUC, F1, confusion matrix, classification report, global SHAP feature importance
8. **💌 Retention Actions** — Prioritized, expandable action list for at-risk customers, sorted by CLV
9. **📥 Reports** — Download filtered CSV, high-risk-only CSV, or a full multi-sheet Excel workbook

All filters (risk segment, contract type, tenure range) in the sidebar apply across every page.

> **Note:** the developer toolbar (Deploy button, Rerun, Clear cache, Record screen) is hidden by
> default via `client.toolbarMode = "minimal"` in `.streamlit/config.toml`, since this is meant to
> be an end-user-facing app rather than a dev preview. If you want those developer options back
> while actively building, change it to `"auto"` or `"developer"` in that file. In its place, a
> small custom top bar shows the current page, when the data was last refreshed, and a manual
> **Refresh** button that clears cached data and reloads — a safer, end-user-appropriate stand-in
> for the dev tools we hid.

---

## ⚡ Performance

Streamlit's execution model re-runs your whole script on every interaction, which is what makes
Streamlit apps *feel* slow compared to a static page — every widget change means "run the file
from top to bottom again." Rather than blindly rewriting the entire app in a different framework
(which would mean rebuilding the login system, all 9 pages, file uploads, and every chart from
scratch, with real risk of breaking things that already work), ChurnIQ applies the concrete fixes
that actually address this:

- **`st.fragment` on the What-If Simulator.** This was the single biggest source of lag — every
  slider drag used to re-run the *entire* app (reload data, rebuild the sidebar, everything).
  It's now scoped to a fragment, so a slider drag only re-renders that one panel.
- **Cached model, explainer, and data loading.** The trained model, SHAP explainer, and processed
  datasets are loaded once via `@st.cache_resource` / `@st.cache_data` / `functools.lru_cache`,
  not re-read from disk on every rerun.
- **A fast path for live predictions.** The What-If Simulator scores a scenario *without* SHAP
  (`with_shap=False`) so it updates instantly as you type/drag; the full SHAP explanation is only
  computed on demand when you click "Explain this scenario."
- **`browser.gatherUsageStats = false`** skips a network call to Streamlit's analytics endpoint on
  startup.
- **A fast static snapshot mode** (`python generate_snapshot.py`) for when you don't need
  interactivity at all — see "How to Run" above. This is a genuinely different, framework-free
  path: a plain HTML file that opens instantly, with zero Python process involved once generated.

In practice: the *first* page load of the full app will still take a few seconds (loading the
model and building the SHAP explainer happens once per session) — that's inherent to a
model-backed interactive app and true of any framework you'd rewrite this in. Every page after
that, and every What-If Simulator slider drag, should now feel fast.

---

## 🔐 Accounts & Authentication

ChurnIQ requires an account before showing the dashboard. The login/signup page is a split-screen
layout — a form on the left, an on-brand illustrated panel on the right previewing what the
dashboard actually does (a mini churn-risk chart mockup), rather than a generic stock graphic.

- **Sign up** with a name, username, email, and password (passwords are hashed with
  PBKDF2 — never stored in plaintext). Right after signing up, you're automatically switched to
  the Log In view with a brief animated welcome banner, and your username and password are
  already filled in — just click **Sign In**, no retyping.
- **Log in** with your username or email + password. A **"Remember me"** checkbox is there for
  familiarity, but it's currently visual only — Streamlit sessions are tied to the browser tab,
  so real persistence across tab closes would need browser cookies as a follow-up enhancement.
- **"Forgot password?"** shows an honest explanation rather than a dead link, since there's no
  reset flow yet — see Troubleshooting below for the manual workaround.
- **Sign in with Google** — a real OAuth 2.0 flow. The button is automatically hidden
  until you configure Google credentials (see below); the rest of the app works fine
  without it.

**Where is user data stored?** In a local JSON file at `data/users/users.json` (accounts)
and a per-user folder at `data/users/<username>/` (their manually added customers). This
is genuine persistent local storage on the machine running the app — it survives restarts
and each user only ever sees their own data. (Note: true browser `localStorage` isn't
reachable from Streamlit's Python backend, so a server-side per-account store like this is
the correct and more durable equivalent — your data doesn't disappear if you clear your
browser cache.)

### Setting up "Sign in with Google"

1. Go to the [Google Cloud Console credentials page](https://console.cloud.google.com/apis/credentials)
2. Create an **OAuth 2.0 Client ID** (application type: **Web application**)
3. Under "Authorized redirect URIs," add the exact URL you run the app on, e.g.
   `http://localhost:8501`
4. Copy your Client ID and Client Secret into `.env`:
   ```
   CHURNIQ_GOOGLE_CLIENT_ID=your_client_id.apps.googleusercontent.com
   CHURNIQ_GOOGLE_CLIENT_SECRET=your_client_secret
   CHURNIQ_GOOGLE_REDIRECT_URI=http://localhost:8501
   ```
5. Restart the app — the "Sign in with Google" button will now appear on the login page.

---

## ➕ Adding a Customer & Getting an Instant Prediction

The **"Add Customer & Predict"** page lets you type in one customer's details (contract,
services, charges, tenure, etc.) and immediately get:

- Their churn probability and risk segment
- A live SHAP chart explaining exactly why the model thinks they're at risk
- An estimated Customer Lifetime Value
- A concrete retention recommendation

Every customer you add is saved to **your account only** and automatically flows into the
rest of the dashboard — the Executive Overview totals, the Segmentation view, and the
Customer Explorer all update to include your added customers (you can toggle this in the
sidebar filter at any time, or clear your added customers from that page).

---

## 🎛️ What-If Simulator

Drag sliders — contract type, tenure, internet service, monthly charges, payment method — and
watch a live gauge chart update the churn probability instantly, no button click required. You
can start from a blank scenario or load an existing customer as a baseline and see exactly how
much risk changes as you tweak one thing at a time. Click "Explain this scenario" any time to get
the full SHAP breakdown for the exact combination you've built. Nothing here is saved — it's a
pure sandbox for testing "what would happen if..." questions.

## 📤 Bulk Upload & Predict

Already have a spreadsheet of customers? Upload a CSV (a starter template is one click away) and
ChurnIQ scores every row at once — churn probability, risk segment, CLV, and a retention
recommendation for each — with summary charts and a downloadable results file. You can also save
the whole batch to your account so it flows into the rest of the dashboard alongside everything
else.

## 🗃️ Switching to PostgreSQL / MySQL

By default, ChurnIQ uses a local SQLite file (`data/processed/churniq.db`) — zero configuration
needed. To use a real database server instead:

1. Install the relevant driver:
   ```bash
   pip install psycopg2-binary   # for PostgreSQL
   # or
   pip install pymysql           # for MySQL
   ```

2. Set `CHURNIQ_DB_URL` in your `.env` file:
   ```
   # PostgreSQL
   CHURNIQ_DB_URL=postgresql+psycopg2://user:password@localhost:5432/churniq

   # MySQL
   CHURNIQ_DB_URL=mysql+pymysql://user:password@localhost:3306/churniq
   ```

3. Re-run `python train_pipeline.py` — it will create tables and write data to your real database.

---

## 📧 Setting Up Email Alerts

By default, alerts are written to `logs/email_alerts.log` instead of being sent (so the project
runs out of the box with no email server). To send real emails:

1. In `.env`, set:
   ```
   CHURNIQ_SMTP_HOST=smtp.gmail.com
   CHURNIQ_SMTP_PORT=587
   CHURNIQ_SMTP_USER=your_email@gmail.com
   CHURNIQ_SMTP_PASSWORD=your_app_password
   CHURNIQ_ALERT_RECIPIENTS=manager@company.com,team@company.com
   ```
   (For Gmail, use an [App Password](https://support.google.com/accounts/answer/185833), not your
   regular password.)

2. Run `python scheduler.py --once` — you'll receive a summary email listing newly flagged
   high-risk customers, their CLV, and the recommended action for each.

---

## 🧠 How the Model Works

- **Algorithm:** XGBoost gradient-boosted trees (falls back to scikit-learn's
  `GradientBoostingClassifier` automatically if XGBoost isn't installed)
- **Target:** Binary churn flag (Yes/No)
- **Key engineered features:** tenure groups, add-on service count, contract risk score, payment
  risk score, charge-to-tenure ratio, new-customer flag
- **Explainability:** SHAP `TreeExplainer` computes both global feature importance and
  per-customer contribution breakdowns, so every prediction is fully auditable — no black box
- **Typical performance:** ROC-AUC ≈ 0.84, which is realistic and strong for this type of churn
  problem (a "too perfect" 0.99 AUC usually signals data leakage — this model is intentionally
  validated to avoid that)

---

## 💡 Customer Lifetime Value (CLV) Methodology

```
Expected Remaining Months = 1 / monthly_churn_hazard   (capped at 60 months)
CLV Estimate              = Monthly Charges × Expected Remaining Months
```

This is a standard, explainable "simplified survival" CLV approximation — easy to defend to
stakeholders, unlike opaque deep-learning LTV models.

---

## 🔧 Troubleshooting

| Issue | Fix |
|---|---|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` inside your activated virtual environment |
| `ValueError: could not convert string to float: '[...]'` during SHAP step | This is a known XGBoost/SHAP version-mismatch issue — usually caused by reusing a virtual environment from a different project. ChurnIQ **automatically detects and works around this** by falling back to XGBoost's native SHAP computation, so the pipeline will still complete successfully (you'll see a warning printed, not a crash). If you still hit a hard crash, create a **fresh, dedicated virtual environment** for this project (see Installation step 3) instead of reusing one from another project — mixed package versions are the root cause |
| `ImportError: cannot import name 'DEFAULT_EXCLUDED_CONTENT_TYPES' from 'starlette.middleware.gzip'` when running `streamlit run app.py` | Streamlit's own internal web server depends on a recent `starlette` version; a shared/reused venv can have an older, incompatible one already installed. Fix with `pip install --upgrade streamlit starlette`, or better, use a fresh dedicated virtual environment (see below) |
| Dashboard shows "No predictions found" | Run `python train_pipeline.py` first |
| Forgot your password | There's no reset flow yet — delete your entry from `data/users/users.json` and sign up again (or ask an admin to do this for you in a real deployment) |
| "Sign in with Google" button doesn't appear | You haven't configured `CHURNIQ_GOOGLE_CLIENT_ID` / `CHURNIQ_GOOGLE_CLIENT_SECRET` in `.env` yet — see "Accounts & Authentication" above. The app works fully without it |
| Google Sign-In redirects but shows an error | Double-check that the "Authorized redirect URI" in Google Cloud Console *exactly* matches `CHURNIQ_GOOGLE_REDIRECT_URI` in `.env`, including `http://` vs `https://` and the port number |
| XGBoost fails to install | The project automatically falls back to scikit-learn's GradientBoostingClassifier — no action needed |
| SHAP explanation is slow | This is normal for tree-based SHAP on first load; subsequent customers in the same session are fast (model is cached) |
| Want to reset everything | Delete `data/raw/telco_churn.csv`, everything in `data/processed/`, and everything in `models/`, then re-run `python train_pipeline.py` |

---

## 🛠️ Tech Stack

Python · Pandas · NumPy · Scikit-learn · XGBoost · SHAP · SQLAlchemy (SQLite/PostgreSQL/MySQL) ·
Streamlit · Plotly · Git

---

## 📝 License

This project is provided for educational and portfolio purposes. Feel free to use, modify, and
extend it for your own learning, coursework, or job-application portfolio.

---

## 👤 Author Notes

This project was built as a complete, recruiter-ready portfolio piece demonstrating:
- End-to-end data engineering (ETL + SQL)
- Applied machine learning with proper validation
- Explainable AI (SHAP)
- Business intelligence dashboarding
- Production concerns (scheduling, alerting, config management)

Feel free to push this to GitHub, add screenshots of the dashboard to the README, and link it
from your resume/portfolio site.
