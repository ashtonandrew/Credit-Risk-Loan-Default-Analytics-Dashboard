# Credit Risk & Loan Default Analytics Dashboard
## Portfolio Project Blueprint for Bank Internship Applications

**Version:** 1.0
**Target Timeline:** 2–4 weeks part-time
**Author:** [Your Name]
**Last Updated:** January 2026

---

# 1. PROJECT ONE-PAGER (The "Pitch")

## Title
**Credit Risk Analytics Dashboard: Predicting Loan Defaults with Machine Learning**

## Problem Statement
Consumer lending institutions face significant financial losses from loan defaults. Without predictive analytics, credit decisions rely heavily on static credit scores, missing nuanced risk signals in applicant profiles. This project builds an end-to-end credit risk analytics solution that:
1. Identifies key drivers of loan default
2. Predicts default probability for new loan applications
3. Enables risk-based portfolio segmentation for stakeholder decision-making

## Stakeholder
**Primary:** Credit Risk Manager / Portfolio Analytics Team
**Secondary:** Loan Underwriting, Collections Strategy, Executive Leadership

## Why It Matters
- **Financial Impact:** Charge-offs directly reduce profitability; a 1% reduction in default rate on a $1B portfolio = $10M saved annually
- **Regulatory Relevance:** Banks must demonstrate sound credit risk management (Basel III/IV, OSFI guidelines in Canada)
- **Business Decision Support:** Enables data-driven credit policy adjustments, pricing optimization, and collections prioritization

## Success Criteria
| Criterion | Target |
|-----------|--------|
| Model AUC-ROC | ≥ 0.70 (baseline), ≥ 0.75 (improved) |
| Dashboard Load Time | < 5 seconds |
| Coverage | At least 100K loans analyzed |
| Explainability | Top 10 features documented with business interpretation |
| Portfolio Ready | GitHub repo with README, screenshots, working demo |

## Key Questions the Dashboard Answers (5–8)

1. **What is the overall default rate, and how does it vary by loan grade (A–G)?**
2. **Which loan purposes carry the highest risk of charge-off?**
3. **How do debt-to-income (DTI) ratio and FICO score interact to predict default?**
4. **What is the expected loss rate by vintage (origination cohort)?**
5. **Which states or regions show elevated default concentrations?**
6. **How does loan term (36 vs 60 months) affect default probability?**
7. **What is the risk-adjusted yield by grade segment?** (Interest rate minus expected loss)
8. **If we tightened underwriting criteria (e.g., min FICO +20), what volume and risk trade-off would we see?**

## The 60-Second Recruiter Demo

> "I built an end-to-end credit risk analytics pipeline using 500K+ LendingClub loans. I performed ETL in Python, stored clean data in SQLite, engineered 15+ risk features, and trained an XGBoost classifier achieving 0.76 AUC-ROC. The interactive dashboard lets users segment by grade, purpose, and region—plus a what-if tool to simulate underwriting policy changes. The model's top predictors align with industry expectations: FICO score, DTI, and revolving utilization."

---

# 2. END-TO-END ARCHITECTURE

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           CREDIT RISK ANALYTICS PIPELINE                     │
└─────────────────────────────────────────────────────────────────────────────┘

┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  INGEST  │───▶│  CLEAN   │───▶│ FEATURE  │───▶│  MODEL   │───▶│DASHBOARD │
│          │    │          │    │   ENG    │    │          │    │          │
│ Kaggle   │    │ Python   │    │ Python   │    │ Scikit   │    │Streamlit │
│ CSV      │    │ Pandas   │    │ Pandas   │    │ XGBoost  │    │ Plotly   │
│ (~2.2M)  │    │          │    │          │    │          │    │          │
└──────────┘    └──────────┘    └──────────┘    └──────────┘    └──────────┘
                     │               │               │
                     ▼               ▼               ▼
              ┌──────────┐    ┌──────────┐    ┌──────────┐
              │  SQLite  │    │  SQLite  │    │  Pickle/ │
              │   raw    │    │ features │    │  Joblib  │
              └──────────┘    └──────────┘    └──────────┘
```

## Tooling Decisions

| Component | Recommended | Alternative | Rationale |
|-----------|-------------|-------------|-----------|
| **Database** | SQLite | PostgreSQL | SQLite is zero-config, portable, sufficient for 500K rows. Use Postgres only if deploying to cloud. |
| **ETL** | Python + Pandas | PySpark | Pandas handles 500K rows easily. PySpark is overkill unless you showcase Big Data skills. |
| **Modeling** | Scikit-learn + XGBoost | LightGBM | XGBoost is industry standard, well-documented, and interviewers recognize it. |
| **Dashboard** | Streamlit | Tableau/Power BI | Streamlit is free, Python-native, deployable to Streamlit Cloud, and demonstrates coding ability. |
| **Visualization** | Plotly | Matplotlib/Altair | Plotly offers interactivity out-of-the-box, works seamlessly with Streamlit. |
| **Version Control** | Git + GitHub | GitLab | GitHub is standard for portfolios; enables GitHub Pages for docs. |

**Assumption:** You have Python 3.9+ and can install packages via pip. SQLite is built into Python.

## Repository Structure

```
Credit-Risk-Loan-Default-Analytics-Dashboard/
│
├── README.md                    # Project overview, setup, demo link
├── PROJECT_BLUEPRINT.md         # This document
├── requirements.txt             # Python dependencies
├── .gitignore                   # Ignore data/, models/, .env
│
├── data/
│   ├── raw/                     # Original CSV (gitignored, too large)
│   │   └── .gitkeep
│   ├── processed/               # Cleaned CSVs or parquet
│   │   └── loans_cleaned.parquet
│   ├── loans.db                 # SQLite database
│   └── data_dictionary.md       # Field definitions
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_model_evaluation.ipynb
│
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py        # Load and sample raw data
│   ├── data_cleaning.py         # Handle missing values, types
│   ├── feature_engineering.py   # Create derived features
│   ├── database.py              # SQLite read/write utilities
│   ├── modeling.py              # Train, evaluate, save models
│   └── utils.py                 # Helper functions
│
├── models/
│   ├── baseline_logreg.joblib
│   ├── xgboost_model.joblib
│   └── model_metadata.json      # Metrics, feature list, timestamp
│
├── dashboard/
│   ├── app.py                   # Streamlit main app
│   ├── pages/
│   │   ├── 1_Executive_Summary.py
│   │   └── 2_Analyst_Deep_Dive.py
│   └── components/
│       ├── kpi_cards.py
│       ├── charts.py
│       └── whatif.py
│
├── tests/
│   ├── test_data_cleaning.py
│   └── test_feature_engineering.py
│
├── assets/
│   ├── screenshots/             # For README and portfolio
│   └── demo_video.mp4           # Optional: 2-min walkthrough
│
└── docs/
    └── model_card.md            # Model documentation for governance
```

---

# 3. PHASE PLAN (2–4 Week Roadmap)

## Overview Timeline

| Phase | Duration | Focus |
|-------|----------|-------|
| A | Days 1–3 | Data Prep + ETL |
| B | Days 4–6 | EDA + Storytelling |
| C | Days 7–10 | Modeling |
| D | Days 11–14 | Dashboard Build |
| E | Days 15–16 | Packaging + Portfolio |

---

## Phase A: Data Prep + ETL (Days 1–3)

### Goal
Download, sample, clean, and store LendingClub data in SQLite with documented transformations.

### Tasks Checklist

- [ ] Download LendingClub dataset from Kaggle (~2.2M rows)
  - Source: `https://www.kaggle.com/datasets/wordsforthewise/lending-club`
- [ ] Implement sampling strategy (see below)
- [ ] Load sample into Pandas DataFrame
- [ ] Perform initial data profiling (dtypes, null counts, cardinality)
- [ ] Define target variable (`loan_status` → binary `is_default`)
- [ ] Filter to terminal loan statuses only (exclude "Current")
- [ ] Handle missing values per strategy (Section 4)
- [ ] Convert date columns to datetime
- [ ] Standardize column names (lowercase, underscores)
- [ ] Write cleaned data to SQLite database
- [ ] Create `data_dictionary.md`

### Sampling Strategy (Laptop-Friendly)

```python
# Recommended: Stratified sample of 500K loans
# Preserves class balance and temporal distribution

import pandas as pd

# Load in chunks to avoid memory issues
chunks = pd.read_csv('lending_club_loans.csv', chunksize=100000)
df = pd.concat([chunk for chunk in chunks])

# Filter to terminal statuses
terminal_statuses = ['Fully Paid', 'Charged Off', 'Default']
df = df[df['loan_status'].isin(terminal_statuses)]

# Stratified sample
from sklearn.model_selection import train_test_split
df_sample, _ = train_test_split(
    df,
    train_size=500000,
    stratify=df['loan_status'],
    random_state=42
)
```

**Columns to Keep (Core 40):**
```
id, loan_amnt, term, int_rate, installment, grade, sub_grade,
emp_title, emp_length, home_ownership, annual_inc, verification_status,
issue_d, loan_status, purpose, addr_state, dti, delinq_2yrs,
earliest_cr_line, fico_range_low, fico_range_high, inq_last_6mths,
open_acc, pub_rec, revol_bal, revol_util, total_acc, initial_list_status,
application_type, mort_acc, pub_rec_bankruptcies,
total_pymnt, total_rec_prncp, total_rec_int, recoveries,
last_pymnt_d, last_pymnt_amnt, last_fico_range_high, last_fico_range_low
```

### Deliverables
1. `src/data_ingestion.py` – Sampling and loading script
2. `src/data_cleaning.py` – Cleaning transformations
3. `data/loans.db` – SQLite database with `loans_clean` table
4. `data/data_dictionary.md` – Field definitions

### Definition of Done
- [ ] SQLite database contains 400K–500K rows
- [ ] Zero rows with "Current" loan status
- [ ] All date columns parsed correctly
- [ ] Null percentages documented
- [ ] Script runs end-to-end without errors

---

## Phase B: EDA + Storytelling (Days 4–6)

### Goal
Generate insights about default drivers through visualizations; document 5–8 key findings.

### Tasks Checklist

- [ ] Create `01_data_exploration.ipynb`
- [ ] Compute and visualize:
  - [ ] Default rate by grade (A–G)
  - [ ] Default rate by loan purpose
  - [ ] FICO distribution: defaulters vs non-defaulters
  - [ ] DTI distribution by outcome
  - [ ] Correlation heatmap (numeric features)
  - [ ] Default rate by state (choropleth map)
  - [ ] Time series: default rate by issue year/quarter
  - [ ] Bivariate: FICO vs DTI colored by default
- [ ] Write 1-paragraph interpretation for each visual
- [ ] Identify top 5 features correlated with default
- [ ] Check for data leakage (post-origination fields)
- [ ] Export key charts as PNGs for README

### Key EDA Questions

| Question | Expected Visual |
|----------|-----------------|
| Does default rate increase as grade worsens (A→G)? | Bar chart |
| Is there a FICO threshold below which defaults spike? | Histogram with vertical line |
| Do 60-month loans default more than 36-month? | Stacked bar |
| Which purposes are riskiest? | Horizontal bar, sorted |
| Are there regional hotspots? | US choropleth |

### Deliverables
1. `notebooks/01_data_exploration.ipynb` – Fully annotated
2. `assets/screenshots/` – 5+ key visualizations
3. Summary table of findings (copy into README)

### Definition of Done
- [ ] Notebook runs top-to-bottom without errors
- [ ] 8+ visualizations with interpretations
- [ ] Leakage check documented
- [ ] Key insight bullets written

---

## Phase C: Modeling (Days 7–10)

### Goal
Train baseline and improved classifiers; evaluate with credit-risk-appropriate metrics.

### Tasks Checklist

- [ ] Create `02_feature_engineering.ipynb`
- [ ] Engineer 15+ features (see Section 4)
- [ ] Create train/test split (time-based if dates exist; else stratified 80/20)
- [ ] Handle class imbalance (document method chosen)
- [ ] Train baseline: Logistic Regression
- [ ] Evaluate baseline: AUC-ROC, PR-AUC, classification report
- [ ] Train improved: XGBoost with hyperparameter tuning
- [ ] Evaluate improved model
- [ ] Generate feature importance plot
- [ ] Create SHAP summary plot (global explanations)
- [ ] Select operating threshold based on business trade-off
- [ ] Save models to `models/` folder
- [ ] Write `model_metadata.json`

### Model Comparison Table (Fill During Build)

| Metric | Logistic Regression | XGBoost |
|--------|---------------------|---------|
| AUC-ROC | ___ | ___ |
| PR-AUC | ___ | ___ |
| Precision @20% recall | ___ | ___ |
| Recall @50% precision | ___ | ___ |

### Deliverables
1. `notebooks/02_feature_engineering.ipynb`
2. `notebooks/03_modeling.ipynb`
3. `models/baseline_logreg.joblib`
4. `models/xgboost_model.joblib`
5. `models/model_metadata.json`
6. Feature importance visualization (PNG)

### Definition of Done
- [ ] XGBoost AUC-ROC ≥ 0.72
- [ ] No data leakage (verified)
- [ ] Train/test dates don't overlap (if time-split)
- [ ] Feature importance makes business sense
- [ ] Models saved and loadable

---

## Phase D: Dashboard Build (Days 11–14)

### Goal
Build interactive Streamlit dashboard with executive and analyst views.

### Tasks Checklist

- [ ] Set up `dashboard/app.py` with page navigation
- [ ] Build Page 1: Executive Summary
  - [ ] KPI cards (default rate, total funded, avg interest, loss rate)
  - [ ] Default rate by grade (bar chart)
  - [ ] Geographic distribution (map)
  - [ ] Key insight callouts
- [ ] Build Page 2: Analyst Deep Dive
  - [ ] Filters: grade, purpose, term, state, date range
  - [ ] Segmentation table with metrics
  - [ ] FICO vs Default scatter/heatmap
  - [ ] Feature importance chart
  - [ ] What-if underwriting simulator
- [ ] Add model prediction component (optional: single-loan scorer)
- [ ] Optimize load time (cache data with `@st.cache_data`)
- [ ] Test on sample data
- [ ] Deploy to Streamlit Cloud (free tier)

### Deliverables
1. `dashboard/app.py` + page files
2. Live deployment URL
3. Screenshots of each page
4. 2-minute demo video (optional but recommended)

### Definition of Done
- [ ] Dashboard loads in < 5 seconds
- [ ] All filters work correctly
- [ ] What-if tool produces sensible outputs
- [ ] Deployed and accessible via public URL

---

## Phase E: Packaging + Portfolio (Days 15–16)

### Goal
Polish repository for recruiter review; create resume bullets and interview prep.

### Tasks Checklist

- [ ] Write comprehensive README.md (see Section 7)
- [ ] Add screenshots to README
- [ ] Create model_card.md (governance documentation)
- [ ] Record demo video (optional)
- [ ] Clean up notebooks (remove debug cells)
- [ ] Ensure all code runs from fresh clone
- [ ] Add requirements.txt with pinned versions
- [ ] Write 3 resume bullets
- [ ] Prepare 6 interview talking points
- [ ] Update LinkedIn with project

### Deliverables
1. Polished README.md
2. Screenshots in `assets/screenshots/`
3. Demo video (if created)
4. Resume bullets document
5. Interview prep notes

### Definition of Done
- [ ] Fresh `git clone` + `pip install` + run works
- [ ] README has setup instructions, demo link, screenshots
- [ ] No hardcoded paths or secrets
- [ ] Repo is public and pinned on GitHub profile

---

# 4. DATA PREP & FEATURE ENGINEERING SPEC

## Target Label Definition

```python
# Binary target: is_default
# 1 = Charged Off, Default
# 0 = Fully Paid

def create_target(loan_status):
    if loan_status in ['Charged Off', 'Default']:
        return 1
    elif loan_status == 'Fully Paid':
        return 0
    else:
        return None  # Exclude Current, Late, In Grace Period
```

**Handling "Current" Loans:**
- **Exclude entirely** from training/test sets
- Rationale: Outcome unknown; including would bias model toward non-default
- Document this decision clearly

**Assumption:** We use loans issued 2012–2018 (sufficient time for terminal status).

## Missingness Strategy

| Column | Null % (typical) | Strategy |
|--------|------------------|----------|
| `emp_title` | ~5% | Fill with "Unknown" (categorical) |
| `emp_length` | ~5% | Fill with median or "Unknown" |
| `revol_util` | ~0.5% | Fill with median |
| `mort_acc` | ~10% | Fill with 0 (assume no mortgage) |
| `pub_rec_bankruptcies` | ~0.5% | Fill with 0 |
| `dti` | ~0.1% | Fill with median |
| `annual_inc` | Rare | Drop rows (critical field) |
| `last_pymnt_d` | ~5% | Leave as-is (not used in model) |

**General Rules:**
1. Numeric: Fill with median (robust to outliers)
2. Categorical: Fill with "Unknown" or mode
3. Critical fields (income, FICO): Drop rows if missing
4. Document all imputation in notebook

## Leakage Checks (CRITICAL)

**Columns to EXCLUDE from modeling (post-origination / outcome-dependent):**

```python
LEAKAGE_COLUMNS = [
    'total_pymnt',           # Payment made (outcome dependent)
    'total_rec_prncp',       # Principal received
    'total_rec_int',         # Interest received
    'total_rec_late_fee',    # Late fees
    'recoveries',            # Collections recovery
    'collection_recovery_fee',
    'last_pymnt_d',          # Last payment date
    'last_pymnt_amnt',       # Last payment amount
    'last_credit_pull_d',    # Post-origination
    'last_fico_range_high',  # Post-origination FICO
    'last_fico_range_low',
    'hardship_flag',         # Post-origination
    'debt_settlement_flag',  # Post-origination
]
```

**Rule:** Only use features available at time of loan origination.

## Feature List by Category

### Category 1: Credit Profile (Bureau Data)

| Feature | Source Column(s) | Description |
|---------|------------------|-------------|
| `fico_score` | `fico_range_low`, `fico_range_high` | Average of range |
| `fico_bucket` | Derived | Buckets: <620, 620-659, 660-699, 700-739, 740+ |
| `inq_last_6mths` | Raw | Credit inquiries (hard pulls) |
| `open_acc` | Raw | Open credit lines |
| `total_acc` | Raw | Total credit accounts ever |
| `pub_rec` | Raw | Public derogatory records |
| `pub_rec_bankruptcies` | Raw | Bankruptcy filings |
| `delinq_2yrs` | Raw | Delinquencies in past 2 years |
| `credit_history_years` | `earliest_cr_line` | Years since first credit line |

### Category 2: Affordability / Capacity

| Feature | Source Column(s) | Description |
|---------|------------------|-------------|
| `annual_inc` | Raw | Self-reported annual income |
| `dti` | Raw | Debt-to-income ratio |
| `installment` | Raw | Monthly payment amount |
| `income_verified` | `verification_status` | Binary: Source Verified or Verified |
| `payment_to_income` | Derived | `installment * 12 / annual_inc` |
| `loan_to_income` | Derived | `loan_amnt / annual_inc` |

### Category 3: Loan Terms

| Feature | Source Column(s) | Description |
|---------|------------------|-------------|
| `loan_amnt` | Raw | Loan amount requested |
| `int_rate` | Raw | Interest rate (%) |
| `term_months` | `term` | 36 or 60 months |
| `grade` | Raw | LC grade A-G |
| `sub_grade` | Raw | LC sub-grade (A1-G5) |
| `purpose` | Raw | Loan purpose category |
| `initial_list_status` | Raw | Whole (w) or Fractional (f) |

### Category 4: Stability Indicators

| Feature | Source Column(s) | Description |
|---------|------------------|-------------|
| `emp_length_years` | `emp_length` | Employment length in years |
| `home_ownership` | Raw | RENT, OWN, MORTGAGE, OTHER |
| `addr_state` | Raw | US state |
| `mort_acc` | Raw | Number of mortgage accounts |

### Category 5: Utilization & Behavior

| Feature | Source Column(s) | Description |
|---------|------------------|-------------|
| `revol_bal` | Raw | Revolving balance |
| `revol_util` | Raw | Revolving utilization % |
| `avg_bal_per_acc` | Derived | `revol_bal / open_acc` |

## Engineered Features (15 Defensible Features)

```python
def engineer_features(df):
    """
    Create derived features for credit risk modeling.
    All features use origination-time data only.
    """

    # 1. FICO Score (midpoint of range)
    df['fico_score'] = (df['fico_range_low'] + df['fico_range_high']) / 2

    # 2. FICO Bucket (ordinal encoding for business interpretation)
    df['fico_bucket'] = pd.cut(
        df['fico_score'],
        bins=[0, 619, 659, 699, 739, 850],
        labels=['Very Poor (<620)', 'Fair (620-659)',
                'Good (660-699)', 'Very Good (700-739)', 'Excellent (740+)']
    )

    # 3. Credit History Length (years)
    df['earliest_cr_line'] = pd.to_datetime(df['earliest_cr_line'])
    df['issue_d'] = pd.to_datetime(df['issue_d'])
    df['credit_history_years'] = (
        (df['issue_d'] - df['earliest_cr_line']).dt.days / 365.25
    )

    # 4. Payment-to-Income Ratio (affordability stress)
    df['payment_to_income'] = (df['installment'] * 12) / df['annual_inc']

    # 5. Loan-to-Income Ratio
    df['loan_to_income'] = df['loan_amnt'] / df['annual_inc']

    # 6. Income Verified Flag (binary)
    df['income_verified'] = df['verification_status'].isin(
        ['Verified', 'Source Verified']
    ).astype(int)

    # 7. Employment Stability (years, numeric)
    emp_map = {
        '< 1 year': 0.5, '1 year': 1, '2 years': 2, '3 years': 3,
        '4 years': 4, '5 years': 5, '6 years': 6, '7 years': 7,
        '8 years': 8, '9 years': 9, '10+ years': 10
    }
    df['emp_length_years'] = df['emp_length'].map(emp_map).fillna(0)

    # 8. Term (numeric months)
    df['term_months'] = df['term'].str.extract('(\d+)').astype(int)

    # 9. Grade Numeric (A=1, G=7)
    grade_map = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
    df['grade_num'] = df['grade'].map(grade_map)

    # 10. High Utilization Flag (>80% revol_util is risky)
    df['high_utilization'] = (df['revol_util'] > 80).astype(int)

    # 11. Recent Inquiries Flag (>2 in 6 months)
    df['many_recent_inquiries'] = (df['inq_last_6mths'] > 2).astype(int)

    # 12. Has Derogatory Records (any pub_rec or delinq)
    df['has_derogatory'] = (
        (df['pub_rec'] > 0) | (df['delinq_2yrs'] > 0)
    ).astype(int)

    # 13. Account Utilization (open accounts / total accounts)
    df['account_utilization'] = df['open_acc'] / df['total_acc'].replace(0, 1)

    # 14. Average Balance per Account
    df['avg_bal_per_account'] = df['revol_bal'] / df['open_acc'].replace(0, 1)

    # 15. High DTI Flag (>35% is elevated risk)
    df['high_dti'] = (df['dti'] > 35).astype(int)

    # 16. Interest Rate Bucket (for segmentation)
    df['rate_bucket'] = pd.cut(
        df['int_rate'],
        bins=[0, 10, 15, 20, 25, 35],
        labels=['Low (<10%)', 'Medium (10-15%)',
                'High (15-20%)', 'Very High (20-25%)', 'Extreme (>25%)']
    )

    return df
```

## Data Dictionary Format

```markdown
| Column Name | Type | Description | Source | Example |
|-------------|------|-------------|--------|---------|
| loan_amnt | float | Loan amount ($) | Raw | 15000.0 |
| term_months | int | Loan term in months | Derived | 36 |
| int_rate | float | Interest rate (%) | Raw | 13.49 |
| grade | str | LendingClub grade | Raw | B |
| fico_score | float | Average FICO score | Derived | 695.0 |
| dti | float | Debt-to-income ratio | Raw | 22.5 |
| annual_inc | float | Annual income ($) | Raw | 65000.0 |
| payment_to_income | float | Annual payment / income | Derived | 0.12 |
| is_default | int | Target: 1=default, 0=paid | Derived | 0 |
```

---

# 5. MODELING PLAN

## Train/Test Split Strategy

**Preferred: Time-Based Split**
```python
# Sort by issue date
df = df.sort_values('issue_d')

# Train: 2012-2016, Test: 2017-2018
train = df[df['issue_d'] < '2017-01-01']
test = df[df['issue_d'] >= '2017-01-01']

# Verify no temporal leakage
print(f"Train period: {train['issue_d'].min()} to {train['issue_d'].max()}")
print(f"Test period: {test['issue_d'].min()} to {test['issue_d'].max()}")
```

**Rationale:** Time-based split mimics real deployment (model trained on historical data, applied to future loans). This is more realistic than random split.

**Alternative:** If dates are unreliable, use stratified random split (80/20) with `stratify=y`.

## Class Imbalance Handling

**Typical LendingClub default rate:** ~15-20%

**Recommended Approach:** Adjust class weights (not oversampling)

```python
from sklearn.utils.class_weight import compute_class_weight

# Compute balanced weights
classes = [0, 1]
weights = compute_class_weight('balanced', classes=classes, y=y_train)
class_weight_dict = {0: weights[0], 1: weights[1]}

# For Logistic Regression
logreg = LogisticRegression(class_weight='balanced', max_iter=1000)

# For XGBoost
scale_pos_weight = len(y_train[y_train==0]) / len(y_train[y_train==1])
xgb_model = XGBClassifier(scale_pos_weight=scale_pos_weight)
```

**Why not SMOTE?**
- Adds complexity without clear benefit for tabular credit data
- Class weights are simpler and equally effective
- Easier to explain in interviews

## Baseline Model: Logistic Regression

```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Feature set (numeric only for baseline)
baseline_features = [
    'fico_score', 'dti', 'annual_inc', 'loan_amnt', 'int_rate',
    'revol_util', 'open_acc', 'inq_last_6mths', 'delinq_2yrs',
    'emp_length_years', 'credit_history_years', 'payment_to_income'
]

# Pipeline with scaling
baseline_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('logreg', LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        random_state=42
    ))
])

baseline_pipeline.fit(X_train[baseline_features], y_train)
```

## Improved Model: XGBoost

```python
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV

# Extended feature set (can include categoricals via encoding)
model_features = baseline_features + [
    'grade_num', 'term_months', 'home_ownership_enc',
    'purpose_enc', 'high_utilization', 'has_derogatory',
    'loan_to_income', 'many_recent_inquiries'
]

# Hyperparameter search space
param_dist = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 4, 5, 6],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.8, 0.9, 1.0],
    'colsample_bytree': [0.8, 0.9, 1.0],
    'min_child_weight': [1, 3, 5]
}

xgb_base = XGBClassifier(
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric='auc',
    use_label_encoder=False
)

search = RandomizedSearchCV(
    xgb_base, param_dist,
    n_iter=20,
    scoring='roc_auc',
    cv=3,
    random_state=42,
    n_jobs=-1
)

search.fit(X_train[model_features], y_train)
best_xgb = search.best_estimator_
```

## Evaluation Metrics

### Primary Metrics

```python
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
    precision_recall_curve
)

# Predict probabilities
y_prob = model.predict_proba(X_test)[:, 1]

# AUC-ROC
auc_roc = roc_auc_score(y_test, y_prob)
print(f"AUC-ROC: {auc_roc:.4f}")

# PR-AUC (better for imbalanced data)
pr_auc = average_precision_score(y_test, y_prob)
print(f"PR-AUC: {pr_auc:.4f}")
```

### Threshold Selection (Business-Driven)

```python
# Precision-Recall curve
precision, recall, thresholds = precision_recall_curve(y_test, y_prob)

# Find threshold for desired precision (e.g., 50% precision)
target_precision = 0.50
idx = np.argmin(np.abs(precision - target_precision))
selected_threshold = thresholds[idx]

print(f"At threshold {selected_threshold:.3f}:")
print(f"  Precision: {precision[idx]:.3f}")
print(f"  Recall: {recall[idx]:.3f}")

# Apply threshold
y_pred = (y_prob >= selected_threshold).astype(int)
print(classification_report(y_test, y_pred))
```

### Calibration Check

```python
from sklearn.calibration import calibration_curve

# Check if predicted probabilities match actual rates
fraction_positive, mean_predicted = calibration_curve(
    y_test, y_prob, n_bins=10
)

# Plot calibration curve (should be close to diagonal)
import matplotlib.pyplot as plt
plt.plot(mean_predicted, fraction_positive, marker='o')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel('Mean Predicted Probability')
plt.ylabel('Fraction Positive')
plt.title('Calibration Curve')
```

## Explainability

### Feature Importance (XGBoost)

```python
import pandas as pd
import matplotlib.pyplot as plt

# Get feature importances
importance = pd.DataFrame({
    'feature': model_features,
    'importance': best_xgb.feature_importances_
}).sort_values('importance', ascending=False)

# Plot top 15
plt.figure(figsize=(10, 8))
plt.barh(importance['feature'][:15], importance['importance'][:15])
plt.xlabel('Feature Importance (Gain)')
plt.title('Top 15 Default Risk Predictors')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('assets/screenshots/feature_importance.png')
```

### SHAP Values (Global Explanation)

```python
import shap

# Create explainer
explainer = shap.TreeExplainer(best_xgb)
shap_values = explainer.shap_values(X_test[model_features])

# Summary plot
shap.summary_plot(shap_values, X_test[model_features], show=False)
plt.tight_layout()
plt.savefig('assets/screenshots/shap_summary.png')
```

### Non-Technical Interpretation

**Include this section in your notebook/README:**

> **What Drives Loan Default?**
>
> Our model identified these top factors that predict whether a borrower will default:
>
> 1. **FICO Score** - Borrowers with scores below 660 are 3x more likely to default
> 2. **Interest Rate** - Higher rates (>20%) correlate with higher default risk (these borrowers are already flagged as risky)
> 3. **Debt-to-Income Ratio** - DTI above 35% signals financial strain
> 4. **Revolving Utilization** - Using >80% of available credit indicates cash flow stress
> 5. **Recent Credit Inquiries** - Multiple recent applications may signal desperation
>
> These findings align with industry credit risk principles: capacity (income, DTI), credit history (FICO, delinquencies), and stability (employment, home ownership) are fundamental to creditworthiness.

## Leakage Audit Checklist

- [ ] No payment-related columns in features (total_pymnt, recoveries, etc.)
- [ ] No post-origination FICO scores (last_fico_*)
- [ ] No hardship or settlement flags
- [ ] Train data is strictly before test data (if time-split)
- [ ] Target is defined only from terminal statuses
- [ ] No features derived from loan performance data

---

# 6. DASHBOARD SPECIFICATION

## Tool: Streamlit + Plotly

**Rationale:**
- Free to deploy (Streamlit Cloud)
- Python-native (demonstrates coding ability)
- Interactive out-of-the-box
- Easy to iterate

## Page Structure

### Page 1: Executive Summary

**Purpose:** High-level KPIs and trends for leadership

**Layout:**
```
┌─────────────────────────────────────────────────────────────────────────────┐
│  CREDIT RISK DASHBOARD - EXECUTIVE SUMMARY                        [Filters]│
├─────────────┬─────────────┬─────────────┬─────────────────────────────────┤
│   DEFAULT   │   TOTAL     │    AVG      │         NET CHARGE-OFF          │
│    RATE     │   FUNDED    │  INT RATE   │            PROXY                │
│   15.2%     │   $2.1B     │   13.4%     │            $312M                │
├─────────────┴─────────────┴─────────────┴─────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────┐   ┌─────────────────────────────────────┐ │
│  │  Default Rate by Grade      │   │  Default Rate Trend (Quarterly)     │ │
│  │  [Bar Chart: A-G]           │   │  [Line Chart with shaded area]      │ │
│  │                             │   │                                     │ │
│  └─────────────────────────────┘   └─────────────────────────────────────┘ │
│                                                                             │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │  Geographic Distribution - Default Rate by State                        ││
│  │  [US Choropleth Map]                                                    ││
│  │                                                                         ││
│  └─────────────────────────────────────────────────────────────────────────┘│
│                                                                             │
│  KEY INSIGHTS:                                                              │
│  • Grade G loans default at 4x the rate of Grade A loans                   │
│  • 60-month terms show 1.5x higher default rate than 36-month              │
│  • Debt consolidation is the largest and riskiest purpose category         │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Page 2: Analyst Deep Dive

**Purpose:** Interactive exploration and what-if analysis

**Layout:**
```
┌─────────────────────────────────────────────────────────────────────────────┐
│  CREDIT RISK DASHBOARD - ANALYST VIEW                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│  FILTERS                                                                    │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌─────────────────────┐│
│  │ Grade    │ │ Purpose  │ │  Term    │ │  State   │ │    Date Range       ││
│  │ [Multi]  │ │ [Multi]  │ │ [36/60]  │ │ [Multi]  │ │ [2012-01 to 2018-12]││
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └─────────────────────┘│
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────────────────────────────┐ ┌─────────────────────────────────┐│
│  │  Segmentation Table                 │ │  FICO vs Default Rate           ││
│  │  Grade | Count | Default% | Avg DTI │ │  [Scatter/Heatmap]              ││
│  │  ------+-------+----------+-------- │ │                                 ││
│  │  A     | 85K   | 5.2%     | 12.3    │ │                                 ││
│  │  B     | 95K   | 9.1%     | 15.1    │ │                                 ││
│  │  ...   |       |          |         │ │                                 ││
│  └─────────────────────────────────────┘ └─────────────────────────────────┘│
│                                                                             │
│  ┌─────────────────────────────────────┐ ┌─────────────────────────────────┐│
│  │  Feature Importance                 │ │  Default by Purpose             ││
│  │  [Horizontal Bar Chart]             │ │  [Horizontal Bar Chart]         ││
│  │                                     │ │                                 ││
│  └─────────────────────────────────────┘ └─────────────────────────────────┘│
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│  WHAT-IF UNDERWRITING SIMULATOR                                             │
│  ┌─────────────────────────────────────────────────────────────────────────┐│
│  │  Adjust underwriting criteria to see impact on portfolio:               ││
│  │                                                                         ││
│  │  Minimum FICO Score: [====●========] 660                                ││
│  │  Maximum DTI:        [========●====] 35%                                ││
│  │  Exclude Grades:     [ ] F  [ ] G                                       ││
│  │                                                                         ││
│  │  ┌─────────────────┬─────────────────┬─────────────────┐                ││
│  │  │   CURRENT       │   SIMULATED     │   DELTA         │                ││
│  │  ├─────────────────┼─────────────────┼─────────────────┤                ││
│  │  │ Loans: 500K     │ Loans: 420K     │ -80K (-16%)     │                ││
│  │  │ Default: 15.2%  │ Default: 11.8%  │ -3.4pp          │                ││
│  │  │ Loss: $312M     │ Loss: $198M     │ -$114M (-37%)   │                ││
│  │  │ Yield: 13.4%    │ Yield: 11.2%    │ -2.2pp          │                ││
│  │  └─────────────────┴─────────────────┴─────────────────┘                ││
│  └─────────────────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────────────┘
```

## KPI Definitions

| KPI | Formula | Notes |
|-----|---------|-------|
| **Default Rate** | `count(is_default=1) / count(all)` | Primary risk metric |
| **Total Funded** | `sum(loan_amnt)` | Portfolio size |
| **Avg Interest Rate** | `mean(int_rate)` | Portfolio yield |
| **Net Charge-Off Proxy** | `sum(loan_amnt where is_default=1) - sum(recoveries)` | Actual loss; if recoveries unavailable, use `sum(loan_amnt where is_default=1) * 0.7` as loss estimate |

**Note on ROI/IRR:** Computing true ROI or IRR requires detailed cash flow data (payment timing, prepayments). This is not readily available in the LendingClub dataset. Instead, we use:
- **Expected Loss Rate** = Default Rate × (1 - Recovery Rate)
- **Risk-Adjusted Yield** = Avg Interest Rate - Expected Loss Rate

## Visual Specifications

| Visual | Library | Chart Type | Key Config |
|--------|---------|------------|------------|
| KPI Cards | Streamlit | `st.metric` | delta coloring |
| Default by Grade | Plotly | `px.bar` | sorted, color by grade |
| Default Trend | Plotly | `px.line` | fill='tozeroy' |
| Geographic Map | Plotly | `px.choropleth` | scope='usa' |
| FICO vs Default | Plotly | `px.scatter` or `px.density_heatmap` | trendline |
| Feature Importance | Plotly | `px.bar` | orientation='h', sorted |
| Purpose Analysis | Plotly | `px.bar` | orientation='h', sorted |

## What-If Analysis Implementation

```python
def whatif_simulator(df, min_fico, max_dti, excluded_grades):
    """
    Simulate portfolio impact of underwriting changes.

    Parameters:
    -----------
    df : DataFrame - Full loan dataset
    min_fico : int - Minimum FICO score (e.g., 660)
    max_dti : float - Maximum DTI ratio (e.g., 35)
    excluded_grades : list - Grades to exclude (e.g., ['F', 'G'])

    Returns:
    --------
    dict with current vs simulated metrics
    """
    # Current portfolio stats
    current_loans = len(df)
    current_default_rate = df['is_default'].mean()
    current_loss = df[df['is_default']==1]['loan_amnt'].sum()

    # Apply filters
    filtered = df[
        (df['fico_score'] >= min_fico) &
        (df['dti'] <= max_dti) &
        (~df['grade'].isin(excluded_grades))
    ]

    # Simulated stats
    sim_loans = len(filtered)
    sim_default_rate = filtered['is_default'].mean() if len(filtered) > 0 else 0
    sim_loss = filtered[filtered['is_default']==1]['loan_amnt'].sum()

    return {
        'current': {
            'loans': current_loans,
            'default_rate': current_default_rate,
            'loss': current_loss
        },
        'simulated': {
            'loans': sim_loans,
            'default_rate': sim_default_rate,
            'loss': sim_loss
        },
        'delta': {
            'loans': sim_loans - current_loans,
            'loans_pct': (sim_loans - current_loans) / current_loans,
            'default_rate_pp': sim_default_rate - current_default_rate,
            'loss': sim_loss - current_loss
        }
    }
```

## Streamlit Code Structure

```python
# dashboard/app.py
import streamlit as st

st.set_page_config(
    page_title="Credit Risk Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Credit Risk Analytics Dashboard")
st.markdown("Interactive analysis of LendingClub loan portfolio")

# Sidebar navigation happens automatically with pages/ folder
```

```python
# dashboard/pages/1_Executive_Summary.py
import streamlit as st
import plotly.express as px
from src.database import load_data

@st.cache_data
def get_data():
    return load_data()

df = get_data()

# KPI Row
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Default Rate", f"{df['is_default'].mean()*100:.1f}%")
with col2:
    st.metric("Total Funded", f"${df['loan_amnt'].sum()/1e9:.1f}B")
# ... etc
```

---

# 7. RESUME + LINKEDIN + INTERVIEW ASSETS

## Resume Bullets (3 Impact-First Statements)

**Use these as templates - fill in your actual numbers:**

> **Credit Risk Analytics Dashboard** | Python, SQL, XGBoost, Streamlit
> - Developed end-to-end credit risk analytics pipeline processing **~500K consumer loans** from LendingClub, achieving **0.76 AUC-ROC** in default prediction using XGBoost with engineered features (DTI ratios, FICO buckets, utilization flags)
> - Built interactive **Streamlit dashboard** enabling risk segmentation by grade, purpose, and geography, plus a what-if simulator that quantified **$114M reduction in projected losses** from tightened underwriting criteria
> - Implemented **time-based train/test split** and leakage auditing to ensure model validity; documented feature engineering and model decisions in portfolio-ready GitHub repository with SHAP explainability analysis

**Alternative bullets (pick best fit for role):**

For **Data Engineering** focus:
> - Designed ETL pipeline ingesting **2.2M raw loan records**, applying **15+ data quality transformations** (type casting, imputation, deduplication), and loading cleaned data into SQLite for downstream analytics

For **SQL/Analytics** focus:
> - Wrote **SQL queries** to compute cohort-level default rates, segmented KPIs, and trend analyses; created reusable views for dashboard consumption

For **ML Engineering** focus:
> - Trained and hyperparameter-tuned XGBoost classifier using **RandomizedSearchCV** (20 iterations, 3-fold CV), improving AUC-ROC from **0.68 (baseline logistic regression) to 0.76**

## GitHub README Outline

```markdown
# Credit Risk & Loan Default Analytics Dashboard

> End-to-end credit risk analytics pipeline with ML-powered default prediction and interactive dashboard.

![Dashboard Screenshot](assets/screenshots/executive_summary.png)

## 🎯 Project Overview

[2-3 sentences: What problem does this solve? What's the business value?]

**Key Features:**
- Default prediction model (XGBoost, 0.76 AUC-ROC)
- Interactive Streamlit dashboard with filtering and drill-down
- What-if underwriting simulator
- Comprehensive EDA with 15+ visualizations

## 📊 Live Demo

[**Launch Dashboard →**](https://your-app.streamlit.app)

## 🏗️ Architecture

[Include the ASCII architecture diagram from Section 2]

## 📁 Repository Structure

[Include folder structure]

## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- pip

### Installation
```bash
git clone https://github.com/yourusername/credit-risk-dashboard.git
cd credit-risk-dashboard
pip install -r requirements.txt
```

### Run Dashboard Locally
```bash
streamlit run dashboard/app.py
```

## 📈 Key Findings

| Insight | Detail |
|---------|--------|
| Default rate increases 4x from Grade A to G | ... |
| FICO < 660 is a strong default predictor | ... |
| 60-month loans default 1.5x more than 36-month | ... |

## 🤖 Model Performance

| Metric | Logistic Regression | XGBoost |
|--------|---------------------|---------|
| AUC-ROC | 0.68 | 0.76 |
| PR-AUC | 0.42 | 0.51 |

[Include feature importance chart]

## 📚 Data Source

LendingClub loan data from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- ~500K loans (sampled from 2.2M)
- 2012-2018 originations
- Terminal statuses only (Fully Paid, Charged Off)

## 🛠️ Technologies

- **ETL:** Python, Pandas
- **Database:** SQLite
- **Modeling:** Scikit-learn, XGBoost, SHAP
- **Dashboard:** Streamlit, Plotly
- **Version Control:** Git, GitHub

## 📝 License

MIT License

## 👤 Author

[Your Name] - [LinkedIn](https://linkedin.com/in/yourprofile) - [Email](mailto:you@email.com)
```

## Interview Talking Points (6 STAR-Style)

### 1. Technical Challenge: Data Leakage

**Situation:** Building a credit risk model requires careful feature selection to avoid leakage.

**Task:** Ensure the model only uses information available at loan origination.

**Action:**
- Created explicit `LEAKAGE_COLUMNS` list documenting 15+ post-origination fields
- Implemented automated checks in feature engineering pipeline
- Used time-based train/test split (train: 2012-2016, test: 2017-2018)

**Result:** Model performance on test set matched cross-validation expectations (no inflated metrics), validating the leakage-free approach.

---

### 2. Business Impact: What-If Analysis

**Situation:** Wanted to make the dashboard actionable for business users, not just descriptive.

**Task:** Build a tool that connects model insights to business decisions.

**Action:**
- Designed what-if simulator letting users adjust FICO minimums, DTI caps, and grade exclusions
- Computed real-time impact on loan volume, default rate, and projected losses
- Used clear formatting: current vs. simulated vs. delta

**Result:** Demonstrated that tightening FICO minimum from 620 to 680 would reduce projected losses by 25% while only rejecting 12% of applications - a quantified trade-off for decision-makers.

---

### 3. Technical Decision: Model Selection

**Situation:** Needed to choose between multiple modeling approaches.

**Task:** Select a model that balances performance, interpretability, and industry relevance.

**Action:**
- Started with logistic regression baseline (0.68 AUC) for interpretability
- Tested XGBoost (0.76 AUC) for improved performance
- Used SHAP values to maintain explainability with the more complex model
- Documented threshold selection process for business use case

**Result:** XGBoost improved detection by 12% (AUC lift) while SHAP ensured we could explain decisions to stakeholders - matching industry practice where ensemble models + explainability is standard.

---

### 4. Data Quality: Handling Missingness

**Situation:** Raw LendingClub data had significant missing values in key fields.

**Task:** Develop a defensible imputation strategy that wouldn't bias the model.

**Action:**
- Profiled all columns for missing rates and patterns
- Used median imputation for numeric fields (robust to outliers)
- Created "Unknown" category for categorical missingness
- Dropped rows only for critical fields (income, FICO) where imputation would be inappropriate
- Documented all decisions in data dictionary

**Result:** Retained 98% of records while ensuring clean input for modeling; imputation choices were transparent and auditable.

---

### 5. Stakeholder Communication: Dashboard Design

**Situation:** Dashboard needed to serve both executives (high-level) and analysts (detailed).

**Task:** Design a multi-audience interface.

**Action:**
- Created two-page structure: Executive Summary (KPIs, trends, map) and Analyst Deep Dive (filters, segmentation, what-if)
- Used consistent color coding (red = high risk, green = low risk)
- Added contextual insights ("Grade G defaults at 4x the rate of Grade A")
- Ensured all charts had clear titles and interpretations

**Result:** Executive page loads in 3 seconds with 4 key metrics; Analyst page enables self-service exploration without technical knowledge.

---

### 6. Project Management: Scoping for Timeline

**Situation:** Had 3 weeks part-time to build a portfolio-ready project.

**Task:** Scope realistically while maximizing impact.

**Action:**
- Created phased plan with clear deliverables for each phase
- Prioritized working end-to-end pipeline over perfect components
- Made explicit trade-offs: SQLite over Postgres (faster setup), Streamlit over Power BI (Python-native, free deployment)
- Used sampling (500K rows) to avoid compute bottlenecks

**Result:** Completed full pipeline in 2.5 weeks with working dashboard, deployed demo, and documented repository - demonstrating practical project execution.

---

# 8. STRETCH GOALS (Optional)

Pick 2-3 based on your interests and remaining time:

## Option A: Data Quality Tests (dbt-style)

**What:** Automated tests that validate data before loading to production tables.

**Implementation:**
```python
# tests/test_data_quality.py
import pytest
import pandas as pd

def test_no_future_dates(df):
    """Issue dates should not be in the future."""
    assert df['issue_d'].max() <= pd.Timestamp.now()

def test_positive_loan_amounts(df):
    """All loan amounts should be positive."""
    assert (df['loan_amnt'] > 0).all()

def test_valid_grades(df):
    """Grades should be A-G only."""
    valid_grades = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
    assert df['grade'].isin(valid_grades).all()

def test_no_duplicate_ids(df):
    """Loan IDs should be unique."""
    assert df['id'].is_unique

def test_target_is_binary(df):
    """Target variable should be 0 or 1 only."""
    assert df['is_default'].isin([0, 1]).all()
```

**Resume Bullet:**
> Implemented **automated data quality testing suite** with 10+ assertions (schema validation, referential integrity, business rule checks) to ensure pipeline reliability

---

## Option B: Model Monitoring Plan

**What:** Document how you would monitor model performance in production.

**Deliverable:** `docs/model_monitoring.md`

```markdown
# Model Monitoring Plan

## Metrics to Track
1. **Prediction distribution shift** - Compare weekly predicted default rate to training distribution
2. **Feature drift** - Monitor input feature distributions (FICO, DTI) for changes
3. **Actual vs. Predicted** - Once outcomes are known, compare predicted vs. actual default rates

## Alerts
- Alert if weekly predicted default rate deviates >2 standard deviations from baseline
- Alert if any feature mean shifts >10% from training mean

## Retraining Triggers
- Quarterly scheduled retraining
- Ad-hoc retraining if AUC drops >5% on recent validation data

## Dashboards
- Weekly model performance summary
- Feature distribution comparison (training vs. recent)
```

**Resume Bullet:**
> Designed **model monitoring framework** specifying drift detection metrics, alerting thresholds, and retraining triggers aligned with MLOps best practices

---

## Option C: Anomaly Detection for Suspicious Applications

**What:** Flag loan applications that look unusual (potential fraud or data errors).

**Implementation:**
```python
from sklearn.ensemble import IsolationForest

# Train anomaly detector on origination features
anomaly_features = ['loan_amnt', 'annual_inc', 'dti', 'fico_score',
                    'revol_util', 'inq_last_6mths']

iso_forest = IsolationForest(
    contamination=0.01,  # Expect ~1% anomalies
    random_state=42
)

df['anomaly_score'] = iso_forest.fit_predict(df[anomaly_features])
df['is_anomaly'] = (df['anomaly_score'] == -1).astype(int)

# Analyze anomalies
print(f"Flagged {df['is_anomaly'].sum()} anomalous applications")
print(df[df['is_anomaly']==1][anomaly_features].describe())
```

**Resume Bullet:**
> Implemented **Isolation Forest anomaly detection** to flag ~1% of loan applications with unusual feature combinations for manual review

---

## Option D: CI/CD Pipeline with GitHub Actions

**What:** Automated testing and deployment on push.

**Implementation:** `.github/workflows/ci.yml`

```yaml
name: CI Pipeline

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.9'
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Run tests
        run: pytest tests/ -v

  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Run linter
        run: |
          pip install flake8
          flake8 src/ --max-line-length=100
```

**Resume Bullet:**
> Configured **GitHub Actions CI pipeline** with automated testing and linting, ensuring code quality on every commit

---

## Option E: Streamlit Cloud Deployment with Secrets Management

**What:** Deploy dashboard to Streamlit Cloud with proper configuration.

**Implementation:**
1. Add `.streamlit/config.toml` for theming
2. Use `st.secrets` for any sensitive config
3. Add deployment instructions to README

```toml
# .streamlit/config.toml
[theme]
primaryColor = "#1f77b4"
backgroundColor = "#ffffff"
secondaryBackgroundColor = "#f0f2f6"
textColor = "#262730"
```

**Resume Bullet:**
> Deployed interactive dashboard to **Streamlit Cloud** with custom theming and optimized caching for <5 second load times

---

# APPENDIX: Quick Reference

## Key Dates
- LendingClub data spans: 2007-2018 (use 2012-2018 for quality)
- Terminal status timing: Allow 3+ years for loans to reach terminal status

## Important Thresholds
| Metric | Threshold | Interpretation |
|--------|-----------|----------------|
| FICO | 660 | Below = subprime |
| DTI | 35% | Above = elevated risk |
| Revol Util | 80% | Above = maxed out |
| Inquiries (6mo) | 2 | Above = credit seeking |

## Common Gotchas
1. **Interest rate format:** May be stored as "13.49%" string - convert to float
2. **Term format:** "36 months" string - extract numeric
3. **Employment length:** "10+ years" - needs mapping
4. **Date parsing:** Various formats - use `pd.to_datetime` with `format` argument
5. **State mapping:** Need state codes for choropleth

## Useful SQL Queries

```sql
-- Default rate by grade
SELECT
    grade,
    COUNT(*) as loan_count,
    SUM(is_default) as defaults,
    ROUND(AVG(is_default) * 100, 2) as default_rate_pct
FROM loans_clean
GROUP BY grade
ORDER BY grade;

-- Monthly origination trend
SELECT
    strftime('%Y-%m', issue_d) as month,
    COUNT(*) as loans,
    ROUND(AVG(is_default) * 100, 2) as default_rate
FROM loans_clean
GROUP BY strftime('%Y-%m', issue_d)
ORDER BY month;

-- Top 10 states by default rate (min 1000 loans)
SELECT
    addr_state,
    COUNT(*) as loans,
    ROUND(AVG(is_default) * 100, 2) as default_rate
FROM loans_clean
GROUP BY addr_state
HAVING COUNT(*) >= 1000
ORDER BY default_rate DESC
LIMIT 10;
```

---

**END OF BLUEPRINT**

*This document is your execution guide. Work through the phases systematically, check off tasks as you complete them, and refer back to the specifications when building each component. Good luck!*
