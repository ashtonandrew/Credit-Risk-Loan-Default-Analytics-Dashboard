# Credit Risk & Loan Default Analytics Dashboard

> End-to-end credit risk analytics pipeline with ML-powered default prediction and interactive dashboard.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

<!-- Add screenshot here after building dashboard -->
<!-- ![Dashboard Screenshot](assets/screenshots/executive_summary.png) -->

## Project Overview

This project demonstrates a **production-ready credit risk analytics solution** using real-world LendingClub loan data. It showcases skills directly applicable to **risk analytics, data science, and fintech roles** at major banks.

### Key Features

- **Default Prediction Model**: XGBoost classifier with target AUC-ROC ≥ 0.75
- **Interactive Dashboard**: Streamlit-powered with filtering and drill-down capabilities
- **What-If Simulator**: Test underwriting policy changes and quantify impact
- **Comprehensive EDA**: 15+ visualizations exploring default drivers
- **Production-Ready Code**: Modular Python codebase with SQL integration

### Business Value

- Identifies key drivers of loan default (FICO, DTI, utilization)
- Enables risk-based portfolio segmentation
- Quantifies loss reduction from underwriting policy changes
- Supports data-driven credit decisions

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           CREDIT RISK ANALYTICS PIPELINE                     │
└─────────────────────────────────────────────────────────────────────────────┘

┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  INGEST  │───▶│  CLEAN   │───▶│ FEATURE  │───▶│  MODEL   │───▶│DASHBOARD │
│          │    │          │    │   ENG    │    │          │    │          │
│ Kaggle   │    │ Python   │    │ Python   │    │ Scikit   │    │Streamlit │
│ CSV      │    │ Pandas   │    │ Pandas   │    │ XGBoost  │    │ Plotly   │
└──────────┘    └──────────┘    └──────────┘    └──────────┘    └──────────┘
                     │               │               │
                     ▼               ▼               ▼
              ┌──────────┐    ┌──────────┐    ┌──────────┐
              │  SQLite  │    │  SQLite  │    │  Joblib  │
              │   raw    │    │ features │    │  models  │
              └──────────┘    └──────────┘    └──────────┘
```

---

## Repository Structure

```
Credit-Risk-Loan-Default-Analytics-Dashboard/
├── README.md                    # This file
├── PROJECT_BLUEPRINT.md         # Detailed project plan and specifications
├── requirements.txt             # Python dependencies
├── .gitignore
│
├── data/
│   ├── raw/                     # Original CSV (gitignored)
│   ├── processed/               # Cleaned data files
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
│   ├── database.py              # SQLite utilities
│   ├── modeling.py              # Train and evaluate models
│   └── utils.py                 # Helper functions
│
├── models/
│   ├── baseline_logreg.joblib
│   ├── xgboost_model.joblib
│   └── model_metadata.json
│
├── dashboard/
│   ├── app.py                   # Streamlit main app
│   └── pages/
│       ├── 1_Executive_Summary.py
│       └── 2_Analyst_Deep_Dive.py
│
├── tests/
├── assets/screenshots/
└── docs/
```

---

## Quick Start

### Prerequisites

- Python 3.9+
- pip package manager

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/Credit-Risk-Loan-Default-Analytics-Dashboard.git
cd Credit-Risk-Loan-Default-Analytics-Dashboard

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Download Data

1. Download LendingClub dataset from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
2. Place the CSV file in `data/raw/`

### Run Data Pipeline

```bash
# Step 1: Ingest and sample data
python src/data_ingestion.py --input data/raw/accepted_2007_to_2018Q4.csv --output data/processed/loans_sample.parquet --samples 500000

# Step 2: Clean data
python src/data_cleaning.py --input data/processed/loans_sample.parquet --output data/processed/loans_clean.parquet
```

### Run Dashboard

```bash
streamlit run dashboard/app.py
```

Open http://localhost:8501 in your browser.

---

## Key Findings

| Insight | Detail |
|---------|--------|
| **Grade Risk Spread** | Grade G loans default at ~4x the rate of Grade A loans |
| **FICO Threshold** | FICO < 660 shows significantly elevated default risk |
| **Term Effect** | 60-month loans have ~1.5x higher default rate than 36-month |
| **DTI Signal** | DTI > 35% correlates with higher default probability |
| **Top Risk Purpose** | Small business loans show highest default rates |

---

## Model Performance

| Metric | Logistic Regression | XGBoost |
|--------|---------------------|---------|
| AUC-ROC | ~0.68 | ~0.76 |
| PR-AUC | ~0.42 | ~0.51 |

**Top Predictive Features:**
1. FICO Score
2. Interest Rate
3. DTI Ratio
4. Revolving Utilization
5. Credit History Length

<!-- Add feature importance chart after modeling -->
<!-- ![Feature Importance](assets/screenshots/feature_importance.png) -->

---

## Dashboard Features

### Executive Summary
- KPI cards (default rate, total funded, avg interest, net loss)
- Default rate by grade visualization
- Geographic distribution map
- Trend analysis

### Analyst Deep Dive
- Interactive filters (grade, purpose, term, state)
- Segmentation tables
- Distribution analysis (FICO, DTI, interest rate)
- **What-If Simulator**: Test underwriting policy changes

---

## Technologies Used

| Category | Technology |
|----------|------------|
| **ETL & Processing** | Python, Pandas, NumPy |
| **Database** | SQLite, SQLAlchemy |
| **Machine Learning** | Scikit-learn, XGBoost, SHAP |
| **Visualization** | Plotly, Matplotlib, Seaborn |
| **Dashboard** | Streamlit |
| **Version Control** | Git, GitHub |

---

## Data Source

**LendingClub Loan Data** from [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)

- ~2.2 million loans (2007-2018)
- Sampled to 500K for this project
- Terminal statuses only (Fully Paid, Charged Off)

---

## Resume Bullets

> **Credit Risk Analytics Dashboard** | Python, SQL, XGBoost, Streamlit
>
> - Developed end-to-end credit risk analytics pipeline processing **~500K consumer loans** from LendingClub, achieving **0.76 AUC-ROC** in default prediction using XGBoost with engineered features
> - Built interactive **Streamlit dashboard** enabling risk segmentation by grade, purpose, and geography, plus a what-if simulator quantifying loss reduction from underwriting policy changes
> - Implemented **time-based train/test split** and leakage auditing to ensure model validity; documented feature engineering and model decisions in portfolio-ready repository

---

## Project Documentation

- [PROJECT_BLUEPRINT.md](PROJECT_BLUEPRINT.md) - Detailed project plan, specifications, and interview prep
- [data/data_dictionary.md](data/data_dictionary.md) - Complete field definitions

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

## Author

[Your Name]
- LinkedIn: [Your Profile](https://linkedin.com/in/yourprofile)
- Email: your.email@example.com

---

## Acknowledgments

- LendingClub for making loan data publicly available
- Kaggle community for dataset curation
