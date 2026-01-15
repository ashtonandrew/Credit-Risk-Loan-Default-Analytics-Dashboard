# Data Dictionary

## Credit Risk Analytics Dashboard

This document describes all fields used in the credit risk analytics pipeline, including raw LendingClub fields and engineered features.

---

## Target Variable

| Column | Type | Description | Values |
|--------|------|-------------|--------|
| `is_default` | int | Binary target: loan defaulted or charged off | 0 = Fully Paid, 1 = Charged Off/Default |

---

## Raw LendingClub Fields

### Loan Information

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `id` | str | Unique loan identifier | LC12345 |
| `loan_amnt` | float | Loan amount requested ($) | 15000.0 |
| `term` | str | Loan term (raw) | "36 months" |
| `int_rate` | float | Interest rate (%) | 13.49 |
| `installment` | float | Monthly payment amount ($) | 512.34 |
| `grade` | str | LendingClub assigned grade | A, B, C, D, E, F, G |
| `sub_grade` | str | LendingClub sub-grade | A1, A2, ..., G5 |
| `purpose` | str | Loan purpose | debt_consolidation, credit_card, home_improvement, etc. |
| `issue_d` | datetime | Loan issue date | 2015-06-01 |

### Borrower Information

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `emp_title` | str | Job title | Software Engineer |
| `emp_length` | str | Employment length (raw) | "10+ years" |
| `home_ownership` | str | Housing status | RENT, OWN, MORTGAGE, OTHER |
| `annual_inc` | float | Self-reported annual income ($) | 65000.0 |
| `verification_status` | str | Income verification status | Verified, Source Verified, Not Verified |
| `addr_state` | str | US state (2-letter code) | CA, NY, TX |

### Credit Profile

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `dti` | float | Debt-to-income ratio (%) | 22.5 |
| `fico_range_low` | int | Lower bound of FICO range | 680 |
| `fico_range_high` | int | Upper bound of FICO range | 684 |
| `earliest_cr_line` | datetime | Date of earliest credit line | 2005-03-01 |
| `inq_last_6mths` | int | Credit inquiries in last 6 months | 2 |
| `open_acc` | int | Number of open credit accounts | 8 |
| `total_acc` | int | Total number of credit accounts | 15 |
| `pub_rec` | int | Number of derogatory public records | 0 |
| `pub_rec_bankruptcies` | int | Number of bankruptcy records | 0 |
| `delinq_2yrs` | int | Delinquencies in past 2 years | 0 |
| `revol_bal` | float | Revolving balance ($) | 12500.0 |
| `revol_util` | float | Revolving utilization (%) | 45.2 |
| `mort_acc` | int | Number of mortgage accounts | 1 |

### Loan Status (Outcome)

| Column | Type | Description | Values |
|--------|------|-------------|--------|
| `loan_status` | str | Current loan status | Fully Paid, Charged Off, Current, Late, etc. |

---

## Engineered Features

### FICO Features

| Column | Type | Description | Derivation |
|--------|------|-------------|------------|
| `fico_score` | float | Average FICO score | (fico_range_low + fico_range_high) / 2 |
| `fico_bucket` | str | FICO score category | Binned: Very Poor (<620), Fair (620-659), Good (660-699), Very Good (700-739), Excellent (740+) |

### Credit History Features

| Column | Type | Description | Derivation |
|--------|------|-------------|------------|
| `credit_history_years` | float | Years since first credit line | (issue_d - earliest_cr_line).days / 365.25 |
| `has_derogatory` | int | Has public records or delinquencies | 1 if pub_rec > 0 OR delinq_2yrs > 0 |
| `many_recent_inquiries` | int | Multiple recent credit checks | 1 if inq_last_6mths > 2 |

### Affordability Features

| Column | Type | Description | Derivation |
|--------|------|-------------|------------|
| `payment_to_income` | float | Annual payment burden | (installment * 12) / annual_inc |
| `loan_to_income` | float | Loan as fraction of income | loan_amnt / annual_inc |
| `income_verified` | int | Income was verified | 1 if verification_status in (Verified, Source Verified) |
| `high_dti` | int | Elevated debt-to-income | 1 if dti > 35 |

### Utilization Features

| Column | Type | Description | Derivation |
|--------|------|-------------|------------|
| `high_utilization` | int | High credit utilization | 1 if revol_util > 80 |
| `avg_bal_per_account` | float | Average balance per account | revol_bal / open_acc |
| `account_utilization` | float | Fraction of accounts open | open_acc / total_acc |

### Loan Features

| Column | Type | Description | Derivation |
|--------|------|-------------|------------|
| `term_months` | int | Loan term in months | Extracted from term (36 or 60) |
| `grade_num` | int | Numeric grade (1-7) | A=1, B=2, C=3, D=4, E=5, F=6, G=7 |
| `rate_bucket` | str | Interest rate category | Binned: Low (<10%), Medium (10-15%), High (15-20%), Very High (20-25%), Extreme (>25%) |
| `is_long_term` | int | 60-month loan | 1 if term_months == 60 |

### Stability Features

| Column | Type | Description | Derivation |
|--------|------|-------------|------------|
| `emp_length_years` | float | Employment length in years | Mapped from emp_length (0.5 to 10) |
| `is_homeowner` | int | Owns or has mortgage | 1 if home_ownership in (OWN, MORTGAGE) |
| `has_mortgage` | int | Has mortgage accounts | 1 if mort_acc > 0 |
| `stable_employment` | int | Long employment tenure | 1 if emp_length_years >= 5 |

### Encoded Features

| Column | Type | Description | Derivation |
|--------|------|-------------|------------|
| `home_ownership_enc` | int | Home ownership encoded | RENT=0, MORTGAGE=1, OWN=2 |
| `purpose_risk` | int | Purpose risk level | debt_consolidation=1, small_business=2, home_improvement=0, etc. |

---

## Leakage Columns (Excluded from Modeling)

These columns contain information that would not be available at loan origination time and must NOT be used as model features:

| Column | Reason for Exclusion |
|--------|---------------------|
| `total_pymnt` | Payment made (outcome dependent) |
| `total_rec_prncp` | Principal received (post-origination) |
| `total_rec_int` | Interest received (post-origination) |
| `total_rec_late_fee` | Late fees collected (post-origination) |
| `recoveries` | Collections recovery amount |
| `collection_recovery_fee` | Collection fees |
| `last_pymnt_d` | Last payment date |
| `last_pymnt_amnt` | Last payment amount |
| `last_credit_pull_d` | Last credit check date |
| `last_fico_range_high` | Post-origination FICO (high) |
| `last_fico_range_low` | Post-origination FICO (low) |
| `hardship_flag` | Hardship program indicator |
| `debt_settlement_flag` | Debt settlement indicator |

---

## Important Thresholds

Based on industry standards and EDA findings:

| Metric | Threshold | Risk Interpretation |
|--------|-----------|---------------------|
| FICO Score | < 620 | Subprime / high risk |
| FICO Score | 620-659 | Fair / elevated risk |
| FICO Score | 660-699 | Good / moderate risk |
| FICO Score | 700-739 | Very Good / low risk |
| FICO Score | ≥ 740 | Excellent / minimal risk |
| DTI | > 35% | Elevated default risk |
| Revolving Utilization | > 80% | Credit stress indicator |
| Inquiries (6 mo) | > 2 | Credit seeking behavior |
| Employment Length | < 1 year | Stability concern |

---

## Data Quality Notes

1. **Missing Values**: See `src/data_cleaning.py` for imputation strategy
2. **Outliers**: Income and loan amounts capped at 99th percentile for visualization
3. **Date Range**: Model trained on 2012-2016, tested on 2017-2018
4. **Sample Size**: Full dataset ~2.2M rows, sampled to 500K for modeling
