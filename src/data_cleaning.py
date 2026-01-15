"""
Data Cleaning Module
====================

Handle missing values, type conversions, and data quality transformations.
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional


# Target variable definition
TARGET_POSITIVE = ['Charged Off', 'Default']  # is_default = 1
TARGET_NEGATIVE = ['Fully Paid']               # is_default = 0

# Columns known to cause leakage (post-origination data)
LEAKAGE_COLUMNS = [
    'total_pymnt', 'total_rec_prncp', 'total_rec_int', 'total_rec_late_fee',
    'recoveries', 'collection_recovery_fee', 'last_pymnt_d', 'last_pymnt_amnt',
    'last_credit_pull_d', 'last_fico_range_high', 'last_fico_range_low',
    'hardship_flag', 'debt_settlement_flag'
]


def create_target_variable(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create binary target variable: is_default.

    Parameters
    ----------
    df : pd.DataFrame
        Loan data with 'loan_status' column

    Returns
    -------
    pd.DataFrame
        DataFrame with 'is_default' column added
    """
    def map_status(status):
        if status in TARGET_POSITIVE:
            return 1
        elif status in TARGET_NEGATIVE:
            return 0
        else:
            return np.nan

    df = df.copy()
    df['is_default'] = df['loan_status'].apply(map_status)

    # Drop rows with undefined target
    before = len(df)
    df = df.dropna(subset=['is_default'])
    df['is_default'] = df['is_default'].astype(int)
    after = len(df)

    if before != after:
        print(f"Dropped {before - after} rows with undefined target")

    print(f"Target distribution:\n{df['is_default'].value_counts(normalize=True)}")
    return df


def clean_interest_rate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert interest rate from string to float.
    Handles formats like '13.49%' -> 13.49
    """
    df = df.copy()
    if df['int_rate'].dtype == object:
        df['int_rate'] = df['int_rate'].str.replace('%', '').astype(float)
    return df


def clean_term(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract numeric term from string.
    Handles formats like ' 36 months' -> 36
    """
    df = df.copy()
    if df['term'].dtype == object:
        df['term_months'] = df['term'].str.extract(r'(\d+)').astype(int)
    else:
        df['term_months'] = df['term'].astype(int)
    return df


def clean_employment_length(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert employment length to numeric years.
    """
    emp_map = {
        '< 1 year': 0.5, '1 year': 1, '2 years': 2, '3 years': 3,
        '4 years': 4, '5 years': 5, '6 years': 6, '7 years': 7,
        '8 years': 8, '9 years': 9, '10+ years': 10
    }

    df = df.copy()
    df['emp_length_years'] = df['emp_length'].map(emp_map).fillna(0)
    return df


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse date columns to datetime.
    """
    df = df.copy()

    date_columns = ['issue_d', 'earliest_cr_line', 'last_pymnt_d', 'last_credit_pull_d']

    for col in date_columns:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format='mixed', errors='coerce')

    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values according to strategy.

    Strategy:
    - Numeric critical (annual_inc, fico): Drop rows
    - Numeric non-critical: Fill with median
    - Categorical: Fill with 'Unknown'
    """
    df = df.copy()

    # Critical fields - drop if missing
    critical_fields = ['annual_inc', 'fico_range_low', 'fico_range_high', 'loan_amnt']
    before = len(df)
    df = df.dropna(subset=[c for c in critical_fields if c in df.columns])
    after = len(df)
    if before != after:
        print(f"Dropped {before - after} rows with missing critical fields")

    # Numeric fields - fill with median
    numeric_fill = ['dti', 'revol_util', 'open_acc', 'total_acc', 'mort_acc',
                    'pub_rec', 'pub_rec_bankruptcies', 'delinq_2yrs', 'inq_last_6mths']

    for col in numeric_fill:
        if col in df.columns:
            median_val = df[col].median()
            null_count = df[col].isnull().sum()
            if null_count > 0:
                df[col] = df[col].fillna(median_val)
                print(f"Filled {null_count} nulls in '{col}' with median {median_val:.2f}")

    # Categorical fields - fill with 'Unknown'
    categorical_fill = ['emp_title', 'emp_length', 'home_ownership', 'purpose']

    for col in categorical_fill:
        if col in df.columns:
            null_count = df[col].isnull().sum()
            if null_count > 0:
                df[col] = df[col].fillna('Unknown')
                print(f"Filled {null_count} nulls in '{col}' with 'Unknown'")

    return df


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize column names: lowercase, underscores.
    """
    df.columns = df.columns.str.lower().str.strip().str.replace(' ', '_')
    return df


def remove_leakage_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove columns that could cause data leakage.
    """
    df = df.copy()
    cols_to_drop = [c for c in LEAKAGE_COLUMNS if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        print(f"Removed {len(cols_to_drop)} leakage columns: {cols_to_drop}")
    return df


def clean_data(df: pd.DataFrame, remove_leakage: bool = True) -> pd.DataFrame:
    """
    Main cleaning pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Raw sampled data
    remove_leakage : bool
        Whether to remove leakage columns (default True)

    Returns
    -------
    pd.DataFrame
        Cleaned data ready for feature engineering
    """
    print("=" * 60)
    print("DATA CLEANING PIPELINE")
    print("=" * 60)

    # Step 1: Standardize column names
    print("\n[1/8] Standardizing column names...")
    df = standardize_column_names(df)

    # Step 2: Create target variable
    print("\n[2/8] Creating target variable...")
    df = create_target_variable(df)

    # Step 3: Parse dates
    print("\n[3/8] Parsing date columns...")
    df = parse_dates(df)

    # Step 4: Clean interest rate
    print("\n[4/8] Cleaning interest rate...")
    df = clean_interest_rate(df)

    # Step 5: Clean term
    print("\n[5/8] Cleaning term...")
    df = clean_term(df)

    # Step 6: Clean employment length
    print("\n[6/8] Cleaning employment length...")
    df = clean_employment_length(df)

    # Step 7: Handle missing values
    print("\n[7/8] Handling missing values...")
    df = handle_missing_values(df)

    # Step 8: Remove leakage columns (optional)
    if remove_leakage:
        print("\n[8/8] Removing leakage columns...")
        df = remove_leakage_columns(df)
    else:
        print("\n[8/8] Skipping leakage removal (keep for EDA)")

    print("\n" + "=" * 60)
    print("CLEANING COMPLETE")
    print(f"Final shape: {df.shape}")
    print("=" * 60)

    return df


def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate summary of missing values.
    """
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)

    summary = pd.DataFrame({
        'missing_count': missing,
        'missing_pct': missing_pct,
        'dtype': df.dtypes
    })

    return summary[summary['missing_count'] > 0].sort_values('missing_pct', ascending=False)


if __name__ == "__main__":
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description="Clean loan data")
    parser.add_argument("--input", type=str, required=True, help="Path to input parquet")
    parser.add_argument("--output", type=str, required=True, help="Path for output parquet")

    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    df_clean = clean_data(df)
    df_clean.to_parquet(args.output, index=False)
    print(f"\nSaved to {args.output}")
