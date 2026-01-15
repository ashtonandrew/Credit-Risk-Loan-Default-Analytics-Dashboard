"""
Feature Engineering Module
==========================

Create derived features for credit risk modeling.
All features use origination-time data only (no leakage).
"""

import pandas as pd
import numpy as np
from typing import List, Dict


def create_fico_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create FICO score related features.
    """
    df = df.copy()

    # Average FICO score
    df['fico_score'] = (df['fico_range_low'] + df['fico_range_high']) / 2

    # FICO buckets for segmentation
    df['fico_bucket'] = pd.cut(
        df['fico_score'],
        bins=[0, 619, 659, 699, 739, 850],
        labels=['Very Poor (<620)', 'Fair (620-659)',
                'Good (660-699)', 'Very Good (700-739)', 'Excellent (740+)']
    )

    return df


def create_credit_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features based on credit history.
    """
    df = df.copy()

    # Credit history length in years
    if 'earliest_cr_line' in df.columns and 'issue_d' in df.columns:
        df['credit_history_years'] = (
            (df['issue_d'] - df['earliest_cr_line']).dt.days / 365.25
        )
        # Cap negative values (data quality issues)
        df['credit_history_years'] = df['credit_history_years'].clip(lower=0)
    else:
        df['credit_history_years'] = 0

    # Has derogatory records
    df['has_derogatory'] = (
        (df['pub_rec'] > 0) | (df['delinq_2yrs'] > 0)
    ).astype(int)

    # Many recent inquiries (credit seeking behavior)
    df['many_recent_inquiries'] = (df['inq_last_6mths'] > 2).astype(int)

    return df


def create_affordability_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create affordability/capacity features.
    """
    df = df.copy()

    # Payment-to-income ratio (monthly payment burden)
    df['payment_to_income'] = (df['installment'] * 12) / df['annual_inc'].replace(0, np.nan)
    df['payment_to_income'] = df['payment_to_income'].fillna(0)

    # Loan-to-income ratio
    df['loan_to_income'] = df['loan_amnt'] / df['annual_inc'].replace(0, np.nan)
    df['loan_to_income'] = df['loan_to_income'].fillna(0)

    # Income verification flag
    df['income_verified'] = df['verification_status'].isin(
        ['Verified', 'Source Verified']
    ).astype(int)

    # High DTI flag
    df['high_dti'] = (df['dti'] > 35).astype(int)

    return df


def create_utilization_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create credit utilization features.
    """
    df = df.copy()

    # High utilization flag
    df['high_utilization'] = (df['revol_util'] > 80).astype(int)

    # Average balance per account
    df['avg_bal_per_account'] = df['revol_bal'] / df['open_acc'].replace(0, np.nan)
    df['avg_bal_per_account'] = df['avg_bal_per_account'].fillna(0)

    # Account utilization ratio
    df['account_utilization'] = df['open_acc'] / df['total_acc'].replace(0, np.nan)
    df['account_utilization'] = df['account_utilization'].fillna(0)

    return df


def create_loan_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create loan term related features.
    """
    df = df.copy()

    # Grade as numeric
    grade_map = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
    df['grade_num'] = df['grade'].map(grade_map)

    # Interest rate buckets
    df['rate_bucket'] = pd.cut(
        df['int_rate'],
        bins=[0, 10, 15, 20, 25, 35],
        labels=['Low (<10%)', 'Medium (10-15%)',
                'High (15-20%)', 'Very High (20-25%)', 'Extreme (>25%)']
    )

    # Long term flag (60 months)
    df['is_long_term'] = (df['term_months'] == 60).astype(int)

    return df


def create_stability_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create stability indicator features.
    """
    df = df.copy()

    # Homeowner flag
    df['is_homeowner'] = df['home_ownership'].isin(['OWN', 'MORTGAGE']).astype(int)

    # Has mortgage accounts
    df['has_mortgage'] = (df['mort_acc'] > 0).astype(int)

    # Stable employment (5+ years)
    df['stable_employment'] = (df['emp_length_years'] >= 5).astype(int)

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical variables for modeling.
    """
    df = df.copy()

    # Home ownership encoding
    home_map = {'RENT': 0, 'MORTGAGE': 1, 'OWN': 2, 'OTHER': 0, 'NONE': 0, 'ANY': 0}
    df['home_ownership_enc'] = df['home_ownership'].map(home_map).fillna(0).astype(int)

    # Purpose encoding (frequency-based or target encoding can be added later)
    # For now, just create dummy encoding option
    purpose_risk = {
        'debt_consolidation': 1,
        'credit_card': 1,
        'small_business': 2,
        'home_improvement': 0,
        'major_purchase': 0,
        'car': 0,
        'wedding': 0,
        'vacation': 1,
        'medical': 1,
        'moving': 1,
        'house': 0,
        'renewable_energy': 0,
        'educational': 1,
        'other': 1
    }
    df['purpose_risk'] = df['purpose'].str.lower().map(purpose_risk).fillna(1).astype(int)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Main feature engineering pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned loan data

    Returns
    -------
    pd.DataFrame
        Data with engineered features
    """
    print("=" * 60)
    print("FEATURE ENGINEERING PIPELINE")
    print("=" * 60)

    # Step 1: FICO features
    print("\n[1/7] Creating FICO features...")
    df = create_fico_features(df)

    # Step 2: Credit history features
    print("[2/7] Creating credit history features...")
    df = create_credit_history_features(df)

    # Step 3: Affordability features
    print("[3/7] Creating affordability features...")
    df = create_affordability_features(df)

    # Step 4: Utilization features
    print("[4/7] Creating utilization features...")
    df = create_utilization_features(df)

    # Step 5: Loan features
    print("[5/7] Creating loan features...")
    df = create_loan_features(df)

    # Step 6: Stability features
    print("[6/7] Creating stability features...")
    df = create_stability_features(df)

    # Step 7: Encode categoricals
    print("[7/7] Encoding categorical variables...")
    df = encode_categoricals(df)

    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETE")
    print(f"Total features: {len(df.columns)}")
    print("=" * 60)

    return df


def get_feature_groups() -> Dict[str, List[str]]:
    """
    Return feature groups for analysis and documentation.
    """
    return {
        'credit_profile': [
            'fico_score', 'fico_bucket', 'inq_last_6mths', 'open_acc',
            'total_acc', 'pub_rec', 'pub_rec_bankruptcies', 'delinq_2yrs',
            'credit_history_years', 'has_derogatory', 'many_recent_inquiries'
        ],
        'affordability': [
            'annual_inc', 'dti', 'installment', 'income_verified',
            'payment_to_income', 'loan_to_income', 'high_dti'
        ],
        'loan_terms': [
            'loan_amnt', 'int_rate', 'term_months', 'grade', 'grade_num',
            'sub_grade', 'purpose', 'rate_bucket', 'is_long_term'
        ],
        'utilization': [
            'revol_bal', 'revol_util', 'high_utilization',
            'avg_bal_per_account', 'account_utilization'
        ],
        'stability': [
            'emp_length_years', 'home_ownership', 'is_homeowner',
            'mort_acc', 'has_mortgage', 'stable_employment'
        ],
        'encoded': [
            'home_ownership_enc', 'purpose_risk'
        ]
    }


def get_model_features() -> List[str]:
    """
    Return list of features to use in modeling.
    """
    return [
        # Numeric features
        'fico_score', 'dti', 'annual_inc', 'loan_amnt', 'int_rate',
        'revol_util', 'open_acc', 'inq_last_6mths', 'delinq_2yrs',
        'emp_length_years', 'credit_history_years', 'payment_to_income',
        'loan_to_income', 'revol_bal', 'total_acc', 'mort_acc',
        'pub_rec', 'pub_rec_bankruptcies',

        # Derived flags
        'grade_num', 'term_months', 'high_utilization', 'has_derogatory',
        'income_verified', 'high_dti', 'many_recent_inquiries',
        'is_long_term', 'is_homeowner', 'has_mortgage', 'stable_employment',

        # Encoded
        'home_ownership_enc', 'purpose_risk'
    ]


if __name__ == "__main__":
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description="Engineer features")
    parser.add_argument("--input", type=str, required=True, help="Path to cleaned parquet")
    parser.add_argument("--output", type=str, required=True, help="Path for output parquet")

    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    df_features = engineer_features(df)
    df_features.to_parquet(args.output, index=False)
    print(f"\nSaved to {args.output}")
