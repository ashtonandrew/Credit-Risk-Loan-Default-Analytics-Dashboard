"""
Data Ingestion Module
=====================

Load and sample LendingClub loan data from raw CSV files.
Handles large file processing with chunked reading.
"""

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


# Columns to keep for analysis (reduces memory footprint)
COLUMNS_TO_KEEP = [
    'id', 'loan_amnt', 'term', 'int_rate', 'installment', 'grade', 'sub_grade',
    'emp_title', 'emp_length', 'home_ownership', 'annual_inc', 'verification_status',
    'issue_d', 'loan_status', 'purpose', 'addr_state', 'dti', 'delinq_2yrs',
    'earliest_cr_line', 'fico_range_low', 'fico_range_high', 'inq_last_6mths',
    'open_acc', 'pub_rec', 'revol_bal', 'revol_util', 'total_acc', 'initial_list_status',
    'application_type', 'mort_acc', 'pub_rec_bankruptcies',
    'total_pymnt', 'total_rec_prncp', 'total_rec_int', 'recoveries',
    'last_pymnt_d', 'last_pymnt_amnt', 'last_fico_range_high', 'last_fico_range_low'
]

# Terminal loan statuses (loan outcome is determined)
TERMINAL_STATUSES = ['Fully Paid', 'Charged Off', 'Default']


def load_raw_data(filepath: str, chunksize: int = 100000) -> pd.DataFrame:
    """
    Load raw LendingClub data from CSV, processing in chunks.

    Parameters
    ----------
    filepath : str
        Path to raw CSV file
    chunksize : int
        Number of rows per chunk (default 100000)

    Returns
    -------
    pd.DataFrame
        Concatenated dataframe from all chunks
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    chunks = []
    for chunk in pd.read_csv(filepath, chunksize=chunksize, low_memory=False):
        # Select only needed columns that exist
        existing_cols = [c for c in COLUMNS_TO_KEEP if c in chunk.columns]
        chunks.append(chunk[existing_cols])

    df = pd.concat(chunks, ignore_index=True)
    print(f"Loaded {len(df):,} rows with {len(df.columns)} columns")
    return df


def filter_terminal_statuses(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter to loans with terminal statuses only.

    Excludes 'Current', 'In Grace Period', 'Late' statuses where
    the final outcome is not yet determined.

    Parameters
    ----------
    df : pd.DataFrame
        Raw loan data

    Returns
    -------
    pd.DataFrame
        Filtered to terminal statuses only
    """
    before = len(df)
    df_filtered = df[df['loan_status'].isin(TERMINAL_STATUSES)].copy()
    after = len(df_filtered)
    print(f"Filtered to terminal statuses: {before:,} -> {after:,} rows ({after/before*100:.1f}%)")
    return df_filtered


def create_stratified_sample(
    df: pd.DataFrame,
    n_samples: int = 500000,
    stratify_col: str = 'loan_status',
    random_state: int = 42
) -> pd.DataFrame:
    """
    Create stratified sample of data, preserving class distribution.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset
    n_samples : int
        Target number of samples (default 500000)
    stratify_col : str
        Column to stratify by (default 'loan_status')
    random_state : int
        Random seed for reproducibility

    Returns
    -------
    pd.DataFrame
        Stratified sample
    """
    if len(df) <= n_samples:
        print(f"Dataset size ({len(df):,}) <= target ({n_samples:,}), using full data")
        return df

    df_sample, _ = train_test_split(
        df,
        train_size=n_samples,
        stratify=df[stratify_col],
        random_state=random_state
    )
    print(f"Created stratified sample: {len(df_sample):,} rows")
    print(f"Class distribution:\n{df_sample[stratify_col].value_counts(normalize=True)}")
    return df_sample


def ingest_data(
    raw_filepath: str,
    n_samples: int = 500000,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Main ingestion pipeline: load, filter, sample.

    Parameters
    ----------
    raw_filepath : str
        Path to raw CSV file
    n_samples : int
        Target sample size
    random_state : int
        Random seed

    Returns
    -------
    pd.DataFrame
        Processed sample ready for cleaning
    """
    print("=" * 60)
    print("DATA INGESTION PIPELINE")
    print("=" * 60)

    # Step 1: Load raw data
    print("\n[1/3] Loading raw data...")
    df = load_raw_data(raw_filepath)

    # Step 2: Filter to terminal statuses
    print("\n[2/3] Filtering to terminal statuses...")
    df = filter_terminal_statuses(df)

    # Step 3: Create stratified sample
    print("\n[3/3] Creating stratified sample...")
    df = create_stratified_sample(df, n_samples=n_samples, random_state=random_state)

    print("\n" + "=" * 60)
    print("INGESTION COMPLETE")
    print("=" * 60)

    return df


if __name__ == "__main__":
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description="Ingest LendingClub data")
    parser.add_argument("--input", type=str, required=True, help="Path to raw CSV")
    parser.add_argument("--output", type=str, required=True, help="Path for output parquet")
    parser.add_argument("--samples", type=int, default=500000, help="Target sample size")

    args = parser.parse_args()

    df = ingest_data(args.input, n_samples=args.samples)
    df.to_parquet(args.output, index=False)
    print(f"\nSaved to {args.output}")
