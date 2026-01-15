"""
Database Module
===============

SQLite database utilities for storing and retrieving loan data.
"""

import sqlite3
import pandas as pd
from pathlib import Path
from typing import Optional, List


DEFAULT_DB_PATH = Path(__file__).parent.parent / "data" / "loans.db"


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """
    Get SQLite database connection.

    Parameters
    ----------
    db_path : str, optional
        Path to database file

    Returns
    -------
    sqlite3.Connection
        Database connection
    """
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    return sqlite3.connect(db_path)


def create_table(df: pd.DataFrame, table_name: str, db_path: Optional[str] = None) -> None:
    """
    Create or replace table from DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Data to store
    table_name : str
        Name of table
    db_path : str, optional
        Path to database file
    """
    conn = get_connection(db_path)
    df.to_sql(table_name, conn, if_exists='replace', index=False)
    conn.close()
    print(f"Created table '{table_name}' with {len(df):,} rows")


def load_data(
    table_name: str = "loans_features",
    db_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Load data from SQLite table.

    Parameters
    ----------
    table_name : str
        Name of table to load
    db_path : str, optional
        Path to database file

    Returns
    -------
    pd.DataFrame
        Loaded data
    """
    conn = get_connection(db_path)
    df = pd.read_sql(f"SELECT * FROM {table_name}", conn)
    conn.close()
    return df


def execute_query(query: str, db_path: Optional[str] = None) -> pd.DataFrame:
    """
    Execute SQL query and return results.

    Parameters
    ----------
    query : str
        SQL query to execute
    db_path : str, optional
        Path to database file

    Returns
    -------
    pd.DataFrame
        Query results
    """
    conn = get_connection(db_path)
    df = pd.read_sql(query, conn)
    conn.close()
    return df


def get_table_names(db_path: Optional[str] = None) -> List[str]:
    """
    Get list of tables in database.
    """
    conn = get_connection(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row[0] for row in cursor.fetchall()]
    conn.close()
    return tables


def get_default_rate_by_grade(db_path: Optional[str] = None) -> pd.DataFrame:
    """
    Get default rate by loan grade.
    """
    query = """
    SELECT
        grade,
        COUNT(*) as loan_count,
        SUM(is_default) as defaults,
        ROUND(AVG(is_default) * 100, 2) as default_rate_pct,
        ROUND(AVG(int_rate), 2) as avg_int_rate,
        ROUND(AVG(dti), 2) as avg_dti
    FROM loans_features
    GROUP BY grade
    ORDER BY grade
    """
    return execute_query(query, db_path)


def get_default_rate_by_purpose(db_path: Optional[str] = None) -> pd.DataFrame:
    """
    Get default rate by loan purpose.
    """
    query = """
    SELECT
        purpose,
        COUNT(*) as loan_count,
        SUM(is_default) as defaults,
        ROUND(AVG(is_default) * 100, 2) as default_rate_pct
    FROM loans_features
    GROUP BY purpose
    ORDER BY default_rate_pct DESC
    """
    return execute_query(query, db_path)


def get_default_rate_by_state(db_path: Optional[str] = None) -> pd.DataFrame:
    """
    Get default rate by state.
    """
    query = """
    SELECT
        addr_state as state,
        COUNT(*) as loan_count,
        SUM(is_default) as defaults,
        ROUND(AVG(is_default) * 100, 2) as default_rate_pct,
        SUM(loan_amnt) as total_funded
    FROM loans_features
    GROUP BY addr_state
    HAVING COUNT(*) >= 100
    ORDER BY default_rate_pct DESC
    """
    return execute_query(query, db_path)


def get_portfolio_summary(db_path: Optional[str] = None) -> dict:
    """
    Get overall portfolio summary statistics.
    """
    query = """
    SELECT
        COUNT(*) as total_loans,
        SUM(loan_amnt) as total_funded,
        AVG(int_rate) as avg_int_rate,
        AVG(is_default) as default_rate,
        SUM(CASE WHEN is_default = 1 THEN loan_amnt ELSE 0 END) as charged_off_amount
    FROM loans_features
    """
    result = execute_query(query, db_path)
    return result.iloc[0].to_dict()


if __name__ == "__main__":
    # Example: Print table info
    tables = get_table_names()
    print(f"Tables in database: {tables}")

    if 'loans_features' in tables:
        summary = get_portfolio_summary()
        print(f"\nPortfolio Summary:")
        for key, value in summary.items():
            print(f"  {key}: {value:,.2f}" if isinstance(value, float) else f"  {key}: {value:,}")
