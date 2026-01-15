"""
Utility Functions
=================

Helper functions used across the project.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional


def format_currency(value: float, decimals: int = 0) -> str:
    """Format number as currency string."""
    if value >= 1e9:
        return f"${value/1e9:.1f}B"
    elif value >= 1e6:
        return f"${value/1e6:.1f}M"
    elif value >= 1e3:
        return f"${value/1e3:.1f}K"
    else:
        return f"${value:,.{decimals}f}"


def format_percentage(value: float, decimals: int = 1) -> str:
    """Format decimal as percentage string."""
    return f"{value * 100:.{decimals}f}%"


def format_number(value: float, decimals: int = 0) -> str:
    """Format number with thousands separator."""
    if value >= 1e6:
        return f"{value/1e6:.1f}M"
    elif value >= 1e3:
        return f"{value/1e3:.1f}K"
    else:
        return f"{value:,.{decimals}f}"


def calculate_kpis(df: pd.DataFrame) -> Dict:
    """
    Calculate key performance indicators for dashboard.

    Parameters
    ----------
    df : pd.DataFrame
        Loan data with is_default column

    Returns
    -------
    Dict
        Dictionary of KPIs
    """
    total_loans = len(df)
    total_funded = df['loan_amnt'].sum()
    avg_int_rate = df['int_rate'].mean()
    default_rate = df['is_default'].mean()

    # Charged off amount
    charged_off = df[df['is_default'] == 1]['loan_amnt'].sum()

    # Estimated loss (assuming 30% recovery rate)
    recovery_rate = 0.30
    estimated_loss = charged_off * (1 - recovery_rate)

    return {
        'total_loans': total_loans,
        'total_funded': total_funded,
        'avg_int_rate': avg_int_rate,
        'default_rate': default_rate,
        'charged_off_amount': charged_off,
        'estimated_loss': estimated_loss,
        'loss_rate': estimated_loss / total_funded if total_funded > 0 else 0
    }


def whatif_simulator(
    df: pd.DataFrame,
    min_fico: int = 0,
    max_dti: float = 100,
    excluded_grades: List[str] = None,
    min_income: float = 0
) -> Dict:
    """
    Simulate impact of underwriting changes.

    Parameters
    ----------
    df : pd.DataFrame
        Loan data
    min_fico : int
        Minimum FICO score cutoff
    max_dti : float
        Maximum DTI ratio
    excluded_grades : List[str]
        Grades to exclude (e.g., ['F', 'G'])
    min_income : float
        Minimum annual income

    Returns
    -------
    Dict
        Comparison of current vs simulated metrics
    """
    if excluded_grades is None:
        excluded_grades = []

    # Current portfolio
    current_kpis = calculate_kpis(df)

    # Apply filters
    filtered = df.copy()

    if 'fico_score' in filtered.columns and min_fico > 0:
        filtered = filtered[filtered['fico_score'] >= min_fico]

    if 'dti' in filtered.columns and max_dti < 100:
        filtered = filtered[filtered['dti'] <= max_dti]

    if 'grade' in filtered.columns and excluded_grades:
        filtered = filtered[~filtered['grade'].isin(excluded_grades)]

    if 'annual_inc' in filtered.columns and min_income > 0:
        filtered = filtered[filtered['annual_inc'] >= min_income]

    # Simulated portfolio
    simulated_kpis = calculate_kpis(filtered)

    # Calculate deltas
    deltas = {
        'loans_delta': simulated_kpis['total_loans'] - current_kpis['total_loans'],
        'loans_delta_pct': (simulated_kpis['total_loans'] - current_kpis['total_loans']) / current_kpis['total_loans'] if current_kpis['total_loans'] > 0 else 0,
        'funded_delta': simulated_kpis['total_funded'] - current_kpis['total_funded'],
        'default_rate_delta_pp': (simulated_kpis['default_rate'] - current_kpis['default_rate']) * 100,
        'loss_delta': simulated_kpis['estimated_loss'] - current_kpis['estimated_loss']
    }

    return {
        'current': current_kpis,
        'simulated': simulated_kpis,
        'deltas': deltas,
        'filters_applied': {
            'min_fico': min_fico,
            'max_dti': max_dti,
            'excluded_grades': excluded_grades,
            'min_income': min_income
        }
    }


def get_segmentation_table(
    df: pd.DataFrame,
    segment_col: str
) -> pd.DataFrame:
    """
    Create segmentation summary table.

    Parameters
    ----------
    df : pd.DataFrame
        Loan data
    segment_col : str
        Column to segment by

    Returns
    -------
    pd.DataFrame
        Segmentation summary
    """
    summary = df.groupby(segment_col).agg({
        'loan_amnt': ['count', 'sum', 'mean'],
        'int_rate': 'mean',
        'dti': 'mean',
        'is_default': 'mean'
    }).round(2)

    summary.columns = ['Loan Count', 'Total Funded', 'Avg Loan', 'Avg Rate', 'Avg DTI', 'Default Rate']
    summary = summary.reset_index()

    # Format
    summary['Total Funded'] = summary['Total Funded'].apply(format_currency)
    summary['Avg Loan'] = summary['Avg Loan'].apply(format_currency)
    summary['Avg Rate'] = summary['Avg Rate'].apply(lambda x: f"{x:.2f}%")
    summary['Avg DTI'] = summary['Avg DTI'].apply(lambda x: f"{x:.1f}")
    summary['Default Rate'] = summary['Default Rate'].apply(lambda x: f"{x*100:.2f}%")

    return summary


def filter_dataframe(
    df: pd.DataFrame,
    filters: Dict
) -> pd.DataFrame:
    """
    Apply filters to dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Data to filter
    filters : Dict
        Dictionary of {column: [values]} or {column: (min, max)}

    Returns
    -------
    pd.DataFrame
        Filtered data
    """
    filtered = df.copy()

    for col, values in filters.items():
        if col not in filtered.columns:
            continue

        if isinstance(values, (list, tuple)) and len(values) == 2 and all(isinstance(v, (int, float)) for v in values):
            # Range filter
            filtered = filtered[(filtered[col] >= values[0]) & (filtered[col] <= values[1])]
        elif isinstance(values, list):
            # Categorical filter
            if values:  # Only filter if values provided
                filtered = filtered[filtered[col].isin(values)]
        else:
            # Single value
            filtered = filtered[filtered[col] == values]

    return filtered


# Color schemes for visualizations
RISK_COLORS = {
    'low': '#2ecc71',      # Green
    'medium': '#f39c12',   # Orange
    'high': '#e74c3c',     # Red
    'very_high': '#8e44ad' # Purple
}

GRADE_COLORS = {
    'A': '#27ae60',
    'B': '#2ecc71',
    'C': '#f1c40f',
    'D': '#e67e22',
    'E': '#e74c3c',
    'F': '#c0392b',
    'G': '#8e44ad'
}

# US State codes for mapping
US_STATE_CODES = {
    'AL': 'Alabama', 'AK': 'Alaska', 'AZ': 'Arizona', 'AR': 'Arkansas',
    'CA': 'California', 'CO': 'Colorado', 'CT': 'Connecticut', 'DE': 'Delaware',
    'FL': 'Florida', 'GA': 'Georgia', 'HI': 'Hawaii', 'ID': 'Idaho',
    'IL': 'Illinois', 'IN': 'Indiana', 'IA': 'Iowa', 'KS': 'Kansas',
    'KY': 'Kentucky', 'LA': 'Louisiana', 'ME': 'Maine', 'MD': 'Maryland',
    'MA': 'Massachusetts', 'MI': 'Michigan', 'MN': 'Minnesota', 'MS': 'Mississippi',
    'MO': 'Missouri', 'MT': 'Montana', 'NE': 'Nebraska', 'NV': 'Nevada',
    'NH': 'New Hampshire', 'NJ': 'New Jersey', 'NM': 'New Mexico', 'NY': 'New York',
    'NC': 'North Carolina', 'ND': 'North Dakota', 'OH': 'Ohio', 'OK': 'Oklahoma',
    'OR': 'Oregon', 'PA': 'Pennsylvania', 'RI': 'Rhode Island', 'SC': 'South Carolina',
    'SD': 'South Dakota', 'TN': 'Tennessee', 'TX': 'Texas', 'UT': 'Utah',
    'VT': 'Vermont', 'VA': 'Virginia', 'WA': 'Washington', 'WV': 'West Virginia',
    'WI': 'Wisconsin', 'WY': 'Wyoming', 'DC': 'District of Columbia'
}
