"""
Credit Risk Analytics Dashboard
===============================

Main Streamlit application entry point.
"""

import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Credit Risk Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-top: 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stMetric {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Main title
st.markdown('<p class="main-header">Credit Risk Analytics Dashboard</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Interactive analysis of LendingClub loan portfolio with ML-powered default prediction</p>', unsafe_allow_html=True)

st.divider()

# Welcome content
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("""
    ### Welcome to the Credit Risk Dashboard

    This dashboard provides comprehensive analytics for a consumer lending portfolio,
    including:

    - **Portfolio Overview**: Key metrics and performance indicators
    - **Risk Segmentation**: Analysis by grade, purpose, geography
    - **Default Prediction**: ML model insights and feature importance
    - **What-If Analysis**: Simulate underwriting policy changes

    👈 **Use the sidebar to navigate between pages**
    """)

    st.info("""
    **Getting Started**

    1. Load your loan data (processed LendingClub dataset)
    2. Navigate to 'Executive Summary' for high-level KPIs
    3. Explore 'Analyst Deep Dive' for detailed analysis
    4. Use the What-If simulator to test policy changes
    """)

with col2:
    st.markdown("""
    ### Quick Stats

    After loading data, you'll see:

    - 📊 Default Rate by Grade
    - 💰 Total Funded Amount
    - 📈 Trend Analysis
    - 🗺️ Geographic Distribution
    """)

# Data loading status
st.divider()

st.markdown("### Data Status")

# Check for data
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from src.database import get_table_names, get_portfolio_summary

    tables = get_table_names()

    if 'loans_features' in tables:
        st.success("✅ Loan data loaded successfully!")

        summary = get_portfolio_summary()
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Loans", f"{summary['total_loans']:,.0f}")
        with col2:
            st.metric("Total Funded", f"${summary['total_funded']/1e9:.2f}B")
        with col3:
            st.metric("Default Rate", f"{summary['default_rate']*100:.1f}%")
        with col4:
            st.metric("Avg Interest", f"{summary['avg_int_rate']:.1f}%")
    else:
        st.warning("""
        ⚠️ No loan data found in database.

        To load data, run the data pipeline:
        ```bash
        python src/data_ingestion.py --input data/raw/loans.csv --output data/processed/loans_sample.parquet
        python src/data_cleaning.py --input data/processed/loans_sample.parquet --output data/processed/loans_clean.parquet
        ```

        Or see the notebooks for interactive data loading.
        """)
except Exception as e:
    st.warning(f"Database not initialized yet. Please run the data pipeline first. Error: {e}")

# Footer
st.divider()
st.markdown("""
<div style="text-align: center; color: #888; font-size: 0.9rem;">
    Credit Risk Analytics Dashboard | Built with Streamlit + Plotly<br>
    Data Source: LendingClub (Kaggle)
</div>
""", unsafe_allow_html=True)
