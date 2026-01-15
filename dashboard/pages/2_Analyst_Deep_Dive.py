"""
Analyst Deep Dive Page
======================

Detailed analysis with filters, segmentation, and what-if simulator.
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

st.set_page_config(page_title="Analyst Deep Dive", page_icon="🔍", layout="wide")

st.title("🔍 Analyst Deep Dive")
st.markdown("Detailed analysis with interactive filters and what-if simulation")

try:
    from src.database import load_data
    from src.utils import (
        format_currency, calculate_kpis, whatif_simulator,
        get_segmentation_table, filter_dataframe, GRADE_COLORS
    )

    @st.cache_data
    def get_data():
        return load_data()

    df = get_data()

    # Sidebar Filters
    st.sidebar.header("Filters")

    # Grade filter
    all_grades = sorted(df['grade'].dropna().unique().tolist())
    selected_grades = st.sidebar.multiselect(
        "Loan Grade",
        options=all_grades,
        default=all_grades
    )

    # Purpose filter
    all_purposes = sorted(df['purpose'].dropna().unique().tolist())
    selected_purposes = st.sidebar.multiselect(
        "Loan Purpose",
        options=all_purposes,
        default=all_purposes
    )

    # Term filter
    if 'term_months' in df.columns:
        all_terms = sorted(df['term_months'].dropna().unique().tolist())
        selected_terms = st.sidebar.multiselect(
            "Loan Term (months)",
            options=all_terms,
            default=all_terms
        )
    else:
        selected_terms = []

    # State filter
    if 'addr_state' in df.columns:
        all_states = sorted(df['addr_state'].dropna().unique().tolist())
        selected_states = st.sidebar.multiselect(
            "State (top 10 by volume shown)",
            options=all_states[:10],
            default=[]
        )

    # Apply filters
    filters = {
        'grade': selected_grades,
        'purpose': selected_purposes
    }
    if selected_terms:
        filters['term_months'] = selected_terms
    if selected_states:
        filters['addr_state'] = selected_states

    df_filtered = filter_dataframe(df, filters)

    st.markdown(f"**Showing {len(df_filtered):,} loans** (filtered from {len(df):,} total)")

    st.divider()

    # Tab layout
    tab1, tab2, tab3 = st.tabs(["📊 Segmentation", "📈 Distributions", "🔮 What-If Analysis"])

    with tab1:
        st.markdown("### Segmentation Analysis")

        segment_col = st.selectbox(
            "Segment by:",
            options=['grade', 'purpose', 'home_ownership', 'term_months'],
            index=0
        )

        seg_table = get_segmentation_table(df_filtered, segment_col)
        st.dataframe(seg_table, use_container_width=True)

        # Visualization
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"#### Default Rate by {segment_col.title()}")

            seg_data = df_filtered.groupby(segment_col)['is_default'].mean().reset_index()
            seg_data.columns = [segment_col, 'Default Rate']
            seg_data['Default Rate'] = seg_data['Default Rate'] * 100
            seg_data = seg_data.sort_values('Default Rate', ascending=True)

            fig = px.bar(
                seg_data,
                x='Default Rate',
                y=segment_col,
                orientation='h',
                color='Default Rate',
                color_continuous_scale='RdYlGn_r',
                labels={'Default Rate': 'Default Rate (%)'}
            )
            fig.update_layout(coloraxis_showscale=False, yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown(f"#### Loan Volume by {segment_col.title()}")

            vol_data = df_filtered.groupby(segment_col)['loan_amnt'].sum().reset_index()
            vol_data.columns = [segment_col, 'Total Funded']
            vol_data = vol_data.sort_values('Total Funded', ascending=True)

            fig = px.bar(
                vol_data,
                x='Total Funded',
                y=segment_col,
                orientation='h',
                color_discrete_sequence=['#3498db']
            )
            fig.update_layout(yaxis_title="", xaxis_tickformat='$.2s')
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("### Feature Distributions")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### FICO Score vs Default")

            if 'fico_score' in df_filtered.columns:
                fig = px.histogram(
                    df_filtered,
                    x='fico_score',
                    color='is_default',
                    barmode='overlay',
                    nbins=30,
                    color_discrete_map={0: '#2ecc71', 1: '#e74c3c'},
                    labels={'is_default': 'Default', 'fico_score': 'FICO Score'}
                )
                fig.update_layout(
                    legend_title="Default",
                    xaxis_title="FICO Score",
                    yaxis_title="Count"
                )
                st.plotly_chart(fig, use_container_width=True)

            # FICO vs DTI scatter
            st.markdown("#### FICO Score vs DTI (Sample)")

            if 'fico_score' in df_filtered.columns and 'dti' in df_filtered.columns:
                sample = df_filtered.sample(min(5000, len(df_filtered)))
                fig = px.scatter(
                    sample,
                    x='fico_score',
                    y='dti',
                    color='is_default',
                    opacity=0.5,
                    color_discrete_map={0: '#2ecc71', 1: '#e74c3c'},
                    labels={'is_default': 'Default', 'fico_score': 'FICO Score', 'dti': 'DTI (%)'}
                )
                fig.update_layout(
                    legend_title="Default",
                    xaxis_title="FICO Score",
                    yaxis_title="DTI (%)"
                )
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### DTI Distribution")

            if 'dti' in df_filtered.columns:
                fig = px.histogram(
                    df_filtered,
                    x='dti',
                    color='is_default',
                    barmode='overlay',
                    nbins=30,
                    color_discrete_map={0: '#2ecc71', 1: '#e74c3c'},
                    labels={'is_default': 'Default', 'dti': 'DTI (%)'}
                )
                fig.update_layout(
                    legend_title="Default",
                    xaxis_title="DTI (%)",
                    yaxis_title="Count"
                )
                st.plotly_chart(fig, use_container_width=True)

            # Interest Rate Distribution
            st.markdown("#### Interest Rate Distribution")

            if 'int_rate' in df_filtered.columns:
                fig = px.histogram(
                    df_filtered,
                    x='int_rate',
                    color='is_default',
                    barmode='overlay',
                    nbins=30,
                    color_discrete_map={0: '#2ecc71', 1: '#e74c3c'},
                    labels={'is_default': 'Default', 'int_rate': 'Interest Rate (%)'}
                )
                fig.update_layout(
                    legend_title="Default",
                    xaxis_title="Interest Rate (%)",
                    yaxis_title="Count"
                )
                st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.markdown("### What-If Underwriting Simulator")
        st.markdown("Adjust underwriting criteria to see the impact on portfolio risk and volume.")

        col1, col2 = st.columns([1, 2])

        with col1:
            st.markdown("#### Underwriting Criteria")

            min_fico = st.slider(
                "Minimum FICO Score",
                min_value=550,
                max_value=750,
                value=620,
                step=10
            )

            max_dti = st.slider(
                "Maximum DTI (%)",
                min_value=10,
                max_value=50,
                value=40,
                step=5
            )

            excluded_grades = st.multiselect(
                "Exclude Grades",
                options=['E', 'F', 'G'],
                default=[]
            )

            min_income = st.number_input(
                "Minimum Annual Income ($)",
                min_value=0,
                max_value=200000,
                value=0,
                step=10000
            )

        with col2:
            st.markdown("#### Simulation Results")

            # Run simulation
            results = whatif_simulator(
                df_filtered,
                min_fico=min_fico,
                max_dti=max_dti,
                excluded_grades=excluded_grades,
                min_income=min_income
            )

            # Display results
            result_col1, result_col2, result_col3 = st.columns(3)

            with result_col1:
                st.markdown("**Current Portfolio**")
                st.metric("Loans", f"{results['current']['total_loans']:,}")
                st.metric("Default Rate", f"{results['current']['default_rate']*100:.2f}%")
                st.metric("Est. Loss", format_currency(results['current']['estimated_loss']))

            with result_col2:
                st.markdown("**Simulated Portfolio**")
                st.metric("Loans", f"{results['simulated']['total_loans']:,}")
                st.metric("Default Rate", f"{results['simulated']['default_rate']*100:.2f}%")
                st.metric("Est. Loss", format_currency(results['simulated']['estimated_loss']))

            with result_col3:
                st.markdown("**Impact (Delta)**")

                loans_delta_pct = results['deltas']['loans_delta_pct'] * 100
                st.metric(
                    "Loan Volume",
                    f"{loans_delta_pct:+.1f}%",
                    f"{results['deltas']['loans_delta']:+,} loans",
                    delta_color="normal" if results['deltas']['loans_delta'] >= 0 else "inverse"
                )

                st.metric(
                    "Default Rate",
                    f"{results['deltas']['default_rate_delta_pp']:+.2f}pp",
                    delta_color="inverse" if results['deltas']['default_rate_delta_pp'] < 0 else "normal"
                )

                st.metric(
                    "Est. Loss",
                    format_currency(results['deltas']['loss_delta']),
                    delta_color="inverse" if results['deltas']['loss_delta'] < 0 else "normal"
                )

            # Summary
            if results['deltas']['loss_delta'] < 0:
                savings = -results['deltas']['loss_delta']
                volume_loss = -results['deltas']['loans_delta_pct'] * 100
                st.success(f"""
                **Summary:** By tightening criteria (FICO ≥{min_fico}, DTI ≤{max_dti}%),
                you could reduce estimated losses by **{format_currency(savings)}**
                while sacrificing **{volume_loss:.1f}%** of loan volume.
                """)
            else:
                st.info("Current criteria appear optimal or more restrictive than simulated.")

except Exception as e:
    st.error(f"""
    Unable to load data. Please ensure the database is initialized.

    Error: {e}
    """)
