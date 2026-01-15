"""
Executive Summary Page
======================

High-level KPIs and visualizations for leadership.
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

st.set_page_config(page_title="Executive Summary", page_icon="📊", layout="wide")

st.title("📊 Executive Summary")
st.markdown("High-level portfolio performance and risk metrics")

# Try to load data
try:
    from src.database import load_data, get_default_rate_by_grade, get_default_rate_by_state
    from src.utils import format_currency, format_percentage, calculate_kpis

    @st.cache_data
    def get_data():
        return load_data()

    df = get_data()

    # KPI Cards
    st.markdown("### Key Performance Indicators")

    kpis = calculate_kpis(df)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Default Rate",
            value=f"{kpis['default_rate']*100:.1f}%",
            delta=None,
            help="Percentage of loans that defaulted"
        )

    with col2:
        st.metric(
            label="Total Funded",
            value=format_currency(kpis['total_funded']),
            delta=None,
            help="Total loan amount funded"
        )

    with col3:
        st.metric(
            label="Avg Interest Rate",
            value=f"{kpis['avg_int_rate']:.1f}%",
            delta=None,
            help="Average interest rate across portfolio"
        )

    with col4:
        st.metric(
            label="Est. Net Loss",
            value=format_currency(kpis['estimated_loss']),
            delta=f"{kpis['loss_rate']*100:.2f}% of funded",
            delta_color="inverse",
            help="Estimated loss after 30% recovery"
        )

    st.divider()

    # Charts Row 1
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Default Rate by Grade")

        grade_data = get_default_rate_by_grade()

        fig = px.bar(
            grade_data,
            x='grade',
            y='default_rate_pct',
            color='default_rate_pct',
            color_continuous_scale=['#27ae60', '#f39c12', '#e74c3c'],
            labels={'default_rate_pct': 'Default Rate (%)', 'grade': 'Loan Grade'},
            text='default_rate_pct'
        )
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(
            showlegend=False,
            coloraxis_showscale=False,
            yaxis_title="Default Rate (%)",
            xaxis_title="Loan Grade"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### Default Rate Trend")

        if 'issue_d' in df.columns:
            df['issue_quarter'] = pd.to_datetime(df['issue_d']).dt.to_period('Q').astype(str)
            trend_data = df.groupby('issue_quarter').agg({
                'is_default': 'mean',
                'loan_amnt': 'count'
            }).reset_index()
            trend_data.columns = ['Quarter', 'Default Rate', 'Loan Count']
            trend_data['Default Rate'] = trend_data['Default Rate'] * 100

            fig = px.area(
                trend_data,
                x='Quarter',
                y='Default Rate',
                labels={'Default Rate': 'Default Rate (%)'},
                color_discrete_sequence=['#3498db']
            )
            fig.update_layout(
                yaxis_title="Default Rate (%)",
                xaxis_title="Origination Quarter"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Date column not available for trend analysis")

    st.divider()

    # Geographic Map
    st.markdown("### Geographic Distribution - Default Rate by State")

    state_data = get_default_rate_by_state()

    fig = px.choropleth(
        state_data,
        locations='state',
        locationmode='USA-states',
        color='default_rate_pct',
        scope='usa',
        color_continuous_scale='RdYlGn_r',
        labels={'default_rate_pct': 'Default Rate (%)'},
        hover_data=['loan_count', 'total_funded']
    )
    fig.update_layout(
        geo=dict(bgcolor='rgba(0,0,0,0)'),
        margin=dict(l=0, r=0, t=0, b=0)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Key Insights
    st.markdown("### Key Insights")

    col1, col2, col3 = st.columns(3)

    with col1:
        # Grade insight
        best_grade = grade_data.iloc[0]
        worst_grade = grade_data.iloc[-1]
        st.info(f"""
        **Grade Risk Spread**

        Grade {worst_grade['grade']} loans default at
        **{worst_grade['default_rate_pct']/best_grade['default_rate_pct']:.1f}x**
        the rate of Grade {best_grade['grade']} loans.
        """)

    with col2:
        # Term insight
        if 'term_months' in df.columns:
            term_rates = df.groupby('term_months')['is_default'].mean()
            if len(term_rates) >= 2:
                rate_60 = term_rates.get(60, 0) * 100
                rate_36 = term_rates.get(36, 0) * 100
                st.info(f"""
                **Loan Term Impact**

                60-month loans have a **{rate_60:.1f}%** default rate
                vs **{rate_36:.1f}%** for 36-month loans
                ({rate_60/rate_36:.1f}x higher risk).
                """)
        else:
            st.info("Term analysis not available")

    with col3:
        # Top purpose insight
        purpose_rates = df.groupby('purpose')['is_default'].mean().sort_values(ascending=False)
        top_purpose = purpose_rates.index[0]
        top_rate = purpose_rates.iloc[0] * 100
        st.info(f"""
        **Riskiest Purpose**

        **{top_purpose.title()}** loans have the highest
        default rate at **{top_rate:.1f}%**.
        """)

except Exception as e:
    st.error(f"""
    Unable to load data. Please ensure the database is initialized.

    Error: {e}

    Run the data pipeline first to load loan data.
    """)
