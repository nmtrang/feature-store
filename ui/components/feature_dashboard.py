"""
Feature dashboard component showing distributions and drift detection.
"""
from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.utils.drift_detection import FeatureDriftDetector


def render_feature_dashboard(
    feature_store,
    feature_set_name: str,
    drift_thresholds: dict,
    start_date: datetime,
    end_date: datetime,
    demo_mode: bool = False,
    config: dict = None
):
    """
    Render feature monitoring dashboard with distributions and drift detection.

    Args:
        feature_store: FeatureStore instance or demo data dict
        feature_set_name: Name of the feature set
        drift_thresholds: Drift detection thresholds
        start_date: Start date for data
        end_date: End date for data
        demo_mode: Whether in demo mode
        config: Configuration dictionary
    """

    # Get feature set configuration
    if demo_mode:
        feature_config = next((fs for fs in config['feature_store']['feature_sets']
                              if fs['name'] == feature_set_name), None)
        if not feature_config:
            st.error(f"Feature set {feature_set_name} not found in config")
            return
        feature_names = feature_config['features']
    else:
        feature_set = feature_store.get_feature_set(feature_set_name)
        if not feature_set:
            st.error(f"Feature set {feature_set_name} not found")
            return
        feature_names = feature_set.features

    # Load data
    with st.spinner("Loading feature data..."):
        if demo_mode:
            # Load from demo data
            if feature_set_name in feature_store['feature_data']:
                current_data = feature_store['feature_data'][feature_set_name]['current']
                reference_data = feature_store['feature_data'][feature_set_name]['reference']
            else:
                st.warning(f"No demo data available for {feature_set_name}")
                return
        else:
            # Load from database
            current_data = feature_store.get_features(
                feature_set_name, start_date, end_date, limit=10000)

            if current_data.empty:
                st.warning("No data available for the selected time range")
                return

            # Load reference data (30 days before start_date)
            reference_start = start_date - pd.Timedelta(days=30)
            reference_data = feature_store.get_features(
                feature_set_name,
                reference_start,
                start_date,
                limit=10000
            )

    # Show data summary
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Current Samples", f"{len(current_data):,}")
    with col2:
        st.metric("Reference Samples",
                  f"{len(reference_data):,}" if not reference_data.empty else "N/A")
    with col3:
        st.metric("Features", len(feature_names))
    with col4:
        # Count features with drift
        if not reference_data.empty:
            drift_detector = FeatureDriftDetector(drift_thresholds)
            drift_results = drift_detector.detect_drift(
                reference_data,
                current_data,
                feature_names
            )
            drift_count = sum(1 for r in drift_results.values()
                              if r.get('drift_detected', False))
            st.metric("Features with Drift", drift_count,
                      delta=None, delta_color="inverse")
        else:
            st.metric("Features with Drift", "N/A")

    st.divider()

    # Drift Detection Section
    if not reference_data.empty:
        st.subheader("🔍 Drift Detection Results")

        drift_detector = FeatureDriftDetector(drift_thresholds)
        drift_results = drift_detector.detect_drift(
            reference_data,
            current_data,
            feature_names
        )

        # Create drift summary table
        drift_summary = []
        for feature, result in drift_results.items():
            drift_summary.append({
                "Feature": feature,
                "Type": result['type'],
                "Drift Detected": "🔴 Yes" if result['drift_detected'] else "🟢 No",
                "Severity": result['severity'].upper(),
                "PSI": f"{result.get('psi', 0):.3f}" if 'psi' in result else "N/A",
                "KS Statistic": f"{result.get('ks_statistic', 0):.3f}" if 'ks_statistic' in result else "N/A"
            })

        drift_df = pd.DataFrame(drift_summary)

        # Color code based on drift detection
        def highlight_drift(row):
            if "🔴 Yes" in str(row['Drift Detected']):
                return ['background-color: #ffcccc'] * len(row)
            return [''] * len(row)

        st.dataframe(
            drift_df.style.apply(highlight_drift, axis=1),
            use_container_width=True,
            hide_index=True
        )

    # Feature Distribution Plots
    st.subheader("📈 Feature Distributions")

    # Select feature to visualize
    selected_feature = st.selectbox(
        "Select feature to visualize",
        options=feature_names
    )

    if selected_feature and selected_feature in current_data.columns:
        is_numeric = pd.api.types.is_numeric_dtype(
            current_data[selected_feature])

        if is_numeric:
            # Numeric feature - show histogram
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=("Current Distribution", "Reference vs Current")
            )

            # Current distribution histogram
            fig.add_trace(
                go.Histogram(
                    x=current_data[selected_feature].dropna(),
                    name="Current",
                    nbinsx=50,
                    marker_color='#1f77b4'
                ),
                row=1, col=1
            )

            # Overlaid distributions
            fig.add_trace(
                go.Histogram(
                    x=current_data[selected_feature].dropna(),
                    name="Current",
                    nbinsx=50,
                    marker_color='#1f77b4',
                    opacity=0.7
                ),
                row=1, col=2
            )

            if not reference_data.empty and selected_feature in reference_data.columns:
                fig.add_trace(
                    go.Histogram(
                        x=reference_data[selected_feature].dropna(),
                        name="Reference",
                        nbinsx=50,
                        marker_color='#ff7f0e',
                        opacity=0.7
                    ),
                    row=1, col=2
                )

            fig.update_layout(
                height=400,
                showlegend=True,
                barmode='overlay'
            )
            fig.update_xaxes(title_text=selected_feature)
            fig.update_yaxes(title_text="Count")

            st.plotly_chart(fig, use_container_width=True)

            # Show statistics
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Current Statistics**")
                stats = current_data[selected_feature].describe()
                st.dataframe(stats, use_container_width=True)

            with col2:
                if not reference_data.empty and selected_feature in reference_data.columns:
                    st.markdown("**Reference Statistics**")
                    ref_stats = reference_data[selected_feature].describe()
                    st.dataframe(ref_stats, use_container_width=True)

        else:
            # Categorical feature - show bar chart
            current_counts = current_data[selected_feature].value_counts().head(
                20)

            if not reference_data.empty and selected_feature in reference_data.columns:
                reference_counts = reference_data[selected_feature].value_counts().head(
                    20)

                # Combine for comparison
                comparison_df = pd.DataFrame({
                    'Current': current_counts,
                    'Reference': reference_counts
                }).fillna(0)

                fig = go.Figure(data=[
                    go.Bar(name='Current', x=comparison_df.index,
                           y=comparison_df['Current']),
                    go.Bar(name='Reference', x=comparison_df.index,
                           y=comparison_df['Reference'])
                ])
                fig.update_layout(
                    barmode='group',
                    height=400,
                    xaxis_title=selected_feature,
                    yaxis_title="Count"
                )
            else:
                fig = px.bar(
                    x=current_counts.index,
                    y=current_counts.values,
                    labels={'x': selected_feature, 'y': 'Count'}
                )
                fig.update_layout(height=400)

            st.plotly_chart(fig, use_container_width=True)

    # All features overview
    st.divider()
    st.subheader("📊 All Features Overview")

    # Create a grid of small distribution plots
    num_features = len(feature_names)
    cols_per_row = 3

    for i in range(0, num_features, cols_per_row):
        cols = st.columns(cols_per_row)

        for j, col in enumerate(cols):
            feature_idx = i + j
            if feature_idx < num_features:
                feature = feature_names[feature_idx]

                with col:
                    if feature in current_data.columns:
                        is_numeric = pd.api.types.is_numeric_dtype(
                            current_data[feature])

                        if is_numeric:
                            fig = px.histogram(
                                current_data,
                                x=feature,
                                nbins=30,
                                title=feature
                            )
                        else:
                            counts = current_data[feature].value_counts().head(
                                10)
                            fig = px.bar(x=counts.index,
                                         y=counts.values, title=feature)

                        fig.update_layout(
                            height=250,
                            showlegend=False,
                            margin=dict(l=20, r=20, t=40, b=20)
                        )
                        st.plotly_chart(fig, use_container_width=True)
