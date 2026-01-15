"""
Model performance dashboard component.
"""
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src.utils.metrics import MetricsTracker


def render_model_dashboard(
    model_registry,
    feature_store,
    monitoring_config: dict,
    start_date: datetime,
    end_date: datetime,
    demo_mode: bool = False,
    config: dict = None
):
    """
    Render model performance monitoring dashboard.

    Args:
        model_registry: ModelRegistry instance or demo data dict
        feature_store: FeatureStore instance or demo data dict
        monitoring_config: Model monitoring configuration
        start_date: Start date for data
        end_date: End date for data
        demo_mode: Whether in demo mode
        config: Configuration dictionary
    """

    # Get feature sets
    if demo_mode:
        feature_sets = [fs['name']
                        for fs in config['feature_store']['feature_sets']]
    else:
        feature_sets = feature_store.list_feature_sets()

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_feature_set = st.selectbox(
            "Filter by Feature Set",
            options=["All"] + feature_sets,
            key="model_feature_set_filter"
        )

    # Get models
    if demo_mode:
        models_data = model_registry.get('models', {})
        if selected_feature_set == "All":
            models = list(models_data.values())
        else:
            models = [m for m in models_data.values()
                      if m['feature_set'] == selected_feature_set]
    else:
        if selected_feature_set == "All":
            models = model_registry.list_models()
        else:
            models = model_registry.get_models_by_feature_set(
                selected_feature_set)

    if not models:
        st.warning("No models found for the selected feature set")
        return

    with col2:
        st.metric("Total Models", len(models))

    st.divider()

    # Model performance overview
    st.subheader("🎯 Model Performance Overview")

    # Create performance summary table
    model_summaries = []
    for model in models:
        if demo_mode:
            # Calculate metrics from predictions
            if 'predictions' in model and 'actuals' in model:
                metrics_tracker = MetricsTracker()
                predictions = np.array(model['predictions'])
                actuals = np.array(model['actuals'])

                if model['model_type'] == 'classification':
                    metrics = metrics_tracker.calculate_classification_metrics(
                        actuals, predictions
                    )
                else:
                    metrics = metrics_tracker.calculate_regression_metrics(
                        actuals, predictions
                    )
            else:
                metrics = {}

            model_summaries.append({
                "Model Name": model['name'],
                "Version": model['version'],
                "Type": model['model_type'].capitalize(),
                "Feature Set": model['feature_set'],
                "Framework": model['framework'],
                **{k.upper(): f"{v:.4f}" for k, v in metrics.items()},
                "Created": model['created_at'][:10] if isinstance(model['created_at'], str) else model['created_at'].strftime("%Y-%m-%d")
            })
        else:
            metrics = model.metrics
            model_summaries.append({
                "Model Name": model.name,
                "Version": model.version,
                "Type": model.model_type.capitalize(),
                "Feature Set": model.feature_set,
                "Framework": model.framework,
                **{k.upper(): f"{v:.4f}" for k, v in metrics.items()},
                "Created": model.created_at.strftime("%Y-%m-%d")
            })

    summary_df = pd.DataFrame(model_summaries)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.divider()

    # Select model for detailed view
    st.subheader("📊 Detailed Model Analysis")

    model_names = []
    for model in models:
        if demo_mode:
            model_names.append(f"{model['name']} (v{model['version']})")
        else:
            model_names.append(f"{model.name} (v{model.version})")

    selected_model_name = st.selectbox(
        "Select model for detailed analysis", options=model_names)

    if selected_model_name:
        # Parse model name and version
        model_name_parts = selected_model_name.split(" (v")
        model_name = model_name_parts[0]
        model_version = model_name_parts[1].rstrip(")")

        # Find the model
        selected_model = None
        for model in models:
            if demo_mode:
                if model['name'] == model_name and model['version'] == model_version:
                    selected_model = model
                    break
            else:
                if model.name == model_name and model.version == model_version:
                    selected_model = model
                    break

        if selected_model:
            # Model details
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown("**Model Information**")
                if demo_mode:
                    st.text(f"ID: {selected_model['model_id']}")
                    st.text(f"Type: {selected_model['model_type']}")
                    st.text(f"Framework: {selected_model['framework']}")
                else:
                    st.text(f"ID: {selected_model.model_id}")
                    st.text(f"Type: {selected_model.model_type}")
                    st.text(f"Framework: {selected_model.framework}")

            with col2:
                st.markdown("**Feature Set**")
                if demo_mode:
                    st.text(selected_model['feature_set'])
                    feature_config = next((fs for fs in config['feature_store']['feature_sets']
                                          if fs['name'] == selected_model['feature_set']), None)
                    if feature_config:
                        st.text(f"Features: {len(feature_config['features'])}")
                else:
                    st.text(selected_model.feature_set)
                    feature_set = feature_store.get_feature_set(
                        selected_model.feature_set)
                    if feature_set:
                        st.text(f"Features: {len(feature_set.features)}")

            with col3:
                st.markdown("**Timeline**")
                if demo_mode:
                    created_at = selected_model['created_at'][:10] if isinstance(
                        selected_model['created_at'], str) else selected_model['created_at'].strftime("%Y-%m-%d")
                    st.text(f"Created: {created_at}")
                else:
                    st.text(
                        f"Created: {selected_model.created_at.strftime('%Y-%m-%d')}")
                    st.text(
                        f"Updated: {selected_model.updated_at.strftime('%Y-%m-%d')}")

            if demo_mode and 'description' in selected_model:
                st.markdown(
                    f"**Description:** {selected_model['description']}")
            elif not demo_mode and selected_model.description:
                st.markdown(f"**Description:** {selected_model.description}")

            st.divider()

        # Current metrics
        st.subheader("📈 Current Performance Metrics")

        # Get metrics
        if demo_mode:
            # Calculate metrics from predictions
            if 'predictions' in selected_model and 'actuals' in selected_model:
                metrics_tracker = MetricsTracker()
                predictions = np.array(selected_model['predictions'])
                actuals = np.array(selected_model['actuals'])

                if selected_model['model_type'] == 'classification':
                    metrics = metrics_tracker.calculate_classification_metrics(
                        actuals, predictions
                    )
                else:
                    metrics = metrics_tracker.calculate_regression_metrics(
                        actuals, predictions
                    )
            else:
                metrics = {}
        else:
            metrics = selected_model.metrics

        # Determine metric categories based on model type
        model_type = selected_model['model_type'] if demo_mode else selected_model.model_type
        if model_type == "classification":
            primary_metrics = ['accuracy',
                               'precision', 'recall', 'f1_score']
            secondary_metrics = ['auc_roc', 'log_loss']
        else:
            primary_metrics = ['r2_score', 'mae', 'rmse']
            secondary_metrics = ['mse', 'mape']

        # Display primary metrics
        cols = st.columns(len(primary_metrics))
        for idx, metric in enumerate(primary_metrics):
            if metric in metrics:
                with cols[idx]:
                    # Determine if metric is good when high or low
                    is_higher_better = metric not in [
                        'log_loss', 'mse', 'rmse', 'mae', 'mape']

                    st.metric(
                        metric.upper().replace('_', ' '),
                        f"{metrics[metric]:.4f}"
                    )

        # Display secondary metrics if available
        if any(m in metrics for m in secondary_metrics):
            st.markdown("**Additional Metrics**")
            cols = st.columns(len(secondary_metrics))
            for idx, metric in enumerate(secondary_metrics):
                if metric in metrics:
                    with cols[idx]:
                        st.metric(
                            metric.upper().replace('_', ' '),
                            f"{metrics[metric]:.4f}"
                        )

        # Metrics history (if available)
        st.divider()
        st.subheader("📉 Performance Trends")

        try:
            if demo_mode:
                # Load metrics history from demo data
                model_id = selected_model['model_id']
                if model_id in model_registry.get('metrics_history', {}):
                    history_data = model_registry['metrics_history'][model_id]
                    history = pd.DataFrame(history_data)
                    history['timestamp'] = pd.to_datetime(history['timestamp'])
                else:
                    history = pd.DataFrame()
            else:
                history = model_registry.get_model_metrics_history(
                    selected_model.model_id)

            if not history.empty and 'timestamp' in history.columns:
                # Plot metrics over time
                metric_columns = [col for col in history.columns if col not in [
                    'model_id', 'timestamp']]

                if metric_columns:
                    selected_metrics = st.multiselect(
                        "Select metrics to plot",
                        options=metric_columns,
                        default=metric_columns[:3] if len(
                            metric_columns) >= 3 else metric_columns
                    )

                    if selected_metrics:
                        fig = go.Figure()

                        for metric in selected_metrics:
                            fig.add_trace(go.Scatter(
                                x=history['timestamp'],
                                y=history[metric],
                                mode='lines+markers',
                                name=metric.upper()
                            ))

                        fig.update_layout(
                            height=400,
                            xaxis_title="Time",
                            yaxis_title="Metric Value",
                            hovermode='x unified'
                        )

                        st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No metric history available")
            else:
                st.info("No performance history available for this model")

        except Exception as e:
            st.warning(f"Could not load performance history: {e}")

        # Performance alerts
        st.divider()
        st.subheader("⚠️ Performance Alerts")

        alert_thresholds = monitoring_config.get('alert_thresholds', {})

        alerts = []
        for metric_name, threshold in alert_thresholds.items():
            # Extract metric name from threshold key (e.g., 'accuracy_drop' -> 'accuracy')
            base_metric = metric_name.replace(
                '_drop', '').replace('_increase', '')

            if base_metric in metrics:
                metric_value = metrics[base_metric]

                # Simple alert logic (can be enhanced with historical comparison)
                if 'drop' in metric_name and metric_value < (1 - threshold):
                    alerts.append({
                        "Metric": base_metric.upper(),
                        "Current Value": f"{metric_value:.4f}",
                        "Threshold": f"{threshold:.2%} drop",
                        "Status": "🔴 Warning"
                    })
                elif 'increase' in metric_name and metric_value > threshold:
                    alerts.append({
                        "Metric": base_metric.upper(),
                        "Current Value": f"{metric_value:.4f}",
                        "Threshold": f"{threshold:.2%} increase",
                        "Status": "🔴 Warning"
                    })

        if alerts:
            alert_df = pd.DataFrame(alerts)
            st.dataframe(alert_df, use_container_width=True,
                         hide_index=True)
        else:
            st.success(
                "✅ No performance alerts. All metrics within acceptable ranges.")

    # Model comparison
    st.divider()
    st.subheader("🔄 Model Comparison")

    if len(models) > 1:
        # Select models to compare
        comparison_models = st.multiselect(
            "Select models to compare",
            options=model_names,
            default=model_names[:min(3, len(model_names))]
        )

        if len(comparison_models) >= 2:
            # Extract metrics for comparison
            comparison_data = []

            for model_name_full in comparison_models:
                model_name_parts = model_name_full.split(" (v")
                model_name = model_name_parts[0]
                model_version = model_name_parts[1].rstrip(")")

                for model in models:
                    if demo_mode:
                        if model['name'] == model_name and model['version'] == model_version:
                            # Calculate metrics for demo mode
                            if 'predictions' in model and 'actuals' in model:
                                metrics_tracker = MetricsTracker()
                                predictions = np.array(model['predictions'])
                                actuals = np.array(model['actuals'])

                                if model['model_type'] == 'classification':
                                    metrics = metrics_tracker.calculate_classification_metrics(
                                        actuals, predictions
                                    )
                                else:
                                    metrics = metrics_tracker.calculate_regression_metrics(
                                        actuals, predictions
                                    )

                                for metric_name, metric_value in metrics.items():
                                    comparison_data.append({
                                        "Model": model_name_full,
                                        "Metric": metric_name.upper(),
                                        "Value": metric_value
                                    })
                    else:
                        if model.name == model_name and model.version == model_version:
                            for metric_name, metric_value in model.metrics.items():
                                comparison_data.append({
                                    "Model": model_name_full,
                                    "Metric": metric_name.upper(),
                                    "Value": metric_value
                                })

            comparison_df = pd.DataFrame(comparison_data)

            # Plot comparison
            if not comparison_df.empty:
                # Get unique metrics
                unique_metrics = comparison_df['Metric'].unique()

                selected_comparison_metric = st.selectbox(
                    "Select metric to compare",
                    options=unique_metrics
                )

                metric_data = comparison_df[comparison_df['Metric']
                                            == selected_comparison_metric]

                fig = px.bar(
                    metric_data,
                    x='Model',
                    y='Value',
                    title=f"{selected_comparison_metric} Comparison",
                    text='Value'
                )
                fig.update_traces(
                    texttemplate='%{text:.4f}', textposition='outside')
                fig.update_layout(height=400)

                st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Add more models to enable comparison")
