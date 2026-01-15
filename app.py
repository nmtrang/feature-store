"""
Main Streamlit application for ML Platform monitoring dashboard.
"""
from src.utils.metrics import MetricsTracker
from src.utils.drift_detection import ConceptDriftDetector, FeatureDriftDetector
from ui.components.model_dashboard import render_model_dashboard
from ui.components.feature_selector import render_feature_selector
from ui.components.feature_dashboard import render_feature_dashboard
import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

# Check if demo mode (no database connections)
DEMO_MODE = True  # Set to False when databases are configured

# Set page config
st.set_page_config(
    page_title="ML Platform - Feature & Model Monitor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import UI components

if not DEMO_MODE:
    from src.database.connections import HDFSConnection, PostgresConnection
    from src.backend.feature_store import FeatureSet, FeatureStore
    from src.backend.model_registry import ModelRegistry


# Import custom modules


@st.cache_resource
def load_config():
    """Load configuration from YAML file."""
    config_path = Path("config.yaml")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


@st.cache_data
def load_demo_data():
    """Load demo data from files."""
    demo_dir = Path("demo_data")

    if not demo_dir.exists():
        return None

    data = {
        'feature_data': {},
        'models': {},
        'metrics_history': {}
    }

    # Load feature data
    feature_files = {
        'user_engagement_v1': ('user_engagement_reference.parquet', 'user_engagement_current.parquet'),
        'vip_behavior_v1': ('vip_behavior_reference.parquet', 'vip_behavior_current.parquet'),
        'monetization_v1': ('monetization_reference.parquet', 'monetization_current.parquet')
    }

    for feature_set, (ref_file, cur_file) in feature_files.items():
        ref_path = demo_dir / ref_file
        cur_path = demo_dir / cur_file
        if ref_path.exists() and cur_path.exists():
            data['feature_data'][feature_set] = {
                'reference': pd.read_parquet(ref_path),
                'current': pd.read_parquet(cur_path)
            }

    # Load models data
    models_file = demo_dir / "models_data.json"
    if models_file.exists():
        with open(models_file, 'r') as f:
            data['models'] = json.load(f)

    # Load metrics history
    metrics_file = demo_dir / "metrics_history.json"
    if metrics_file.exists():
        with open(metrics_file, 'r') as f:
            data['metrics_history'] = json.load(f)

    return data


@st.cache_resource
def initialize_connections(_config):
    """Initialize database connections."""
    if DEMO_MODE:
        return None, None
    postgres_conn = PostgresConnection(_config['database']['postgres'])
    hdfs_conn = HDFSConnection(_config['database']['hadoop'])
    return postgres_conn, hdfs_conn


@st.cache_resource
def initialize_feature_store(_postgres_conn, _hdfs_conn, _config):
    """Initialize feature store with configured feature sets."""
    if DEMO_MODE:
        return None

    from src.backend.feature_store import FeatureSet, FeatureStore
    feature_store = FeatureStore(_postgres_conn, _hdfs_conn)

    # Register feature sets from config
    for fs_config in _config['feature_store']['feature_sets']:
        feature_set = FeatureSet(
            name=fs_config['name'],
            description=fs_config['description'],
            features=fs_config['features']
        )
        feature_store.register_feature_set(feature_set)

    return feature_store


@st.cache_resource
def initialize_model_registry(_hdfs_conn, _postgres_conn):
    """Initialize model registry."""
    if DEMO_MODE:
        return None
    from src.backend.model_registry import ModelRegistry
    return ModelRegistry(_hdfs_conn, _postgres_conn)


def main():
    """Main application entry point."""

    # Load configuration
    config = load_config()

    # Title and header
    st.title("🎮 ML Platform - Mobile Game Analytics")

    # Check for demo data
    demo_data = load_demo_data() if DEMO_MODE else None

    if DEMO_MODE and demo_data is None:
        st.warning("⚠️ Demo data not found. Please run the data generator first.")
        st.code("python scripts/generate_demo_data.py", language="bash")
        st.info("After generating demo data, refresh this page.")
        return

    if DEMO_MODE:
        st.info("🎯 **Demo Mode**: Using sample data. Set `DEMO_MODE = False` in app.py to use live database connections.")

    st.markdown(
        "Monitor feature distributions, detect drift, and track model performance")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Refresh button
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()

        st.divider()

        # Time range selector
        st.subheader("Time Range")
        time_range = st.selectbox(
            "Select time range",
            ["Last 24 hours", "Last 7 days", "Last 30 days", "Custom"],
            index=1
        )

        if time_range == "Custom":
            start_date = st.date_input("Start date")
            end_date = st.date_input("End date")
        else:
            end_date = datetime.now()
            if time_range == "Last 24 hours":
                start_date = end_date - timedelta(days=1)
            elif time_range == "Last 7 days":
                start_date = end_date - timedelta(days=7)
            else:  # Last 30 days
                start_date = end_date - timedelta(days=30)

        st.divider()

        # About section
        st.subheader("About")
        st.markdown("""
        This platform monitors:
        - **Feature Drift**: Changes in feature distributions
        - **Concept Drift**: Changes in feature-target relationships
        - **Model Performance**: Track accuracy and other metrics
        - **Prediction Drift**: Changes in model predictions
        """)

    try:
        if DEMO_MODE:
            # Use demo data
            feature_store = demo_data
            model_registry = demo_data
        else:
            # Initialize connections
            postgres_conn, hdfs_conn = initialize_connections(config)

            # Initialize feature store and model registry
            feature_store = initialize_feature_store(
                postgres_conn, hdfs_conn, config)
            model_registry = initialize_model_registry(
                hdfs_conn, postgres_conn)

        # Main content tabs
        tab1, tab2 = st.tabs(["📊 Feature Monitoring", "🤖 Model Performance"])

        with tab1:
            st.header("Feature Set Monitoring")

            # Feature selector
            selected_feature_set = render_feature_selector(
                feature_store, config, DEMO_MODE)

            if selected_feature_set:
                # Render feature dashboard
                render_feature_dashboard(
                    feature_store,
                    selected_feature_set,
                    config['drift_detection']['thresholds'],
                    start_date,
                    end_date,
                    DEMO_MODE,
                    config
                )

        with tab2:
            st.header("Model Performance Dashboard")

            # Render model dashboard
            render_model_dashboard(
                model_registry,
                feature_store,
                config['model_monitoring'],
                start_date,
                end_date,
                DEMO_MODE,
                config
            )

    except Exception as e:
        st.error(f"Error initializing application: {e}")
        st.exception(e)


if __name__ == "__main__":
    main()
