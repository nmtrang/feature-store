"""
Example script demonstrating how to use the ML Platform.
"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.backend.feature_store import FeatureSet, FeatureStore
from src.backend.model_registry import ModelMetadata, ModelRegistry
from src.database.connections import HDFSConnection, PostgresConnection
from src.utils.drift_detection import FeatureDriftDetector
from src.utils.metrics import MetricsTracker


def load_config():
    """Load configuration from YAML file."""
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)


def generate_sample_data(n_samples=1000):
    """Generate sample game analytics data."""
    np.random.seed(42)

    data = pd.DataFrame({
        'user_id': range(n_samples),
        'session_count_7d': np.random.poisson(10, n_samples),
        'avg_session_duration': np.random.gamma(5, 2, n_samples),
        'days_since_install': np.random.randint(1, 365, n_samples),
        'purchase_count': np.random.poisson(2, n_samples),
        'total_spend': np.random.gamma(2, 50, n_samples),
        'created_at': [datetime.now() - timedelta(days=i % 30) for i in range(n_samples)]
    })

    # Create target: VIP user (based on spend and engagement)
    data['is_vip'] = (
        (data['total_spend'] > 100) &
        (data['session_count_7d'] > 10)
    ).astype(int)

    return data


def example_1_feature_store():
    """Example 1: Setting up feature store and saving features."""
    print("=" * 60)
    print("Example 1: Feature Store Setup")
    print("=" * 60)

    # Load config
    config = load_config()

    # Initialize connections
    postgres_conn = PostgresConnection(config['database']['postgres'])
    hdfs_conn = HDFSConnection(config['database']['hadoop'])

    # Create feature store
    feature_store = FeatureStore(postgres_conn, hdfs_conn)

    # Register feature set
    feature_set = FeatureSet(
        name="user_engagement_v1",
        description="User engagement features for VIP prediction",
        features=[
            'session_count_7d',
            'avg_session_duration',
            'days_since_install',
            'purchase_count',
            'total_spend'
        ]
    )
    feature_store.register_feature_set(feature_set)
    print(f"✓ Registered feature set: {feature_set.name}")

    # Generate and save sample data
    data = generate_sample_data(1000)
    feature_store.save_features("user_engagement_v1", data, save_to_hdfs=False)
    print(f"✓ Saved {len(data)} samples to feature store")

    # Retrieve features
    retrieved_data = feature_store.get_features("user_engagement_v1", limit=10)
    print(f"\n✓ Retrieved features (first 5 rows):")
    print(retrieved_data.head())

    # Get feature statistics
    stats = feature_store.get_feature_statistics("user_engagement_v1")
    print(f"\n✓ Feature statistics:")
    for feature, stat_dict in list(stats.items())[:2]:  # Show first 2 features
        print(f"\n  {feature}:")
        for key, value in stat_dict.items():
            print(f"    {key}: {value}")


def example_2_model_registry():
    """Example 2: Training a model and registering it."""
    print("\n" + "=" * 60)
    print("Example 2: Model Training and Registration")
    print("=" * 60)

    # Load config
    config = load_config()

    # Initialize connections
    postgres_conn = PostgresConnection(config['database']['postgres'])
    hdfs_conn = HDFSConnection(config['database']['hadoop'])

    # Initialize model registry
    model_registry = ModelRegistry(hdfs_conn, postgres_conn)

    # Generate training data
    data = generate_sample_data(1000)

    # Prepare features and target
    feature_columns = [
        'session_count_7d',
        'avg_session_duration',
        'days_since_install',
        'purchase_count',
        'total_spend'
    ]
    X = data[feature_columns]
    y = data['is_vip']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    print("\n✓ Training RandomForest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)

    # Calculate metrics
    metrics_tracker = MetricsTracker()
    metrics = metrics_tracker.calculate_classification_metrics(
        y_test.values,
        y_pred,
        y_pred_proba
    )

    print(f"\n✓ Model performance:")
    for metric_name, metric_value in metrics.items():
        print(f"  {metric_name}: {metric_value:.4f}")

    # Create model metadata
    metadata = ModelMetadata(
        model_id="vip_predictor_rf_v1",
        name="vip_predictor",
        version="1.0",
        feature_set="user_engagement_v1",
        model_type="classification",
        framework="sklearn",
        metrics=metrics,
        description="Random Forest model for VIP prediction"
    )

    # Register model (without saving artifact for this example)
    model_id = model_registry.register_model(metadata, model_artifact=None)
    print(f"\n✓ Model registered with ID: {model_id}")

    # List registered models
    models = model_registry.list_models()
    print(f"\n✓ Total registered models: {len(models)}")


def example_3_drift_detection():
    """Example 3: Detecting feature drift."""
    print("\n" + "=" * 60)
    print("Example 3: Drift Detection")
    print("=" * 60)

    # Generate reference (historical) data
    print("\n✓ Generating reference and current data...")
    reference_data = generate_sample_data(1000)

    # Generate current data with drift (higher engagement)
    np.random.seed(100)
    current_data = generate_sample_data(1000)
    current_data['session_count_7d'] = np.random.poisson(15, 1000)  # Increased
    current_data['total_spend'] = np.random.gamma(3, 60, 1000)  # Increased

    # Initialize drift detector
    thresholds = {
        'psi_threshold': 0.2,
        'ks_threshold': 0.1,
        'jsd_threshold': 0.1
    }
    drift_detector = FeatureDriftDetector(thresholds)

    # Detect drift
    features = [
        'session_count_7d',
        'avg_session_duration',
        'days_since_install',
        'purchase_count',
        'total_spend'
    ]

    drift_results = drift_detector.detect_drift(
        reference_data,
        current_data,
        features
    )

    # Display results
    print("\n✓ Drift detection results:")
    print(f"\n{'Feature':<25} {'Type':<12} {'Drift':<10} {'PSI':<10} {'Severity'}")
    print("-" * 70)

    for feature, result in drift_results.items():
        drift_status = "YES" if result['drift_detected'] else "NO"
        psi_value = result.get('psi', 0)
        severity = result.get('severity', 'N/A').upper()

        print(f"{feature:<25} {result['type']:<12} {drift_status:<10} "
              f"{psi_value:<10.3f} {severity}")

    # Count drifted features
    drifted_count = sum(1 for r in drift_results.values()
                        if r['drift_detected'])
    print(f"\n✓ Features with drift: {drifted_count}/{len(features)}")


def example_4_metrics_comparison():
    """Example 4: Comparing model metrics over time."""
    print("\n" + "=" * 60)
    print("Example 4: Model Metrics Comparison")
    print("=" * 60)

    # Simulate baseline metrics
    baseline_metrics = {
        'accuracy': 0.85,
        'precision': 0.82,
        'recall': 0.78,
        'f1_score': 0.80,
        'auc_roc': 0.88
    }

    # Simulate current metrics (with some degradation)
    current_metrics = {
        'accuracy': 0.80,  # Dropped by 5%
        'precision': 0.78,
        'recall': 0.75,
        'f1_score': 0.76,
        'auc_roc': 0.85
    }

    # Alert thresholds
    alert_thresholds = {
        'accuracy_drop': 0.05,
        'precision_drop': 0.05,
        'recall_drop': 0.05
    }

    # Compare metrics
    metrics_tracker = MetricsTracker()
    comparison = metrics_tracker.compare_metrics(
        baseline_metrics,
        current_metrics,
        alert_thresholds
    )

    # Display comparison
    print("\n✓ Metrics comparison:")
    print(
        f"\n{'Metric':<15} {'Baseline':<12} {'Current':<12} {'Change':<12} {'Alert'}")
    print("-" * 65)

    for metric_name, comp in comparison.items():
        baseline = comp['reference_value']
        current = comp['current_value']
        change = comp['change_percentage']
        alert = "⚠️ YES" if comp['alert'] else "✓ NO"

        print(f"{metric_name:<15} {baseline:<12.4f} {current:<12.4f} "
              f"{change:>+10.2f}% {alert}")

    # Count alerts
    alert_count = sum(1 for c in comparison.values() if c['alert'])
    print(f"\n✓ Metrics with alerts: {alert_count}/{len(comparison)}")


def main():
    """Run all examples."""
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 10 + "ML Platform - Usage Examples" + " " * 20 + "║")
    print("╚" + "═" * 58 + "╝")

    try:
        # Run examples
        example_1_feature_store()
        example_2_model_registry()
        example_3_drift_detection()
        example_4_metrics_comparison()

        print("\n" + "=" * 60)
        print("✓ All examples completed successfully!")
        print("=" * 60)
        print("\nNext steps:")
        print("1. Run the Streamlit dashboard: streamlit run app.py")
        print("2. Configure your database connections in .env")
        print("3. Customize feature sets in config.yaml")
        print("=" * 60 + "\n")

    except Exception as e:
        print(f"\n❌ Error running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
