"""
Generate demo data for the ML Platform dashboard.
Creates realistic mobile game analytics data with drift scenarios.
"""
import json
import pickle
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


def generate_game_analytics_data(n_samples=5000, date_offset_days=0, drift_factor=1.0):
    """
    Generate realistic mobile game analytics data.

    Args:
        n_samples: Number of samples to generate
        date_offset_days: Days to offset from current date (negative for past)
        drift_factor: Multiplier to introduce drift (1.0 = no drift, >1.0 = higher values)
    """
    np.random.seed(42 + date_offset_days)

    base_date = datetime.now() - timedelta(days=abs(date_offset_days))

    # User engagement features
    data = pd.DataFrame({
        'user_id': range(n_samples),
        'session_count_7d': np.maximum(1, np.random.poisson(10 * drift_factor, n_samples)),
        'avg_session_duration': np.maximum(1, np.random.gamma(5, 2 * drift_factor, n_samples)),
        'days_since_install': np.random.randint(1, 365, n_samples),
        'purchase_count': np.maximum(0, np.random.poisson(2 * drift_factor, n_samples)),
        'total_spend': np.maximum(0, np.random.gamma(2, 50 * drift_factor, n_samples)),
        'created_at': [base_date - timedelta(hours=i % 168) for i in range(n_samples)]
    })

    # VIP behavior features
    data['premium_item_purchases'] = np.maximum(
        0, np.random.poisson(1.5 * drift_factor, n_samples))
    data['guild_activity_score'] = np.maximum(
        0, np.random.gamma(3, 10 * drift_factor, n_samples))
    data['daily_login_streak'] = np.maximum(
        0, np.random.poisson(7 * drift_factor, n_samples))
    data['friend_count'] = np.maximum(
        0, np.random.poisson(15 * drift_factor, n_samples))
    data['level_progression'] = np.maximum(
        1, np.random.randint(1, 100, n_samples))

    # Monetization features
    data['revenue_7d'] = np.maximum(
        0, np.random.gamma(2, 30 * drift_factor, n_samples))
    data['revenue_30d'] = data['revenue_7d'] * \
        np.random.uniform(3, 5, n_samples)
    data['avg_transaction_value'] = np.where(
        data['purchase_count'] > 0,
        data['total_spend'] / data['purchase_count'],
        0
    )
    data['purchase_frequency'] = data['purchase_count'] / \
        np.maximum(1, data['days_since_install'])
    data['time_to_first_purchase'] = np.random.randint(0, 30, n_samples)

    return data


def generate_model_predictions(data, model_type='ltv'):
    """Generate model predictions and actuals."""
    np.random.seed(42)

    if model_type == 'ltv':
        # LTV prediction (regression)
        true_ltv = (
            data['total_spend'] * 1.5 +
            data['session_count_7d'] * 5 +
            np.random.normal(0, 50, len(data))
        )
        predicted_ltv = true_ltv + np.random.normal(0, 30, len(data))
        return predicted_ltv, true_ltv

    elif model_type == 'vip':
        # VIP prediction (classification)
        vip_probability = (
            (data['total_spend'] > 100).astype(float) * 0.4 +
            (data['session_count_7d'] > 15).astype(float) * 0.3 +
            (data['purchase_count'] > 3).astype(float) * 0.3
        )
        true_vip = (vip_probability +
                    np.random.normal(0, 0.1, len(data))) > 0.5
        predicted_vip = (vip_probability +
                         np.random.normal(0, 0.15, len(data))) > 0.5
        return predicted_vip.astype(int), true_vip.astype(int)

    else:  # churn
        # Churn prediction (classification)
        churn_probability = (
            (data['session_count_7d'] < 5).astype(float) * 0.4 +
            (data['days_since_install'] > 180).astype(float) * 0.3 +
            (data['purchase_count'] == 0).astype(float) * 0.3
        )
        true_churn = (churn_probability +
                      np.random.normal(0, 0.1, len(data))) > 0.5
        predicted_churn = (churn_probability +
                           np.random.normal(0, 0.15, len(data))) > 0.5
        return predicted_churn.astype(int), true_churn.astype(int)


def create_demo_data_structure():
    """Create complete demo data structure."""

    print("🎮 Generating ML Platform Demo Data...")
    print("=" * 60)

    # Create data directory
    data_dir = Path("demo_data")
    data_dir.mkdir(exist_ok=True)

    # 1. Generate feature data with temporal progression
    print("\n📊 Generating feature data...")

    # Reference data (30 days ago) - baseline
    print("  - Reference data (30 days ago)...")
    reference_data = generate_game_analytics_data(
        n_samples=3000,
        date_offset_days=30,
        drift_factor=1.0
    )
    reference_data.to_parquet(data_dir / "user_engagement_reference.parquet")

    # Current data (last 7 days) - with some drift
    print("  - Current data (with drift)...")
    current_data = generate_game_analytics_data(
        n_samples=3000,
        date_offset_days=3,
        drift_factor=1.3  # 30% increase to simulate drift
    )
    current_data.to_parquet(data_dir / "user_engagement_current.parquet")

    # VIP behavior data
    print("  - VIP behavior features...")
    vip_reference = generate_game_analytics_data(
        n_samples=2000, date_offset_days=30, drift_factor=1.0)
    vip_current = generate_game_analytics_data(
        n_samples=2000, date_offset_days=3, drift_factor=1.2)
    vip_reference.to_parquet(data_dir / "vip_behavior_reference.parquet")
    vip_current.to_parquet(data_dir / "vip_behavior_current.parquet")

    # Monetization data
    print("  - Monetization features...")
    mon_reference = generate_game_analytics_data(
        n_samples=2500, date_offset_days=30, drift_factor=1.0)
    mon_current = generate_game_analytics_data(
        n_samples=2500, date_offset_days=3, drift_factor=1.1)
    mon_reference.to_parquet(data_dir / "monetization_reference.parquet")
    mon_current.to_parquet(data_dir / "monetization_current.parquet")

    # 2. Generate model data and metrics
    print("\n🤖 Generating model predictions and metrics...")

    models_data = {}

    # LTV Prediction Model (Regression)
    print("  - LTV prediction model...")
    ltv_pred, ltv_true = generate_model_predictions(current_data, 'ltv')
    models_data['ltv_predictor_v1'] = {
        'model_id': 'ltv_predictor_v1',
        'name': 'ltv_predictor',
        'version': '1.0',
        'feature_set': 'user_engagement_v1',
        'model_type': 'regression',
        'framework': 'xgboost',
        'description': 'XGBoost model for 30-day LTV prediction',
        'predictions': ltv_pred,
        'actuals': ltv_true,
        'created_at': (datetime.now() - timedelta(days=60)).isoformat()
    }

    # VIP Prediction Model (Classification)
    print("  - VIP prediction model...")
    vip_pred, vip_true = generate_model_predictions(vip_current, 'vip')
    models_data['vip_predictor_v2'] = {
        'model_id': 'vip_predictor_v2',
        'name': 'vip_predictor',
        'version': '2.0',
        'feature_set': 'vip_behavior_v1',
        'model_type': 'classification',
        'framework': 'sklearn',
        'description': 'Random Forest model for VIP player identification',
        'predictions': vip_pred,
        'actuals': vip_true,
        'created_at': (datetime.now() - timedelta(days=45)).isoformat()
    }

    # Churn Prediction Model (Classification)
    print("  - Churn prediction model...")
    churn_pred, churn_true = generate_model_predictions(current_data, 'churn')
    models_data['churn_predictor_v1'] = {
        'model_id': 'churn_predictor_v1',
        'name': 'churn_predictor',
        'version': '1.5',
        'feature_set': 'user_engagement_v1',
        'model_type': 'classification',
        'framework': 'lightgbm',
        'description': 'LightGBM model for 7-day churn prediction',
        'predictions': churn_pred,
        'actuals': churn_true,
        'created_at': (datetime.now() - timedelta(days=30)).isoformat()
    }

    # 3. Generate metrics history (time series)
    print("\n📈 Generating metrics history...")

    metrics_history = {}

    for model_id, model_info in models_data.items():
        print(f"  - {model_info['name']} v{model_info['version']}...")

        # Generate 30 days of daily metrics
        history = []
        for days_ago in range(30, 0, -1):
            timestamp = datetime.now() - timedelta(days=days_ago)

            # Add some variance and degradation over time
            degradation = 1 - (days_ago / 100)  # Slight degradation
            noise = np.random.normal(0, 0.01)

            if model_info['model_type'] == 'classification':
                metrics = {
                    'timestamp': timestamp.isoformat(),
                    'accuracy': min(0.95, 0.85 * degradation + noise),
                    'precision': min(0.93, 0.82 * degradation + noise),
                    'recall': min(0.91, 0.80 * degradation + noise),
                    'f1_score': min(0.92, 0.81 * degradation + noise),
                    'auc_roc': min(0.96, 0.88 * degradation + noise)
                }
            else:  # regression
                base_mae = 120
                base_rmse = 180
                metrics = {
                    'timestamp': timestamp.isoformat(),
                    'mae': max(100, base_mae / degradation + np.random.normal(0, 5)),
                    'rmse': max(150, base_rmse / degradation + np.random.normal(0, 8)),
                    'mse': max(22500, (base_rmse / degradation) ** 2),
                    'r2_score': min(0.90, 0.78 * degradation + noise),
                    'mape': max(8, 12 / degradation + np.random.normal(0, 0.5))
                }

            history.append(metrics)

        metrics_history[model_id] = history

    # Save models data
    with open(data_dir / "models_data.json", 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        models_serializable = {}
        for k, v in models_data.items():
            v_copy = v.copy()
            if 'predictions' in v_copy:
                v_copy['predictions'] = v_copy['predictions'].tolist()
            if 'actuals' in v_copy:
                v_copy['actuals'] = v_copy['actuals'].tolist()
            models_serializable[k] = v_copy

        json.dump(models_serializable, f, indent=2)

    # Save metrics history
    with open(data_dir / "metrics_history.json", 'w') as f:
        json.dump(metrics_history, f, indent=2)

    print("\n✅ Demo data generation complete!")
    print(f"\n📁 Data saved to: {data_dir.absolute()}")
    print("\nGenerated files:")
    print("  - Feature data (6 parquet files)")
    print("  - Model metadata and predictions (models_data.json)")
    print("  - Metrics history (metrics_history.json)")
    print("\n🚀 Run the Streamlit app: streamlit run app.py")
    print("=" * 60)

    return data_dir


if __name__ == "__main__":
    create_demo_data_structure()
