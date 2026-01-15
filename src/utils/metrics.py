"""
Model metrics tracking and monitoring utilities.
"""
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


class MetricsTracker:
    """Tracks and computes model performance metrics."""

    @staticmethod
    def calculate_classification_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Calculate classification metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (optional)

        Returns:
            Dictionary of metric names to values
        """
        metrics = {}

        try:
            metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
            metrics['precision'] = float(precision_score(
                y_true, y_pred, average='weighted', zero_division=0))
            metrics['recall'] = float(recall_score(
                y_true, y_pred, average='weighted', zero_division=0))
            metrics['f1_score'] = float(
                f1_score(y_true, y_pred, average='weighted', zero_division=0))

            # Calculate AUC if probabilities are provided
            if y_pred_proba is not None:
                try:
                    if len(np.unique(y_true)) == 2:
                        # Binary classification
                        metrics['auc_roc'] = float(roc_auc_score(
                            y_true, y_pred_proba[:, 1] if y_pred_proba.ndim > 1 else y_pred_proba))
                    else:
                        # Multi-class classification
                        metrics['auc_roc'] = float(roc_auc_score(
                            y_true, y_pred_proba, multi_class='ovr', average='weighted'))

                    metrics['log_loss'] = float(log_loss(y_true, y_pred_proba))
                except Exception as e:
                    logger.warning(f"Could not calculate AUC/log_loss: {e}")

        except Exception as e:
            logger.error(f"Error calculating classification metrics: {e}")

        return metrics

    @staticmethod
    def calculate_regression_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate regression metrics.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            Dictionary of metric names to values
        """
        metrics = {}

        try:
            mse = mean_squared_error(y_true, y_pred)
            metrics['mse'] = float(mse)
            metrics['rmse'] = float(np.sqrt(mse))
            metrics['mae'] = float(mean_absolute_error(y_true, y_pred))
            metrics['r2_score'] = float(r2_score(y_true, y_pred))

            # MAPE (Mean Absolute Percentage Error)
            mask = y_true != 0
            if mask.any():
                mape = np.mean(
                    np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
                metrics['mape'] = float(mape)

        except Exception as e:
            logger.error(f"Error calculating regression metrics: {e}")

        return metrics

    @staticmethod
    def compare_metrics(
        reference_metrics: Dict[str, float],
        current_metrics: Dict[str, float],
        alert_thresholds: Dict[str, float]
    ) -> Dict[str, Dict]:
        """
        Compare current metrics against reference metrics.

        Args:
            reference_metrics: Baseline metrics
            current_metrics: Current metrics
            alert_thresholds: Threshold for each metric (as degradation percentage)

        Returns:
            Dictionary with comparison results
        """
        comparison = {}

        for metric_name in reference_metrics.keys():
            if metric_name not in current_metrics:
                continue

            ref_value = reference_metrics[metric_name]
            cur_value = current_metrics[metric_name]

            # Calculate change
            if ref_value != 0:
                change_pct = ((cur_value - ref_value) / abs(ref_value)) * 100
            else:
                change_pct = 0.0

            # Determine if alert should be raised
            threshold = alert_thresholds.get(f"{metric_name}_drop", 0.05)

            # For metrics where lower is better (e.g., MSE, MAE)
            if metric_name in ['mse', 'rmse', 'mae', 'mape', 'log_loss']:
                alert = change_pct > (threshold * 100)
                improvement = change_pct < 0
            else:
                # For metrics where higher is better (e.g., accuracy, precision)
                alert = change_pct < -(threshold * 100)
                improvement = change_pct > 0

            comparison[metric_name] = {
                'reference_value': ref_value,
                'current_value': cur_value,
                'change_percentage': change_pct,
                'alert': alert,
                'improvement': improvement
            }

        return comparison


class PerformanceLogger:
    """Logs model performance over time."""

    def __init__(self):
        self.performance_history: List[Dict] = []

    def log_performance(
        self,
        model_id: str,
        metrics: Dict[str, float],
        timestamp: Optional[datetime] = None,
        metadata: Optional[Dict] = None
    ):
        """
        Log model performance metrics.

        Args:
            model_id: Model identifier
            metrics: Dictionary of metrics
            timestamp: Timestamp (defaults to now)
            metadata: Additional metadata
        """
        if timestamp is None:
            timestamp = datetime.now()

        log_entry = {
            'model_id': model_id,
            'timestamp': timestamp,
            'metrics': metrics,
            'metadata': metadata or {}
        }

        self.performance_history.append(log_entry)
        logger.info(f"Logged performance for model {model_id}: {metrics}")

    def get_performance_history(
        self,
        model_id: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Retrieve performance history as DataFrame.

        Args:
            model_id: Filter by model ID
            start_date: Filter by start date
            end_date: Filter by end date

        Returns:
            DataFrame with performance history
        """
        if not self.performance_history:
            return pd.DataFrame()

        df = pd.DataFrame(self.performance_history)

        # Apply filters
        if model_id:
            df = df[df['model_id'] == model_id]

        if start_date:
            df = df[df['timestamp'] >= start_date]

        if end_date:
            df = df[df['timestamp'] <= end_date]

        return df

    def get_latest_performance(self, model_id: str) -> Optional[Dict]:
        """Get the most recent performance entry for a model."""
        history = self.get_performance_history(model_id=model_id)

        if history.empty:
            return None

        latest = history.sort_values('timestamp', ascending=False).iloc[0]
        return latest.to_dict()
