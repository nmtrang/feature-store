"""
Drift detection utilities for monitoring data and model drift.
Includes concept drift, feature drift, prediction drift, and error drift detection.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import roc_auc_score


class DriftDetector:
    """Base class for drift detection."""

    def __init__(self, thresholds: Dict[str, float]):
        """
        Initialize drift detector.

        Args:
            thresholds: Dictionary of threshold values for different metrics
        """
        self.thresholds = thresholds

    def population_stability_index(
        self,
        reference: pd.Series,
        current: pd.Series,
        bins: int = 10
    ) -> float:
        """
        Calculate Population Stability Index (PSI).

        PSI measures distribution shift between reference and current data.
        PSI < 0.1: No significant change
        0.1 <= PSI < 0.2: Moderate change
        PSI >= 0.2: Significant change

        Args:
            reference: Reference distribution
            current: Current distribution
            bins: Number of bins for discretization

        Returns:
            PSI value
        """
        try:
            # Create bins based on reference data
            breakpoints = np.percentile(
                reference, np.linspace(0, 100, bins + 1))
            breakpoints = np.unique(breakpoints)

            # Calculate distributions
            ref_percents = np.histogram(reference, bins=breakpoints)[
                0] / len(reference)
            cur_percents = np.histogram(current, bins=breakpoints)[
                0] / len(current)

            # Avoid division by zero
            ref_percents = np.where(ref_percents == 0, 0.0001, ref_percents)
            cur_percents = np.where(cur_percents == 0, 0.0001, cur_percents)

            # Calculate PSI
            psi = np.sum((cur_percents - ref_percents) *
                         np.log(cur_percents / ref_percents))

            return float(psi)

        except Exception as e:
            logger.error(f"Error calculating PSI: {e}")
            return 0.0

    def kolmogorov_smirnov_test(
        self,
        reference: pd.Series,
        current: pd.Series
    ) -> Tuple[float, float]:
        """
        Perform Kolmogorov-Smirnov test for distribution comparison.

        Args:
            reference: Reference distribution
            current: Current distribution

        Returns:
            Tuple of (KS statistic, p-value)
        """
        try:
            statistic, pvalue = stats.ks_2samp(reference, current)
            return float(statistic), float(pvalue)
        except Exception as e:
            logger.error(f"Error in KS test: {e}")
            return 0.0, 1.0

    def jensen_shannon_divergence(
        self,
        reference: pd.Series,
        current: pd.Series,
        bins: int = 50
    ) -> float:
        """
        Calculate Jensen-Shannon Divergence between two distributions.

        Args:
            reference: Reference distribution
            current: Current distribution
            bins: Number of bins

        Returns:
            JSD value (0 to 1, where 0 means identical distributions)
        """
        try:
            # Create common bins
            combined = pd.concat([reference, current])
            bin_edges = np.histogram_bin_edges(combined, bins=bins)

            # Calculate histograms
            ref_hist, _ = np.histogram(reference, bins=bin_edges, density=True)
            cur_hist, _ = np.histogram(current, bins=bin_edges, density=True)

            # Normalize to probability distributions
            ref_hist = ref_hist / ref_hist.sum()
            cur_hist = cur_hist / cur_hist.sum()

            # Calculate JSD
            jsd = jensenshannon(ref_hist, cur_hist)

            return float(jsd)

        except Exception as e:
            logger.error(f"Error calculating JSD: {e}")
            return 0.0

    def chi_square_test(
        self,
        reference: pd.Series,
        current: pd.Series
    ) -> Tuple[float, float]:
        """
        Perform Chi-square test for categorical data.

        Args:
            reference: Reference categorical data
            current: Current categorical data

        Returns:
            Tuple of (chi-square statistic, p-value)
        """
        try:
            # Get value counts
            ref_counts = reference.value_counts()
            cur_counts = current.value_counts()

            # Align categories
            all_categories = list(set(ref_counts.index) |
                                  set(cur_counts.index))
            ref_aligned = [ref_counts.get(cat, 0) for cat in all_categories]
            cur_aligned = [cur_counts.get(cat, 0) for cat in all_categories]

            # Perform chi-square test
            statistic, pvalue = stats.chisquare(cur_aligned, ref_aligned)

            return float(statistic), float(pvalue)

        except Exception as e:
            logger.error(f"Error in chi-square test: {e}")
            return 0.0, 1.0


class FeatureDriftDetector(DriftDetector):
    """Detects drift in feature distributions."""

    def detect_drift(
        self,
        reference_data: pd.DataFrame,
        current_data: pd.DataFrame,
        features: List[str]
    ) -> Dict[str, Dict]:
        """
        Detect drift in multiple features.

        Args:
            reference_data: Reference dataset
            current_data: Current dataset
            features: List of feature names to check

        Returns:
            Dictionary with drift metrics for each feature
        """
        drift_results = {}

        for feature in features:
            if feature not in reference_data.columns or feature not in current_data.columns:
                logger.warning(f"Feature {feature} not found in data")
                continue

            ref_feature = reference_data[feature].dropna()
            cur_feature = current_data[feature].dropna()

            if len(ref_feature) == 0 or len(cur_feature) == 0:
                continue

            # Check if numeric or categorical
            is_numeric = pd.api.types.is_numeric_dtype(ref_feature)

            if is_numeric:
                # Numeric feature drift detection
                psi = self.population_stability_index(ref_feature, cur_feature)
                ks_stat, ks_pval = self.kolmogorov_smirnov_test(
                    ref_feature, cur_feature)
                jsd = self.jensen_shannon_divergence(ref_feature, cur_feature)

                drift_detected = (
                    psi > self.thresholds.get('psi_threshold', 0.2) or
                    ks_stat > self.thresholds.get('ks_threshold', 0.1) or
                    jsd > self.thresholds.get('jsd_threshold', 0.1)
                )

                drift_results[feature] = {
                    "type": "numeric",
                    "psi": psi,
                    "ks_statistic": ks_stat,
                    "ks_pvalue": ks_pval,
                    "jsd": jsd,
                    "drift_detected": drift_detected,
                    "severity": "high" if psi > 0.2 else "medium" if psi > 0.1 else "low"
                }
            else:
                # Categorical feature drift detection
                chi2_stat, chi2_pval = self.chi_square_test(
                    ref_feature, cur_feature)

                drift_detected = chi2_pval < self.thresholds.get(
                    'chi_square_threshold', 0.05)

                drift_results[feature] = {
                    "type": "categorical",
                    "chi_square_statistic": chi2_stat,
                    "chi_square_pvalue": chi2_pval,
                    "drift_detected": drift_detected,
                    "severity": "high" if chi2_pval < 0.01 else "medium" if chi2_pval < 0.05 else "low"
                }

        return drift_results


class ConceptDriftDetector(DriftDetector):
    """Detects concept drift (change in relationship between features and target)."""

    def detect_drift(
        self,
        reference_predictions: np.ndarray,
        current_predictions: np.ndarray,
        reference_actuals: Optional[np.ndarray] = None,
        current_actuals: Optional[np.ndarray] = None
    ) -> Dict[str, any]:
        """
        Detect concept drift based on prediction distributions and accuracy.

        Args:
            reference_predictions: Reference model predictions
            current_predictions: Current model predictions
            reference_actuals: Reference actual values (optional)
            current_actuals: Current actual values (optional)

        Returns:
            Dictionary with drift metrics
        """
        results = {}

        # Prediction distribution drift
        ref_pred_series = pd.Series(reference_predictions)
        cur_pred_series = pd.Series(current_predictions)

        psi = self.population_stability_index(ref_pred_series, cur_pred_series)
        ks_stat, ks_pval = self.kolmogorov_smirnov_test(
            ref_pred_series, cur_pred_series)

        results['prediction_psi'] = psi
        results['prediction_ks_statistic'] = ks_stat
        results['prediction_ks_pvalue'] = ks_pval

        # If actuals are available, check for performance drift
        if reference_actuals is not None and current_actuals is not None:
            ref_accuracy = np.mean(reference_predictions == reference_actuals)
            cur_accuracy = np.mean(current_predictions == current_actuals)
            accuracy_drop = ref_accuracy - cur_accuracy

            results['reference_accuracy'] = float(ref_accuracy)
            results['current_accuracy'] = float(cur_accuracy)
            results['accuracy_drop'] = float(accuracy_drop)
            results['performance_drift_detected'] = accuracy_drop > 0.05

        results['concept_drift_detected'] = psi > self.thresholds.get(
            'psi_threshold', 0.2)

        return results


class PredictionDriftDetector(DriftDetector):
    """Detects drift in model predictions."""

    def detect_drift(
        self,
        reference_predictions: np.ndarray,
        current_predictions: np.ndarray,
        prediction_type: str = 'classification'
    ) -> Dict[str, any]:
        """
        Detect drift in prediction distributions.

        Args:
            reference_predictions: Reference predictions
            current_predictions: Current predictions
            prediction_type: 'classification' or 'regression'

        Returns:
            Dictionary with drift metrics
        """
        ref_pred = pd.Series(reference_predictions)
        cur_pred = pd.Series(current_predictions)

        results = {
            'prediction_type': prediction_type
        }

        if prediction_type == 'classification':
            # For classification, check class distribution drift
            chi2_stat, chi2_pval = self.chi_square_test(ref_pred, cur_pred)

            results['chi_square_statistic'] = chi2_stat
            results['chi_square_pvalue'] = chi2_pval
            results['drift_detected'] = chi2_pval < self.thresholds.get(
                'chi_square_threshold', 0.05)
        else:
            # For regression, use PSI and KS test
            psi = self.population_stability_index(ref_pred, cur_pred)
            ks_stat, ks_pval = self.kolmogorov_smirnov_test(ref_pred, cur_pred)

            results['psi'] = psi
            results['ks_statistic'] = ks_stat
            results['ks_pvalue'] = ks_pval
            results['drift_detected'] = psi > self.thresholds.get(
                'psi_threshold', 0.2)

        return results


class ErrorDriftDetector(DriftDetector):
    """Detects drift in model errors."""

    def detect_drift(
        self,
        reference_errors: np.ndarray,
        current_errors: np.ndarray,
        error_type: str = 'absolute'
    ) -> Dict[str, any]:
        """
        Detect drift in error distributions.

        Args:
            reference_errors: Reference errors (e.g., absolute errors, squared errors)
            current_errors: Current errors
            error_type: Type of error ('absolute', 'squared', 'percentage')

        Returns:
            Dictionary with drift metrics
        """
        ref_errors = pd.Series(reference_errors)
        cur_errors = pd.Series(current_errors)

        # Statistical tests
        psi = self.population_stability_index(ref_errors, cur_errors)
        ks_stat, ks_pval = self.kolmogorov_smirnov_test(ref_errors, cur_errors)

        # Mean error comparison
        ref_mean_error = float(ref_errors.mean())
        cur_mean_error = float(cur_errors.mean())
        error_increase = cur_mean_error - ref_mean_error
        error_increase_pct = (
            error_increase / ref_mean_error * 100) if ref_mean_error > 0 else 0

        results = {
            'error_type': error_type,
            'psi': psi,
            'ks_statistic': ks_stat,
            'ks_pvalue': ks_pval,
            'reference_mean_error': ref_mean_error,
            'current_mean_error': cur_mean_error,
            'error_increase': error_increase,
            'error_increase_percentage': float(error_increase_pct),
            'drift_detected': (
                psi > self.thresholds.get('psi_threshold', 0.2) or
                abs(error_increase_pct) > 10
            )
        }

        return results
