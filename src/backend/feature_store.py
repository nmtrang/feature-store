"""
Feature Store module for managing feature sets and their metadata.
"""
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import pandas as pd
from loguru import logger

from src.database.connections import HDFSConnection, PostgresConnection


class FeatureSet:
    """Represents a feature set with metadata."""

    def __init__(self, name: str, description: str, features: List[str]):
        self.name = name
        self.description = description
        self.features = features
        self.created_at = datetime.now()
        self.updated_at = datetime.now()

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "features": self.features,
            "created_at": self.created_at,
            "updated_at": self.updated_at
        }


class FeatureStore:
    """Manages feature storage and retrieval."""

    def __init__(self, postgres_conn: PostgresConnection, hdfs_conn: HDFSConnection):
        """
        Initialize Feature Store.

        Args:
            postgres_conn: PostgreSQL connection
            hdfs_conn: HDFS connection
        """
        self.postgres = postgres_conn
        self.hdfs = hdfs_conn
        self.feature_sets: Dict[str, FeatureSet] = {}

    def register_feature_set(self, feature_set: FeatureSet):
        """
        Register a new feature set.

        Args:
            feature_set: FeatureSet object
        """
        self.feature_sets[feature_set.name] = feature_set
        logger.info(f"Registered feature set: {feature_set.name}")

    def get_feature_set(self, name: str) -> Optional[FeatureSet]:
        """Get feature set by name."""
        return self.feature_sets.get(name)

    def list_feature_sets(self) -> List[str]:
        """List all registered feature sets."""
        return list(self.feature_sets.keys())

    def get_features(
        self,
        feature_set_name: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Retrieve features from storage.

        Args:
            feature_set_name: Name of the feature set
            start_date: Start date for filtering
            end_date: End date for filtering
            limit: Maximum number of rows to return

        Returns:
            DataFrame with features
        """
        try:
            # Try reading from HDFS first (faster for large datasets)
            hdfs_path = f"{self.hdfs.feature_path}/{feature_set_name}/latest.parquet"

            if self.hdfs.file_exists(hdfs_path):
                df = self.hdfs.read_parquet(hdfs_path)
                logger.info(
                    f"Loaded {len(df)} rows from HDFS for {feature_set_name}")
            else:
                # Fallback to PostgreSQL
                query = f"SELECT * FROM features.{feature_set_name}"
                conditions = []

                if start_date:
                    conditions.append(f"created_at >= '{start_date}'")
                if end_date:
                    conditions.append(f"created_at <= '{end_date}'")

                if conditions:
                    query += " WHERE " + " AND ".join(conditions)

                if limit:
                    query += f" LIMIT {limit}"

                df = self.postgres.execute_query(query)
                logger.info(
                    f"Loaded {len(df)} rows from PostgreSQL for {feature_set_name}")

            # Apply date filtering if needed
            if 'created_at' in df.columns:
                if start_date:
                    df = df[df['created_at'] >= start_date]
                if end_date:
                    df = df[df['created_at'] <= end_date]

            if limit:
                df = df.head(limit)

            return df

        except Exception as e:
            logger.error(
                f"Error retrieving features for {feature_set_name}: {e}")
            return pd.DataFrame()

    def get_feature_statistics(self, feature_set_name: str) -> Dict:
        """
        Get statistical summary of features.

        Args:
            feature_set_name: Name of the feature set

        Returns:
            Dictionary with statistics
        """
        df = self.get_features(feature_set_name)

        if df.empty:
            return {}

        feature_set = self.get_feature_set(feature_set_name)
        if not feature_set:
            return {}

        stats = {}
        for feature in feature_set.features:
            if feature in df.columns:
                col_data = df[feature]

                if pd.api.types.is_numeric_dtype(col_data):
                    stats[feature] = {
                        "type": "numeric",
                        "mean": float(col_data.mean()),
                        "std": float(col_data.std()),
                        "min": float(col_data.min()),
                        "max": float(col_data.max()),
                        "median": float(col_data.median()),
                        "null_count": int(col_data.isnull().sum()),
                        "null_percentage": float(col_data.isnull().sum() / len(col_data) * 100)
                    }
                else:
                    value_counts = col_data.value_counts()
                    stats[feature] = {
                        "type": "categorical",
                        "unique_values": int(col_data.nunique()),
                        "most_common": value_counts.head(5).to_dict(),
                        "null_count": int(col_data.isnull().sum()),
                        "null_percentage": float(col_data.isnull().sum() / len(col_data) * 100)
                    }

        return stats

    def save_features(self, feature_set_name: str, df: pd.DataFrame, save_to_hdfs: bool = True):
        """
        Save features to storage.

        Args:
            feature_set_name: Name of the feature set
            df: DataFrame with features
            save_to_hdfs: Whether to save to HDFS (in addition to PostgreSQL)
        """
        try:
            # Save to PostgreSQL
            self.postgres.write_dataframe(
                df, f"{feature_set_name}", if_exists='append')

            # Save to HDFS for faster access
            if save_to_hdfs:
                hdfs_path = f"{self.hdfs.feature_path}/{feature_set_name}/latest.parquet"
                self.hdfs.write_parquet(df, hdfs_path, overwrite=True)

            # Update feature set metadata
            if feature_set_name in self.feature_sets:
                self.feature_sets[feature_set_name].updated_at = datetime.now()

            logger.info(
                f"Saved {len(df)} rows for feature set {feature_set_name}")

        except Exception as e:
            logger.error(f"Error saving features for {feature_set_name}: {e}")
            raise
