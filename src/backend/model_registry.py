"""
Model Registry for managing ML models and their artifacts.
"""
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import pandas as pd
from loguru import logger

from src.database.connections import HDFSConnection, PostgresConnection


class ModelMetadata:
    """Represents model metadata."""

    def __init__(
        self,
        model_id: str,
        name: str,
        version: str,
        feature_set: str,
        model_type: str,
        framework: str,
        metrics: Dict[str, float],
        description: str = ""
    ):
        self.model_id = model_id
        self.name = name
        self.version = version
        self.feature_set = feature_set
        self.model_type = model_type  # 'classification' or 'regression'
        self.framework = framework  # e.g., 'sklearn', 'xgboost', 'tensorflow'
        self.metrics = metrics
        self.description = description
        self.created_at = datetime.now()
        self.updated_at = datetime.now()

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "model_id": self.model_id,
            "name": self.name,
            "version": self.version,
            "feature_set": self.feature_set,
            "model_type": self.model_type,
            "framework": self.framework,
            "metrics": self.metrics,
            "description": self.description,
            "created_at": self.created_at,
            "updated_at": self.updated_at
        }


class ModelRegistry:
    """Manages ML models and their lifecycle."""

    def __init__(self, hdfs_conn: HDFSConnection, postgres_conn: PostgresConnection):
        """
        Initialize Model Registry.

        Args:
            hdfs_conn: HDFS connection for storing model artifacts
            postgres_conn: PostgreSQL connection for model metadata
        """
        self.hdfs = hdfs_conn
        self.postgres = postgres_conn
        self.models: Dict[str, ModelMetadata] = {}

    def register_model(
        self,
        model_metadata: ModelMetadata,
        model_artifact: Optional[object] = None
    ) -> str:
        """
        Register a new model in the registry.

        Args:
            model_metadata: ModelMetadata object
            model_artifact: Trained model object (optional)

        Returns:
            Model ID
        """
        try:
            # Store metadata in dictionary
            self.models[model_metadata.model_id] = model_metadata

            # Save metadata to PostgreSQL
            metadata_df = pd.DataFrame([model_metadata.to_dict()])
            self.postgres.write_dataframe(
                metadata_df, "model_registry", if_exists='append')

            # Save model artifact to HDFS if provided
            if model_artifact is not None:
                model_path = (
                    f"{self.hdfs.model_path}/{model_metadata.name}/"
                    f"v{model_metadata.version}/model.pkl"
                )

                # Serialize model locally first
                temp_path = Path(f"/tmp/{model_metadata.model_id}.pkl")
                joblib.dump(model_artifact, temp_path)

                # Upload to HDFS
                with open(temp_path, 'rb') as f:
                    self.hdfs.get_client().write(model_path, f, overwrite=True)

                # Clean up temp file
                temp_path.unlink()

                logger.info(f"Saved model artifact to HDFS: {model_path}")

            logger.info(f"Registered model: {model_metadata.model_id}")
            return model_metadata.model_id

        except Exception as e:
            logger.error(f"Error registering model: {e}")
            raise

    def get_model_metadata(self, model_id: str) -> Optional[ModelMetadata]:
        """Get model metadata by ID."""
        return self.models.get(model_id)

    def list_models(self, feature_set: Optional[str] = None) -> List[ModelMetadata]:
        """
        List all registered models, optionally filtered by feature set.

        Args:
            feature_set: Filter by feature set name

        Returns:
            List of ModelMetadata objects
        """
        models = list(self.models.values())

        if feature_set:
            models = [m for m in models if m.feature_set == feature_set]

        return sorted(models, key=lambda x: x.created_at, reverse=True)

    def get_models_by_feature_set(self, feature_set: str) -> List[ModelMetadata]:
        """Get all models using a specific feature set."""
        return self.list_models(feature_set=feature_set)

    def load_model(self, model_id: str) -> object:
        """
        Load model artifact from HDFS.

        Args:
            model_id: Model ID

        Returns:
            Loaded model object
        """
        try:
            metadata = self.get_model_metadata(model_id)
            if not metadata:
                raise ValueError(f"Model {model_id} not found in registry")

            model_path = (
                f"{self.hdfs.model_path}/{metadata.name}/"
                f"v{metadata.version}/model.pkl"
            )

            # Download from HDFS to temp file
            temp_path = Path(f"/tmp/{model_id}.pkl")
            with self.hdfs.get_client().read(model_path) as reader:
                with open(temp_path, 'wb') as f:
                    f.write(reader.read())

            # Load model
            model = joblib.load(temp_path)

            # Clean up temp file
            temp_path.unlink()

            logger.info(f"Loaded model: {model_id}")
            return model

        except Exception as e:
            logger.error(f"Error loading model {model_id}: {e}")
            raise

    def update_model_metrics(self, model_id: str, new_metrics: Dict[str, float]):
        """
        Update model metrics (e.g., after new evaluation).

        Args:
            model_id: Model ID
            new_metrics: Dictionary of metric name to value
        """
        try:
            if model_id in self.models:
                self.models[model_id].metrics.update(new_metrics)
                self.models[model_id].updated_at = datetime.now()

                # Log metrics update
                metrics_df = pd.DataFrame([{
                    "model_id": model_id,
                    "timestamp": datetime.now(),
                    **new_metrics
                }])
                self.postgres.write_dataframe(
                    metrics_df, "model_metrics_history", if_exists='append')

                logger.info(
                    f"Updated metrics for model {model_id}: {new_metrics}")
            else:
                logger.warning(f"Model {model_id} not found")

        except Exception as e:
            logger.error(f"Error updating metrics for model {model_id}: {e}")
            raise

    def get_model_metrics_history(self, model_id: str) -> pd.DataFrame:
        """
        Get historical metrics for a model.

        Args:
            model_id: Model ID

        Returns:
            DataFrame with metrics over time
        """
        try:
            query = f"""
                SELECT * FROM model_metrics_history
                WHERE model_id = '{model_id}'
                ORDER BY timestamp DESC
            """
            return self.postgres.execute_query(query)
        except Exception as e:
            logger.error(
                f"Error retrieving metrics history for {model_id}: {e}")
            return pd.DataFrame()
