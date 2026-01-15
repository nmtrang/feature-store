"""
Database connection utilities for Postgres and HDFS.
"""
import os
from typing import Optional
import pandas as pd
from sqlalchemy import create_engine, Engine
from sqlalchemy.pool import QueuePool
from hdfs import InsecureClient
from loguru import logger
from dotenv import load_dotenv

load_dotenv()


class PostgresConnection:
    """Manages PostgreSQL database connections."""
    
    def __init__(self, config: dict):
        """
        Initialize Postgres connection.
        
        Args:
            config: Database configuration dictionary
        """
        self.host = os.getenv("POSTGRES_HOST", config.get("host", "localhost"))
        self.port = os.getenv("POSTGRES_PORT", config.get("port", 5432))
        self.database = os.getenv("POSTGRES_DB", config.get("database", "feature_store"))
        self.user = os.getenv("POSTGRES_USER", "postgres")
        self.password = os.getenv("POSTGRES_PASSWORD", "")
        self.schema = config.get("schema", "public")
        self._engine: Optional[Engine] = None
    
    def get_engine(self) -> Engine:
        """Get or create SQLAlchemy engine."""
        if self._engine is None:
            connection_string = (
                f"postgresql://{self.user}:{self.password}@"
                f"{self.host}:{self.port}/{self.database}"
            )
            self._engine = create_engine(
                connection_string,
                poolclass=QueuePool,
                pool_size=5,
                max_overflow=10,
                pool_pre_ping=True
            )
            logger.info(f"Connected to PostgreSQL: {self.host}:{self.port}/{self.database}")
        return self._engine
    
    def execute_query(self, query: str) -> pd.DataFrame:
        """
        Execute SQL query and return results as DataFrame.
        
        Args:
            query: SQL query string
            
        Returns:
            DataFrame with query results
        """
        engine = self.get_engine()
        try:
            df = pd.read_sql(query, engine)
            logger.debug(f"Query executed successfully, returned {len(df)} rows")
            return df
        except Exception as e:
            logger.error(f"Error executing query: {e}")
            raise
    
    def write_dataframe(self, df: pd.DataFrame, table_name: str, if_exists: str = 'append'):
        """
        Write DataFrame to PostgreSQL table.
        
        Args:
            df: DataFrame to write
            table_name: Target table name
            if_exists: How to behave if table exists ('fail', 'replace', 'append')
        """
        engine = self.get_engine()
        try:
            df.to_sql(
                table_name,
                engine,
                schema=self.schema,
                if_exists=if_exists,
                index=False,
                method='multi'
            )
            logger.info(f"Written {len(df)} rows to {self.schema}.{table_name}")
        except Exception as e:
            logger.error(f"Error writing to table {table_name}: {e}")
            raise
    
    def close(self):
        """Close database connection."""
        if self._engine:
            self._engine.dispose()
            logger.info("PostgreSQL connection closed")


class HDFSConnection:
    """Manages HDFS connections."""
    
    def __init__(self, config: dict):
        """
        Initialize HDFS connection.
        
        Args:
            config: HDFS configuration dictionary
        """
        namenode = os.getenv("HDFS_NAMENODE", config.get("namenode", "hdfs://localhost:9000"))
        # Extract host and port from namenode URL
        namenode = namenode.replace("hdfs://", "http://")
        
        self.namenode = namenode
        self.user = os.getenv("HDFS_USER", "hadoop")
        self.feature_path = config.get("feature_path", "/ml_platform/features")
        self.model_path = config.get("model_path", "/ml_platform/models")
        self._client: Optional[InsecureClient] = None
    
    def get_client(self) -> InsecureClient:
        """Get or create HDFS client."""
        if self._client is None:
            self._client = InsecureClient(self.namenode, user=self.user)
            logger.info(f"Connected to HDFS: {self.namenode}")
        return self._client
    
    def read_parquet(self, path: str) -> pd.DataFrame:
        """
        Read Parquet file from HDFS.
        
        Args:
            path: HDFS path to parquet file
            
        Returns:
            DataFrame with data
        """
        client = self.get_client()
        try:
            with client.read(path) as reader:
                df = pd.read_parquet(reader)
            logger.debug(f"Read {len(df)} rows from {path}")
            return df
        except Exception as e:
            logger.error(f"Error reading from HDFS {path}: {e}")
            raise
    
    def write_parquet(self, df: pd.DataFrame, path: str, overwrite: bool = False):
        """
        Write DataFrame to HDFS as Parquet.
        
        Args:
            df: DataFrame to write
            path: HDFS path
            overwrite: Whether to overwrite existing file
        """
        client = self.get_client()
        try:
            with client.write(path, overwrite=overwrite) as writer:
                df.to_parquet(writer, index=False)
            logger.info(f"Written {len(df)} rows to {path}")
        except Exception as e:
            logger.error(f"Error writing to HDFS {path}: {e}")
            raise
    
    def list_files(self, path: str) -> list:
        """
        List files in HDFS directory.
        
        Args:
            path: HDFS directory path
            
        Returns:
            List of file paths
        """
        client = self.get_client()
        try:
            files = client.list(path)
            return files
        except Exception as e:
            logger.error(f"Error listing HDFS directory {path}: {e}")
            return []
    
    def file_exists(self, path: str) -> bool:
        """Check if file exists in HDFS."""
        client = self.get_client()
        try:
            return client.status(path, strict=False) is not None
        except:
            return False
