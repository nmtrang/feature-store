# ML Platform - Mobile Game Analytics Feature Store

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/streamlit-1.29.0-red.svg)](https://streamlit.io/)

An in-house ML platform designed for mobile game analytics, managing the complete lifecycle from raw HDFS logs to deployed models with comprehensive monitoring capabilities.

## 🎯 Features

- **Feature Store Management**: Centralized storage and versioning of feature sets in Hadoop/HDFS and PostgreSQL
- **Model Registry**: Complete model lifecycle management with versioning and artifact storage
- **Drift Detection**:
  - Feature Drift: PSI, KS-test, Jensen-Shannon Divergence
  - Concept Drift: Change in feature-target relationships
  - Prediction Drift: Distribution changes in model outputs
  - Error Drift: Model performance degradation detection
- **Interactive Dashboard**: Real-time monitoring via Streamlit
- **Performance Tracking**: Comprehensive metrics for classification and regression models

## 📊 Use Cases

- **LTV Prediction**: Predict customer lifetime value for mobile game players
- **VIP Prediction**: Identify potential VIP/whale players
- **Churn Prediction**: Detect players at risk of churning
- **Feature Monitoring**: Track feature distributions and detect data quality issues

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Streamlit Dashboard                     │
│  ┌─────────────────────┐  ┌──────────────────────────────┐  │
│  │ Feature Monitoring  │  │   Model Performance          │  │
│  │ - Drift Detection   │  │   - Metrics Tracking         │  │
│  │ - Distributions     │  │   - Comparison               │  │
│  └─────────────────────┘  └──────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                      Backend Services                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ Feature Store│  │Model Registry│  │  Drift Detection │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    Data Storage Layer                        │
│  ┌──────────────────────┐  ┌──────────────────────────────┐ │
│  │   PostgreSQL         │  │      HDFS/Hadoop             │ │
│  │   - Metadata         │  │      - Feature Data          │ │
│  │   - Metrics History  │  │      - Model Artifacts       │ │
│  └──────────────────────┘  └──────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Option 1: One-Command Demo (Recommended for First Time)

```bash
# Windows
run_demo.bat

# Or using Python (cross-platform)
python run_demo.py
```

This will automatically:
1. Generate realistic demo data
2. Start the Streamlit dashboard
3. Open your browser to http://localhost:8501

### Option 2: Manual Setup

#### Prerequisites

- Python 3.8 or higher
- PostgreSQL database
- Hadoop/HDFS cluster (or local instance)
- Git

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd feature-store
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment**
```bash
cp .env.example .env
# Edit .env with your database credentials
```

5. **Update configuration**
Edit `config.yaml` to configure:
- Database connections (PostgreSQL, HDFS)
- Feature sets
- Drift detection thresholds
- Model monitoring settings

### Quick Demo (Without Database Setup)

To try the platform with sample data immediately:

```bash
# Generate demo data
python scripts/generate_demo_data.py

# Run the app
streamlit run app.py
```

The app automatically runs in demo mode when `DEMO_MODE = True` in `app.py`.

### Production Setup

When ready for production:

1. Set up PostgreSQL and HDFS
2. Configure `.env` with your credentials
3. Set `DEMO_MODE = False` in `app.py`
4. Restart the application

### Running the Application

```bash
streamlit run app.py
```

The dashboard will be available at `http://localhost:8501`

## 📁 Project Structure

```
feature-store/
├── app.py                          # Main Streamlit application
├── config.yaml                     # Configuration file
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variables template
│
├── src/
│   ├── backend/
│   │   ├── feature_store.py       # Feature storage and retrieval
│   │   └── model_registry.py      # Model management
│   │
│   ├── database/
│   │   └── connections.py         # Database connections (Postgres, HDFS)
│   │
│   └── utils/
│       ├── drift_detection.py     # Drift detection algorithms
│       └── metrics.py             # Model metrics calculation
│
└── ui/
    └── components/
        ├── feature_selector.py     # Feature set selector
        ├── feature_dashboard.py    # Feature monitoring UI
        └── model_dashboard.py      # Model performance UI
```

## 🔧 Configuration

### Feature Sets

Define your feature sets in `config.yaml`:

```yaml
feature_store:
  feature_sets:
    - name: "user_engagement_v1"
      description: "User engagement features for LTV prediction"
      features:
        - session_count_7d
        - avg_session_duration
        - days_since_install
```

### Drift Detection Thresholds

Configure sensitivity for drift detection:

```yaml
drift_detection:
  thresholds:
    psi_threshold: 0.2          # Population Stability Index
    ks_threshold: 0.1           # Kolmogorov-Smirnov test
    jsd_threshold: 0.1          # Jensen-Shannon divergence
```

### Database Setup

#### PostgreSQL Schema

```sql
-- Create schema for features
CREATE SCHEMA IF NOT EXISTS features;

-- Create model registry table
CREATE TABLE IF NOT EXISTS model_registry (
    model_id VARCHAR(255) PRIMARY KEY,
    name VARCHAR(255),
    version VARCHAR(50),
    feature_set VARCHAR(255),
    model_type VARCHAR(50),
    framework VARCHAR(50),
    metrics JSONB,
    description TEXT,
    created_at TIMESTAMP,
    updated_at TIMESTAMP
);

-- Create metrics history table
CREATE TABLE IF NOT EXISTS model_metrics_history (
    id SERIAL PRIMARY KEY,
    model_id VARCHAR(255),
    timestamp TIMESTAMP,
    accuracy FLOAT,
    precision FLOAT,
    recall FLOAT,
    f1_score FLOAT,
    auc_roc FLOAT,
    FOREIGN KEY (model_id) REFERENCES model_registry(model_id)
);
```

## 📊 Usage Examples

### Registering a Feature Set

```python
from src.backend.feature_store import FeatureStore, FeatureSet
from src.database.connections import PostgresConnection, HDFSConnection

# Initialize connections
postgres = PostgresConnection(config['database']['postgres'])
hdfs = HDFSConnection(config['database']['hadoop'])

# Create feature store
feature_store = FeatureStore(postgres, hdfs)

# Register feature set
feature_set = FeatureSet(
    name="user_engagement_v1",
    description="User engagement features",
    features=["session_count_7d", "avg_session_duration"]
)
feature_store.register_feature_set(feature_set)
```

### Registering a Model

```python
from src.backend.model_registry import ModelRegistry, ModelMetadata
import pickle

# Initialize model registry
model_registry = ModelRegistry(hdfs, postgres)

# Train your model
model = train_your_model()  # Your training logic

# Create metadata
metadata = ModelMetadata(
    model_id="ltv_predictor_v1",
    name="ltv_predictor",
    version="1.0",
    feature_set="user_engagement_v1",
    model_type="regression",
    framework="sklearn",
    metrics={
        "rmse": 150.5,
        "mae": 120.3,
        "r2_score": 0.85
    }
)

# Register model
model_registry.register_model(metadata, model)
```

### Detecting Feature Drift

```python
from src.utils.drift_detection import FeatureDriftDetector

# Initialize detector
drift_detector = FeatureDriftDetector(thresholds={
    'psi_threshold': 0.2,
    'ks_threshold': 0.1
})

# Detect drift
drift_results = drift_detector.detect_drift(
    reference_data=historical_data,
    current_data=recent_data,
    features=["session_count_7d", "avg_session_duration"]
)

# Check results
for feature, result in drift_results.items():
    if result['drift_detected']:
        print(f"Drift detected in {feature}: PSI={result['psi']:.3f}")
```

## 📈 Monitoring Metrics

### Classification Models
- **Accuracy**: Overall correctness
- **Precision**: Positive prediction accuracy
- **Recall**: True positive rate
- **F1 Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under ROC curve
- **Log Loss**: Probabilistic confidence

### Regression Models
- **MSE**: Mean Squared Error
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **R² Score**: Coefficient of determination
- **MAPE**: Mean Absolute Percentage Error

### Drift Detection Methods
- **PSI (Population Stability Index)**: Measures distribution shift
- **KS Test**: Statistical test for distribution comparison
- **Jensen-Shannon Divergence**: Similarity between distributions
- **Chi-Square Test**: For categorical variables

## 🛠️ Development

### Adding New Features

1. **Add to Feature Set Configuration** (`config.yaml`)
2. **Ingest Data** to PostgreSQL/HDFS
3. **Register in Feature Store**
4. **Monitor via Dashboard**

### Adding New Models

1. **Train Model** using your feature set
2. **Create ModelMetadata** with metrics
3. **Register Model** in registry
4. **Track Performance** over time

### Extending Drift Detection

Add custom drift detection methods in `src/utils/drift_detection.py`:

```python
class CustomDriftDetector(DriftDetector):
    def detect_drift(self, reference, current):
        # Your custom logic
        return drift_score
```

## 🐛 Troubleshooting

### Common Issues

**Windows Long Path Error During pip install**

If you get `OSError: [Errno 2] No such file or directory` with a long path:

**Solution 1 (Recommended):** Enable Windows Long Paths
```powershell
# Run as Administrator
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
```
Restart terminal and retry installation.

**Solution 2:** Move project to shorter path
```powershell
Move-Item "current\long\path\feature-store" "C:\feature-store"
cd C:\feature-store
pip install -r requirements.txt
```

**Solution 3:** Upgrade pip and use no-cache
```powershell
python -m pip install --upgrade pip setuptools wheel
pip install --no-cache-dir -r requirements.txt
```

**HDFS Connection Failed**
- Verify HDFS namenode is running
- Check `HDFS_NAMENODE` in `.env`
- Ensure network connectivity

**PostgreSQL Connection Error**
- Verify PostgreSQL is running
- Check credentials in `.env`
- Ensure database exists

**Import Errors**
- Activate virtual environment
- Reinstall dependencies: `pip install -r requirements.txt`

## 📝 Best Practices

1. **Feature Versioning**: Use semantic versioning for feature sets (v1, v2, etc.)
2. **Regular Monitoring**: Check drift detection results daily
3. **Baseline Updates**: Update reference distributions monthly
4. **Model Retraining**: Retrain when drift is consistently detected
5. **Metric Tracking**: Log all model predictions and actual outcomes

## 🔐 Security

- Store credentials in `.env` file (never commit to Git)
- Use environment variables for sensitive data
- Implement access controls on PostgreSQL and HDFS
- Audit model access and modifications

## 📚 Additional Resources

- [Streamlit Documentation](https://docs.streamlit.io/)
- [PostgreSQL Documentation](https://www.postgresql.org/docs/)
- [HDFS Documentation](https://hadoop.apache.org/docs/stable/hadoop-project-dist/hadoop-hdfs/HdfsUserGuide.html)
- [Evidently AI - Drift Detection](https://docs.evidentlyai.com/)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is proprietary and confidential.

## 👥 Support

For issues and questions:
- Create an issue in the repository
- Contact the ML Platform team

---

**Built with ❤️ for Mobile Game Analytics**
