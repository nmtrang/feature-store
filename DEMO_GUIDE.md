# 🎮 ML Platform Demo - Complete Guide

## What You Get

This demo showcases a complete ML monitoring platform for mobile game analytics with:

### 📊 3 Feature Sets
1. **user_engagement_v1** - User engagement metrics (LTV prediction)
   - session_count_7d, avg_session_duration, days_since_install, etc.

2. **vip_behavior_v1** - VIP player identification features
   - premium_item_purchases, guild_activity_score, daily_login_streak, etc.

3. **monetization_v1** - Revenue and monetization features
   - revenue_7d, revenue_30d, avg_transaction_value, etc.

### 🤖 3 ML Models
1. **LTV Predictor** (Regression - XGBoost)
   - Predicts 30-day customer lifetime value
   - Metrics: MAE, RMSE, R², MAPE

2. **VIP Predictor** (Classification - Random Forest)
   - Identifies potential VIP/whale players
   - Metrics: Accuracy, Precision, Recall, F1, AUC-ROC

3. **Churn Predictor** (Classification - LightGBM)
   - Predicts 7-day player churn
   - Metrics: Accuracy, Precision, Recall, F1, AUC-ROC

### 📈 30 Days of Metrics History
- Daily performance tracking
- Realistic performance trends with slight degradation
- Ready for visualization

### 🔍 Drift Detection
- **Feature Drift**: Intentional 20-30% drift in current data vs reference
- Statistical tests: PSI, KS-test, Jensen-Shannon Divergence
- Categorical tests: Chi-square
- Color-coded alerts

## How to Run

### Super Quick Start (2 commands)
```bash
python scripts/generate_demo_data.py
streamlit run app.py
```

### Even Easier (1 command)
```bash
python run_demo.py
```

## What You'll See

### Feature Monitoring Dashboard
✅ Feature set selector dropdown
✅ Summary statistics (samples, features, drift count)
✅ Drift detection table with severity levels
✅ Interactive distribution plots
  - Histograms for numeric features
  - Bar charts for categorical features
  - Reference vs Current overlays
✅ Small multiples view of all features

### Model Performance Dashboard
✅ Model filtering by feature set
✅ Performance summary table
✅ Detailed model analysis
  - Model metadata
  - Current performance metrics
  - Performance trends over time (interactive charts)
  - Alert system for degradation
✅ Model comparison tools

## Demo Data Characteristics

### Realistic Mobile Game Data
- 3,000+ samples per feature set
- Realistic distributions (Poisson, Gamma for game metrics)
- Temporal progression (reference → current)
- Intentional drift scenarios

### Drift Scenarios
- User engagement: 30% increase (players more active)
- VIP behavior: 20% increase (more premium activity)
- Monetization: 10% increase (higher revenue)

### Model Predictions
- Synthetic but realistic predictions
- Matched to feature distributions
- Ground truth labels for metric calculation
- Noise added for realism

## Exploring the Dashboard

### 1. Feature Monitoring Tab

**Try This:**
1. Select "user_engagement_v1"
2. Check the drift table - you'll see several features flagged
3. Select "session_count_7d" from the dropdown
4. See the histogram showing distribution shift
5. Scroll down to see all features at once

**What to Notice:**
- PSI > 0.2 = significant drift (red flags)
- Visual differences in reference vs current
- Statistics comparing baseline to current

### 2. Model Performance Tab

**Try This:**
1. Filter by "user_engagement_v1"
2. Select "ltv_predictor (v1.0)" for details
3. View current metrics
4. Check "Performance Trends" - select multiple metrics
5. See how performance changes over 30 days

**What to Notice:**
- Slight performance degradation over time
- Different metrics for classification vs regression
- Interactive charts for trend analysis
- Alert thresholds (configurable in config.yaml)

## Customization

### Change Drift Severity
Edit `scripts/generate_demo_data.py`:
```python
# Line 128-131: Adjust drift_factor
current_data = generate_game_analytics_data(
    n_samples=3000,
    date_offset_days=3,
    drift_factor=1.5  # Change this (1.0 = no drift, 2.0 = 100% increase)
)
```

### Add More Models
Edit `scripts/generate_demo_data.py` - duplicate the model generation code and modify

### Adjust Alert Thresholds
Edit `config.yaml`:
```yaml
drift_detection:
  thresholds:
    psi_threshold: 0.2  # Lower = more sensitive
    
model_monitoring:
  alert_thresholds:
    accuracy_drop: 0.05  # 5% degradation triggers alert
```

## Next Steps

### When Ready for Production

1. **Set up databases**
   - PostgreSQL for metadata
   - HDFS for feature/model storage

2. **Configure connections**
   ```bash
   cp .env.example .env
   # Edit .env with your credentials
   ```

3. **Switch to production mode**
   Edit `app.py`:
   ```python
   DEMO_MODE = False  # Line 13
   ```

4. **Load real data**
   - Use `examples/usage_examples.py` as template
   - Implement data ingestion pipelines
   - Register your actual models

### Integrate with Your ML Pipeline

The platform is designed to integrate with:
- **MLflow** - for experiment tracking
- **Apache Airflow** - for pipeline orchestration
- **Spark/Hadoop** - for big data processing
- **Any ML framework** - sklearn, XGBoost, TensorFlow, etc.

## Troubleshooting

**No drift detected?**
- Regenerate data with higher drift_factor
- Check reference vs current data dates

**Charts not showing?**
- Clear browser cache
- Click "Refresh Data" in sidebar

**Import errors?**
- Activate virtual environment
- `pip install -r requirements.txt`

## Tips

💡 **Use the sidebar time range selector** to filter data

💡 **Click "Refresh Data"** after regenerating demo data

💡 **Open browser dev tools** (F12) to see any JavaScript errors

💡 **Check Streamlit terminal** for Python errors

## Architecture

```
Demo Data Flow:
┌──────────────────┐
│ generate_demo_   │
│ data.py          │──┐
└──────────────────┘  │
                      ▼
┌──────────────────────────────────┐
│      demo_data/                  │
│  ├── *_reference.parquet         │
│  ├── *_current.parquet           │
│  ├── models_data.json            │
│  └── metrics_history.json        │
└──────────────────────────────────┘
                      │
                      ▼
┌──────────────────────────────────┐
│         app.py                   │
│   (DEMO_MODE = True)             │
│   ├── Load demo data             │
│   ├── Pass to UI components      │
│   └── Render dashboards          │
└──────────────────────────────────┘
```

## Questions?

Check:
- Main README.md for architecture details
- config.yaml for all configuration options
- examples/usage_examples.py for code samples

Happy monitoring! 📊🎮
