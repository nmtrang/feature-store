# Quick Start with Demo Data

Follow these steps to run the ML Platform with sample data:

## 1. Install Dependencies

```bash
pip install -r requirements.txt
```

## 2. Generate Demo Data

```bash
python scripts/generate_demo_data.py
```

This will create:
- `demo_data/` folder with sample feature and model data
- Feature sets: user_engagement_v1, vip_behavior_v1, monetization_v1
- 3 sample models: LTV predictor, VIP predictor, Churn predictor
- 30 days of metrics history for each model

## 3. Run the Dashboard

```bash
streamlit run app.py
```

The app will automatically detect and use the demo data.

## 4. Explore the Dashboard

### Feature Monitoring Tab
- View feature distributions
- Detect drift using PSI, KS-test, etc.
- Compare reference vs current data
- See all features at a glance

### Model Performance Tab
- View all registered models
- Track performance metrics over time
- Compare multiple models
- Monitor for performance degradation

## Switch to Production Mode

When your databases are ready:

1. Configure database connections in `.env`
2. Set `DEMO_MODE = False` in `app.py`
3. Restart the application

Enjoy exploring! 🎮📊
