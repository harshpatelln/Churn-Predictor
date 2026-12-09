---
name: quick-ref
description: One-page quick reference for PDF generation
metadata:
  type: reference
---

# Quick Reference: Customer Churn Prediction Project

## One-Line Overview
Streamlit app for churn prediction + segmentation with pre-trained Random Forest model (ROC-AUC 0.866).

## Run Command
```bash
streamlit run app.py   # → http://localhost:8501
```

## Model Input (10 columns, all required)
| Column | Type | Range/Values |
|--------|------|-------------|
| CreditScore | numeric | 300-900 |
| Geography | categorical | France, Germany, Spain |
| Gender | categorical | Male, Female |
| Age | numeric | 18-100 |
| Tenure | numeric | 0-10 |
| Balance | numeric | 0+ |
| NumOfProducts | integer | 1-4 |
| HasCrCard | binary | 0/1 or Yes/No |
| IsActiveMember | binary | 0/1 or Yes/No |
| EstimatedSalary | numeric | 0+ |

## Output
- **Churn_Prob**: Probability [0,1] → risk band color
- **Segment**: K-means cluster (0-3 default)
- **Downloadable CSVs**: overview, segments, high-risk, individual results

## Key Pages (9 total)
1. **Overview** - Metrics + histogram
2. **Segments** - Cluster profiles + comparisons
3. **Predict one customer** - Risk gauge + feature impact + what-if simulator
4. **Feature importance** - Random Forest rankings
5. **High-risk customers** - Filterable list + campaign ROI
6. **Model performance** - Precision/Recall/F1/ROC-AUC
7. **Train on your own data** - Upload CSV to retrain
8. **Business Case Simulation** - 3 industry playbooks

## Validation
- Warnings for out-of-range/unknown values (predictions still run)
- Errors for missing columns or non-numeric data (block scoring)
- Yes/No auto-converted to 0/1 for HasCrCard/IsActiveMember

## Dependencies
scikit-learn==1.9.1, pandas==3.1.1, streamlit==1.67.0, plotly==7.2.0, joblib==1.6.0, numpy==2.5.5, shap==0.54.1, xgboost==3.4.1