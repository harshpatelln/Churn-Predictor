---
name: project-overview
description: Summary of the customer churn prediction project structure and key files
metadata:
  type: project
---

# Project Overview

This is a customer churn prediction Streamlit application with the following structure:

## Key Files
- **app.py** (49KB) - Main Streamlit app with 9 interactive pages
- **trainer.py** (15KB) - Training/segmentation utilities for "Train your own data" page  
- **churn_model.joblib** (738KB) - Pre-trained Random Forest model
- **kmeans.joblib** (68KB) - K-means clustering model
- **seg_scaler.joblib** (108KB) - Scaler for segmentation features
- **churnprediction (1).ipynb** (202KB) - Jupyter notebook that trained the models
- **dataChurn_Modelling.csv** (685KB) - Original processed training data
- **customer_churn_telecomservices.csv** (901KB) - Raw telecom dataset
- **segmented_customers.csv** (693KB) - Customers with segments + churn probabilities
- **model_results.csv** (1KB) - Model performance comparison (Random Forest best: ROC-AUC 0.866)
- **requirements.txt** - Python dependencies

## Model Details
- **Type**: Random Forest Classifier with preprocessing pipeline
- **ROC-AUC**: 0.866 on held-out test set
- **Required input columns**: CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
- **Risk bands**: Low (<0.34), Medium (0.34-0.67), High (>0.67)

## Application Pages (9)
1. Overview - High-level metrics and churn distribution
2. Segments - K-means clusters with comparisons
3. Predict one customer - Manual input + risk gauge + feature impact
4. Feature importance - Random Forest rankings
5. High-risk customers - Filterable list + campaign ROI
6. Model performance - Test set metrics
7. Train on your own data - Upload CSV to retrain
8. Business Case Simulation - 3 industry playbooks

## How to Run
```bash
streamlit run app.py
# Access at: http://localhost:8501
```

## Output/Export Files
- overview_data.csv, segment_profile.csv, high_risk_customers.csv, customer_score.csv, scored_customers.csv