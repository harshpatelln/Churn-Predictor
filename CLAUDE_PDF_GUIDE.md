# Claude PDF Generation Guide
## Customer Churn Prediction Project

### Quick Reference for Claude

#### Project Overview
A Streamlit web app for customer churn analysis with:
- Pre-trained Random Forest model (ROC-AUC: 0.866)
- K-means customer segmentation (4 segments)
- 9 interactive dashboard pages
- Retention campaign ROI simulation

#### Model Specifications
- **Model type**: RandomForestClassifier
- **File**: churn_model.joblib
- **Inputs (10 required columns)**:
  CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
- **Risk bands**:
  - Low (<0.34): green
  - Medium (0.34-0.67): orange  
  - High (>0.67): red

#### Data Files & Sizes
| File | Size | Purpose |
|------|------|---------|
| churn_model.joblib | 738KB | Pre-trained churn model |
| kmeans.joblib | 68KB | K-means clustering model |
| seg_scaler.joblib | 108KB | Scaler for segmentation |
| segmented_customers.csv | 693KB | Customers with segments+risk |
| model_results.csv | 1KB | Model performance comparison |
| customer_churn_telecomservices.csv | 901KB | Original training data |
| dataChurn_Modelling.csv | 685KB | Processed training data |
| churnprediction (1).ipynb | 202KB | Jupyter training notebook |

#### Streamlit App Pages (9 total)

1. **Overview** - Metrics + churn distribution histogram
2. **Segments** - K-means clusters, segment comparisons
3. **Predict one customer** - Manual input + risk gauge + feature impact + what-if simulator
4. **Feature importance** - Random Forest rankings
5. **High-risk customers** - Filterable list + campaign ROI estimator
6. **Model performance** - Test set metrics (Precision/Recall/F1/ROC-AUC)
7. **Train on your own data** - Upload CSV to retrain models
8. **Business Case Simulation** - 3 industry playbooks (E-commerce, Food Tech, Streaming)

#### How to Run
```bash
streamlit run app.py
# Access at: http://localhost:8501
```

#### Key Interactive Features for PDF
- Risk gauge visual meter per customer
- Feature impact bars (per-customer explanation)
- What-if intervention simulator (adjust attributes, see risk change)
- Segment comparisons (avg risk, balance, products per group)
- Campaign ROI: cost per intervention, lifetime value, save rate → net value + ROI
- Download CSVs for: overview data, segment profiles, high-risk customers, individual results

#### Validation Rules (what the app accepts)
- Geography: France, Germany, Spain (others → warning)
- Gender: Male, Female (others → warning)  
- HasCrCard/IsActiveMember: 0/1 or Yes/No (auto-converted)
- Numeric ranges enforced with warnings (not hard errors):
  - CreditScore: 300-900
  - Age: 18-100
  - Tenure: 0-10
  - Balance: 0+
  - NumOfProducts: 1-4
  - EstimatedSalary: 0+

#### Output/Export Files
- `overview_data.csv` - Current dataset
- `segment_profile.csv` - Segment summaries
- `high_risk_customers.csv` - Filtered high-risk list
- `customer_score.csv` - Individual prediction results
- `scored_customers.csv` - All scored customers (from training)

#### Dependencies (requirements.txt)
```
scikit-learn==1.9.1
pandas==3.1.1
streamlit==1.67.0
plotly==7.2.0
joblib==1.6.0
numpy==2.5.5
shap==0.54.1
xgboost==3.4.1
```

#### Training Pipeline (from notebook cells)
- Used 80/20 stratified split, random_state=42
- Preprocessing: StandardScaler + OneHotEncoder(drop="first") + passthrough binary
- Models compared: Logistic Regression, Decision Tree, Random Forest
- Best model: Random Forest (ROC-AUC 0.866)
- K-means: n_clusters=4, n_init=10, random_state=42
- Feature importance from Random Forest's best iteration

#### Claude-Specific Notes
- All model files (.joblib, .csv) live alongside app.py
- App uses `st.cache_resource` for models, `st.cache_data` for CSVs
- Uploaded files processed in memory only (privacy notice on sidebar)
- "Reset to defaults" button clears session state and reloads original data
- Error handling is generous — warnings vs. errors distinguished clearly
- Feature impact uses dataset mode (mean/replacement values) for per-customer explanation