# Customer Churn Prediction Project - Summary

## Overview
This is a Streamlit-based web application for customer churn analysis and prediction. The project includes a pre-trained machine learning model, clustering-based customer segmentation, and interactive dashboards for exploring churn risk, customer segments, and business case simulations.

## Project Structure

### Key Files
- **app.py** (49KB) - Main Streamlit application with 9 interactive pages
- **trainer.py** (15KB) - Training and segmentation utilities for "Train your own data" page
- **churn_model.joblib** (738KB) - Pre-trained Random Forest churn prediction model
- **kmeans.joblib** (68KB) - K-means clustering model for customer segmentation
- **seg_scaler.joblib** (108KB) - Scaler for segmentation features
- **churnprediction (1).ipynb** (202KB) - Jupyter notebook used to train the original models
- **dataChurn_Modelling.csv** (693KB) - Training dataset used to create the models
- **customer_churn_telecomservices.csv** (901KB) - Original telecom customer dataset
- **segmented_customers.csv** (693KB) - Dataset with segment assignments and churn probabilities
- **model_results.csv** (1KB) - Model performance comparison (Random Forest best at ROC-AUC 0.866)
- **requirements.txt** - Python dependencies (scikit-learn, pandas, streamlit, plotly, joblib, numpy, shap, xgboost)

### Pages in the Application
1. **Overview** - High-level metrics (total customers, average risk, high-risk count) and churn risk distribution histogram
2. **Segments** - Customer segments via K-means clustering, segment summaries, and segment risk comparison
3. **Predict one customer** - Manual customer input with churn probability prediction, feature impact analysis, risk gauge, and "what-if" intervention simulator
4. **Feature importance** - Random Forest feature importance chart showing key churn drivers
5. **High-risk customers** - Filterable list of high-risk customers with campaign ROI estimator
6. **Model performance** - Test set metrics (Precision, Recall, F1, ROC-AUC) for Logistic Regression, Decision Tree, and Random Forest
7. **Train on your own data** - Upload CSV to train new models, segment customers, and evaluate
8. **Business Case Simulation** - Three industry playbooks (E-commerce, Food Tech, Streaming) with retention campaign simulation
9. **Business Case Simulation** continues... (see app.py for full details)

## Data Contract

### Required Columns (for pre-trained model)
```
CreditScore, Geography, Gender, Age, Tenure, Balance,
NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
```

### Segment Features (for K-means clustering)
```
Age, Tenure, Balance, NumOfProducts, EstimatedSalary, IsActiveMember
```

### Labels Map (UI display names)
- `CreditScore` → "Credit score"
- `Age` → "Age"
- `Tenure` → "Years with the bank"
- `Balance` → "Account balance"
- `NumOfProducts` → "Number of products"
- `EstimatedSalary` → "Estimated yearly income"
- `Geography` → "Country"
- `Gender` → "Gender"
- `HasCrCard` → "Has a credit card"
- `IsActiveMember` → "Uses the account regularly"

### Risk Bands
- **Low risk**: probability < 0.34 (green: #2E7D6B)
- **Medium risk**: probability 0.34–0.67 (orange: #C08A2E)
- **High risk**: probability > 0.67 (red: #B23A3A)

### Validation Rules
- **Geography**: Must be France, Germany, or Spain (other values produce warnings)
- **Gender**: Must be Male or Female (other values produce warnings)
- **HasCrCard/IsActiveMember**: Accept 0/1 or Yes/No strings
- **Numeric ranges**: CreditScore (300–900), Age (18–100), Tenure (0–10), Balance (0+), NumOfProducts (1–4), EstimatedSalary (0+)

## Models

### Pre-trained Model (churn_model.joblib)
- **Type**: Random Forest Classifier
- **Features**: 10 columns (CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary)
- **Preprocessing**: ColumnTransformer with StandardScaler (numeric) + OneHotEncoder (categorical)
- **Performance on test set**: ROC-AUC 0.866, Precision 0.554, Recall 0.713, F1 0.624

### Training Pipeline (from notebook)
- Used RandomForestClassifier(n_estimators=300, max_depth=8) with class_weight="balanced"
- Preprocessing: StandardScaler for numeric, OneHotEncoder(drop="first") for categorical, passthrough for binary
- Split: 80/20 train/test with stratification, random_state=42

### Segmentation (K-means)
- **Algorithm**: K-means with n_init=10, random_state=42
- **Features**: Age, Tenure, Balance, NumOfProducts, EstimatedSalary, IsActiveMember
- **Default k=4** segments (determined during training)

## How to Run

```bash
streamlit run app.py
```

The app will start at `http://localhost:8501`

## Usage Notes

### For PDF Generation
When creating a PDF summary, the following information is most useful:

1. **Project purpose**: Customer churn prediction and retention analysis
2. **Model details**: Random Forest with ROC-AUC 0.866, trained on telecom customer data
3. **Data requirements**: 10 specific columns needed for predictions
4. **User interface**: 9-page Streamlit app with interactive visualizations
5. **Business value**: ROI calculator for retention campaigns, segment-based insights
6. **Export capabilities**: CSV downloads for overview data, segment profiles, high-risk customers, and individual predictions

### Key Interactive Features
- **Risk gauge**: Visual meter showing individual customer churn risk
- **Feature impact**: Per-customer explanation showing which features drive the prediction
- **What-if simulator**: Adjust customer attributes and see how risk changes
- **Segment analysis**: Group customers by traits and compare churn rates
- **Campaign ROI**: Estimate financial impact of retention offers
- **Model comparison**: See which algorithm performs best on test data

### Deployment
- Requires Python 3.9+ with dependencies from requirements.txt
- No external API keys or internet access needed after model files are loaded
- All data processing happens in memory; uploaded files are not saved to disk
- Session resets available via "Reset to defaults" button

## Output Files Generated by App
- `overview_data.csv` - Current dataset download
- `segment_profile.csv` - Segment summary CSV
- `high_risk_customers.csv` - Filtered high-risk customer list
- `customer_score.csv` - Individual prediction results
- `scored_customers.csv` - All scored customers from "Train your own data"