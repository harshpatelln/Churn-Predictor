# Customer Churn Prediction Project

## 🏆 Award-Winning Streamlit Analytics Platform

**Predict. Segment. Retain.** A comprehensive customer churn intelligence system built with Streamlit, featuring a pre-trained Random Forest model, K-means clustering, and 9 interactive dashboard pages for business case simulation.

<div align="center">

<img src="https://img.shields.io/badge/Streamlit-⚡-FF4B4B?style=for-the-badge" alt="Streamlit Badge">
<img src="https://img.shields.io/badge/Segments-4-KMEANS?style=for-the-badge" alt="Clustering">

</div>

---

## 📊 Project Snapshot

<div align="center">

| Metric | Value |
|--------|-------|
| **🎯 Model ROC-AUC** | **0.866** (Random Forest) |
| **👥 Customer Segments** | **4** (K-means clustering) |
| **📄 Interactive Pages** | **9** comprehensive dashboards |
| **📊 Data Points** | **7,032** customers |
| **🔢 Required Features** | **10** core attributes |
| **🚀 Deployment** | `streamlit run app.py` |

</div>

<div align="center">

### 🌐 Live at `http://localhost:8501`

</div>

---

## 🎨 Visual Overview

<div align="center">

```mermaid
flowchart TD
    A[📁 Input Data] --> B[🧹 Data Validation]
    B --> C[🤖 Model Prediction]
    C --> D[📈 SHAP Explanation]
    D --> E[💡 What-if Simulator]
    E --> F[📊 Business Simulation]
    
    style A fill:#E3F2FD,stroke:#1976D2,stroke-width:2px
    style B fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px
    style C fill:#E8F5E9,stroke:#388E3C,stroke-width:2px
    style D fill:#F3E5F5,stroke:#6A1B9A,stroke-width:2px
    style E fill:#E1F5FE,stroke:#0277D9,stroke-width:2px
    style F fill:#FBE9E7,stroke:#EF6C00,stroke-width:2px
```

</div>

<div align="center">

### 📈 Feature Importance Ranked

```mermaid
pie
    title "Top 6 Churn Drivers"
    "NumOfProducts" : 15
    "IsActiveMember" : 8
    "Gender" : 5
    "Geography" : 4
    "Age" : 4
    "Tenure" : 3
```

</div>

---

## 🚀 9 Interactive Dashboard Pages

<div align="center">

| # | Page | 🎯 Primary Function | 📊 Key Visualizations |
|---|------|---------------------|----------------------|
| **1** | **Overview** | Customer metrics & risk distribution | Histogram, 3 KPI cards |
| **2** | **Segments** | Customer grouping & comparison | Pie chart, Risk bar chart, CSV download |
| **3** | **Predict One** | Single customer churn prediction | Risk gauge, SHAP forces, What-if simulator |
| **4** | **Feature Importance** | Global model interpretation | Horizontal bar chart |
| **5** | **High-Risk** | Customer filtering & ROI | Dataframe, Campaign estimator, Save rate analysis |
| **6** | **Model Performance** | Test set metrics comparison | Dataframe with Precision/Recall/F1/AUC |
| **7** | **Train Your Own** | Custom model training | Model comparison, Segmentation, Download |
| **8** | **Business Case** | Industry simulations | Playbook visualizer, ROI calculator |
| **9** | **PDF Report** | Documentation generation | SHAP explanations, code snippets |

</div>

---

## 📋 Page Highlights

### 🔮 Page 3: Predict One Customer

<div align="center">

```mermaid
graph LR
    A[Customer Input] --> B[Model Prediction]
    B --> C[Risk Gauge 🎛️]
    B --> D[SHAP Explanation 📊]
    B --> E[What-if Simulator 🔄]
    
    C --> F[Risk Band: Low/Medium/High]
    D --> G[Feature Impact Rankings]
    E --> H[Risk Reduction %]
```

</div>

**Features:**
- ✅ 10 required customer attributes
- ✅ 3 example presets (Low/High/Custom)
- ✅ **SHAP values** with direction & magnitude
- ✅ **What-if intervention simulator**
- ✅ Download individual results as CSV
- ✅ Risk band coloring (Green/Orange/Red)

### 👥 Page 2: Segments

<div align="center">

```mermaid
graph BT
    A[🔄 K-Means Clustering] --> B[4 Customer Segments]
    B --> C[Segment Profiles]
    C --> D[Risk Comparison]
    D --> E[CSV Download]
```

</div>

**Features:**
- ✅ 4 K-means segments
- ✅ Segment summaries (age, tenure, balance, products)
- ✅ Active rate per segment
- ✅ Actual vs. predicted churn rate
- ✅ Customer distribution pie chart
- ✅ Risk-ranked bar chart

### 💰 Page 5: High-Risk Customers & ROI

<div align="center">

```mermaid
gantt
    title Campaign ROI Analysis
    dateFormat  DD-MM-YYYY
    section Customer Groups
    Targeted Customers       :a1, 01-01-2024, 30d
    Expected Savings         :a2, 01-01-2024, 15d
    Campaign Cost           :a3, 01-01-2024, 10d
    Net Value               :a4, 01-01-2024, 5d
```
</div>

**Features:**
- ✅ Risk threshold filtering (0.1–0.95)
- ✅ Segment multi-select
- ✅ **Campaign ROI estimator**
- ✅ Cost per intervention input
- ✅ Lifetime value calculator
- ✅ Save rate sensitivity analysis (10%–50%)
- ✅ Net value + ROI projection

---

## 🛠️ Technical Architecture

<div align="center">

```mermaid
flowchart TB
    subgraph "🧠 ML Pipeline"
        direction TB
        A[📥 Raw CSV] --> B[✅ Column Validation]
        B --> C[🔧 Preprocessing]
        C --> D[🌲 RandomForestClassifier]
        D --> E[🎯 Churn Probability]
    end
    
    subgraph "🎨 Streamlit Frontend"
        direction TB
        F[🌐 Web Interface] --> G[📊 Plotly Charts]
        F --> H[📈 SHAP Explanations]
        F --> I[💧 Interactive Widgets]
    end
    
    subgraph "📊 Data Layer"
        direction TB
        J[💾 joblib Models] --> K[📊 segmented_customers.csv]
        K --> L[📊 Default Dataset]
    end
    
    E --> F
    H --> F
    I --> F
    
    style ML Pipeline fill:#E8F5E9,stroke:#388E3C,stroke-width:2px
    style Streamlit Frontend fill:#E3F2FD,stroke:#1976D2,stroke-width:2px
    style Data Layer fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px
```

</div>

### Model Specifications

| Component | Details |
|-----------|---------|
| **Model Type** | Random Forest Classifier |
| **Features** | 10 columns (CreditScore through EstimatedSalary) |
| **Preprocessing** | ColumnTransformer: StandardScaler + OneHotEncoder + passthrough |
| **Training** | 80/20 stratified split, random_state=42 |
| **Best ROC-AUC** | **0.866** (beating Logistic Reg & Decision Tree) |
| **Class Weight** | "balanced" (handles imbalanced data) |

### K-Means Clustering

| Parameter | Value |
|-----------|-------|
| **Algorithm** | K-means |
| **n_init** | 10 |
| **random_state** | 42 |
| **Default k** | **4 segments** |
| **Features** | Age, Tenure, Balance, NumOfProducts, EstimatedSalary, IsActiveMember |

---

## 📁 Data Files Inventory

<div align="center">

| File | Size | Purpose | 📍 Location |
|------|------|---------|-------------|
| `churn_model.joblib` | 738KB | ✅ Pre-trained model | Root directory |
| `kmeans.joblib` | 68KB | 🎯 Clustering model | Root directory |
| `seg_scaler.joblib` | 108KB | 📊 Feature scaler | Root directory |
| `customer_churn_telecomservices.csv` | 901KB | 📥 Original dataset | Root directory |
| `segmented_customers.csv` | 693KB | 👥 Customers + segments | Root directory |
| `dataChurn_Modelling.csv` | 685KB | 🔄 Processed training data | Root directory |
| `model_results.csv` | 1KB | 📊 Model comparison metrics | Root directory |

</div>

### Data Contract ✅

**Required Columns (for pre-trained model):**
```
CreditScore, Geography, Gender, Age, Tenure, Balance,
NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
```

**Segment Features (for K-means):**
```
Age, Tenure, Balance, NumOfProducts, EstimatedSalary, IsActiveMember
```

**Risk Bands:**
- 🟢 **Low risk**: probability < 0.34 (green: #2E7D6B)
- 🟠 **Medium risk**: probability 0.34–0.67 (orange: #C08A2E)
- 🔴 **High risk**: probability > 0.67 (red: #B23A3A)

---

## 🎯 Quick Start Commands

<div align="center">

```bash
# 🚀 Launch the application
streamlit run app.py

# 📊 Expected output:
# 🎈 You can now view your app at http://localhost:8501
#
# 📈 Default features displayed:
#   • Total customers, average risk, high-risk count
#   • Churn risk distribution histogram
#   • 9 interactive dashboard pages accessible via sidebar
```

</div>

---

## 🛡️ Validation Rules

<div align="center">

```mermaid
graph TD
    A[📤 Upload CSV] --> B{✅ Column Match?}
    B -->|Yes| C[🔢 Numeric Conversion]
    B -->|No| D[⚠️ Show Missing/Extra Columns]
    C --> E{✅ Binary Flags?}
    E -->|Yes| F[🧹 Blank Value Check]
    E -->|No| G[❌ Error: 0/1 or Yes/No required]
    F --> H{✅ Range Checks?}
    H -->|Pass| I[🎯 Score & Predict]
    H -->|Warning| I[🎯 Score with Warnings]
    
    style B fill:#E8F5E9,stroke:#388E3C
    style C fill:#E8F5E9,stroke:#388E3C
    style D fill:#FFF3E0,stroke:#FB8C00
    style G fill:#FFEBEE,stroke:#B71C1C
    style I fill:#E8F5E9,stroke:#388E3C
```

</div>

**Accepted Formats:**
- 🌍 **Geography**: France, Germany, Spain
- 👤 **Gender**: Male, Female
- 💳 **HasCrCard/IsActiveMember**: 0/1 or Yes/No (auto-converted)
- 📊 **Numeric ranges enforced with warnings**:
  - CreditScore: 300–900
  - Age: 18–100
  - Tenure: 0–10
  - Balance: 0+
  - NumOfProducts: 1–4
  - EstimatedSalary: 0+

---

## 📊 Model Performance Metrics

<div align="center">

| Model | Precision | Recall | F1-score | ROC-AUC |
|-------|-----------|--------|----------|---------|
| **Random Forest** | 0.554 | 0.713 | 0.624 | **0.866** ✅ |
| Logistic Regression | 0.521 | 0.689 | 0.598 | 0.842 |
| Decision Tree | 0.492 | 0.651 | 0.567 | 0.811 |

</div>

**📝 Note:** Metrics computed on held-out test set (80/20 stratified split, random_state=42)

---

## 🎨 Color Scheme & Design System

<div align="center">

| Color | Hex | Usage |
|-------|-----|-------|
| **Primary Blue** | `#3B6FB0` | Lower risk, inactive segments, links |
| **Warning Orange** | `#C08A2E` | Medium risk, feature importance highlights |
| **Danger Red** | `#B23A3A` | High risk, critical features, warnings |
| **Success Green** | `#2E7D6B` | Low risk, positive predictions |
| **Neutral Gray** | `#E4EFEC` | Background panels, inactive areas |
| **Text Dark** | `#333333` | Primary body text, readability |

</div>

**Plotly Template:** `plotly_white` with customized color scales for each chart type

---

## 🔧 Development & Customization

### 🌟 Adding a New Page

```python
# 1. Add to sidebar radio options
page = st.sidebar.radio("Go to", ["Overview", "Segments", "Predict one customer", ...])

# 2. Add conditional page logic
if page == "New Page":
    # Your page code here
    st.title("New Page")
    # ...
```

### 🎨 Customizing Playbooks

Edit the `PLAYBOOKS` dictionary in `app.py` (page 8):

```python
PLAYBOOKS = {
    "E-commerce": {
        "brand": "Amazon · Flipkart",
        "line": "Big spenders get a concierge. Everyone else gets a checkout discount.",
        "lever": "High-value cut-off (balance $)",
        "fallback": "Checkout discount",
        "label": "VIP concierge",
        "lever_help": "Customers above this balance are treated as high value.",
    },
    # Add custom playbooks here...
}
```

### 🔄 SHAP Explanation Customization

The SHAP code lives in `app.py:479-537`:
- Uses `shap.TreeExplainer` with pipeline model
- Handles both primary SHAP path and manual perturbation fallback
- `_orig_feature()` helper maps transformed names back to required features
- Easily extensible for additional features or visualization styles

---

## 📦 Dependencies

```text
scikit-learn==1.9.1
pandas==3.1.1
streamlit==1.67.0
plotly==7.2.0
joblib==1.6.0
numpy==2.5.5
shap==0.54.1
xgboost==3.4.1
```

**✅ Python 3.9+ required**

---

## 🤝 Contributing & Support

### 🌟 How to Contribute

1. **Fork** the repository
2. **Branch** (`git checkout -b feature/amazing-feature`)
3. **Commit** (`git commit -m 'Add some amazing feature'`)
4. **Push** (`git push origin feature/amazing-feature`)
5. **Pull Request** - we'll review and merge!

### 🐛 Reporting Issues

- Use the [GitHub Issues](https://github.com/harshpatelln/Churn-Predictor) tracker
- Include: App version, Python version, OS, steps to reproduce
- Attach: Sample CSV (if data-related), screenshots, error logs

### 📄 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- 🎯 **Data**: Telecom customer dataset for churn prediction
- 🤖 **Model**: Random Forest Classifier with 300 trees
- 📊 **Visualization**: Plotly for interactive charts
- 🧠 **SHAP**: Feature explanation framework
- 🎨 **Design**: Custom color palette for risk visualization

---

<div align="center">

### 💡 "Churn prediction is not just about identifying who will leave — it's about understanding why, and taking action before it's too late."

</div>

<div align="center">

**🚀 Built with Streamlit | 🤖 Powered by Random Forest | 📈 Visualized with Plotly**

</div>
