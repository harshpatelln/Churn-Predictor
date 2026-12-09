---
name: data-contract
description: Required columns, validation rules, and data contract for the churn model
metadata:
  type: reference
---

# Data Contract

## Required Columns (10 total)
```
CreditScore, Geography, Gender, Age, Tenure, Balance,
NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary
```

## Segment Features (6 columns for K-means)
```
Age, Tenure, Balance, NumOfProducts, EstimatedSalary, IsActiveMember
```

## Labels (UI display names)
- CreditScore → "Credit score"
- Age → "Age"
- Tenure → "Years with the bank"
- Balance → "Account balance"
- NumOfProducts → "Number of products"
- EstimatedSalary → "Estimated yearly income"
- Geography → "Country"
- Gender → "Gender"
- HasCrCard → "Has a credit card"
- IsActiveMember → "Uses the account regularly"

## Risk Bands
- Low risk: probability < 0.34 (green: #2E7D6B)
- Medium risk: 0.34 ≤ probability < 0.67 (orange: #C08A2E)
- High risk: probability ≥ 0.67 (red: #B23A3A)

## Validation Rules
- **Geography**: Must be France, Germany, or Spain (other values → warnings only)
- **Gender**: Must be Male or Female (other values → warnings only)
- **HasCrCard/IsActiveMember**: Accept 0/1 or Yes/No strings (auto-converted)
- **Numeric ranges** (soft warnings, not hard errors):
  - CreditScore: 300-900
  - Age: 18-100
  - Tenure: 0-10
  - Balance: 0+ (unbounded above)
  - NumOfProducts: 1-4
  - EstimatedSalary: 0+ (unbounded above)

## Encoding
- Geography: One-hot encoded (3 categories: France, Germany, Spain)
- Gender: One-hot encoded (2 categories: Male, Female)
- Binary flags (HasCrCard, IsActiveMember): 0/1 or Yes/No → mapped to 0/1
- Numeric: StandardScaler (mean=0, std=1)

## Missing/Blank Handling
- Blank values in required columns → error, must fill/remove those rows
- Non-numeric values in numeric columns → error with count
- Unknown Geography/Gender values → warning, model treats as unknown