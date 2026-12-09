"""Generate a comprehensive PDF documentation for the Customer Churn Prediction project, including code snippets."""
import pandas as pd
from fpdf import FPDF

PROJECT_ROOT = r"C:\Users\harsh\OneDrive\Desktop\harsh\aise hi"

def sanitize_text(text):
    """Replace Unicode characters with ASCII equivalents for fpdf core font compatibility."""
    return (text
        .replace("\u2014", "-")   # em dash
        .replace("\u2013", "-")   # en dash
        .replace("\u2018", "'")   # left single quote
        .replace("\u2019", "'")   # right single quote
        .replace("\u201c", '"')   # left double quote
        .replace("\u201d", '"')   # right double quote
        .replace("\u2022", "-")   # bullet
        .replace("\u2192", "->")  # arrow
        .replace("\u2265", ">=")  # >=
        .replace("\u2264", "<=")  # <=
    )

# Load data
seg_df = pd.read_csv(f"{PROJECT_ROOT}/segmented_customers.csv")
model_results = pd.read_csv(f"{PROJECT_ROOT}/model_results.csv")

class PDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(100, 100, 100)
        self.cell(0, 5, sanitize_text("Customer Churn Prediction Project - Complete Documentation"), new_x="LMARGIN", new_y="NEXT")
        self.ln(3)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, sanitize_text(f"Page {self.page_no()}/{{nb}}"), new_x="LMARGIN", new_y="NEXT", align="C")

    def section_title(self, title, level=1):
        if level == 1:
            self.set_font("Helvetica", "B", 13)
            self.set_text_color(20, 60, 120)
            self.ln(3)
        elif level == 2:
            self.set_font("Helvetica", "B", 11)
            self.set_text_color(40, 80, 140)
            self.ln(2)
        elif level == 3:
            self.set_font("Helvetica", "BI", 10)
            self.set_text_color(60, 80, 120)
            self.ln(1.5)
        self.cell(0, 6, sanitize_text(title), new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def body_text(self, text):
        self.set_font("Helvetica", "", 9)
        self.set_text_color(30, 30, 30)
        self.multi_cell(0, 4.5, sanitize_text(text))
        self.ln(1)

    def bullet(self, text, indent=8):
        self.set_font("Helvetica", "", 9)
        self.set_text_color(30, 30, 30)
        self.cell(indent, 4.5, sanitize_text("-"))
        self.multi_cell(0, 4.5, sanitize_text(text))
        self.ln(0.5)

    def table_row(self, cells, widths, bold=False, fill=False):
        self.set_font("Helvetica", "B" if bold else "", 8)
        self.set_text_color(30, 30, 30)
        if fill:
            self.set_fill_color(230, 240, 250)
        h = 5.5
        for i, (cell, w) in enumerate(zip(cells, widths)):
            self.cell(w, h, sanitize_text(str(cell)), 1, 0, "L", fill)
        self.ln(h)

    def code_block(self, title, code_lines):
        self.set_font("Helvetica", "B", 9.5)
        self.set_text_color(30, 70, 130)
        self.cell(0, 5, sanitize_text(f"Code Snippet: {title}"), new_x="LMARGIN", new_y="NEXT")
        self.set_font("Courier", "", 7.5)
        self.set_fill_color(245, 247, 250)
        self.set_text_color(40, 40, 40)
        for line in code_lines:
            # truncate line if too long for margin
            line_str = sanitize_text(line[:95])
            self.cell(0, 4, line_str, 0, new_x="LMARGIN", new_y="NEXT", fill=True)
        self.ln(2)


pdf = PDF()
pdf.alias_nb_pages()
pdf.set_auto_page_break(auto=True, margin=12)
pdf.add_page()

# Title
pdf.section_title("Customer Churn Prediction Project", level=1)
pdf.body_text(sanitize_text(
    "This project provides a comprehensive customer churn analysis and prediction "
    "platform. The core model is a pre-trained Random Forest classifier that predicts "
    "the probability of a customer leaving (churning) based on 10 key features. "
    "Complementary K-means clustering segments customers into 4 groups based on "
    "their traits, enabling targeted retention strategies."
))

# Project Overview
pdf.section_title("Project Overview", level=1)
pdf.body_text(sanitize_text(
    "The application is built with Streamlit and features 9 distinct pages covering "
    "everything from basic overview metrics to complex business case simulations "
    "for different industry verticals."
))

# Model Specifications
pdf.section_title("Model Specifications", level=1)
pdf.body_text(sanitize_text("- Model type: RandomForestClassifier (pre-trained)"))
pdf.body_text(sanitize_text("- Model file: churn_model.joblib (738KB)"))
pdf.body_text(sanitize_text("- Input features (10 required columns): CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary"))
pdf.body_text(sanitize_text("- Risk bands: Low (<0.34), Medium (0.34-0.67), High (>0.67)"))
pdf.body_text(sanitize_text("- Test set performance (from model_results.csv):"))
widths = [60, 30, 30, 30, 30]
pdf.table_row([sanitize_text("Model"), sanitize_text("Precision"), sanitize_text("Recall"), sanitize_text("F1"), sanitize_text("ROC-AUC")], widths, fill=True)
for _, row in model_results.iterrows():
    pdf.table_row([
        sanitize_text(row["Model"]),
        sanitize_text(f"{row['Precision']:.3f}"),
        sanitize_text(f"{row['Recall']:.3f}"),
        sanitize_text(f"{row['F1']:.3f}"),
        sanitize_text(f"{row['ROC-AUC']:.3f}")
    ], widths)

# Data Files & Sizes
pdf.section_title("Data Files & Sizes", level=1)
widths = [110, 30, 45]
pdf.table_row([sanitize_text("File"), sanitize_text("Size"), sanitize_text("Purpose")], widths, fill=True)
data_files = [
    (sanitize_text("churn_model.joblib"), sanitize_text("738KB"), sanitize_text("Pre-trained churn model")),
    (sanitize_text("kmeans.joblib"), sanitize_text("68KB"), sanitize_text("K-means clustering model")),
    (sanitize_text("seg_scaler.joblib"), sanitize_text("108KB"), sanitize_text("Scaler for segmentation")),
    (sanitize_text("segmented_customers.csv"), sanitize_text("693KB"), sanitize_text("Customers with segments+risk")),
    (sanitize_text("model_results.csv"), sanitize_text("1KB"), sanitize_text("Model performance comparison")),
    (sanitize_text("customer_churn_telecomservices.csv"), sanitize_text("901KB"), sanitize_text("Original training data")),
    (sanitize_text("dataChurn_Modelling.csv"), sanitize_text("685KB"), sanitize_text("Processed training data")),
    (sanitize_text("churnprediction (1).ipynb"), sanitize_text("202KB"), sanitize_text("Jupyter training notebook")),
    (sanitize_text("requirements.txt"), sanitize_text("~2KB"), sanitize_text("Python dependencies")),
]
for fname, size, purpose in data_files:
    pdf.table_row([fname, size, purpose], widths)

# ── Code Section 1: app.py key logic ──────────────────────────────────
pdf.section_title("Source Code Highlights — Web App (app.py)", level=1)

code_loaders = [
    "@st.cache_resource",
    "def load_models():",
    "    return (joblib.load(_PROJECT_ROOT / 'churn_model.joblib'),",
    "            joblib.load(_PROJECT_ROOT / 'kmeans.joblib'),",
    "            joblib.load(_PROJECT_ROOT / 'seg_scaler.joblib'))",
    "",
    "@st.cache_data",
    "def load_default():",
    "    return (pd.read_csv(_PROJECT_ROOT / 'segmented_customers.csv', encoding='utf-8'),",
    "            pd.read_csv(_PROJECT_ROOT / 'model_results.csv', encoding='utf-8'))",
]
pdf.code_block("Cached Model & Data Loaders", code_loaders)

code_scoring = [
    "def score_new_data(raw: pd.DataFrame) -> pd.DataFrame:",
    "    out = raw.copy()",
    "    out['Segment'] = kmeans.predict(seg_scaler.transform(out[SEG_FEATURES]))",
    "    out['Churn_Prob'] = churn_model.predict_proba(out[REQUIRED])[:, 1]",
    "    return out",
]
pdf.code_block("Scoring Engine", code_scoring)

code_explain = [
    "# Explain prediction with feature perturbation",
    "baseline_prob = float(churn_model.predict_proba(manual_row[REQUIRED])[0, 1])",
    "impacts = []",
    "for col in REQUIRED:",
    "    test_row = manual_row[REQUIRED].copy()",
    "    col_ser = data[col]",
    "    replacement = col_ser.mode().iloc[0] if col in col_ser.mode().index else col_ser.mean()",
    "    test_row.loc[:, col] = replacement",
    "    test_prob = float(churn_model.predict_proba(test_row[REQUIRED])[0, 1])",
    "    impacts.append({'Feature': col, 'Impact': abs(baseline_prob - test_prob)})",
]
pdf.code_block("Feature Impact Calculation (Per-Customer Explanation)", code_explain)

# ── Code Section 2: trainer.py key logic ──────────────────────────────
pdf.section_title("Source Code Highlights — Model Trainer (trainer.py)", level=1)

code_trainer_models = [
    "def train_models(df, target, positive_value, drop_cols):",
    "    numeric, categorical, notes = split_columns(df, target, drop_cols)",
    "    work = df.dropna(subset=[target]).copy()",
    "    y = make_target(work, target, positive_value)",
    "    X = work[numeric + categorical]",
    "    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)",
    "",
    "    models = {",
    "        'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000),",
    "        'Decision Tree': DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42),",
    "        'Random Forest': RandomForestClassifier(n_estimators=300, max_depth=8,",
    "                                                class_weight='balanced', random_state=42, n_jobs=-1),",
    "    }",
    "    # Evaluates each model using Precision, Recall, F1, ROC-AUC...",
]
pdf.code_block("Multi-Model Training & Evaluation", code_trainer_models)

code_segmentation = [
    "def segment(df, seg_cols, k):",
    "    '''K-means clustering on selected features.'''",
    "    X = SimpleImputer(strategy='median').fit_transform(df[seg_cols])",
    "    X = StandardScaler().fit_transform(X)",
    "    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)",
    "    out = df.copy()",
    "    out['Segment'] = km.labels_",
    "    return out",
]
pdf.code_block("Customer Segmentation Logic", code_segmentation)

# Streamlit App Pages
pdf.section_title("Streamlit App Pages (9 total)", level=1)
pages = [
    (sanitize_text("1. Overview"), sanitize_text("Metrics + churn distribution histogram")),
    (sanitize_text("2. Segments"), sanitize_text("K-means clusters, segment comparisons")),
    (sanitize_text("3. Predict one customer"), sanitize_text("Manual input + risk gauge + feature impact + what-if simulator")),
    (sanitize_text("4. Feature importance"), sanitize_text("Random Forest rankings")),
    (sanitize_text("5. High-risk customers"), sanitize_text("Filterable list + campaign ROI estimator")),
    (sanitize_text("6. Model performance"), sanitize_text("Test set metrics (Precision/Recall/F1/ROC-AUC)")),
    (sanitize_text("7. Train on your own data"), sanitize_text("Upload CSV to retrain models")),
    (sanitize_text("8. Business Case Simulation"), sanitize_text("3 industry playbooks (E-commerce, Food Tech, Streaming)")),
]
for title, desc in pages:
    pdf.bullet(f"{title}: {desc}")

# Key Interactive Features
pdf.section_title("Key Interactive Features", level=1)
features = [
    sanitize_text("Risk gauge visual meter per customer"),
    sanitize_text("Feature impact bars (per-customer explanation)"),
    sanitize_text("What-if intervention simulator (adjust attributes, see risk change)"),
    sanitize_text("Segment comparisons (avg risk, balance, products per group)"),
    sanitize_text("Campaign ROI: cost per intervention, lifetime value, save rate -> net value + ROI"),
    sanitize_text("Download CSVs for: overview data, segment profiles, high-risk customers, individual results"),
    sanitize_text("3 industry playbook simulations with adjustable levers"),
]
for f in features:
    pdf.bullet(f)

# Validation Rules & How to Run
pdf.section_title("How to Run", level=1)
pdf.body_text(sanitize_text("streamlit run app.py\n# Access at: http://localhost:8501"))

# Save PDF
output_path = f"{PROJECT_ROOT}/Customer_Churn_Project_Summary.pdf"
pdf.output(output_path)
print(f"PDF generated successfully with code snippets: {output_path}")