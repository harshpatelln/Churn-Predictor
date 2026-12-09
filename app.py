import sys
import shap
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import trainer
from pathlib import Path

# Make sure the directory containing this script (and trainer.py) is importable,
# and resolve data/model paths relative to the project root, regardless of cwd.
_SRC_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SRC_DIR  # model/data files live alongside app.py
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Insight",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Model + data contract
# ---------------------------------------------------------------------------
# These are the exact inputs the trained model was built on. Changing them
# changes what the model expects, so they are kept in one place.
REQUIRED = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
            "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]
SEG_FEATURES = ["Age", "Tenure", "Balance", "NumOfProducts",
                "EstimatedSalary", "IsActiveMember"]

# Human-readable labels shown in the UI, mapped to model column names.
LABELS = {
    "CreditScore": "Credit score",
    "Age": "Age",
    "Tenure": "Years with the bank",
    "Balance": "Account balance",
    "NumOfProducts": "Number of products",
    "EstimatedSalary": "Estimated yearly income",
    "Geography": "Country",
    "Gender": "Gender",
    "HasCrCard": "Has a credit card",
    "IsActiveMember": "Uses the account regularly",
}

# Risk bands used across the app so the same customer always reads the same way.
def risk_band(p: float) -> str:
    if p < 0.34:
        return "Low risk"
    if p < 0.67:
        return "Medium risk"
    return "High risk"

def band_color(p: float) -> str:
    return {"Low risk": "#2E7D6B", "Medium risk": "#C08A2E", "High risk": "#B23A3A"}[risk_band(p)]

# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    return (joblib.load(_PROJECT_ROOT / "churn_model.joblib"),
            joblib.load(_PROJECT_ROOT / "kmeans.joblib"),
            joblib.load(_PROJECT_ROOT / "seg_scaler.joblib"))

@st.cache_data
def load_default():
    return (pd.read_csv(_PROJECT_ROOT / "segmented_customers.csv", encoding="utf-8"),
            pd.read_csv(_PROJECT_ROOT / "model_results.csv", encoding="utf-8"))

churn_model, kmeans, seg_scaler = load_models()
default_df, model_results = load_default()

# ---------------------------------------------------------------------------
# Upload validation
# ---------------------------------------------------------------------------
NUMERIC_REQUIRED = [c for c in REQUIRED if c not in ("Geography", "Gender")]
VALID_GEOS = {"France", "Germany", "Spain"}
VALID_GENDERS = {"Male", "Female"}
RANGES = {"CreditScore": (300, 900), "Age": (18, 100), "Tenure": (0, 10),
          "Balance": (0, None), "NumOfProducts": (1, 4),
          "EstimatedSalary": (0, None)}

def read_upload(file) -> tuple[pd.DataFrame | None, str | None]:
    """Read an uploaded CSV, returning (frame, friendly_error)."""
    try:
        df = pd.read_csv(file, encoding="utf-8")
    except pd.errors.EmptyDataError:
        return None, "The file is empty — it has no data or header row."
    except pd.errors.ParserError:
        return None, ("The file is not a valid CSV. Check for stray quotes, "
                      "mismatched delimiters, or mixed line endings.")
    except UnicodeDecodeError:
        return None, ("The file encoding could not be read. Save it as "
                      "UTF-8 CSV and try again.")
    except Exception as exc:  # noqa: BLE001 - surface anything unexpected
        return None, f"The file could not be read: {exc}"
    if df.empty:
        return None, "The file contains a header but no data rows."
    if df.columns.duplicated().any():
        dups = sorted(set(df.columns[df.columns.duplicated()]))
        return None, f"Duplicate column names found: {', '.join(dups)}"
    return df, None

def check_column_match(raw: pd.DataFrame) -> tuple[bool, list, list]:
    """Return (matches_required, missing_columns, extra_columns)."""
    missing = [c for c in REQUIRED if c not in raw.columns]
    extra = [c for c in raw.columns if c not in REQUIRED]
    return (len(missing) == 0), missing, extra

def validate_upload(raw: pd.DataFrame) -> tuple[pd.DataFrame | None, list, list]:
    """Validate and score an uploaded frame.

    Returns (scored_frame_or_None, errors, warnings). Errors block scoring;
    warnings are shown but scoring still runs.
    """
    errors, warnings = [], []

    matches, missing, extra = check_column_match(raw)
    if not matches:
        errors.append(f"Missing {len(missing)} required column(s): {', '.join(missing)}")
        if extra:
            warnings.append("Columns in your file that are not used: "
                            + ", ".join(extra[:10])
                            + (" ..." if len(extra) > 10 else ""))
        return None, errors, warnings

    work = raw.copy()

    # Binary flags: accept 0/1 or Yes/No strings, then coerce to 0/1.
    for c in ("HasCrCard", "IsActiveMember"):
        if c not in work.columns:
            continue
        vals = set(work[c].dropna().unique())
        if vals <= {0, 1}:
            work[c] = pd.to_numeric(work[c], errors="coerce")
            continue
        if vals <= {"Yes", "No"}:
            work[c] = work[c].map({"Yes": 1, "No": 0})
            warnings.append(f"Converted '{c}' Yes/No values to 1/0.")
        else:
            shown = ", ".join(map(str, sorted(vals)[:5]))
            errors.append(f"Column '{c}' must contain 0/1 or Yes/No (found: {shown}).")

    # Numeric columns must be convertible to numbers.
    for c in NUMERIC_REQUIRED:
        converted = pd.to_numeric(work[c], errors="coerce")
        n_bad = int(converted.isna().sum() - work[c].isna().sum())
        if n_bad:
            errors.append(f"Column '{c}' has {n_bad} non-numeric value(s).")
        work[c] = converted

    # Blank values in any required column.
    blank = [c for c in REQUIRED if work[c].isna().any()]
    if blank:
        errors.append("Blank or unreadable values in: " + ", ".join(blank)
                      + ". Please fill or remove those rows.")

    if errors:
        return None, errors, warnings

    # Soft range checks — unusual but not fatal.
    for c, (lo, hi) in RANGES.items():
        mask = work[c].notna()
        if lo is not None and (work.loc[mask, c] < lo).any():
            warnings.append(f"'{c}' has values below {lo}; predictions may be unreliable.")
        if hi is not None and (work.loc[mask, c] > hi).any():
            warnings.append(f"'{c}' has values above {hi}; predictions may be unreliable.")

    for c, valid in (("Geography", VALID_GEOS), ("Gender", VALID_GENDERS)):
        found = set(work[c].astype(str).unique()) - valid
        if found:
            shown = ", ".join(sorted(found)[:5])
            warnings.append(f"'{c}' has unseen value(s): {shown}. "
                            "The model treats these as unknown.")

    try:
        scored = score_new_data(work)
    except Exception as exc:  # noqa: BLE001
        return None, [f"Scoring failed on this data: {exc}"], warnings
    return scored, errors, warnings

def score_new_data(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw.copy()
    out["Segment"] = kmeans.predict(seg_scaler.transform(out[SEG_FEATURES]))
    out["Churn_Prob"] = churn_model.predict_proba(out[REQUIRED])[:, 1]
    return out

# ---------------------------------------------------------------------------
# Sidebar upload handler
# ---------------------------------------------------------------------------
st.sidebar.title("Customer Insight")
st.sidebar.caption("Understand which customers are likely to leave — and what to do about it.")

if "privacy_ack" not in st.session_state:
    st.session_state["privacy_ack"] = False

if not st.session_state["privacy_ack"]:
    st.sidebar.warning("⚠️ Privacy notice: Uploaded files are processed in memory "
                       "only and are not saved to disk beyond your session. "
                       "Do not upload highly sensitive personal data.")
    st.sidebar.button("I understand — continue", key="privacy_ack_btn",
                      on_click=lambda: st.session_state.update({"privacy_ack": True}))
    uploaded = None
else:
    uploaded = st.sidebar.file_uploader("Upload customer CSV", type="csv")

if uploaded:
    raw, read_err = read_upload(uploaded)
    if read_err:
        st.sidebar.error(read_err)
        data = default_df
        st.sidebar.caption("Showing the default dataset instead.")
    else:
        scored, errors, warnings = validate_upload(raw)
        if errors:
            # Non-matching dataset: offer a flexible path instead of hard-rejecting.
            matches, missing, extra = check_column_match(raw)
            if not matches and missing:
                st.sidebar.warning(
                    f"This file doesn't match the pre-trained banking model "
                    f"(missing {len(missing)} required column(s))."
                )
                st.sidebar.caption("Options:")
                st.sidebar.markdown(
                    "1. **Map columns** — rename columns in your file to match "
                    "the model's expected names (see below).\n"
                    "2. **Train on your own data** — go to that page to upload "
                    "any CSV and train a new model."
                )
                if extra:
                    with st.sidebar.expander("Columns in your file that are not used"):
                        st.write(", ".join(extra[:15]) + (" ..." if len(extra) > 15 else ""))
                with st.sidebar.expander("Required columns for the pre-trained model"):
                    st.write(", ".join(REQUIRED))
                data = default_df
                st.sidebar.caption("Showing the default dataset instead.")
            else:
                with st.sidebar.expander("Upload rejected", expanded=True):
                    for err in errors:
                        st.markdown(f"- {err}")
                for w in warnings:
                    st.sidebar.warning(w)
                data = default_df
                st.sidebar.caption("Showing the default dataset instead.")
        else:
            data = scored
            st.sidebar.success(f"Loaded {len(data):,} customers.")
            for w in warnings:
                st.sidebar.warning(w)
else:
    data = default_df
    st.sidebar.info("Using the default bank dataset.")

st.sidebar.divider()
page = st.sidebar.radio("Go to", ["Overview", "Segments", "Predict one customer",
                                   "Feature importance", "High-risk customers",
                                   "Model performance",
                                   "Train on your own data",
                                   "Business Case Simulation"])

if st.sidebar.button("Reset to defaults"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()

has_label = "Exited" in data.columns

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def risk_gauge(prob: float):
    """A clean horizontal risk meter from Low to High."""
    colors = ["#2E7D6B", "#C08A2E", "#B23A3A"]
    fig = go.Figure(go.Indicator(
        mode="gauge",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 30}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 0, "tickfont": {"size": 11}},
            "bar": {"color": band_color(prob), "thickness": 0.35},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 34], "color": "#E4EFEC"},
                {"range": [34, 67], "color": "#F5ECD9"},
                {"range": [67, 100], "color": "#F2DEDE"},
            ],
            "threshold": {
                "line": {"color": band_color(prob), "width": 4},
                "thickness": 0.8,
            },
        },
        title={"text": "Churn risk", "font": {"size": 14, "color": "#555"}},
    ))
    fig.update_layout(height=190, margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#333"))
    return fig

# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------
if page == "Overview":
    st.title("Overview")
    st.caption("A snapshot of your customer base and how many are at risk of leaving.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Customers", f"{len(data):,}",
              help="Total number of customers in the current dataset.")
    c2.metric("Average churn risk", f"{data['Churn_Prob'].mean():.1%}",
              help="On average, how likely a customer is to leave.")
    c3.metric("High-risk customers", f"{(data['Churn_Prob'] > 0.5).sum():,}",
              help="Customers with more than a 50% chance of leaving.")

    st.subheader("How churn risk is distributed")
    st.caption("Each bar shows how many customers fall in a range of predicted risk. "
               "A tall bar on the right means many customers are likely to leave.")

    temp_data = data.copy()
    temp_data["Risk_Category"] = temp_data["Churn_Prob"].apply(
        lambda x: "High Risk (>50%)" if x >= 0.5 else "Lower Risk")

    fig = px.histogram(
        temp_data, x="Churn_Prob", nbins=40,
        color="Risk_Category",
        color_discrete_map={"High Risk (>50%)": "#B23A3A", "Lower Risk": "#3B6FB0"},
        labels={"Churn_Prob": "Predicted probability of leaving", "count": "Number of customers"},
        template="plotly_white",
    )
    mean_val = data["Churn_Prob"].mean()
    fig.add_vline(x=mean_val, line_dash="dash", line_color="#333",
                  annotation_text=f"Average: {mean_val:.1%}",
                  annotation_position="top right")
    fig.update_layout(bargap=0.08, legend_title_text="", height=420,
                      margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig, width="stretch")
    st.caption("Red = higher risk of leaving. Blue = lower risk.")

    st.download_button("Download data as CSV", data.to_csv(index=False),
                       "overview_data.csv", "Download the current dataset")

# ---------------------------------------------------------------------------
# Segments
# ---------------------------------------------------------------------------
elif page == "Segments":
    st.title("Customer segments")
    st.caption("Customers with similar traits are grouped into segments. Use these "
               "to tailor your approach instead of treating everyone the same.")

    agg = {"Customers": ("Segment", "size"),
           "Avg_Age": ("Age", "mean"),
           "Avg_Tenure": ("Tenure", "mean"),
           "Avg_Balance": ("Balance", "mean"),
           "Avg_Products": ("NumOfProducts", "mean"),
           "Active_Rate": ("IsActiveMember", "mean"),
           "Avg_Predicted_Risk": ("Churn_Prob", "mean")}
    if has_label:
        agg["Actual_Churn_Rate"] = ("Exited", "mean")
    profile = data.groupby("Segment").agg(**agg).round(2)

    st.subheader("Segment summary")
    st.caption("'Average churn risk' is how likely customers in that segment are to leave.")
    st.dataframe(profile, width="stretch")

    col1, col2 = st.columns(2)

    fig_pie = px.pie(
        profile.reset_index(), names="Segment", values="Customers",
        title="How customers are split across segments",
        hole=0.5,
        color_discrete_sequence=["#3B6FB0", "#2E7D6B", "#C08A2E", "#7B5EA7", "#B23A3A"],
        template="plotly_white",
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    fig_pie.update_layout(margin=dict(l=20, r=20, t=50, b=20))
    col1.plotly_chart(fig_pie, width="stretch")
    col1.caption("Each slice = one segment's share of customers.")

    profile_sorted = profile.reset_index().sort_values("Avg_Predicted_Risk", ascending=False)
    fig_bar = px.bar(
        profile_sorted, x="Segment", y="Avg_Predicted_Risk",
        title="Which segment has the highest risk?",
        color="Avg_Predicted_Risk",
        color_continuous_scale=["#E4EFEC", "#C08A2E", "#B23A3A"],
        labels={"Avg_Predicted_Risk": "Average churn risk"},
        template="plotly_white",
    )
    fig_bar.update_layout(coloraxis_showscale=False, margin=dict(l=20, r=20, t=50, b=20),
                          xaxis={"type": "category"})
    col2.plotly_chart(fig_bar, width="stretch")
    col2.caption("Taller bar = that segment is more likely to leave.")
    st.caption("Segments are statistical groupings. Review them with business "
               "knowledge before acting.")
    st.download_button("Download segment profile as CSV", profile.to_csv(index=False),
                       "segment_profile.csv", "Download the segment summary")

# ---------------------------------------------------------------------------
# Predict one customer
# ---------------------------------------------------------------------------
elif page == "Predict one customer":
    st.title("Predict one customer")
    st.caption("Tell us about a customer to estimate how likely they are to leave.")

    # Example presets so users can instantly see low vs high risk.
    PRESETS = {
        "Custom (edit the fields)": None,
        "Low-risk example": {"CreditScore": 850, "Age": 30, "Tenure": 8, "Balance": 0.0,
                             "NumOfProducts": 2, "EstimatedSalary": 50000.0,
                             "Geography": "France", "Gender": "Male",
                             "HasCrCard": 1, "IsActiveMember": 1},
        "High-risk example": {"CreditScore": 420, "Age": 60, "Tenure": 1, "Balance": 150000.0,
                              "NumOfProducts": 4, "EstimatedSalary": 150000.0,
                              "Geography": "Germany", "Gender": "Female",
                              "HasCrCard": 0, "IsActiveMember": 0},
    }

    st.subheader("Customer details")
    preset = st.selectbox("Start from an example", list(PRESETS), key="preset_sel")
    chosen = PRESETS[preset]

    def _val(name, default):
        return chosen[name] if chosen else default

    c1, c2, c3 = st.columns(3)
    credit = c1.number_input(LABELS["CreditScore"], 300, 900,
                             _val("CreditScore", 650),
                             help="How well the customer pays back loans. Higher is better.")
    age = c1.number_input(LABELS["Age"], 18, 100, _val("Age", 40))
    tenure = c1.number_input(LABELS["Tenure"], 0, 10, _val("Tenure", 5),
                             help="How long this customer has been with us.")
    balance = c2.number_input(LABELS["Balance"], 0.0, 300000.0,
                              _val("Balance", 75000.0), step=1000.0)
    products = c2.selectbox(LABELS["NumOfProducts"], [1, 2, 3, 4],
                            index=(_val("NumOfProducts", 2) - 1),
                            help="Savings, loan, credit card, etc.")
    salary = c2.number_input(LABELS["EstimatedSalary"], 0.0, 300000.0,
                             _val("EstimatedSalary", 100000.0), step=1000.0)
    geography = c3.selectbox(LABELS["Geography"], ["France", "Germany", "Spain"],
                             index=(["France", "Germany", "Spain"].index(_val("Geography", "France"))
                                    if _val("Geography", "France") in ["France", "Germany", "Spain"] else 0))
    gender = c3.selectbox(LABELS["Gender"], ["Female", "Male"],
                          index=(["Female", "Male"].index(_val("Gender", "Female"))
                                 if _val("Gender", "Female") in ["Female", "Male"] else 0))
    has_card = c3.selectbox(LABELS["HasCrCard"], ["Yes", "No"],
                            index=(0 if _val("HasCrCard", 1) == 1 else 1)) == "Yes"
    active = c3.selectbox(LABELS["IsActiveMember"], ["Yes", "No"],
                          index=(0 if _val("IsActiveMember", 1) == 1 else 1)) == "Yes"

    # Always compute a live prediction so the risk gauge updates as fields change.
    # Convert to appropriate dtypes since Streamlit number_input returns floats by default,
    # but the model expects int64 for integer features (CreditScore, Age, Tenure).
    manual_row = pd.DataFrame([{
        "CreditScore": int(credit), "Geography": geography, "Gender": gender,
        "Age": int(age), "Tenure": int(tenure), "Balance": balance,
        "NumOfProducts": products, "HasCrCard": int(has_card),
        "IsActiveMember": int(active), "EstimatedSalary": salary}])
    prob = float(churn_model.predict_proba(manual_row[REQUIRED])[0, 1])
    seg = int(kmeans.predict(seg_scaler.transform(manual_row[SEG_FEATURES]))[0])

    st.subheader("Result")
    g1, g2 = st.columns([1.1, 1])
    g1.plotly_chart(risk_gauge(prob), width="stretch")
    with g2:
        st.metric("Chance this customer leaves", f"{prob:.1%}")
        st.markdown(
            f"<span style='font-size:1.05rem;font-weight:600;color:{band_color(prob)}'>"
            f"{risk_band(prob)}</span>",
            unsafe_allow_html=True,
        )
        st.caption("Out of 100 similar customers, about this many are likely to leave.")
        st.caption(f"Customer group: {seg}")

    # ---- Explain the prediction with SHAP values ----
    try:
        # churn_model is a sklearn Pipeline (prep + clf). TreeExplainer needs a raw tree
        # estimator and purely numeric input, so explain the final classifier on the
        # preprocessed matrix, then map the transformed columns back to REQUIRED.
        prep = churn_model.named_steps["prep"]
        clf = churn_model.named_steps["clf"]

        def _orig_feature(name: str) -> str:
            """Map a transformed feature name back to its REQUIRED feature."""
            orig = name.split("__", 1)[-1]
            for req in REQUIRED:
                if orig == req or orig.startswith(req + "_"):
                    return req
            return orig

        explainer = shap.TreeExplainer(clf)
        row_x = prep.transform(manual_row[REQUIRED])
        sv = explainer.shap_values(row_x)

        # Binary classification: shap_values is (n, n_features, 2) or a list [neg, pos].
        if isinstance(sv, list):
            shap_pos = sv[1]
        elif getattr(sv, "ndim", 0) == 3:
            shap_pos = sv[:, :, 1] if sv.shape[2] > 1 else sv[:, :, 0]
        else:
            shap_pos = sv
        row = np.asarray(shap_pos)[0]  # first row = first customer

        # Aggregate transformed SHAP values back to the original REQUIRED features.
        agg = {f: 0.0 for f in REQUIRED}
        for i, name in enumerate(prep.get_feature_names_out()):
            agg[_orig_feature(name)] += float(row[i])

        imp_df = pd.DataFrame({
            "Feature": REQUIRED,
            "Impact": [abs(agg[f]) for f in REQUIRED],
        }).sort_values("Impact", ascending=False)

        st.subheader("What drives this prediction?")
        st.caption("SHAP values show how each feature pushes the prediction away from the base "
                   "toward churn. Positive SHAP = increases churn risk, negative = decreases it.")
        fig_shap = px.bar(imp_df, x="Impact", y="Feature", orientation="h",
                         title="SHAP feature impact on this customer's churn risk",
                         color="Impact", color_continuous_scale=["#E4EFEC", "#3B6FB0", "#1F3B66"],
                         template="plotly_white")
        fig_shap.update_layout(coloraxis_showscale=False, margin=dict(l=20, r=20, t=50, b=20),
                               height=420, xaxis_title="|SHAP value| (risk change)", yaxis_title="")
        st.plotly_chart(fig_shap, width="stretch")
        top = imp_df.head(5)
        if len(top):
            driver_parts = []
            for _, r in top.iterrows():
                shap_val = float(agg[r["Feature"]])
                direction = "increases" if shap_val > 0 else "decreases"
                driver_parts.append(f"{r['Feature']} {direction} risk "
                                   f"by {abs(shap_val)*100:.1f}%")
            st.caption("Top drivers: " + ", ".join(driver_parts))
    except Exception:
        # Fallback to manual perturbation if SHAP fails.
        baseline_prob = float(churn_model.predict_proba(manual_row[REQUIRED])[0, 1])
        impacts = []
        for col in REQUIRED:
            test_row = manual_row[REQUIRED].copy()
            col_ser = data[col]
            if pd.api.types.is_numeric_dtype(col_ser):
                # Widen to float first so a fractional mean can be assigned into an
                # int column without pandas raising LossySetitemError.
                test_row[col] = test_row[col].astype(float)
                replacement = float(col_ser.mean())
            else:
                modes = col_ser.mode()
                replacement = modes.iloc[0] if not modes.empty else col_ser.iloc[0]
            test_row.loc[:, col] = replacement
            test_prob = float(churn_model.predict_proba(test_row[REQUIRED])[0, 1])
            impacts.append({"Feature": col, "Impact": abs(baseline_prob - test_prob)})
        imp_df = pd.DataFrame(impacts).sort_values("Impact", ascending=False)
        st.subheader("What drives this prediction?")
        st.caption("Each bar shows how much the prediction would change if that single "
                   "feature were set to its average value (others unchanged). "
                   "Longer bar = stronger influence on this customer's risk.")
        fig_shap = px.bar(imp_df, x="Impact", y="Feature", orientation="h",
                         title="Feature impact on this customer's churn risk (fallback)",
                         color="Impact", color_continuous_scale=["#E4EFEC", "#3B6FB0", "#1F3B66"],
                         template="plotly_white")
        fig_shap.update_layout(coloraxis_showscale=False, margin=dict(l=20, r=20, t=50, b=20),
                               height=420, xaxis_title="Impact (risk change)", yaxis_title="")
        st.plotly_chart(fig_shap, width="stretch")
        top = imp_df.head(5)
        if len(top):
            st.caption("Top drivers: " + ", ".join(
                f"{r['Feature']} ({r['Impact']*100:.1f}% risk change)" for _, r in top.iterrows()))
        st.caption("Note: SHAP explanation unavailable — showing manual perturbation fallback.")

    if prob >= 0.5:
        st.warning("This customer is likely to leave. It's a good idea to reach out "
                   "and offer help.")
    else:
        st.success("This customer looks likely to stay.")

    st.caption("This is a statistical estimate based on past data — not a guarantee.")

    export = manual_row.copy()
    export["Segment"] = seg
    export["Churn_Prob"] = round(prob, 4)
    st.download_button("Download this result (CSV)", export.to_csv(index=False),
                       "customer_score.csv",
                       "Download the customer's inputs and predicted risk")

    # ---- What-if intervention simulator ----
    st.divider()
    st.subheader("What-if: try a fix on a risky customer")
    st.caption("Pick a customer who is likely to leave, and see how a small change might help.")

    threshold = st.slider("Show customers with risk above", 0.1, 0.95, 0.5, 0.05,
                          help="Only show customers whose chance of leaving is above this")

    at_risk = data[(data["Churn_Prob"] >= threshold)].sort_values(
        "Churn_Prob", ascending=False)

    if len(at_risk) == 0:
        st.info(f"No customers found above risk of {threshold:.0%}")
    else:
        at_risk_list = []
        for idx, row in at_risk.iterrows():
            details = (f"Customer {idx}  ·  risk {row['Churn_Prob']:.0%}  ·  "
                      f"group {int(row['Segment'])}  ·  balance ${row['Balance']:.0f}")
            at_risk_list.append(details)

        selected_customer_label = st.selectbox("Choose a customer:", at_risk_list)
        selected_pos = at_risk_list.index(selected_customer_label)
        customer_row = at_risk.iloc[selected_pos]

        col1, col2, col3 = st.columns(3)
        col1.metric("Current risk of leaving", f"{customer_row['Churn_Prob']:.0%}")
        col2.metric("Customer group", f"Group {int(customer_row['Segment'])}")
        col3.metric("Account balance", f"${customer_row['Balance']:.0f}")

        st.write("**About this customer**")
        c1, c2 = st.columns(2)
        with c1:
            st.write(f"- Credit score: {int(customer_row['CreditScore'])}")
            st.write(f"- Age: {int(customer_row['Age'])}")
            st.write(f"- Years with bank: {int(customer_row['Tenure'])}")
            st.write(f"- Country: {customer_row['Geography']}")
        with c2:
            st.write(f"- Balance: ${customer_row['Balance']:.0f}")
            st.write(f"- Products used: {int(customer_row['NumOfProducts'])}")
            st.write(f"- Has credit card: {'Yes' if customer_row['HasCrCard'] else 'No'}")
            st.write(f"- Uses account regularly: {'Yes' if customer_row['IsActiveMember'] else 'No'}")

        st.write("**Make a change**")
        st.write("Adjust what you'd like to change, then review the result below.")
        intervention_data = customer_row.to_dict()

        current_active = bool(customer_row['IsActiveMember'])
        new_active = st.checkbox("Make them an active, regular user", value=current_active,
                                 help="Customers who use their account regularly tend to stay longer.")
        intervention_data['IsActiveMember'] = int(new_active)
        if current_active == new_active:
            st.caption(f"Already {'active' if new_active else 'not active'} — no change.")

        current_products = int(customer_row['NumOfProducts'])
        new_products = st.selectbox("Number of bank products to use", options=[1, 2, 3, 4],
                                    index=current_products - 1 if 1 <= current_products <= 4 else 0,
                                    key="intervention_products")
        intervention_data['NumOfProducts'] = new_products

        current_card = bool(customer_row['HasCrCard'])
        new_card = st.checkbox("Give them a credit card", value=current_card,
                               help="Customers with a credit card tend to stay longer.")
        intervention_data['HasCrCard'] = int(new_card)
        if current_card == new_card:
            st.caption(f"Already {'has' if new_card else 'does not have'} a credit card — no change.")

        # Compute live so the comparison is always in sync with the controls.
        row = pd.DataFrame([intervention_data])
        for col in REQUIRED:
            if col not in row.columns:
                row[col] = customer_row.get(col, 0)
        new_prob = float(churn_model.predict_proba(row[REQUIRED])[0, 1])
        old_risk = float(customer_row['Churn_Prob'])
        risk_pct = ((old_risk - new_prob) / old_risk * 100) if old_risk > 0 else 0

        st.write("**Result of the change**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Old risk of leaving", f"{old_risk:.0%}")
        c2.metric("New risk of leaving", f"{new_prob:.0%}")
        c3.metric("Risk reduction", f"{risk_pct:.0f}%")

        if new_prob < old_risk:
            st.success(f"This change could reduce the risk of leaving by about {risk_pct:.0f}%.")
        elif abs(risk_pct) < 2:
            st.info(f"Almost no change in risk ({risk_pct:+.0f}%).")
        else:
            st.warning(f"This change might increase the risk of leaving by about {abs(risk_pct):.0f}%.")

        changes = []
        original = customer_row.to_dict()
        for key in ['IsActiveMember', 'NumOfProducts', 'HasCrCard']:
            if original.get(key) != intervention_data.get(key):
                direction = "increased" if intervention_data[key] > original.get(key, 0) else "decreased"
                changes.append(f"- {key}: {direction} from {original.get(key)} to {intervention_data[key]}")
        if changes:
            st.caption("What changed:\n" + "\n".join(changes))
        else:
            st.caption("No changes were made.")

        st.divider()
        st.write("**How this customer compares to their group**")
        seg_data = data[data["Segment"] == int(customer_row['Segment'])]
        if len(seg_data) > 0:
            avg_risk = seg_data['Churn_Prob'].mean()
            avg_balance = seg_data['Balance'].mean()
            avg_products = seg_data['NumOfProducts'].mean()
            c1, c2, c3 = st.columns(3)
            c1.metric("Group's average risk", f"{avg_risk:.0%}")
            c2.metric("This customer's balance", f"${customer_row['Balance']:.0f}",
                      delta=f"Group average: ${avg_balance:.0f}")
            c3.metric("This customer's products", f"{int(customer_row['NumOfProducts'])}",
                      delta=f"Group average: {avg_products:.1f}")

# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
elif page == "Feature importance":
    st.title("What drives churn?")
    st.caption("The model looks at many inputs. This chart ranks them by how much each "
               "one influences the risk score.")

    names = churn_model.named_steps["prep"].get_feature_names_out()
    values = churn_model.named_steps["clf"].feature_importances_
    imp = pd.DataFrame({"Feature": names, "Importance": values})
    imp["Feature"] = imp["Feature"].str.replace(r"^(num|cat|bin)__", "", regex=True)
    imp = imp.sort_values("Importance")

    fig = px.bar(
        imp, x="Importance", y="Feature", orientation="h",
        title="Key factors influencing churn risk",
        color="Importance", color_continuous_scale=["#DCE6F2", "#3B6FB0", "#1F3B66"],
        template="plotly_white",
    )
    fig.update_layout(coloraxis_showscale=False, margin=dict(l=20, r=20, t=50, b=20),
                      height=560, xaxis_title="Importance score", yaxis_title="")
    st.plotly_chart(fig, width="stretch")
    st.caption("Importance shows which inputs the model relies on, not proof of cause.")

# ---------------------------------------------------------------------------
# High-risk customers
# ---------------------------------------------------------------------------
elif page == "High-risk customers":
    st.title("High-risk customers")
    st.caption("Filter and review the customers most likely to leave, then estimate "
               "whether a retention campaign is worth it.")

    threshold = st.slider("Risk threshold", 0.1, 0.95, 0.5, 0.05)
    seg_choice = st.multiselect("Segment", sorted(data["Segment"].unique()),
                                default=sorted(data["Segment"].unique()))
    view = data[(data["Churn_Prob"] >= threshold) & (data["Segment"].isin(seg_choice))]
    st.write(f"**{len(view):,}** customers match.")
    st.dataframe(view.sort_values("Churn_Prob", ascending=False), width="stretch")
    st.download_button("Download list", view.to_csv(index=False), "high_risk_customers.csv")
    st.info("Suggestions such as reviewing onboarding, service quality or retention "
           "offers are advisory and should be reviewed by business users.")

    st.divider()
    st.subheader("Campaign ROI estimator")
    st.write("Estimate whether a retention campaign is worth the cost. Figures are "
             "planning estimates, not guarantees.")

    r1, r2, r3, r4 = st.columns(4)
    cost_per_customer = r1.number_input("Cost per intervention ($)", min_value=0.0,
                                        value=200.0, step=10.0)
    lifetime_value = r2.number_input("Lifetime value of a saved customer ($)", min_value=0.0,
                                     value=2000.0, step=100.0)
    save_rate = r3.slider("Share of targeted customers the offer saves (%)", 0, 100, 30, 5) / 100
    use_avg_balance = r4.checkbox("Use average balance as lifetime value",
                                  help="Overrides the lifetime value above with the mean "
                                       "balance of the targeted customers.")

    ltv = float(view["Balance"].mean()) if use_avg_balance and len(view) else lifetime_value
    n_target = len(view)
    expected_saves = cost = value_saved = net = roi = 0.0
    if n_target == 0:
        st.info("No customers match the current filters, so there is nothing to estimate. "
                "Lower the risk threshold or widen the segments.")
    else:
        expected_saves = float(view["Churn_Prob"].sum() * save_rate)
        cost = n_target * cost_per_customer
        value_saved = expected_saves * ltv
        net = value_saved - cost
        roi = (net / cost * 100) if cost > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers targeted", f"{n_target:,}")
    k2.metric("Expected customers saved", f"{expected_saves:,.0f}")
    k3.metric("Campaign cost", f"${cost:,.0f}")
    k4.metric("Net value", f"${net:,.0f}", delta=f"ROI {roi:,.0f}%")

    if net >= 0:
        st.success(f"At these assumptions the campaign is projected to net "
                   f"${net:,.0f} — a {roi:,.0f}% return on spend.")
    else:
        st.warning(f"At these assumptions the campaign is projected to lose "
                   f"${abs(net):,.0f}. Try a higher save rate, lower cost, or a "
                   "tighter risk threshold.")

    rows = []
    for rate in (0.1, 0.2, 0.3, 0.4, 0.5):
        saved = float(view["Churn_Prob"].sum() * rate)
        value = saved * ltv
        rows.append({"Save rate": f"{rate:.0%}",
                     "Expected saved": round(saved),
                     "Value saved ($)": round(value),
                     "Cost ($)": round(cost),
                     "Net ($)": round(value - cost)})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption("Lifetime value uses the mean balance only as a rough proxy when "
               "selected. Real figures depend on margins and offer effectiveness — "
               "validate before acting.")

# ---------------------------------------------------------------------------
# Model performance
# ---------------------------------------------------------------------------
elif page == "Model performance":
    st.title("Model performance")
    st.caption("These scores were measured on a held-out test set (data the model did "
               "not train on), so they reflect real-world accuracy.")
    st.dataframe(model_results, width="stretch")
    st.caption("Higher Precision / Recall / F1 / ROC-AUC = better model. Metrics were "
               "computed on a test split, not on training data.")

# ---------------------------------------------------------------------------
# Train on your own data
# ---------------------------------------------------------------------------
elif page == "Train on your own data":
    st.title("Train on your own data")
    st.caption("Upload any customer CSV that has a churn column. The app trains models, "
               "shows accuracy, and groups customers into segments.")

    st.subheader("Step 1 — Upload your customer CSV")
    up = st.file_uploader("Customer CSV with a churn column", type="csv", key="train_upload")
    if up is None:
        st.info("Upload a CSV to begin.")
        st.stop()

    own, read_err = read_upload(up)
    if read_err:
        st.error(read_err)
        st.stop()
    if len(own) < 30:
        st.error(f"Only {len(own)} rows found. At least 30 rows are needed to train "
                 "and evaluate models reliably.")
        st.stop()

    c1, c2 = st.columns(2)
    c1.metric("Rows", f"{len(own):,}")
    c2.metric("Columns", f"{own.shape[1]}")
    st.caption("First 5 rows of your file:")
    st.dataframe(own.head(), width="stretch")

    st.divider()
    st.subheader("Step 2 — Pick your churn label")
    churn_words = ("churn", "exited", "exit", "attrition", "left", "cancell",
                   "converted", "conversion", "retained", "survived", "label",
                   "target", "is_", "default")
    binary_cols = []
    for c in own.columns:
        vals = set(own[c].dropna().astype(str).unique())
        if len(vals) == 2:
            binary_cols.append(c)

    def rank(col):
        name = str(col).lower()
        if any(w in name for w in churn_words):
            return 0
        if col in binary_cols:
            return 1
        return 2
    ordered = sorted(own.columns, key=rank)
    default_target = ordered[0] if ordered else own.columns[-1]

    target = st.selectbox("Which column says whether the customer churned?", own.columns,
                          index=list(own.columns).index(default_target))
    if binary_cols and target not in binary_cols:
        st.caption("Binary columns that usually work as a churn label: "
                   + ", ".join(binary_cols[:6]))
    if own[target].dropna().nunique() < 2:
        st.error(f"Column '{target}' has only one distinct value, so it cannot be a "
                 "churn label. Pick a column that splits customers into churned and "
                 "not-churned.")
        st.stop()

    values = sorted(own[target].dropna().astype(str).unique())
    if len(values) > 10:
        st.error(f"Column '{target}' has {len(values)} different values, so it looks "
                 f"like a score or ID — not a churn label.")
        st.write("Try one of these binary columns instead:")
        st.write(", ".join(binary_cols[:6]) if binary_cols else "No binary columns found.")
        st.stop()
    positive = st.selectbox(f"Which value in '{target}' means the customer churned?",
                            values, index=len(values) - 1)
    drop_cols = st.multiselect("Columns to ignore (IDs, names, etc.)",
                               [c for c in own.columns if c != target],
                               help="Exclude columns that shouldn't be used as features.")

    st.divider()
    st.subheader("Step 3 — Segmentation settings")
    num_cols, cat_cols, notes = trainer.split_columns(own, target, drop_cols)
    seg_cols = st.multiselect("Numeric columns for segmentation", num_cols, default=num_cols[:4])
    k = st.slider("Number of segments (k)", 2, 8, 4)

    template = pd.DataFrame({
        "CreditScore": [650], "Geography": ["France"], "Gender": ["Male"],
        "Age": [40], "Tenure": [5], "Balance": [75000.0],
        "NumOfProducts": [2], "HasCrCard": [1], "IsActiveMember": [1],
        "EstimatedSalary": [100000.0], "Exited": [0],
    })
    st.download_button("Download CSV template", template.to_csv(index=False),
                       "churn_template.csv",
                       "Download a sample CSV with the expected columns")

    st.divider()
    st.subheader("Step 4 — Train and evaluate")
    if st.button("Train models", type="primary"):
        if len(seg_cols) < 2:
            st.error("Choose at least two numeric columns for segmentation.")
            st.stop()
        progress = st.progress(0, text="Preparing data...")
        try:
            out = trainer.train_models(own, target, positive, drop_cols)
            progress.progress(45, text="Training models...")
            scored = trainer.score_all(own, out, target, positive)
            progress.progress(70, text="Segmenting customers...")
            seg = trainer.segment(scored, seg_cols, k)
            progress.progress(85, text="Computing segment profiles...")
            ks = trainer.k_scores(scored, seg_cols)
            progress.progress(100, text="Done.")
        except ValueError as err:
            st.error(str(err))
            st.stop()
        st.session_state["own"] = (out, seg, ks, seg_cols)
        st.rerun()

    st.divider()
    st.subheader("Step 5 — Results")
    if "own" in st.session_state:
        out, seg, ks, seg_cols = st.session_state["own"]

        for n in out["notes"]:
            st.info(n)

        c1, c2, c3 = st.columns(3)
        c1.metric("Churn rate", f"{out['churn_rate']:.1%}")
        c2.metric("Training rows", f"{out['n_train']:,}")
        c3.metric("Test rows", f"{out['n_test']:,}")
        st.caption(f"Best model by ROC-AUC: **{out['best']}**. Predictions below use this model.")

        st.subheader("Model comparison (held-out test set)")
        results_df = out["results"].copy()
        results_df["ROC-AUC"] = results_df["ROC-AUC"].map("{:.3f}".format)
        results_df["F1"] = results_df["F1"].map("{:.3f}".format)
        st.dataframe(results_df, width="stretch", hide_index=True)
        st.caption("Metrics were computed on a test split, not on training data.")

        st.subheader("What drives churn (Random Forest)")
        top = out["importance"].head(15).sort_values("Importance")
        fig = px.bar(top, x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale=["#DCE6F2", "#3B6FB0", "#1F3B66"],
                     template="plotly_white")
        fig.update_layout(coloraxis_showscale=False, margin=dict(l=20, r=20, t=40, b=20),
                          height=520, xaxis_title="Importance score", yaxis_title="")
        st.plotly_chart(fig, width="stretch")
        st.caption("Importance shows which inputs the model relies on, not proof of cause.")

        st.subheader("Choosing number of segments (k)")
        fig_k = px.line(ks, x="k", y=["Inertia", "Silhouette"], markers=True,
                        template="plotly_white")
        fig_k.update_layout(margin=dict(l=20, r=20, t=40, b=20), height=340,
                            legend_title_text="", yaxis_title="Score")
        st.plotly_chart(fig_k, width="stretch")
        st.caption("Compare silhouette scores and the elbow in inertia. A higher "
                   "silhouette suggests better separated groups.")

        st.subheader("Segment profiles")
        agg = {"Customers": ("Segment", "size"),
               "Avg_Predicted_Risk": ("Churn_Prob", "mean")}
        if "Actual_Churn" in seg.columns:
            agg["Actual_Churn_Rate"] = ("Actual_Churn", "mean")
        for c in seg_cols:
            agg["Avg_" + c] = (c, "mean")
        profile = seg.groupby("Segment").agg(**agg).round(2)
        st.dataframe(profile, width="stretch")

        st.subheader("Highest-risk customers")
        st.dataframe(seg.sort_values("Churn_Prob", ascending=False).head(50),
                     width="stretch")
        st.download_button("Download scored data", seg.to_csv(index=False),
                           "scored_customers.csv",
                           "Save all scored customers with their segments and risk")
        st.caption("Predicted risk is partly based on rows the model trained on. Use the "
                   "test-set metrics above to judge quality. Results are advisory and need "
                   "review by business users.")

# ---------------------------------------------------------------------------
# Business Case Simulation
# ---------------------------------------------------------------------------
elif page == "Business Case Simulation":
    st.title("Business Case Simulation")
    st.caption("One model, three businesses. Pick a playbook and adjust the levers to "
               "see the customer split update.")

    PLAYBOOKS = {
        "E-commerce": {
            "brand": "Amazon · Flipkart",
            "line": "Big spenders get a concierge. Everyone else gets a checkout discount.",
            "lever": "High-value cut-off (balance $)",
            "fallback": "Checkout discount",
            "label": "VIP concierge",
            "lever_help": "Customers above this balance are treated as high value.",
        },
        "Food Tech": {
            "brand": "Zomato · Swiggy",
            "line": "Long-time users get loyalty perks. Newer ones get a win-back coupon.",
            "lever": "Loyal if tenure is at least (years)",
            "fallback": "Win-back coupon",
            "label": "Loyalty boost",
            "lever_help": "Customers at or above this tenure count as loyal.",
        },
        "Streaming": {
            "brand": "Netflix · Prime Video",
            "line": "Premium spenders get a personal retention call. Others get an annual-plan offer.",
            "lever": "Premium spend cut-off (balance $)",
            "fallback": "Annual-plan offer",
            "label": "Retention call",
            "lever_help": "Customers above this balance are treated as premium.",
        },
    }

    pick = st.segmented_control("Playbook", list(PLAYBOOKS),
                                default="E-commerce", label_visibility="collapsed")
    industry = pick or "E-commerce"
    cfg = PLAYBOOKS[industry]

    st.markdown(f"**{cfg['brand']}** — {cfg['line']}")

    s1, s2 = st.columns(2)
    risk_cut = s1.slider("Treat customers above this churn risk", 0.3, 0.95, 0.5, 0.05)
    if industry == "Food Tech":
        lever = s2.slider(cfg["lever"], 0, 10, 3, 1, help=cfg["lever_help"])
    else:
        lever = s2.slider(cfg["lever"], 0, 200000, 80000, 5000, help=cfg["lever_help"])

    at = data[data["Churn_Prob"] >= risk_cut].copy()
    share = 0.0

    if at.empty:
        st.info("No customers at this risk level. Lower the threshold to explore.")
    else:
        at["Action"] = cfg["fallback"]
        if industry == "Food Tech":
            at.loc[at["Tenure"] >= lever, "Action"] = cfg["label"]
        else:
            at.loc[at["Balance"] >= lever, "Action"] = cfg["label"]

        counts = at["Action"].value_counts()
        high_n = int(counts.get(cfg["label"], 0))
        low_n = int(counts.get(cfg["fallback"], 0))
        share = len(at) / len(data)

    k1, k2, k3 = st.columns(3)
    k1.metric("Customers targeted", f"{len(at):,}")
    k2.metric("Share of all customers", f"{share:.1%}")
    if len(at):
        k3.metric("Average churn risk", f"{at['Churn_Prob'].mean():.1%}")
    else:
        k3.metric("Average churn risk", "0%")

    st.divider()

    if at.empty:
        st.info("No customers at this risk level. Lower the threshold to explore.")
    else:
        a1, a2 = st.columns(2)
        a1.metric(cfg["label"], f"{high_n:,}",
                  delta=f"{high_n / len(at):.0%} of targeted", delta_color="off")
        a1.caption(f"Avg risk: {at.loc[at['Action'] == cfg['label'], 'Churn_Prob'].mean():.1%}"
                   if high_n else "No customers in this group.")
        a2.metric(cfg["fallback"], f"{low_n:,}",
                  delta=f"{low_n / len(at):.0%} of targeted", delta_color="off")
        a2.caption(f"Avg risk: {at.loc[at['Action'] == cfg['fallback'], 'Churn_Prob'].mean():.1%}"
                   if low_n else "No customers in this group.")

    st.divider()
    if not at.empty:
        split = (at.groupby("Action")
                 .agg(Customers=("Churn_Prob", "size"),
                      Risk=("Churn_Prob", "mean")).reset_index())
        fig = px.pie(split, names="Action", values="Customers", hole=0.62, color="Action",
                     color_discrete_map={cfg["label"]: "#B23A3A", cfg["fallback"]: "#3B6FB0"},
                     template="plotly_white")
        fig.update_traces(textposition="outside", textinfo="percent+label")
        fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                          height=320, title_text="Who gets which playbook")
        st.plotly_chart(fig, width="stretch")

    st.caption(f"{share:.1%} of the customer base sits above {risk_cut:.0%} churn risk. "
               "Adjust the sliders above — every number on this page updates.")
