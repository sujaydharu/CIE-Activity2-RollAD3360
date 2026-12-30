import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Professional, restrained dashboard styling
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.8rem; padding-bottom: 2.5rem;}
    [data-testid="stMetric"] {
        background: rgba(120, 120, 120, 0.08);
        border: 1px solid rgba(120, 120, 120, 0.18);
        padding: 14px 16px;
        border-radius: 12px;
    }
    .hero {
        padding: 1.35rem 1.5rem;
        border-radius: 16px;
        background: linear-gradient(115deg, #142b45, #245b70);
        color: white;
        margin-bottom: 1rem;
    }
    .hero p {color: #e4edf3; margin-bottom: 0;}
    </style>
    """,
    unsafe_allow_html=True,
)

FEATURE_DESCRIPTIONS = {
    "age": "Age in years",
    "sex": "Sex (0 = Female, 1 = Male)",
    "cp": "Chest pain type (0–3; see project README)",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dl)",
    "fbs": "Fasting blood sugar > 120 mg/dl (0 = No, 1 = Yes)",
    "restecg": "Resting ECG result (dataset code: 0, 1 or 2)",
    "thalach": "Maximum heart rate achieved",
    "exang": "Exercise-induced angina (0 = No, 1 = Yes)",
    "oldpeak": "ST depression induced by exercise relative to rest",
    "slope": "Slope of the peak exercise ST segment (dataset code)",
    "ca": "Number of major vessels (0–3) colored by fluoroscopy",
    "thal": "Thalassemia category (dataset code)",
}

CATEGORICAL_FEATURES = {"sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"}
EXPECTED_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

@st.cache_data
def load_dataset():
    data = pd.read_csv("heart.csv")
    required = set(EXPECTED_FEATURES + ["target"])
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"heart.csv is missing required columns: {', '.join(sorted(missing))}")
    data = data[EXPECTED_FEATURES + ["target"]].drop_duplicates().copy()
    if data.isnull().any().any():
        raise ValueError("The dataset contains missing values. Please clean heart.csv before deployment.")
    return data

@st.cache_resource
def train_model(data):
    X = data[EXPECTED_FEATURES]
    y = data["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(random_state=42)
    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)
    probabilities = model.predict_proba(X_test_scaled)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }
    cm = confusion_matrix(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    coefficients = pd.DataFrame({
        "Feature": EXPECTED_FEATURES,
        "Coefficient": model.coef_[0],
        "Odds Ratio": np.exp(model.coef_[0]),
    }).sort_values("Coefficient", ascending=False)

    return model, scaler, metrics, cm, report, coefficients, y_test, predictions

st.sidebar.title("❤️ Heart Health")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Predict", "Dataset Explorer", "Model Evaluation", "Model Insights"],
)
st.sidebar.divider()
st.sidebar.caption("Machine learning coursework demonstration")
st.sidebar.caption("Logistic Regression · StandardScaler")

st.markdown(
    """
    <div class="hero">
      <h1 style="margin:0;">Heart Disease Prediction</h1>
      <p>Explore the dataset, understand the Logistic Regression model, and try an individual prediction.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    df = load_dataset()
    model, scaler, metrics, cm, report, coefficients, y_test, y_pred = train_model(df)
except Exception as exc:
    st.error(f"Unable to prepare the application: {exc}")
    st.info("Check that heart.csv is present in the same GitHub repository folder as app.py.")
    st.stop()

if page == "Overview":
    st.subheader("Project overview")
    st.write(
        "This application reproduces the workflow in the accompanying notebook: "
        "duplicate removal, an 80/20 stratified train-test split, StandardScaler, "
        "and Logistic Regression."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Dataset rows after deduplication", f"{len(df):,}")
    c2.metric("Input features", len(EXPECTED_FEATURES))
    c3.metric("Target classes", df["target"].nunique())

    st.subheader("Model performance")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    m2.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
    m3.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
    m4.metric("F1-score", f"{metrics['f1'] * 100:.2f}%")
    st.caption(f"ROC-AUC: {metrics['roc_auc']:.4f} · Calculated from the held-out test set.")
    st.info(
        "Educational use only. This model is not a medical device and must not be used "
        "to diagnose, rule out, or guide treatment for heart disease. Consult a qualified clinician."
    )

elif page == "Predict":
    st.subheader("Individual prediction")
    st.write("Enter values for all 13 features. The available category codes are taken from the repository dataset.")
    with st.form("patient_form"):
        cols = st.columns(2)
        patient_values = {}
        for i, feature in enumerate(EXPECTED_FEATURES):
            col = cols[i % 2]
            series = df[feature]
            label = f"{feature} — {FEATURE_DESCRIPTIONS.get(feature, feature)}"
            if feature in CATEGORICAL_FEATURES:
                options = sorted(pd.to_numeric(series).dropna().unique().tolist())
                patient_values[feature] = col.selectbox(
                    label, options=options, format_func=lambda x: str(int(x)) if float(x).is_integer() else str(x)
                )
            else:
                minimum = float(series.min())
                maximum = float(series.max())
                median = float(series.median())
                step = 0.1 if feature == "oldpeak" else 1.0
                patient_values[feature] = col.number_input(
                    label, min_value=minimum, max_value=maximum,
                    value=median, step=step,
                )
        submitted = st.form_submit_button("Run prediction", type="primary", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame([[patient_values[f] for f in EXPECTED_FEATURES]], columns=EXPECTED_FEATURES)
        scaled_input = scaler.transform(input_df)
        prediction = int(model.predict(scaled_input)[0])
        probability = float(model.predict_proba(scaled_input)[0][1])
        st.divider()
        if prediction == 1:
            st.error("Model output: Heart disease class (1)")
        else:
            st.success("Model output: No heart disease class (0)")
        st.metric("Model-estimated probability for class 1", f"{probability * 100:.2f}%")
        st.progress(min(max(probability, 0.0), 1.0))
        st.caption(
            "This is a model probability for the dataset's positive class, not an individual's "
            "clinical risk estimate or diagnosis. The model may be wrong."
        )
        with st.expander("Review submitted feature values"):
            st.dataframe(input_df, use_container_width=True, hide_index=True)

elif page == "Dataset Explorer":
    st.subheader("Dataset explorer")
    a, b, c = st.columns(3)
    a.metric("Rows", f"{len(df):,}")
    b.metric("Columns", len(df.columns))
    c.metric("Duplicate rows remaining", int(df.duplicated().sum()))

    target_filter = st.selectbox("Filter by target", ["All records", "0 — No disease", "1 — Disease present"])
    view = df if target_filter == "All records" else df[df["target"] == (0 if target_filter.startswith("0") else 1)]
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.download_button(
        "Download displayed data as CSV",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="heart_dataset_view.csv",
        mime="text/csv",
    )
    st.subheader("Summary statistics")
    st.dataframe(df.describe().T, use_container_width=True)
    st.subheader("Target distribution")
    counts = df["target"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(["0 — No disease", "1 — Disease present"], [counts.get(0, 0), counts.get(1, 0)])
    ax.set_ylabel("Number of records")
    ax.set_title("Distribution of target classes")
    st.pyplot(fig)
    plt.close(fig)

elif page == "Model Evaluation":
    st.subheader("Held-out test-set evaluation")
    st.caption("80/20 stratified split · random_state=42 · same preprocessing and estimator as the notebook")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    m2.metric("Precision", f"{metrics['precision']:.3f}")
    m3.metric("Recall", f"{metrics['recall']:.3f}")
    m4.metric("F1-score", f"{metrics['f1']:.3f}")
    m5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion matrix**")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["No disease", "Disease"],
            yticklabels=["No disease", "Disease"],
        )
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown("**Classification report**")
        report_df = pd.DataFrame(report).T
        st.dataframe(report_df.round(3), use_container_width=True)

elif page == "Model Insights":
    st.subheader("Feature coefficients and odds ratios")
    st.write(
        "Coefficients are from the fitted Logistic Regression model after StandardScaler. "
        "Their signs describe association with the model's positive class, conditional on the other features."
    )
    st.dataframe(coefficients.round(4), use_container_width=True, hide_index=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ordered = coefficients.sort_values("Coefficient")
    ax.barh(ordered["Feature"], ordered["Coefficient"])
    ax.axvline(0, linewidth=1)
    ax.set_xlabel("Logistic Regression coefficient")
    ax.set_title("Model coefficients by feature")
    st.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Feature correlation")
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation matrix")
    st.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.sidebar.divider()
st.sidebar.caption("Built with Streamlit, Pandas and scikit-learn.")
