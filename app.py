from pathlib import Path
import sys
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.express as px
import joblib


# =========================================================
# PATHS AND CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

CODE_DIR = BASE_DIR / "Code"
sys.path.insert(0, str(CODE_DIR))

from feature_extraction import extract_features

MODEL_PATH = BASE_DIR / "Results" / "Saved_Models" / "best_fake_review_model.joblib"

EVALUATION_DIR = BASE_DIR / "Results" / "Model_Evaluation"

COMPARISON_PATH = EVALUATION_DIR / "model_comparison.csv"

CONFUSION_MATRIX_PATH = EVALUATION_DIR / "CatBoost_confusion_matrix.png"

CLASSIFICATION_REPORT_PATH = EVALUATION_DIR / "CatBoost_classification_report.txt"


# =========================================================
# STREAMLIT CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Fake Review Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS - GRAPHITE & SIGNAL
# =========================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #202832;
    color: #F3F5F7;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #19222C;
}

section[data-testid="stSidebar"] * {
    color: #E4EAF0;
}

/* Headings */
.main-title {
    color: #F3F5F7 !important;
    font-size: 32px;
    font-weight: 750;
}

.section-title {
    color: #F3F5F7 !important;
    font-size: 22px;
    font-weight: 700;
}

.subtitle {
    color: #B8C3CE !important;
    font-size: 15px;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background-color: #303D4B !important;
    border: 1px solid #465667 !important;
    border-radius: 13px !important;
    padding: 20px !important;
    box-shadow: 0 3px 10px rgba(0,0,0,0.12);
}

div[data-testid="stMetric"] * {
    color: #F3F5F7 !important;
}

/* Containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #303D4B !important;
    border: 1px solid #465667 !important;
    border-radius: 13px !important;
}

/* Expanders */
div[data-testid="stExpander"] {
    background-color: #303D4B !important;
    border: 1px solid #465667 !important;
    border-radius: 11px !important;
}

div[data-testid="stExpander"] * {
    color: #F3F5F7;
}

/* Input fields */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
    background-color: #405163 !important;
    color: #FFFFFF !important;
    border: 1px solid #617487 !important;
    border-radius: 8px !important;
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #C1CBD5 !important;
}

/* Select boxes */
.stSelectbox div[data-baseweb="select"] {
    background-color: #405163 !important;
    color: #FFFFFF !important;
}

/* Buttons */
.stButton button {
    background-color: #D99A50 !important;
    color: #202832 !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    transition: 0.2s ease;
}

.stButton button:hover {
    background-color: #EAB36F !important;
    color: #202832 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #C1CBD5 !important;
}

.stTabs [aria-selected="true"] {
    color: #E0A35C !important;
}

/* Data tables */
div[data-testid="stDataFrame"] {
    border: 1px solid #465667;
    border-radius: 10px;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #465667;
}

/* Links */
a {
    color: #7EA8D8 !important;
}

/* Remove black top header area */
header[data-testid="stHeader"] {
    background-color: #202832 !important;
}

/* Toolbar background */
div[data-testid="stToolbar"] {
    background-color: #202832 !important;
}

/* Header decoration */
div[data-testid="stDecoration"] {
    background-color: #202832 !important;
}

/* Main app top area */
.stApp > header {
    background-color: #202832 !important;
}

/* Top-right menu and controls */
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg {
    color: #F3F5F7 !important;
    fill: #F3F5F7 !important;
}

/* Ensure consistent background across pages */
[data-testid="stAppViewContainer"] {
    background-color: #202832 !important;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL AND DATA
# =========================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_comparison_data():
    if not COMPARISON_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(COMPARISON_PATH)


try:
    model = load_model()
    model_error = None
except Exception as error:
    model = None
    model_error = str(error)


comparison_df = load_comparison_data()


# =========================================================
# SESSION HISTORY
# =========================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("## 🔍 ReviewGuard")

    st.caption("Fake Review Detection System")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Review Detection",
            "Prediction History",
            "Model Comparison",
            "Model Evaluation",
            "Confusion Matrix"
        ]
    )

    st.divider()

    st.markdown("### Model Information")

    st.write("**Algorithm:** CatBoost")

    st.write("**Model Type:** Supervised Learning")

    st.write("**Task:** Binary Classification")

    st.caption("Fake Review = 0 | Genuine Review = 1")

    st.divider()

    st.caption("Fake Review Detection Project")


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def get_prediction_label(prediction):

    if prediction == 0:
        return "FAKE REVIEW"

    if prediction == 1:
        return "GENUINE REVIEW"

    return f"UNKNOWN CLASS: {prediction}"


def get_confidence(features, prediction):

    if not hasattr(model, "predict_proba"):
        return None

    probabilities = model.predict_proba(features)[0]
    classes = model.classes_.tolist()

    if prediction not in classes:
        return None

    index = classes.index(prediction)

    return float(probabilities[index] * 100)


def show_page_header(title, description):

    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="subtitle">{description}</div>',
        unsafe_allow_html=True
    )

    st.write("")


# =========================================================
# HOME PAGE
# =========================================================

if page == "Home":

    show_page_header(
        "Fake Review Detection Dashboard",
        "An intelligent machine learning system for identifying potentially fake product reviews."
    )

    if model_error:
        st.error(f"Model loading failed: {model_error}")
        st.stop()

    st.success("Machine learning model loaded successfully.")

    total_models = len(comparison_df)

    catboost_row = comparison_df[
        comparison_df["Model"].astype(str).str.lower() == "catboost"
    ] if not comparison_df.empty else pd.DataFrame()

    if not catboost_row.empty:

        accuracy = catboost_row.iloc[0]["Accuracy"] * 100
        precision = catboost_row.iloc[0]["Precision"] * 100
        recall = catboost_row.iloc[0]["Recall"] * 100
        f1_score = catboost_row.iloc[0]["F1 Score"] * 100

    else:
        accuracy = precision = recall = f1_score = 0

    st.markdown("### Model Performance Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy:.2f}%")
    col2.metric("Precision", f"{precision:.2f}%")
    col3.metric("Recall", f"{recall:.2f}%")
    col4.metric("F1 Score", f"{f1_score:.2f}%")

    st.write("")

    col1, col2, col3 = st.columns(3)

    col1.metric("Models Evaluated", total_models)
    col2.metric(
        "Reviews Analyzed This Session",
        len(st.session_state.prediction_history)
    )
    col3.metric("Selected Model", "CatBoost")

    st.divider()

    st.markdown("### About This Project")

    st.write("""
    This application uses machine learning to classify product reviews
    into two categories:

    - **Fake Review:** A review classified as potentially fake by the model.
    - **Genuine Review:** A review classified as potentially genuine by the model.

    The system uses review-related features such as rating, verified purchase,
    review length, sentiment, readability and linguistic characteristics.
    """)

    st.info(
        "The displayed performance metrics come from the existing model "
        "evaluation results, not from the reviews entered into this dashboard."
    )

    st.warning(
        "Live feature extraction currently uses approximations for some "
        "features. Predictions are experimental and should not be treated "
        "as definitive proof that a review is fake or genuine."
    )


# =========================================================
# REVIEW DETECTION PAGE
# =========================================================

elif page == "Review Detection":

    show_page_header(
        "Review Detection",
        "Enter product review details to generate a machine learning prediction."
    )

    if model_error:
        st.error(f"Model loading failed: {model_error}")
        st.stop()

    with st.form("review_prediction_form"):

        st.markdown("### Review Information")

        title = st.text_input(
            "Review Title",
            placeholder="Example: Excellent product quality"
        )

        review_text = st.text_area(
            "Review Text",
            placeholder="Enter the complete product review here...",
            height=180
        )

        col1, col2 = st.columns(2)

        with col1:
            rating = st.slider(
                "Product Rating",
                min_value=1,
                max_value=5,
                value=4
            )

        with col2:
            verified_purchase = st.selectbox(
                "Verified Purchase",
                options=["Yes", "No"]
            )

        submitted = st.form_submit_button(
            "🔍 Analyze Review",
            use_container_width=True
        )

    if submitted:

        if not review_text.strip():
            st.error("Please enter the review text.")

        else:

            try:

                verified_value = (
                    1 if verified_purchase == "Yes" else 0
                )

                features = extract_features(
                    title=title,
                    review_text=review_text,
                    rating=rating,
                    verified_purchase=verified_value
                )

                prediction = model.predict(features)[0]

                result = get_prediction_label(prediction)

                confidence = get_confidence(
                    features,
                    prediction
                )

                st.divider()

                st.markdown("### Prediction Result")

                if prediction == 0:

                    st.error("🚨 Classification: FAKE REVIEW")

                elif prediction == 1:

                    st.success("✅ Classification: GENUINE REVIEW")

                else:

                    st.warning(result)

                if confidence is not None:

                    st.metric(
                        "Model Score for Predicted Class",
                        f"{confidence:.2f}%"
                    )

                    st.progress(
                        min(max(confidence / 100, 0.0), 1.0)
                    )

                else:

                    st.info("Probability score is not available for this model.")

                st.caption(
                    "This percentage is the model's predicted class probability, "
                    "not a guarantee or independently calibrated certainty."
                )

                st.markdown("### Submitted Review")

                st.write(f"**Title:** {title or 'Not provided'}")

                st.write(f"**Review:** {review_text}")

                st.write(f"**Rating:** {rating}/5")

                st.write(f"**Verified Purchase:** {verified_purchase}")

                # Store result in session history

                history_record = {
                    "Date & Time": datetime.now().strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "Review Title": title,
                    "Review Text": review_text,
                    "Rating": rating,
                    "Verified Purchase": verified_purchase,
                    "Prediction": result,
                    "Model Score (%)": (
                        round(confidence, 2)
                        if confidence is not None
                        else None
                    )
                }

                st.session_state.prediction_history.insert(
                    0,
                    history_record
                )

            except Exception as error:

                st.error(f"Prediction error: {error}")

    st.divider()

    st.warning(
        "Important: Some input features are currently approximated. "
        "The live prediction pipeline must be aligned with the original "
        "dataset preprocessing before claiming reliable real-world detection."
    )


# =========================================================
# PREDICTION HISTORY PAGE
# =========================================================

elif page == "Prediction History":

    show_page_header(
        "Prediction History",
        "Review the predictions generated during the current application session."
    )

    history = st.session_state.prediction_history

    if not history:

        st.info("No predictions available yet. Analyze a review first.")

    else:

        history_df = pd.DataFrame(history)

        fake_count = sum(
            item["Prediction"] == "FAKE REVIEW"
            for item in history
        )

        genuine_count = sum(
            item["Prediction"] == "GENUINE REVIEW"
            for item in history
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Predictions", len(history))

        col2.metric("Fake Reviews", fake_count)

        col3.metric("Genuine Reviews", genuine_count)

        st.divider()

        st.markdown("### Prediction Records")

        st.dataframe(
            history_df.drop(columns=["Review Text"]),
            use_container_width=True,
            hide_index=True
        )

        with st.expander("View Full Review Text"):

            for index, item in enumerate(history):

                st.markdown(
                    f"**{index + 1}. {item['Review Title'] or 'Untitled Review'}**"
                )

                st.write(item["Review Text"])

                st.caption(
                    f"Prediction: {item['Prediction']} | "
                    f"Rating: {item['Rating']}/5"
                )

                st.divider()

        csv_data = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Prediction History",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.prediction_history = []

            st.rerun()

        st.caption(
            "History is stored in application session memory. "
            "It is not yet saved permanently in a database."
        )


# =========================================================
# MODEL COMPARISON PAGE
# =========================================================

elif page == "Model Comparison":

    show_page_header(
        "Model Comparison",
        "Compare the performance of the machine learning algorithms evaluated during training."
    )

    if comparison_df.empty:

        st.error("Model comparison CSV file was not found.")

    else:

        st.markdown("### Model Performance Dataset")

        display_df = comparison_df.copy()

        percentage_columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ]

        for column in percentage_columns:

            if column in display_df.columns:

                display_df[column] = (
                    display_df[column] * 100
                ).round(2)

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.markdown("### Performance Visualization")

        available_metrics = [
            column
            for column in percentage_columns
            if column in comparison_df.columns
        ]

        selected_metric = st.selectbox(
            "Select Performance Metric",
            available_metrics,
            index=3 if "F1 Score" in available_metrics else 0
        )

        chart_df = comparison_df.sort_values(
            by=selected_metric,
            ascending=False
        )

        fig = px.bar(
            chart_df,
            x="Model",
            y=selected_metric,
            color=selected_metric,
            text=chart_df[selected_metric].apply(
                lambda value: f"{value * 100:.2f}%"
            ),
            title=f"Model Comparison - {selected_metric}",
            labels={
                selected_metric: "Score",
                "Model": "Machine Learning Model"
            }
        )

        fig.update_layout(
            yaxis_tickformat=".0%",
            xaxis_tickangle=-35,
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        if "Training Time (seconds)" in comparison_df.columns:

            st.markdown("### Training Time Comparison")

            time_df = comparison_df.sort_values(
                by="Training Time (seconds)",
                ascending=True
            )

            time_fig = px.bar(
                time_df,
                x="Model",
                y="Training Time (seconds)",
                title="Training Time by Model",
                color="Training Time (seconds)"
            )

            time_fig.update_layout(
                xaxis_tickangle=-35,
                showlegend=False
            )

            st.plotly_chart(
                time_fig,
                use_container_width=True
            )

        st.info(
            "These metrics represent the saved training evaluation results "
            "on the original held-out test set."
        )


# =========================================================
# MODEL EVALUATION PAGE
# =========================================================

elif page == "Model Evaluation":

    show_page_header(
        "Model Evaluation",
        "Detailed evaluation results for the selected CatBoost model."
    )

    if not comparison_df.empty:

        catboost_row = comparison_df[
            comparison_df["Model"].astype(str).str.lower() == "catboost"
        ]

        if not catboost_row.empty:

            row = catboost_row.iloc[0]

            st.markdown("### CatBoost Performance Metrics")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Accuracy",
                f"{row['Accuracy'] * 100:.2f}%"
            )

            col2.metric(
                "Precision",
                f"{row['Precision'] * 100:.2f}%"
            )

            col3.metric(
                "Recall",
                f"{row['Recall'] * 100:.2f}%"
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "F1 Score",
                f"{row['F1 Score'] * 100:.2f}%"
            )

            col2.metric(
                "ROC-AUC",
                f"{row['ROC-AUC'] * 100:.2f}%"
            )

            col3.metric(
                "Training Time",
                f"{row['Training Time (seconds)']:.3f} sec"
            )

    st.divider()

    st.markdown("### Classification Report")

    if CLASSIFICATION_REPORT_PATH.exists():

        report_text = CLASSIFICATION_REPORT_PATH.read_text(
            encoding="utf-8"
        )

        st.code(report_text, language="text")

    else:

        st.warning("CatBoost classification report file not found.")

    st.markdown("### Understanding the Metrics")

    st.write("""
    - **Accuracy:** Percentage of all test predictions classified correctly.
    - **Precision:** How many predicted positive cases were actually positive.
    - **Recall:** How many actual positive cases were correctly identified.
    - **F1 Score:** Harmonic mean of precision and recall.
    - **ROC-AUC:** Measures how well the model separates the two classes.
    """)

    st.caption(
        "The evaluation report describes the original test-set performance. "
        "It does not independently validate the current live feature extraction."
    )


# =========================================================
# CONFUSION MATRIX PAGE
# =========================================================

elif page == "Confusion Matrix":

    show_page_header(
        "Confusion Matrix",
        "Visual representation of the CatBoost model's classification results."
    )

    if CONFUSION_MATRIX_PATH.exists():

        st.markdown("### CatBoost Confusion Matrix")

        st.image(
            str(CONFUSION_MATRIX_PATH),
            caption="CatBoost confusion matrix from the saved model evaluation",
            use_container_width=True
        )

        st.markdown("### Confusion Matrix Interpretation")

        st.write("""
        A confusion matrix compares actual labels with predicted labels.

        - **True Positive:** Fake reviews correctly predicted as fake, assuming fake is the positive class.
        - **True Negative:** Genuine reviews correctly predicted as genuine, under that same class convention.
        - **False Positive:** Genuine reviews incorrectly predicted as fake.
        - **False Negative:** Fake reviews incorrectly predicted as genuine.
        """)

        st.info(
            "The exact positive/negative interpretation depends on the class "
            "ordering used when the confusion matrix was generated."
        )

    else:

        st.error(
            f"Confusion matrix image not found: {CONFUSION_MATRIX_PATH}"
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Fake Review Detection System | Machine Learning & NLP | "
    "Predictions are model estimates, not proof of review authenticity."
)