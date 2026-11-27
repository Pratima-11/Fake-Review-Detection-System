
"""
FAKE REVIEW DETECTION
Complete Machine Learning Model Training & Evaluation

Dataset: Datasets/amazon_reviews_training.csv
Target: LABEL_ENCODED
"""

import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    BaggingClassifier
)

from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import (
    LogisticRegression,
    RidgeClassifier,
    SGDClassifier
)

from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.svm import LinearSVC, SVC

warnings.filterwarnings("ignore")


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "Datasets" / "amazon_reviews_training.csv"

RESULTS_DIR = BASE_DIR / "Results" / "Model_Evaluation"
MODELS_DIR = BASE_DIR / "Results" / "Saved_Models"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. DATASET CONFIGURATION
# ==========================================

TARGET_COLUMN = "LABEL_ENCODED"

FEATURE_COLUMNS = [
    "RATING",
    "VERIFIED_PURCHASE",
    "REVIEW_LENGTH",
    "TITLE_LENGTH",
    "SENTIMENT_SCORE",
    "COHERENT_ENCODED",
    "RATING_DEVIATION",
    "READABILITY_FRE",
    "NUM_NOUNS",
    "NUM_VERBS",
    "NUM_ADJECTIVES",
    "NUM_ADVERBS",
    "AVERAGE_RATING",
    "NUM_REVIEWS"
]


# ==========================================
# 3. LOAD DATASET
# ==========================================

print("\n" + "=" * 65)
print("          FAKE REVIEW DETECTION SYSTEM")
print("          MACHINE LEARNING MODEL TRAINING")
print("=" * 65)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nAvailable columns:")
print(df.columns.tolist())


# ==========================================
# 4. DATA VALIDATION
# ==========================================

required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df = df[required_columns].copy()

# Convert features to numeric
for col in FEATURE_COLUMNS:
    df[col] = pd.to_numeric(
        df[col], errors="coerce"
    )

# Handle missing and infinite values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

df.dropna(subset=[TARGET_COLUMN], inplace=True)

df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].fillna(
    df[FEATURE_COLUMNS].median()
)

# Remove duplicate rows
df.drop_duplicates(inplace=True)

X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN]

print("\nDataset after preprocessing:")
print("Features:", X.shape)
print("Target:", y.shape)

print("\nClass distribution:")
print(y.value_counts())


# ==========================================
# 5. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))


# ==========================================
# 6. DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {}


# Traditional ML models

models["LogisticRegression"] = LogisticRegression(
    max_iter=2000,
    random_state=42
)

models["RandomForest"] = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

models["DecisionTree"] = DecisionTreeClassifier(
    random_state=42
)

models["ExtraTree"] = ExtraTreeClassifier(
    random_state=42
)

models["ExtraTrees"] = ExtraTreesClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

models["AdaBoost"] = AdaBoostClassifier(
    n_estimators=100,
    random_state=42
)

models["KNN"] = KNeighborsClassifier(
    n_neighbors=5,
    n_jobs=-1
)

models["Ridge"] = RidgeClassifier()

models["SGD"] = SGDClassifier(
    loss="log_loss",
    max_iter=2000,
    random_state=42
)

models["Bagging"] = BaggingClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

models["MultinomialNB"] = MultinomialNB()

models["BernoulliNB"] = BernoulliNB()

models["LinearSVC"] = LinearSVC(
    max_iter=5000,
    random_state=42
)

models["SVM"] = SVC(
    probability=True,
    random_state=42
)


# Optional advanced models

try:
    from xgboost import XGBClassifier

    models["XGBoost"] = XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )

except ImportError:
    print("\nXGBoost not installed. Skipping XGBoost.")


try:
    from catboost import CatBoostClassifier

    models["CatBoost"] = CatBoostClassifier(
        iterations=150,
        depth=6,
        learning_rate=0.1,
        verbose=0,
        random_seed=42,
        allow_writing_files=False
    )

except ImportError:
    print("\nCatBoost not installed. Skipping CatBoost.")


try:
    from lightgbm import LGBMClassifier

    models["LightGBM"] = LGBMClassifier(
        n_estimators=150,
        learning_rate=0.1,
        random_state=42,
        verbosity=-1,
        n_jobs=-1
    )

except ImportError:
    print("\nLightGBM not installed. Skipping LightGBM.")


# ==========================================
# 7. MODEL TRAINING AND EVALUATION
# ==========================================

results = []

best_model = None
best_model_name = None
best_f1 = -1

print("\n" + "=" * 65)
print("              STARTING MODEL TRAINING")
print("=" * 65)

for model_name, classifier in models.items():

    print(f"\nTraining: {model_name}")

    start_time = time.time()

    try:

        # Scaling is fitted only on training data.
        model_pipeline = Pipeline([
            ("scaler", MinMaxScaler()),
            ("classifier", classifier)
        ])

        # Train model
        model_pipeline.fit(X_train, y_train)

        # Predictions
        y_pred = model_pipeline.predict(X_test)

        # Evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        # ROC-AUC
        roc_auc = np.nan

        try:
            if hasattr(model_pipeline, "predict_proba"):

                y_scores = model_pipeline.predict_proba(X_test)[:, 1]

            elif hasattr(model_pipeline, "decision_function"):

                y_scores = model_pipeline.decision_function(X_test)

            else:
                y_scores = None

            if y_scores is not None:
                roc_auc = roc_auc_score(
                    y_test,
                    y_scores
                )

        except Exception:
            pass

        runtime = time.time() - start_time

        # Store results
        results.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "ROC-AUC": roc_auc,
            "Training Time (seconds)": runtime
        })

        # Save individual model
        model_path = MODELS_DIR / f"{model_name}.joblib"

        joblib.dump(model_pipeline, model_path)

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(7, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=np.unique(y),
            yticklabels=np.unique(y)
        )

        plt.title(f"{model_name} - Confusion Matrix")
        plt.xlabel("Predicted Label")
        plt.ylabel("Actual Label")
        plt.tight_layout()

        plt.savefig(
            RESULTS_DIR / f"{model_name}_confusion_matrix.png",
            dpi=300
        )

        plt.close()

        # Classification report
        report = classification_report(
            y_test,
            y_pred,
            zero_division=0
        )

        with open(
            RESULTS_DIR / f"{model_name}_classification_report.txt",
            "w",
            encoding="utf-8"
        ) as file:

            file.write(f"Model: {model_name}\n\n")
            file.write(report)

        # Best model selection
        if f1 > best_f1:

            best_f1 = f1
            best_model = model_pipeline
            best_model_name = model_name

        print("-" * 45)
        print("Accuracy :", f"{accuracy:.4f}")
        print("Precision:", f"{precision:.4f}")
        print("Recall   :", f"{recall:.4f}")
        print("F1 Score :", f"{f1:.4f}")

        if not np.isnan(roc_auc):
            print("ROC-AUC  :", f"{roc_auc:.4f}")

        print("Time     :", f"{runtime:.2f} seconds")
        print("Status   : SUCCESS")

    except Exception as error:

        print(f"ERROR training {model_name}: {error}")


# ==========================================
# 8. MODEL COMPARISON
# ==========================================

if not results:
    raise RuntimeError(
        "No models were successfully trained."
    )

results_df = pd.DataFrame(results)

results_df.sort_values(
    by="F1 Score",
    ascending=False,
    inplace=True
)

print("\n" + "=" * 65)
print("              MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

# Save comparison CSV
results_df.to_csv(
    RESULTS_DIR / "model_comparison.csv",
    index=False
)


# ==========================================
# 9. MODEL COMPARISON GRAPH
# ==========================================

plt.figure(figsize=(13, 7))

plot_data = results_df.melt(
    id_vars="Model",
    value_vars=[
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],
    var_name="Metric",
    value_name="Score"
)

sns.barplot(
    data=plot_data,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Machine Learning Model Performance Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Performance Score")
plt.xticks(rotation=45, ha="right")
plt.ylim(0, 1.05)
plt.legend(title="Evaluation Metrics")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "model_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 10. SAVE BEST MODEL
# ==========================================

best_model_path = MODELS_DIR / "best_fake_review_model.joblib"

joblib.dump(best_model, best_model_path)

print("\n" + "=" * 65)
print("              BEST MODEL")
print("=" * 65)

print("Best Model:", best_model_name)
print("Best F1 Score:", f"{best_f1:.4f}")
print("Saved Model:", best_model_path)


# ==========================================
# 11. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("          MODEL TRAINING COMPLETED")
print("=" * 65)

print("Total models attempted:", len(models))
print("Successful models:", len(results))
print("Best performing model:", best_model_name)

print("\nResults saved in:")
print(RESULTS_DIR)

print("\nTrained models saved in:")
print(MODELS_DIR)

print("\nGenerated files:")
print("1. model_comparison.csv")
print("2. model_comparison.png")
print("3. Individual confusion matrices")
print("4. Individual classification reports")
print("5. Individual trained model files")
print("6. best_fake_review_model.joblib")

print("\nTRAINING FINISHED SUCCESSFULLY!")
print("=" * 65)
