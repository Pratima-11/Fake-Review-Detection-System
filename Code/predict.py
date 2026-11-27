
from pathlib import Path
import joblib

from feature_extraction import extract_features


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "Results"
    / "Saved_Models"
    / "best_fake_review_model.joblib"
)


def main():
    print("\n" + "=" * 45)
    print("       FAKE REVIEW DETECTION")
    print("=" * 45)

    if not MODEL_PATH.exists():
        print("Model file not found:", MODEL_PATH)
        return

    model = joblib.load(MODEL_PATH)

    print("\nModel loaded successfully!\n")

    title = input("Review Title: ").strip()
    review_text = input("Review Text: ").strip()

    rating = float(input("Product Rating (1-5): "))

    verified_purchase = int(
        input("Verified Purchase (1=Yes, 0=No): ")
    )

    if not 1 <= rating <= 5:
        print("Rating must be between 1 and 5.")
        return

    if verified_purchase not in [0, 1]:
        print("Verified purchase must be 0 or 1.")
        return

    features = extract_features(
        title=title,
        review_text=review_text,
        rating=rating,
        verified_purchase=verified_purchase
    )

    prediction = model.predict(features)[0]

    if prediction == 0:
        result = "FAKE REVIEW"
    elif prediction == 1:
        result = "GENUINE REVIEW"
    else:
        result = f"UNKNOWN CLASS: {prediction}"

    confidence = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        classes = model.classes_.tolist()

        if prediction in classes:
            index = classes.index(prediction)
            confidence = probabilities[index] * 100

    print("\n" + "=" * 45)
    print("           PREDICTION RESULT")
    print("=" * 45)

    print("Prediction:", result)

    if confidence is not None:
        print(f"Confidence: {confidence:.2f}%")
    else:
        print("Confidence: Not available")

    print("=" * 45)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\nError:", error)
