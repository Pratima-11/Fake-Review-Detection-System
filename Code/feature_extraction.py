
import re
import math
import pandas as pd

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

POSITIVE_WORDS = {
    "good", "great", "excellent", "amazing", "love",
    "best", "perfect", "wonderful", "awesome", "happy",
    "useful", "beautiful", "easy", "comfortable", "quality"
}

NEGATIVE_WORDS = {
    "bad", "worst", "poor", "terrible", "hate",
    "broken", "disappointed", "problem", "cheap",
    "useless", "defective", "waste", "damage", "slow"
}

VERBS = {
    "is", "am", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did",
    "use", "used", "work", "works", "worked",
    "buy", "bought", "love", "like", "feel",
    "look", "make", "get", "got", "seem", "need"
}

ADJECTIVES = {
    "good", "great", "excellent", "amazing", "bad",
    "poor", "beautiful", "comfortable", "useful",
    "perfect", "cheap", "expensive", "easy", "hard",
    "wonderful", "awesome", "small", "large", "nice"
}


def tokenize(text):
    return re.findall(r"\b[a-zA-Z]+\b", text.lower())


def count_syllables(word):
    word = word.lower()
    vowels = "aeiouy"
    count = 0
    previous_vowel = False

    for char in word:
        is_vowel = char in vowels

        if is_vowel and not previous_vowel:
            count += 1

        previous_vowel = is_vowel

    if word.endswith("e") and count > 1:
        count -= 1

    return max(count, 1)


def extract_features(
    title,
    review_text,
    rating,
    verified_purchase,
    average_rating=None,
    num_reviews=1
):
    title = str(title or "").strip()
    review_text = str(review_text or "").strip()

    text = (title + " " + review_text).strip()
    words = tokenize(text)

    if not words:
        raise ValueError("Review text cannot be empty.")

    word_count = len(words)
    sentence_count = max(
        len(re.findall(r"[.!?]+", text)), 1
    )

    positive_count = sum(
        word in POSITIVE_WORDS for word in words
    )

    negative_count = sum(
        word in NEGATIVE_WORDS for word in words
    )

    sentiment_score = (
        positive_count - negative_count
    ) / max(word_count, 1)

    # Convert sentiment to a 0-1 range
    sentiment_score = max(
        0.0, min(1.0, 0.5 + sentiment_score)
    )

    syllable_count = sum(
        count_syllables(word) for word in words
    )

    # Approximate Flesch Reading Ease
    readability = (
        206.835
        - 1.015 * (word_count / sentence_count)
        - 84.6 * (syllable_count / word_count)
    )

    readability = max(-100.0, min(120.0, readability))

    # Simple heuristic counts; not a full linguistic POS tagger
    num_verbs = sum(
        word in VERBS or word.endswith(("ed", "ing"))
        for word in words
    )

    num_adjectives = sum(
        word in ADJECTIVES or word.endswith(("ous", "ful", "able"))
        for word in words
    )

    num_adverbs = sum(
        word.endswith("ly") for word in words
    )

    num_nouns = max(
        word_count - num_verbs - num_adjectives - num_adverbs,
        0
    )

    if average_rating is None:
        average_rating = float(rating)

    rating_deviation = float(rating) - float(average_rating)

    features = {
        "RATING": float(rating),
        "VERIFIED_PURCHASE": int(verified_purchase),
        "REVIEW_LENGTH": len(review_text),
        "TITLE_LENGTH": len(title),
        "SENTIMENT_SCORE": sentiment_score,
        "COHERENT_ENCODED": 1,
        "RATING_DEVIATION": rating_deviation,
        "READABILITY_FRE": readability,
        "NUM_NOUNS": num_nouns,
        "NUM_VERBS": num_verbs,
        "NUM_ADJECTIVES": num_adjectives,
        "NUM_ADVERBS": num_adverbs,
        "AVERAGE_RATING": float(average_rating),
        "NUM_REVIEWS": max(int(num_reviews), 1)
    }

    return pd.DataFrame(
        [features],
        columns=FEATURE_COLUMNS
    )
