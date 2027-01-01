import re
import string
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def simple_lemmatize(word: str) -> str:
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 5:
        base = word[:-3]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if word.endswith("ed") and len(word) > 4:
        base = word[:-2]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " url ", text)
    text = re.sub(r"\d+", " num ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = [
        simple_lemmatize(word)
        for word in text.split()
        if word not in ENGLISH_STOP_WORDS
    ]
    return " ".join(tokens)


def main():
    df = pd.read_csv(
        "SMSSpamCollection",
        sep="\t",
        names=["label", "message"],
        encoding="utf-8",
    )

    df["target"] = df["label"].map({"ham": 0, "spam": 1})
    df["cleaned_message"] = df["message"].apply(preprocess)

    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned_message"],
        df["target"],
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )

    vectorizer = TfidfVectorizer(max_features=3000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)
    print(f"Overall Accuracy : {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(f"Spam Precision   : {precision_score(y_test, y_pred) * 100:.2f}%")
    print(f"Spam Recall      : {recall_score(y_test, y_pred) * 100:.2f}%")
    print(f"Spam F1-Score    : {f1_score(y_test, y_pred) * 100:.2f}%")

    joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
    joblib.dump(model, "spam_classifier_model.pkl")
    print("\nSuccess! Saved 'tfidf_vectorizer.pkl' and 'spam_classifier_model.pkl'.")


if __name__ == "__main__":
    main()
