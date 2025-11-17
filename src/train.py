import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
import joblib
import os

def train_model():
    # 1. 載入資料
    df = pd.read_csv("data/sms_spam_no_header.csv", names=["label", "text"])
    print(f"✅ Loaded {len(df)} messages.")

    # 2. 分割訓練集與測試集
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42
    )

    # 3. 向量化
    vectorizer = TfidfVectorizer(stop_words="english")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # 4. 訓練模型
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    # 5. 評估
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    print(f"🎯 Model accuracy: {acc:.4f}")

    # 6. 保存模型
    os.makedirs("model", exist_ok=True)
    joblib.dump((vectorizer, model), "model/spam_model.pkl")
    print("💾 Model saved at: model/spam_model.pkl")

if __name__ == "__main__":
    train_model()
