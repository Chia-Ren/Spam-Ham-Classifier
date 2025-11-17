import joblib

def predict_message(text):
    vectorizer, model = joblib.load("model/spam_model.pkl")
    X = vectorizer.transform([text])
    return model.predict(X)[0]
