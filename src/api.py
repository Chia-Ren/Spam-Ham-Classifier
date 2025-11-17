from fastapi import FastAPI
from pydantic import BaseModel
from src.predict import predict_message

app = FastAPI(title="Email Spam Classifier API")

class Message(BaseModel):
    text: str

@app.post("/predict")
def predict(msg: Message):
    label = predict_message(msg.text)
    return {"label": label}
