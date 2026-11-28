import joblib
import numpy as np
import gradio as gr

model = joblib.load("spam_model.joblib")   # TF-IDF + best classifier pipeline

def predict(message):
    if not message or not message.strip():
        return {"Please enter a message": 1.0}
    clf = model.named_steps["clf"]
    if hasattr(model, "predict_proba"):
        p_spam = float(model.predict_proba([message])[0][1])
    else:  # e.g. LinearSVC has no predict_proba -> squash decision score
        score = float(model.decision_function([message])[0])
        p_spam = 1 / (1 + np.exp(-2 * score))
    return {"Spam": p_spam, "Ham (legitimate)": 1 - p_spam}

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=4, label="Enter an SMS message", placeholder="Type or paste a message..."),
    outputs=gr.Label(num_top_classes=2, label="Prediction"),
    title="SMS Spam Detector",
    description="TF-IDF + machine learning classifier trained on the SMS Spam Collection (AIC354, Assignment 4).",
    examples=[["Congratulations! You won a free iPhone. Click here to claim now"],
              ["Hey, are we still meeting for lunch tomorrow?"],
              ["URGENT: your account is suspended. Call 0800 123456 to verify"]],
)

if __name__ == "__main__":
    demo.launch()
