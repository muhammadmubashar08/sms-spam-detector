import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩")

@st.cache_resource
def load_model():
    return joblib.load("spam_model.joblib")   # TF-IDF + best classifier pipeline

model = load_model()

st.title("📩 SMS Spam Detector")
st.write("TF-IDF + machine learning classifier trained on the SMS Spam Collection (AIC354, Assignment 4).")

examples = {
    "(type your own)": "",
    "Spam example": "Congratulations! You won a free iPhone. Click here to claim now",
    "Ham example": "Hey, are we still meeting for lunch tomorrow?",
    "Spam example 2": "URGENT: your account is suspended. Call 0800 123456 to verify",
}
choice = st.selectbox("Try an example", list(examples.keys()))
message = st.text_area("Enter an SMS message", value=examples[choice], height=120)

if st.button("Predict", type="primary"):
    if not message.strip():
        st.warning("Please enter a message.")
    else:
        if hasattr(model, "predict_proba"):
            p_spam = float(model.predict_proba([message])[0][1])
        else:  # e.g. LinearSVC has no predict_proba -> squash decision score
            score = float(model.decision_function([message])[0])
            p_spam = 1 / (1 + np.exp(-2 * score))
        if p_spam >= 0.5:
            st.error(f"🚨 SPAM  (confidence: {p_spam:.1%})")
        else:
            st.success(f"✅ HAM / legitimate  (confidence: {1 - p_spam:.1%})")
        st.progress(p_spam, text=f"Spam probability: {p_spam:.1%}")
