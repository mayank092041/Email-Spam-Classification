import streamlit as st
import pickle
import numpy as np

# Load trained model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("📧 Email Spam Classifier")

user_input = st.text_area("Enter the email content:")

# Threshold (tune between 0.4–0.6 if needed)
THRESHOLD = 0.45  

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        # Vectorize input
        vec = vectorizer.transform([user_input])

        # Get spam probability
        spam_prob = model.predict_proba(vec)[0][1]

        # Decide based on threshold
        if spam_prob >= THRESHOLD:
            st.error(f"🚨 SPAM ({spam_prob*100:.2f}% confidence)")
        else:
            st.success(f"✅ NOT SPAM ({(1-spam_prob)*100:.2f}% confidence)")