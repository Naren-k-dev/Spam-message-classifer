import streamlit as st
import joblib
import streamlit as st

st.set_page_config(page_title="Debug Test")

st.title("🚀 Streamlit is running")
st.write("If you see this, Streamlit UI rendering works.")


# Load saved artifacts
tfidf = joblib.load("tfidf_vectorizer.pkl")
model = joblib.load("spam_classifier.pkl")

# App title
st.title("📩 SMS Spam Classifier")

st.write("Enter an SMS message below to check whether it is Spam or Ham.")

# Text input
user_input = st.text_area("SMS Message", height=150)

# Predict button
if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message.")
    else:
        # Transform input text
        vector = tfidf.transform([user_input])

        # Prediction
        prediction = model.predict(vector)[0]
        probability = model.predict_proba(vector)[0][1]

        # Output
        if prediction == "spam":
            st.error(f"🚨 SPAM detected (confidence: {probability:.2f})")
        else:
            st.success(f"✅ HAM message (confidence: {1 - probability:.2f})")
