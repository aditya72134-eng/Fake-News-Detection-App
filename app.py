import streamlit as st
import pickle
import string
import os
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Page config
st.set_page_config(page_title="Fake News Detector", layout="wide")

# Title
st.title("📰 Fake News Detection App with Visualizations")
st.markdown("Detect whether a news article is real or fake, and explore its contents visually.")

# Load model & vectorizer
@st.cache_resource
def load_model_and_vectorizer():
    with open("fake_news_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_model_and_vectorizer()

# Preprocessing
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = text.split()
    words = [word for word in words if word not in ENGLISH_STOP_WORDS]
    return " ".join(words)

# Input Methods
st.subheader("✍️ Enter News or Upload File")
user_input = st.text_area("Enter your news content:")

uploaded_file = st.file_uploader("Or upload a .txt or .csv file", type=["txt", "csv"])
input_text = ""

if uploaded_file:
    if uploaded_file.type == "text/plain":
        input_text = uploaded_file.read().decode("utf-8")
    elif uploaded_file.type == "text/csv":
        import pandas as pd
        try:
            df = pd.read_csv(uploaded_file)
            st.write("📊 CSV Preview:", df.head())
            col = st.selectbox("Select column containing news text:", df.columns.tolist())
            input_text = " ".join(df[col].astype(str).tolist())
        except Exception as e:
            st.error(f"Error reading CSV: {e}")
elif user_input.strip():
    input_text = user_input.strip()

# Main Action
if st.button("🔍 Check and Visualize"):

    if not input_text.strip():
        st.warning("Please enter or upload content.")
    else:
        clean = preprocess(input_text)
        vectorized = vectorizer.transform([clean])
        prediction = model.predict(vectorized)[0]
        prob = model.predict_proba(vectorized)[0]

        col1, col2 = st.columns(2)

        with col1:
            if prediction == 1:
                st.success("✅ This news appears to be **REAL**.")
            else:
                st.error("🚨 This news appears to be **FAKE**.")
            st.info(f"Confidence: Real: {prob[1]*100:.2f}% | Fake: {prob[0]*100:.2f}%")

        with col2:
            st.subheader("📊 Word Frequency")
            word_freq = Counter(clean.split())
            most_common = word_freq.most_common(20)
            freq_df = pd.DataFrame(most_common, columns=["Word", "Frequency"])
            st.bar_chart(freq_df.set_index("Word"))

        st.subheader("🌥️ Word Cloud")
        wc = WordCloud(width=800, height=400, background_color='white').generate(clean)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wc, interpolation='bilinear')
        ax.axis("off")
        st.pyplot(fig)
