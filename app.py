import streamlit as st
import pickle
import re
import nltk

nltk.download('stopwords', quiet=True)

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

STOP_WORDS = set(stopwords.words('english'))
# Load the saved model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# Load the saved TF-IDF vectorizer
with open("vectorizer.pkl", "rb") as file:
    tfidf = pickle.load(file)

# Create Porter Stemmer
ps = PorterStemmer()

# Function to preprocess user input
def preprocess(text):
    text = text.lower()
    text = re.sub('[^a-zA-Z]', ' ', text)
    words = text.split()
words = [ps.stem(word) for word in words if word not in STOP_WORDS]
return " ".join(words)

# Streamlit webpage
st.title("📩 Spam SMS Detection")

st.write("Enter an SMS message below to check whether it is Spam or Ham.")

# Text input
message = st.text_area("Enter your message:")

# Predict button
if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter a message.")
    else:
        processed_message = preprocess(message)
        vector = tfidf.transform([processed_message])
        prediction = model.predict(vector)

        if prediction[0] == 1:
            st.error("🚫 Spam Message")
        else:
            st.success("✅ Ham Message")
