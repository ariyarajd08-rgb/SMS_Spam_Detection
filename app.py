
import streamlit as st
import pickle
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download NLTK stopwords
nltk.download('stopwords', quiet=True)

STOP_WORDS = set(stopwords.words('english'))
ps = PorterStemmer()

# Load saved model and vectorizer
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)


# Text preprocessing function
def preprocess(message):
    message = message.lower()
    words = re.sub('[^a-zA-Z]', ' ', message)
    words = words.split()
    words = [ps.stem(word) for word in words if word not in STOP_WORDS]
    return " ".join(words)


# Streamlit application
st.title("SMS Spam Detection")
st.write("Enter a message to check whether it is Spam or Ham.")

message = st.text_area("Enter your SMS message:")

if st.button("Predict"):
    if message.strip() == "":
        st.warning("Please enter a message.")
    else:
        processed_message = preprocess(message)
        transformed_message = vectorizer.transform([processed_message])
        prediction = model.predict(transformed_message)

        if prediction[0] == 1:
            st.error("Spam Message")
        else:
            st.success("Ham Message")
