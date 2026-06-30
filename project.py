

import pandas as pd
import nltk
import re
import pickle
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import os
print("Current Folder:", os.getcwd())
df = pd.read_csv("C:/Users/ARIYA RAJ D/Desktop/Spam-SMS-Detection/Spam_SMS.csv")

le = LabelEncoder()
df['Class'] = le.fit_transform(df['Class'])
print(le.classes_)
ps = PorterStemmer()
def preprocess(text):
    text = text.lower()
    text = re.sub('[^a-zA-Z]',' ',text)
    words = text.split()
    words = [ps.stem(word) for word in words if word not in stopwords.words('english')]
    return " ".join(words)
df['Message'] = df['Message'].apply(preprocess)
print(df.head())

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(df['Message'])
y = df['Class']
print(X.shape)
print(y.shape)
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy*100)
message = ["Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question."]
message = [preprocess(message[0])]
message = tfidf.transform(message)

prediction = model.predict(message)
print(prediction)
if prediction[0] == 1:
    print("Spam Message")
else:
    print("Ham Message")

with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

with open("vectorizer.pkl", "wb") as file:
    pickle.dump(tfidf, file)

print("Model and vectorizer saved successfully!")