# emotion_detector.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_score, recall_score

df = pd.read_csv("emotion_data.csv")

X=df["text"]
y=df["emotion"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=42)

model = Pipeline([
    ("tfidf",TfidfVectorizer(stop_words="english")),
    ("clf",LogisticRegression(max_iter=200))
])

model.fit(X_train,y_train)
y_pred=model.predict(X_test)

print("Precision:",precision_score(y_test,y_pred,average="macro"))
print("Recall:",recall_score(y_test,y_pred,average="macro"))
