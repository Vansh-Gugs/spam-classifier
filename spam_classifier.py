import os
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

DATA_PATH = os.path.join("data", "sample_sms.csv")

# Load dataset: prefer CSV if available, else fall back to a tiny inline sample
if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
else:
    df = pd.DataFrame({
        "text": [
            "Congratulations! You won a free iPhone",
            "Win a lottery now!!!",
            "Hey, are we still meeting tomorrow?",
            "Don’t forget to bring the assignment",
            "Click this link to claim your prize",
            "Lunch at 1 pm?",
            "Urgent! Update your bank details now"
        ],
        "label": ["spam", "spam", "ham", "ham", "spam", "ham", "spam"]
    })

# Feature extraction (Bag-of-Words)
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["text"])
y = df["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Interactive predictions
try:
    while True:
        msg = input("Enter a message (or 'exit' to quit): ")
        if msg.lower().strip() == "exit":
            break
        vec = vectorizer.transform([msg])
        pred = model.predict(vec)[0]
        print("Prediction:", pred)
except KeyboardInterrupt:
    pass
