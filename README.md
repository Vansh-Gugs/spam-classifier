# Spam Email Classifier

A simple machine learning project to classify messages as **Spam** or **Ham** using Python and scikit-learn.

## Features
- Bag-of-Words feature extraction using `CountVectorizer`
- Multinomial Naive Bayes classifier
- Interactive prompt to test custom messages

## Setup
```bash
python -m venv venv
# Windows PowerShell
venv\Scripts\activate
# macOS / Linux
# source venv/bin/activate

pip install -r requirements.txt
```

## Run
```bash
python spam_classifier.py
```

## Example
```
Enter a message (or 'exit' to quit): Win money now!!!
Prediction: spam
```

## Dataset (optional)
A tiny sample dataset is included at `data/sample_sms.csv`. The script will automatically use it if present.
