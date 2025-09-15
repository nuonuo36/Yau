import nltk
import pandas as pd
import re
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report
from matplotlib import pyplot as plt
from scipy.sparse import hstack

import ssl
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('stopwords')

df = pd.read_csv('reddit_anxiety.csv')

def preprocess_text(text):
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)  # remove URLs
    text = text.translate(str.maketrans('', '', string.punctuation))        # remove punctuation
    text = re.sub(r'\d+', '', text)                                        # remove numbers
    text = re.sub(r'\s+', ' ', text).strip()                               # remove extra spaces
    stop_words = set(stopwords.words('english'))
    words = word_tokenize(text)
    words = [word for word in words if word not in stop_words and len(word) > 2]
    return ' '.join(words)

df['cleaned_text'] = df['selftext'].apply(preprocess_text)

def find_best_lexicon_size(X_text, y, max_features_range=range(48, 2048, 150)):
    best_score = 0
    best_size = 0
    results = []

    for max_features in max_features_range:
        print(f"Testing lexicon size: {max_features}")
        
        vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1,2))
        X_tfidf = vectorizer.fit_transform(X_text)
        past_markers = ['used to','no longer','back then','ago',"not anymore","long time ago","used to feel",'used to', 'a while ago','past me', 
                        "i overcame", "i recovered", "i healed", "i moved on","in retrospect",'i survived',
                        "i got better"]

        df['past_context'] = df['selftext'].str.lower().apply(
            lambda x: int(any(marker in str(x).lower() for marker in past_markers))
        )
        X = hstack([X_tfidf, (np.array(df['past_context']).reshape(-1,1))*50])

        model = XGBClassifier(eval_metric='logloss')
        
        scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
        mean_score = scores.mean()
        results.append((max_features, mean_score))
        
        if mean_score > best_score:
            best_score = mean_score
            best_size = max_features
    
    return best_size, best_score, results

X_text = df['cleaned_text']
y = df['majority_vote']

print("\nFinding best lexicon size...")
best_size, best_score, size_results = find_best_lexicon_size(X_text, y)
print(f"\nBest lexicon size: {best_size}")
print(f"Best cross-validation accuracy: {best_score:.4f}")

sizes, scores = zip(*size_results)
plt.figure(figsize=(10, 6))
plt.plot(sizes, scores, 'bo-')
plt.xlabel('Lexicon Size')
plt.ylabel('Cross-Validation Accuracy')
plt.title('GradientBoosting Performance vs Lexicon Size')
plt.grid(True)
plt.savefig('lexicon_size_performance.png')
plt.show()





df = df.sample(frac=0.05, random_state=42).reset_index(drop=True)

vectorizer = TfidfVectorizer(max_features=best_size, ngram_range=(1,2))
X = vectorizer.fit_transform(df['cleaned_text'])
y = df['majority_vote']

X_train, X_test, y_train, y_test, df_train, df_test = train_test_split(
    X, y, df, test_size=0.2, random_state=42
)

model = GradientBoostingClassifier(
    n_estimators=60,
    learning_rate=0.06,
    max_features=.5,
    max_leaf_nodes=400,
    random_state=42,
    min_samples_split=12,
    min_samples_leaf=12,
    tol=0.01
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

misclassified_mask = (y_pred != y_test)
misclassified_df = df_test[misclassified_mask].copy()
misclassified_df["true_label"] = y_test[misclassified_mask]
misclassified_df["predicted_label"] = y_pred[misclassified_mask]

print("\n--- 10 Random Misclassified Posts (from 10% data) ---\n")
sampled_misclassified = misclassified_df.sample(min(10, len(misclassified_df)), random_state=42)
for i, row in sampled_misclassified.iterrows():
    print(f"True: {row['true_label']} | Pred: {row['predicted_label']}")
    print(f"Post: {row['selftext'][:500]}")  
    print("-" * 80)
