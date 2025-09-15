import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from functions import *

df = pd.read_csv('reddit_anxiety.csv')
texts = df['selftext'].fillna('')
labels = df['majority_vote']


X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.3, random_state=42
)

df = pd.read_csv('reddit_anxiety.csv')
df['clean_text'] = df['selftext'].fillna('')
df['clean_text'] = df.apply(
    lambda x: x['title'] if x['clean_text'] == '' else x['clean_text'],
    axis=1
)
texts = df['clean_text']
labels = df['majority_vote']

train_texts = texts.iloc[:4000]
train_labels = labels.iloc[:4000]
test_texts = texts.iloc[4000:]
test_labels = labels.iloc[4000:]

X_train, y_train = balance_data(train_texts, train_labels, 2000)

X_test, y_test = balance_data(test_texts, test_labels, 500)

def train_word2vec(sentences, vector_size=100, window=5, min_count=2, workers=4, epochs=10):
    tokenized_sentences = [simple_preprocess(str(sent), deacc=True) for sent in sentences]
    model = Word2Vec(
        sentences=tokenized_sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        epochs=epochs
    )
    return model

def get_doc_embedding(model, text):
    tokens = simple_preprocess(str(text), deacc=True)
    valid_words = [word for word in tokens if word in model.wv]
    if not valid_words:
        return np.zeros(model.vector_size)  
    return np.mean(model.wv[valid_words], axis=0) 

word2vec_model = train_word2vec(texts.tolist())

X_train_embedded = np.array([get_doc_embedding(word2vec_model, text) for text in X_train])
X_test_embedded = np.array([get_doc_embedding(word2vec_model, text) for text in X_test])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight='balanced'),
    "Decision Tree": DecisionTreeClassifier(max_depth=5),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=50),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(kernel='linear', probability=True),
    "Naive Bayes": GaussianNB(),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    "Neural Network": MLPClassifier(hidden_layer_sizes=(50,), max_iter=500)
}

results = []
for name, model in models.items():
    model.fit(X_train_embedded, y_train)

    y_pred = model.predict(X_test_embedded)
    y_proba = model.predict_proba(X_test_embedded)[:, 1] if hasattr(model, "predict_proba") else [0]*len(y_test)
    
    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1': f1_score(y_test, y_pred),
        'ROC AUC': roc_auc_score(y_test, y_proba) if len(set(y_test)) > 1 else float('nan')
        #  'conf_matrix' : confusion_matrix(y_test, y_proba)
    })

results_df = pd.DataFrame(results)
results_df.to_excel("FINAL_word2vec_Embedding.xlsx")
