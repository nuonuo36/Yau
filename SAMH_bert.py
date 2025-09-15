import pandas as pd
import numpy as np
import torch
from transformers import BertTokenizer, BertModel
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from functions import *
import gc
import matplotlib.pyplot as plt


import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

df = pd.read_csv('shuffled_anxiety_normal_data.csv')
df['clean_text'] = df['statement'].fillna('')
df['clean_text'] = df.apply(
    lambda x: x['title'] if x['clean_text'] == '' else x['clean_text'],
    axis=1
)
texts = df['clean_text']
labels = df['label']

train_texts = texts.iloc[:5500]
train_labels = labels.iloc[:5500]
test_texts = texts.iloc[5500:]
test_labels = labels.iloc[5500:]


def get_bert_embeddings(texts, batch_size=16):
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model = BertModel.from_pretrained('bert-base-uncased')
    model = model.to('cpu') 
    model.eval()
    
    embeddings = []
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Generating BERT embeddings"):
        batch = texts[i:i+batch_size].tolist()
        batch = [str(text) for text in batch]
        
        try:
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to('cpu')  
            
            with torch.no_grad():
                outputs = model(**inputs)
            
            batch_embeddings = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
            embeddings.append(batch_embeddings)
            
            del inputs, outputs, batch_embeddings
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            gc.collect()
            
        except Exception as e:
            print(f"Error processing batch {i//batch_size}: {str(e)}")
            continue
    
    del model, tokenizer
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    gc.collect()
    
    return np.vstack(embeddings)

try:
    X_train_bert = get_bert_embeddings(train_texts, batch_size=8)  
    X_test_bert = get_bert_embeddings(test_texts, batch_size=8)
except Exception as e:
    print(f"Failed to generate embeddings: {str(e)}")
    exit()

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
    try:
        model.fit(X_train_bert, train_labels)
        y_pred = model.predict(X_test_bert)
        y_proba = model.predict_proba(X_test_bert)[:, 1] if hasattr(model, "predict_proba") else [0]*len(test_labels)
        
        results.append({
            'Model': name,
            'Accuracy': accuracy_score(test_labels, y_pred),
            'Precision': precision_score(test_labels, y_pred),
            'Recall': recall_score(test_labels, y_pred),
            'F1': f1_score(test_labels, y_pred),
            'ROC AUC': roc_auc_score(test_labels, y_proba) if len(set(test_labels)) > 1 else float('nan')
        })
    except Exception as e:
        print(f"Error with {name}: {str(e)}")
        continue

results_df = pd.DataFrame(results)
results_df.to_excel("FINAL_Bert_Embedding2.xlsx")
print(results_df)


count_df = pd.read_excel('FINAL_Bert_Embedding2.xlsx', index_col="Model")

count_data = count_df.values.T 

models = count_df.index.tolist()
evaluations = count_df.columns.tolist()

fig, ax = plt.subplots(figsize=(12, 6))
im = ax.imshow(count_data, cmap='YlGnBu', vmin=0, vmax=1)

ax.set_xticks(range(len(models)), labels=models, rotation=45, ha="right", rotation_mode="anchor")
ax.set_yticks(range(len(evaluations)), labels=evaluations)

for i in range(len(evaluations)):
    for j in range(len(models)):
        text_color = 'white' if count_data[i, j] > 0.5 else 'black'
        ax.text(j, i, f'{count_data[i, j]:.2f}',
                ha="center", va="center", color=text_color)

cbar = plt.colorbar(im)
cbar.set_label('Score')

ax.set_title("Bert Vectorizer Model Performance Comparison")

fig.tight_layout()
plt.savefig('bert_metrics.png', dpi=300, bbox_inches='tight')
plt.show()

print("DataFrame from Excel:")
print(count_df)