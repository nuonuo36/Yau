import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from functions import *

df = pd.read_csv('shuffled_anxiety_normal_data.csv')  
x = df['statement'].tolist()
y = df['label']

vectorizer = TfidfVectorizer()
tfidf_embeddings = vectorizer.fit_transform(x)

np.save('tfidf_embeddings.npy', tfidf_embeddings.toarray())    
y.to_csv('tfidf_labels.csv', index=False)      
X = np.load('tfidf_embeddings.npy')            
y = pd.read_csv('tfidf_labels.csv')['label']   
tfidf_X_train, tfidf_X_test, tfidf_y_train, tfidf_y_test= train_test_split(X, y, test_size=0.3, random_state=36)

size = len(df)
embeddings = ['BERT', 'Count Vectorizer', 'Gemini', 'TF-IDF', 'Word2Vec']
models = [
    'Decision Tree', 'Gradient Boosting', 'KNN', 
    'Logistic Regression', 'XGBoost', 'Naive Bayes',
    'Random Forest', 'SVM', 'Neural Network'
]
evaluations = ['accuracy', 'precision', 'recall', 'f1', 'auc_roc']

tfidf_dt_accuracy, tfidf_dt_precision, tfidf_dt_recall, tfidf_dt_f1, tfidf_dt_roc_auc, tfidf_dt_conf_matrix = decision_tree(tfidf_X_train, tfidf_X_test, tfidf_y_train, tfidf_y_test)
tfidf_gbc_accuracy, tfidf_gbc_precision, tfidf_gbc_recall, tfidf_gbc_f1, tfidf_gbc_roc_auc, tfidf_gbc_conf_matrix = gradient_boosting_classifier(tfidf_X_train, tfidf_X_test, tfidf_y_train, tfidf_y_test)
tfidf_knn_accuracy, tfidf_knn_precision, tfidf_knn_recall, tfidf_knn_f1, tfidf_knn_roc_auc, tfidf_knn_conf_matrix = knn(tfidf_X_train, tfidf_X_test, tfidf_y_train, tfidf_y_test)
tfidf_lg_accuracy, tfidf_lg_precision, tfidf_lg_recall, tfidf_lg_f1, tfidf_lg_roc_auc, tfidf_lg_conf_matrix = Logistic_Regression(tfidf_X_train, tfidf_X_test, tfidf_y_train, tfidf_y_test)
tfidf_xgb_accuracy, tfidf_xgb_precision, tfidf_xgb_recall, tfidf_xgb_f1, tfidf_xgb_roc_auc, tfidf_xgb_conf_matrix = XGBoost(tfidf_X_train, tfidf_X_test, tfidf_y_train, tfidf_y_test)
tfidf_nb_accuracy, tfidf_nb_precision, tfidf_nb_recall, tfidf_nb_f1, tfidf_nb_roc_auc, tfidf_nb_conf_matrix = naive_bayes(tfidf_X_train, tfidf_X_test, tfidf_y_train, tfidf_y_test)
tfidf_rf_accuracy, tfidf_rf_precision, tfidf_rf_recall, tfidf_rf_f1, tfidf_rf_roc_auc, tfidf_rf_conf_matrix = random_forest(tfidf_X_train, tfidf_X_test, tfidf_y_train, tfidf_y_test)
tfidf_svm_accuracy, tfidf_svm_precision, tfidf_svm_recall, tfidf_svm_f1, tfidf_svm_roc_auc, tfidf_svm_conf_matrix = SVM(tfidf_X_train, tfidf_X_test, tfidf_y_train, tfidf_y_test)
tfidf_nn_accuracy, tfidf_nn_precision, tfidf_nn_recall, tfidf_nn_f1, tfidf_nn_roc_auc, tfidf_nn_conf_matrix = nn(tfidf_X_train, tfidf_X_test, tfidf_y_train, tfidf_y_test)
tfidf_accuracy = [tfidf_dt_accuracy,tfidf_gbc_accuracy,tfidf_knn_accuracy,tfidf_lg_accuracy,tfidf_xgb_accuracy,tfidf_nb_accuracy,tfidf_rf_accuracy,tfidf_svm_accuracy,tfidf_nn_accuracy]
tfidf_precision = [tfidf_dt_precision,tfidf_gbc_precision,tfidf_knn_precision,tfidf_lg_precision,tfidf_xgb_precision,tfidf_nb_precision,tfidf_rf_precision,tfidf_svm_precision,tfidf_nn_precision]
tfidf_recall = [tfidf_dt_recall,tfidf_gbc_recall,tfidf_knn_recall,tfidf_lg_recall,tfidf_xgb_recall,tfidf_nb_recall,tfidf_rf_recall,tfidf_svm_recall,tfidf_nn_recall]
tfidf_f1 = [tfidf_dt_f1,tfidf_gbc_f1,tfidf_knn_f1,tfidf_lg_f1,tfidf_xgb_f1,tfidf_nb_f1,tfidf_rf_f1,tfidf_svm_f1,tfidf_nn_f1]
tfidf_roc_auc = [tfidf_dt_roc_auc,tfidf_gbc_roc_auc,tfidf_knn_roc_auc,tfidf_lg_roc_auc,tfidf_xgb_roc_auc,tfidf_nb_roc_auc,tfidf_rf_roc_auc,tfidf_svm_roc_auc,tfidf_nn_roc_auc]
tfidf_conf_matrix = [tfidf_dt_conf_matrix,tfidf_gbc_conf_matrix,tfidf_knn_conf_matrix,tfidf_lg_conf_matrix,tfidf_xgb_conf_matrix,tfidf_nb_conf_matrix,tfidf_rf_conf_matrix,tfidf_svm_conf_matrix,tfidf_nn_conf_matrix]

tfidf_df = pd.DataFrame({
    'Model': models,
    'Accuracy': tfidf_accuracy,
    'Precision': tfidf_precision,
    'Recall': tfidf_recall,
    'F1': tfidf_f1,
    'AUC_ROC': tfidf_roc_auc,
})
tfidf_df.set_index('Model', inplace=True)
tfidf_df.to_excel('tfidf_metrics_full.xlsx')

tfidf = np.array([tfidf_accuracy, tfidf_precision, tfidf_recall, tfidf_f1, tfidf_roc_auc])
tfidf = np.round(tfidf, 2)
fig, ax = plt.subplots(figsize=(12, 6))
im = ax.imshow(tfidf, cmap='YlGnBu', vmin=0, vmax=1)
ax.set_xticks(range(len(models)), labels=models,
              rotation=45, ha="right", rotation_mode="anchor")
ax.set_yticks(range(len(evaluations)), labels=evaluations)
for i in range(len(evaluations)):
    for j in range(len(models)):
        text_color = 'white' if tfidf[i,j] > 0.5 else 'black'  
        ax.text(j, i, tfidf[i, j],
                ha="center", va="center", color=text_color)
cbar = plt.colorbar(im)
cbar.set_label('Score')
ax.set_title("TF-IDF Model Performance Comparison")
fig.tight_layout()
plt.savefig('tfidf_metrics.png', dpi=300, bbox_inches='tight')  
plt.show()