from functions import *
df = pd.read_csv('shuffled_anxiety_normal_data.csv')  
size = len(df)
y = df['label']
x = df['statement'].fillna('').tolist()


vectorizer = CountVectorizer()
count_embeddings = vectorizer.fit_transform(x)

np.save('count_vectorizer_embeddings.npy', count_embeddings.toarray())    
y.to_csv('count_vectorizer_labels.csv', index=False)
X = np.load('count_vectorizer_embeddings.npy')            
y = pd.read_csv('count_vectorizer_labels.csv')['label']   
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=36)

embeddings = ['BERT', 'Count Vectorizer', 'Gemini', 'TF-IDF', 'Word2Vec']
models = [
    'Decision Tree', 'Gradient Boosting', 'KNN', 
    'Logistic Regression', 'XGBoost', 'Naive Bayes',
    'Random Forest', 'SVM', 'Neural Network'
]
evaluations = ['accuracy', 'precision', 'recall', 'f1', 'auc_roc']

count_X_train, count_X_test, count_y_train, count_y_test = count_vectorizer(size)
count_dt_accuracy, count_dt_precision, count_dt_recall, count_dt_f1, count_dt_roc_auc, count_dt_conf_matrix = decision_tree(count_X_train, count_X_test, count_y_train, count_y_test)
count_gbc_accuracy, count_gbc_precision, count_gbc_recall, count_gbc_f1, count_gbc_roc_auc, count_gbc_conf_matrix = gradient_boosting_classifier(count_X_train, count_X_test, count_y_train, count_y_test)
count_knn_accuracy, count_knn_precision, count_knn_recall, count_knn_f1, count_knn_roc_auc, count_knn_conf_matrix = knn(count_X_train, count_X_test, count_y_train, count_y_test)
count_lg_accuracy, count_lg_precision, count_lg_recall, count_lg_f1, count_lg_roc_auc, count_lg_conf_matrix = Logistic_Regression(count_X_train, count_X_test, count_y_train, count_y_test)
count_xgb_accuracy, count_xgb_precision, count_xgb_recall, count_xgb_f1, count_xgb_roc_auc, count_xgb_conf_matrix = XGBoost(count_X_train, count_X_test, count_y_train, count_y_test)
count_nb_accuracy, count_nb_precision, count_nb_recall, count_nb_f1, count_nb_roc_auc, count_nb_conf_matrix = naive_bayes(count_X_train, count_X_test, count_y_train, count_y_test)
count_rf_accuracy, count_rf_precision, count_rf_recall, count_rf_f1, count_rf_roc_auc, count_rf_conf_matrix = random_forest(count_X_train, count_X_test, count_y_train, count_y_test)
count_svm_accuracy, count_svm_precision, count_svm_recall, count_svm_f1, count_svm_roc_auc, count_svm_conf_matrix = SVM(count_X_train, count_X_test, count_y_train, count_y_test)
count_nn_accuracy, count_nn_precision, count_nn_recall, count_nn_f1, count_nn_roc_auc, count_nn_conf_matrix = nn(count_X_train, count_X_test, count_y_train, count_y_test)
count_accuracy = [count_dt_accuracy,count_gbc_accuracy,count_knn_accuracy,count_lg_accuracy,count_xgb_accuracy,count_nb_accuracy,count_rf_accuracy,count_svm_accuracy,count_nn_accuracy]
count_precision = [count_dt_precision,count_gbc_precision,count_knn_precision,count_lg_precision,count_xgb_precision,count_nb_precision,count_rf_precision,count_svm_precision,count_nn_precision]
count_recall = [count_dt_recall,count_gbc_recall,count_knn_recall,count_lg_recall,count_xgb_recall,count_nb_recall,count_rf_recall,count_svm_recall,count_nn_recall]
count_f1 = [count_dt_f1,count_gbc_f1,count_knn_f1,count_lg_f1,count_xgb_f1,count_nb_f1,count_rf_f1,count_svm_f1,count_nn_f1]
count_roc_auc = [count_dt_roc_auc,count_gbc_roc_auc,count_knn_roc_auc,count_lg_roc_auc,count_xgb_roc_auc,count_nb_roc_auc,count_rf_roc_auc,count_svm_roc_auc,count_nn_roc_auc]
count_conf_matrix = [count_dt_conf_matrix,count_gbc_conf_matrix,count_knn_conf_matrix,count_lg_conf_matrix,count_xgb_conf_matrix,count_nb_conf_matrix,count_rf_conf_matrix,count_svm_conf_matrix,count_nn_conf_matrix]

count_df = pd.DataFrame({
    'Model': models,
    'Accuracy': count_accuracy,
    'Precision': count_precision,
    'Recall': count_recall,
    'F1': count_f1,
    'AUC_ROC': count_roc_auc,
})
count_df.set_index('Model', inplace=True)
count_df.to_excel('count_metrics_full.xlsx')

count = np.array([count_accuracy, count_precision, count_recall, count_f1, count_roc_auc])
count = np.round(count, 2)
fig, ax = plt.subplots(figsize=(12, 6))
im = ax.imshow(count, cmap='YlGnBu', vmin=0, vmax=1)
ax.set_xticks(range(len(models)), labels=models,
              rotation=45, ha="right", rotation_mode="anchor")
ax.set_yticks(range(len(evaluations)), labels=evaluations)
for i in range(len(evaluations)):
    for j in range(len(models)):
        text_color = 'white' if count[i,j] > 0.5 else 'black'  
        ax.text(j, i, count[i, j],
                ha="center", va="center", color=text_color)
cbar = plt.colorbar(im)
cbar.set_label('Score')
ax.set_title("Count Vectorizer Model Performance Comparison")
fig.tight_layout()
plt.savefig('count_vectorizer_metrics.png', dpi=300, bbox_inches='tight')  
plt.show()
