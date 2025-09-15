from functions import *



df = pd.read_csv('shuffled_anxiety_normal_data.csv')  
size = len(df)
y = df['label']
x = df['statement'].fillna('').tolist()

genai.configure(api_key="AIzaSyBpgrGwUVhU9tTZNkRQ5RyMVBYlDRe5TAI") 
def embedding(one_post):
    model="models/embedding-001"
    return genai.embed_content(model=model, content=one_post)['embedding']

embeddings = []
for post_i in tqdm(x, desc="Progress"):  
    embeddings.append(embedding(str(post_i)))

np.save('gemini_embeddings.npy', embeddings)    
y.to_csv('gemini_labels.csv', index=False)     
X = np.load('gemini_embeddings.npy')            
y = pd.read_csv('gemini_labels.csv')['label']   
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=36)


gemini_X_train, gemini_X_test, gemini_y_train, gemini_y_test = gemini_embedding(size)
gemini_dt_accuracy, gemini_dt_precision, gemini_dt_recall, gemini_dt_f1, gemini_dt_roc_auc, gemini_dt_conf_matrix = decision_tree(gemini_X_train, gemini_X_test, gemini_y_train, gemini_y_test)
gemini_gbc_accuracy, gemini_gbc_precision, gemini_gbc_recall, gemini_gbc_f1, gemini_gbc_roc_auc, gemini_gbc_conf_matrix = gradient_boosting_classifier(gemini_X_train, gemini_X_test, gemini_y_train, gemini_y_test)
gemini_knn_accuracy, gemini_knn_precision, gemini_knn_recall, gemini_knn_f1, gemini_knn_roc_auc, gemini_knn_conf_matrix = knn(gemini_X_train, gemini_X_test, gemini_y_train, gemini_y_test)
gemini_lg_accuracy, gemini_lg_precision, gemini_lg_recall, gemini_lg_f1, gemini_lg_roc_auc, gemini_lg_conf_matrix = Logistic_Regression(gemini_X_train, gemini_X_test, gemini_y_train, gemini_y_test)
gemini_xgb_accuracy, gemini_xgb_precision, gemini_xgb_recall, gemini_xgb_f1, gemini_xgb_roc_auc, gemini_xgb_conf_matrix = XGBoost(gemini_X_train, gemini_X_test, gemini_y_train, gemini_y_test)
gemini_nb_accuracy, gemini_nb_precision, gemini_nb_recall, gemini_nb_f1, gemini_nb_roc_auc, gemini_nb_conf_matrix = naive_bayes(gemini_X_train, gemini_X_test, gemini_y_train, gemini_y_test)
gemini_rf_accuracy, gemini_rf_precision, gemini_rf_recall, gemini_rf_f1, gemini_rf_roc_auc, gemini_rf_conf_matrix = random_forest(gemini_X_train, gemini_X_test, gemini_y_train, gemini_y_test)
gemini_svm_accuracy, gemini_svm_precision, gemini_svm_recall, gemini_svm_f1, gemini_svm_roc_auc, gemini_svm_conf_matrix = SVM(gemini_X_train, gemini_X_test, gemini_y_train, gemini_y_test)
gemini_nn_accuracy, gemini_nn_precision, gemini_nn_recall, gemini_nn_f1, gemini_nn_roc_auc, gemini_nn_conf_matrix = nn(gemini_X_train, gemini_X_test, gemini_y_train, gemini_y_test)
gemini_accuracy = [gemini_dt_accuracy,gemini_gbc_accuracy,gemini_knn_accuracy,gemini_lg_accuracy,gemini_xgb_accuracy,gemini_nb_accuracy,gemini_rf_accuracy,gemini_svm_accuracy,gemini_nn_accuracy]
gemini_precision = [gemini_dt_precision,gemini_gbc_precision,gemini_knn_precision,gemini_lg_precision,gemini_xgb_precision,gemini_nb_precision,gemini_rf_precision,gemini_svm_precision,gemini_nn_precision]
gemini_recall = [gemini_dt_recall,gemini_gbc_recall,gemini_knn_recall,gemini_lg_recall,gemini_xgb_recall,gemini_nb_recall,gemini_rf_recall,gemini_svm_recall,gemini_nn_recall]
gemini_f1 = [gemini_dt_f1,gemini_gbc_f1,gemini_knn_f1,gemini_lg_f1,gemini_xgb_f1,gemini_nb_f1,gemini_rf_f1,gemini_svm_f1,gemini_nn_f1]
gemini_roc_auc = [gemini_dt_roc_auc,gemini_gbc_roc_auc,gemini_knn_roc_auc,gemini_lg_roc_auc,gemini_xgb_roc_auc,gemini_nb_roc_auc,gemini_rf_roc_auc,gemini_svm_roc_auc,gemini_nn_roc_auc]
gemini_conf_matrix = [gemini_dt_conf_matrix,gemini_gbc_conf_matrix,gemini_knn_conf_matrix,gemini_lg_conf_matrix,gemini_xgb_conf_matrix,gemini_nb_conf_matrix,gemini_rf_conf_matrix,gemini_svm_conf_matrix,gemini_nn_conf_matrix]

embeddings = ['BERT', 'Count Vectorizer', 'Gemini', 'TF-IDF', 'Word2Vec']
models = [
    'Decision Tree', 'Gradient Boosting', 'KNN', 
    'Logistic Regression', 'XGBoost', 'Naive Bayes',
    'Random Forest', 'SVM', 'Neural Network'
]
evaluations = ['accuracy', 'precision', 'recall', 'f1', 'auc_roc']

gemini_df = pd.DataFrame({
    'Model': models,
    'Accuracy': gemini_accuracy,
    'Precision': gemini_precision,
    'Recall': gemini_recall,
    'F1': gemini_f1,
    'AUC_ROC': gemini_roc_auc,
})
gemini_df.set_index('Model', inplace=True)
gemini_df.to_excel('gemini_metrics_full.xlsx')

gemini = np.array([gemini_accuracy, gemini_precision, gemini_recall, gemini_f1, gemini_roc_auc])
gemini = np.round(gemini, 2)
fig, ax = plt.subplots(figsize=(12, 6))
im = ax.imshow(gemini, cmap='YlGnBu', vmin=0, vmax=1)
ax.set_xticks(range(len(models)), labels=models,
              rotation=45, ha="right", rotation_mode="anchor")
ax.set_yticks(range(len(evaluations)), labels=evaluations)
for i in range(len(evaluations)):
    for j in range(len(models)):
        text_color = 'white' if gemini[i,j] > 0.5 else 'black'  
        ax.text(j, i, gemini[i, j],
                ha="center", va="center", color=text_color)
cbar = plt.colorbar(im)
cbar.set_label('Score')
ax.set_title("Gemini Model Performance Comparison")
fig.tight_layout()
plt.savefig('gemini_metrics.png', dpi=300, bbox_inches='tight')  
plt.show()