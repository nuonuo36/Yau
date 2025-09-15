from functions import *


df = pd.read_csv('shuffled_anxiety_normal_data.csv')  
size = len(df)
y = df['label']
sentences = df['statement'].fillna('').tolist()
tokenized_sentences = [simple_preprocess(str(sent), deacc=True) for sent in sentences]

model = Word2Vec(
    sentences=tokenized_sentences,
    vector_size=100,
    window=5,
    min_count=2,
    workers=4,
    epochs=10
)

# # Build vocabulary first
# model.build_vocab(tokenized_sentences)

# # Then train the model
# model.train(
#     tokenized_sentences,
#     total_examples=model.corpus_count,
#     epochs=10  # Number of iterations over the corpus
# )
model.save("word2vec_model.model")

def get_doc_embedding(tokens):
    valid_words = [word for word in tokens if word in model.wv]
    if not valid_words:
        return np.zeros(model.vector_size)  
    return np.mean(model.wv[valid_words], axis=0)  

doc_embeddings = [get_doc_embedding(tokens) for tokens in tokenized_sentences]

np.save('word2vec_embeddings.npy', np.array(doc_embeddings))

df['label'].to_csv('word2vec_labels.csv', index=False)
X = np.load('word2vec_embeddings.npy')            
y = pd.read_csv('word2vec_labels.csv')['label']   
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=36)

embeddings = ['BERT', 'Count Vectorizer', 'Gemini', 'TF-IDF', 'Word2Vec']
models = [
    'Decision Tree', 'Gradient Boosting', 'KNN', 
    'Logistic Regression', 'XGBoost', 'Naive Bayes',
    'Random Forest', 'SVM', 'Neural Network'
]
evaluations = ['accuracy', 'precision', 'recall', 'f1', 'auc_roc']

word2vec_X_train, word2vec_X_test, word2vec_y_train, word2vec_y_test = word2vec(size)
word2vec_dt_accuracy, word2vec_dt_precision, word2vec_dt_recall, word2vec_dt_f1, word2vec_dt_roc_auc, word2vec_dt_conf_matrix = decision_tree(word2vec_X_train, word2vec_X_test, word2vec_y_train, word2vec_y_test)
word2vec_gbc_accuracy, word2vec_gbc_precision, word2vec_gbc_recall, word2vec_gbc_f1, word2vec_gbc_roc_auc, word2vec_gbc_conf_matrix = gradient_boosting_classifier(word2vec_X_train, word2vec_X_test, word2vec_y_train, word2vec_y_test)
word2vec_knn_accuracy, word2vec_knn_precision, word2vec_knn_recall, word2vec_knn_f1, word2vec_knn_roc_auc, word2vec_knn_conf_matrix = knn(word2vec_X_train, word2vec_X_test, word2vec_y_train, word2vec_y_test)
word2vec_lg_accuracy, word2vec_lg_precision, word2vec_lg_recall, word2vec_lg_f1, word2vec_lg_roc_auc, word2vec_lg_conf_matrix = Logistic_Regression(word2vec_X_train, word2vec_X_test, word2vec_y_train, word2vec_y_test)
word2vec_xgb_accuracy, word2vec_xgb_precision, word2vec_xgb_recall, word2vec_xgb_f1, word2vec_xgb_roc_auc, word2vec_xgb_conf_matrix = XGBoost(word2vec_X_train, word2vec_X_test, word2vec_y_train, word2vec_y_test)
word2vec_nb_accuracy, word2vec_nb_precision, word2vec_nb_recall, word2vec_nb_f1, word2vec_nb_roc_auc, word2vec_nb_conf_matrix = naive_bayes(word2vec_X_train, word2vec_X_test, word2vec_y_train, word2vec_y_test)
word2vec_rf_accuracy, word2vec_rf_precision, word2vec_rf_recall, word2vec_rf_f1, word2vec_rf_roc_auc, word2vec_rf_conf_matrix = random_forest(word2vec_X_train, word2vec_X_test, word2vec_y_train, word2vec_y_test)
word2vec_svm_accuracy, word2vec_svm_precision, word2vec_svm_recall, word2vec_svm_f1, word2vec_svm_roc_auc, word2vec_svm_conf_matrix = SVM(word2vec_X_train, word2vec_X_test, word2vec_y_train, word2vec_y_test)
word2vec_nn_accuracy, word2vec_nn_precision, word2vec_nn_recall, word2vec_nn_f1, word2vec_nn_roc_auc, word2vec_nn_conf_matrix = nn(word2vec_X_train, word2vec_X_test, word2vec_y_train, word2vec_y_test)
word2vec_accuracy = [word2vec_dt_accuracy,word2vec_gbc_accuracy,word2vec_knn_accuracy,word2vec_lg_accuracy,word2vec_xgb_accuracy,word2vec_nb_accuracy,word2vec_rf_accuracy,word2vec_svm_accuracy,word2vec_nn_accuracy]
word2vec_precision = [word2vec_dt_precision,word2vec_gbc_precision,word2vec_knn_precision,word2vec_lg_precision,word2vec_xgb_precision,word2vec_nb_precision,word2vec_rf_precision,word2vec_svm_precision,word2vec_nn_precision]
word2vec_recall = [word2vec_dt_recall,word2vec_gbc_recall,word2vec_knn_recall,word2vec_lg_recall,word2vec_xgb_recall,word2vec_nb_recall,word2vec_rf_recall,word2vec_svm_recall,word2vec_nn_recall]
word2vec_f1 = [word2vec_dt_f1,word2vec_gbc_f1,word2vec_knn_f1,word2vec_lg_f1,word2vec_xgb_f1,word2vec_nb_f1,word2vec_rf_f1,word2vec_svm_f1,word2vec_nn_f1]
word2vec_roc_auc = [word2vec_dt_roc_auc,word2vec_gbc_roc_auc,word2vec_knn_roc_auc,word2vec_lg_roc_auc,word2vec_xgb_roc_auc,word2vec_nb_roc_auc,word2vec_rf_roc_auc,word2vec_svm_roc_auc,word2vec_nn_roc_auc]
word2vec_conf_matrix = [word2vec_dt_conf_matrix,word2vec_gbc_conf_matrix,word2vec_knn_conf_matrix,word2vec_lg_conf_matrix,word2vec_xgb_conf_matrix,word2vec_nb_conf_matrix,word2vec_rf_conf_matrix,word2vec_svm_conf_matrix,word2vec_nn_conf_matrix]

word2vec_df = pd.DataFrame({
    'Model': models,
    'Accuracy': word2vec_accuracy,
    'Precision': word2vec_precision, 
    'Recall': word2vec_recall,
    'F1': word2vec_f1,
    'AUC_ROC': word2vec_roc_auc,
})
word2vec_df.set_index('Model', inplace=True)
word2vec_df.to_excel('word2vec_metrics_full.xlsx')

word2vec = np.array([word2vec_accuracy, word2vec_precision, word2vec_recall, word2vec_f1, word2vec_roc_auc])
word2vec = np.round(word2vec, 2)
fig, ax = plt.subplots(figsize=(12, 6))
im = ax.imshow(word2vec, cmap='YlGnBu', vmin=0, vmax=1)
ax.set_xticks(range(len(models)), labels=models,
              rotation=45, ha="right", rotation_mode="anchor")
ax.set_yticks(range(len(evaluations)), labels=evaluations)
for i in range(len(evaluations)):
    for j in range(len(models)):
        text_color = 'white' if word2vec[i,j] > 0.5 else 'black'  
        ax.text(j, i, word2vec[i, j],
                ha="center", va="center", color=text_color)
cbar = plt.colorbar(im)
cbar.set_label('Score')
ax.set_title("Word2Vec Model Performance Comparison")
fig.tight_layout()
plt.savefig('word2vec_metrics.png', dpi=300, bbox_inches='tight')  
plt.show()

