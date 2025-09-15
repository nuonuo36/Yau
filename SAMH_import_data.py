import kagglehub
import pandas as pd
import os

path = kagglehub.dataset_download("suchintikasarkar/sentiment-analysis-for-mental-health")
print("Path to dataset files:", path)

csv_path = os.path.join(path, "Combined Data.csv")
df = pd.read_csv(csv_path).dropna()

filtered_df = df[df['status'].isin(['Anxiety', 'Normal'])]

normal_rows = filtered_df[filtered_df['status'] == 'Normal']

normal_sample = normal_rows.sample(n=3888, random_state=42)  

others = filtered_df[filtered_df['status'] != 'Normal']

shuffled_df = pd.concat([normal_sample, others], ignore_index=True)
shuffled_df = shuffled_df.sample(frac=1, random_state=42).reset_index(drop=True)

label_mapping = {'Anxiety': 1, 'Normal': 0}

shuffled_df['label'] = shuffled_df['status'].map(label_mapping)

shuffled_df.to_csv('shuffled_anxiety_normal_data.csv', index=False)
