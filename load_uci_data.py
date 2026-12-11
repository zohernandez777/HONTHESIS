import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


cols = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num']

df = pd.read_csv("data/processed.cleveland.data", header=None, names=cols, na_values='?')


X = df.drop(columns="num")
y = df["num"]

print(X.shape, y.shape)
print(X.head())

print(X.isna().sum()) 

#keep only full rows
mask = X.isna().sum(axis=1) == 0
X = X[mask]
y = y[mask]
print(X.shape, y.shape)

y_has_disease = (y > 0).astype(int) 

print(y_has_disease.value_counts())



#feature groups
categorical_features = ['cp', 'restecg', 'slope', 'ca', 'thal']
binary_features = ['sex', 'fbs', 'exang']
numerical_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']


#save cleaned data to a csv file
cleaned_data = X.assign(target=y_has_disease)
cleaned_data.to_csv("data/cleaned_data_cleaned.csv", index=False)
print("Cleaned data saved to 'data/cleaned_data_cleaned.csv'", cleaned_data.shape)