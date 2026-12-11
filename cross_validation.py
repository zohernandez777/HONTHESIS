

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from train_models import LogisticRegressionModel, GaussianNaiveBayesModel, DecisionTreeModel, RandomForestModel
import datasets as ds
from plots import plot_roc


RANDOM_STATE = 42

# #feature groups
# categorical_features = ['cp', 'restecg', 'slope', 'ca', 'thal']
# binary_features = ['sex', 'fbs', 'exang']
# numerical_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

# #get data for testing
# data = pd.read_csv("data/cleaned_data_cleaned.csv")
# X = data.drop(columns="target")
# y = data["target"]


# #encode catergoies
# X_encoded = pd.get_dummies(X, columns=categorical_features).astype(float)
# X_arr = X_encoded.values
# y_arr = y.values
# num_idx = [X_encoded.columns.get_loc(col) for col in numerical_features] #gets psootions of numerical features in the encoded data

# #using scikit learn just to apply 10 CV-folds
# #Source: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html
# skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

#models that will be testsed 
models = {
    "Logistic Regression": LogisticRegressionModel,
    "Gaussian Naive Bayes": GaussianNaiveBayesModel,
    "Gaussian Naive Bayes (smoothing 1e-2)": lambda: GaussianNaiveBayesModel(var_smoothing=1e-2), #deafult is 1e-9
    "Decision Tree": DecisionTreeModel,
    "Random Forest": RandomForestModel
}


def prepare_fold(X_train, X_test, groups):
   X_train, X_test = X_train.copy(), X_test.copy()  # Create copies to avoid modifying the original data
   num, cat, binry = groups["numerical"], groups["categorical"], groups["binary"]
   #filling i missing data 
   medians = X_train[num].median() # for numeric 
   X_train[num] = X_train[num].fillna(medians) #fills missing values in the training set with the median
   X_test[num] = X_test[num].fillna(medians)  #fills missing values in the test set with the median from the training set
   for col in cat + binry:
      most_common = X_train[col].mode()[0]  # for categorical and binary
      X_train[col] = X_train[col].fillna(most_common)  #fills missing values in the training set with the most common value
      X_test[col] = X_test[col].fillna(most_common)  #same for test set


    #one-hot encodes
   X_train = pd.get_dummies(X_train, columns=cat).astype(float)
   X_test = pd.get_dummies(X_test, columns=cat).astype(float)
   X_test = X_test.reindex(columns=X_train.columns, fill_value=0)  # Ensure test set has the same columns as training set


   #standarize the training stats 
   mean = X_train[num].mean()
   std = X_train[num].std().replace(0, 1)  
   X_train[num] = (X_train[num] - mean) / std
   X_test[num] = (X_test[num] - mean) / std  

   return X_train.values, X_test.values
   

def eval_models(model_class, X, y, groups, n_folds):
  results = {"accuracy": [], "precision": [], "recall": [], "f1": [], "roc_auc": []}
  all_true, all_prob = [],[]

  skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)

  for train_index, test_index in skf.split(X, y):
    X_train, X_test = prepare_fold(X.iloc[train_index], X.iloc[test_index], groups)
    y_train, y_test = y.values[train_index], y.values[test_index]

    # #scale training only 
    # mean = X_train[:, num_idx].mean(axis=0)
    # std = X_train[:, num_idx].std(axis=0)
    # X_train[:, num_idx] = (X_train[:, num_idx] - mean) / std
    # X_test[:, num_idx] = (X_test[:, num_idx] - mean) / std


    #fit the model 
    model = model_class()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test) #binary answers
    y_prob = model.predict_proba(X_test) #probabilities for ROC-AUC


    #record metrics 
    results["accuracy"].append(accuracy_score(y_test, y_pred))
    results["precision"].append(precision_score(y_test, y_pred))
    results["recall"].append(recall_score(y_test, y_pred))
    results["f1"].append(f1_score(y_test, y_pred))
    results["roc_auc"].append(roc_auc_score(y_test, y_prob))

    all_true.extend(y_test)
    all_prob.extend(y_prob)

  return results, np.array(all_true), np.array(all_prob)


#all thedatasets being used
all_datasets = {
    "Cleveland": (ds.load_cleveland, 10),
    "Switzerland": (ds.load_switzerland, 5), #contains only 8 hea;thy paitents so instead of 10 fold doing a 5 fold for this data set
    "Hungarian": (ds.load_hungarian, 10),
    "Long Beach VA": (ds.load_long_beachVA, 10),
    "Statlog": (ds.load_statlog, 10),
    "Kaggle": (ds.load_kaggle_data, 10),
    "Z-Alizadeh Sani": (ds.load_z_alizadeh_sani_data, 10)
}

#Runs each model and buidls a table for it 
summary = {}
for dataset_name, (load_func, n_folds) in all_datasets.items():
    print(f"Evaluating models on {dataset_name} dataset with {n_folds}-fold cross-validation...")
    X, y, groups = load_func()
    model_preds = {} 
    for model_name, model_class in models.items():
        results, y_true, y_prob = eval_models(model_class, X, y, groups, n_folds)
        summary[(dataset_name, model_name)] = {m: f"{np.mean(scores):.4f} ± {np.std(scores):.4f}" for m, scores in results.items()}
        model_preds[model_name] = (y_true, y_prob)  # Store true labels and predicted probabilities for ROC curve plotting
    plot_roc(model_preds, dataset_name)  # plot curves 
    #plot confusion matrix will go here later 

table = pd.DataFrame(summary).T
print(table.to_string())
table.to_csv("results/cv_all_datasets.csv", encoding="utf-8-sig", index=True) 