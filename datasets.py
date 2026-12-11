"""
This file is for loading the different datasets in the data folder
"""

import pandas as pd
import numpy as np

COLS = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num']

Categorical = ['cp', 'restecg', 'slope', 'ca', 'thal']
Binary = ['sex', 'fbs', 'exang']
Numerical = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
MISING_THRESHOLD = 0.4

def load_uci_data(path):
  df = pd.read_csv(path, header=None, names=COLS, na_values='?')

  #split features 
  X = df.drop(columns="num")
  y = (df["num"]>0).astype(int)  # Convert to binary classification (0: no disease, 1: has disease)


  #impossible values get treated as missing values
  X.loc[X["chol"] == 0, "chol"] = np.nan
  X.loc[X["trestbps"] == 0, "trestbps"] = np.nan


  #drop mostly empty columns 
  missing_data = [col for col in X.columns if X[col].isna().mean() > MISING_THRESHOLD]
  X = X.drop(columns=missing_data)


  #keep the urvinig columns 
  suriving_cols  = {
           "numerical": [col for col in Numerical if col in X.columns],
           "categorical": [col for col in Categorical if col in X.columns],
            "binary": [col for col in Binary if col in X.columns]

  }
  return X, y, suriving_cols



def load_cleveland():
  return load_uci_data("data/processed.cleveland.data")


def load_hungarian():
  return load_uci_data("data/processed.hungarian.data")

def load_switzerland():
  return load_uci_data("data/processed.switzerland.data")

def load_long_beachVA():
  return load_uci_data("data/processed.va.data")

def load_statlog():
  df = pd.read_csv("data/statlog_heart.dat", sep=r"\s+", header=None, names=COLS)

  X = df.drop(columns="num")
  y = (df["num"] == 2 ).astype(int)  # 1 is absent , 2 is present for statlog

  suriving_cols  = {
             "numerical": Numerical,
             "categorical": Categorical,
              "binary": Binary
  
    }
  return X, y, suriving_cols


def load_kaggle_data():
  df = pd.read_csv("data/combined_kaggle_heart.csv")

  X = df.drop(columns="HeartDisease")
  y = df["HeartDisease"]


  #Turning text into numerical values
  X["Sex"] = (X["Sex"] == "M").astype(int)
  X["ExerciseAngina"] = (X["ExerciseAngina"] == "Y").astype(int)


  #handle impossible values 
  X.loc[X["Cholesterol"] == 0, "Cholesterol"] = np.nan
  X.loc[X["RestingBP"] == 0, "RestingBP"] = np.nan

  suriving_cols  = {
               "numerical": ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"],
               "categorical": ["ChestPainType", "RestingECG", "ST_Slope"],
                "binary": ["Sex", "FastingBS", "ExerciseAngina"]
    
      }
  return X, y, suriving_cols



def load_z_alizadeh_sani_data():
  df = pd.read_excel("data/Z-Alizadeh sani dataset.xlsx")

  # Cad is 1 normal with no disease is 0
  y = (df["Cath"] == "Cad").astype(int)
  X = df.drop(columns=["Cath"])

  X["Sex"] = (X["Sex"] == "Male").astype(int)

  
  for col in X.columns:
    if set(X[col].unique()) == {"Y", "N"}:
      X[col] = (X[col] == "Y").astype(int)


  #removes any col which has the same value for all patients
  same_value_cols = [col for col in X.columns if X[col].nunique() == 1]
  X = X.drop(columns=same_value_cols)

  
  categorical_features = ["BBB", "VHD"] #BBB is bundle branch block contais values N, LBBB, RBBB VHD is valvular heart disease and contains values N, mild, moderate, server
  binary = [col for col in X.columns if col not in categorical_features and set(X[col].unique()) == {0, 1}]
  numerical = [col for col in X.columns if col not in categorical_features and col not in binary]

  surviving_cols  = {
    "numerical": numerical,
    "categorical": categorical_features,
    "binary": binary
  }
  return X, y, surviving_cols

  





if __name__ == "__main__":
   for loader in [load_cleveland, load_hungarian, load_switzerland, load_long_beachVA, load_statlog, load_kaggle_data, load_z_alizadeh_sani_data]:
       X, y, surviving_cols = loader()
       print(loader.__name__, X.shape, y.value_counts().to_dict())
       print("Surviving columns:", surviving_cols)