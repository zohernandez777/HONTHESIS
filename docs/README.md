# Honors Thesis Project - ML CAD Prediction Across Mutliple Datasets 


This model compares 5 supervised machine learning models for prediciting coronary artery disease (CAD)

- Logistic Regression (LR)
- Gaussian Navie Bayes (default smoothing 1e-9 and 1e-2)
- Decision Tree (w/ Gini impurity)
- Random Forest
- 1D-CNN (not implmented yet, will have done by the 12/25/2026)



## 1. Requirements 

- python 3.10+
- Packages listed in `requirments.txt`


## 2. Download clone

```
git clone https://github.com/zohernandez777/HONTHESIS.git
cd HONTHESIS
```


## 3. Install

```
python -m pip install -r requirments.txt
```

> **Note: **: Statlog and the kaggle dataser overlapp with the cleveland dataset, so they are not indpendent 


## 4. Run it

```
python datasets.py
```

```
python cross_validation.py
```


## 5. Ouputs

The Outputed graphs appear in the figures folder, and the results of all the datasets ran on every model appear in a csv file in the results folder 
