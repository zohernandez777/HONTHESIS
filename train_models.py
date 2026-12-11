import numpy as np
import pandas as pd



class LogisticRegressionModel:
    def __init__(self, learning_rate=0.25, num_iterations=10000):
        self.lr = learning_rate
        self.num_iterations = num_iterations

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        num_rows, num_cols = X.shape
        self.w = np.zeros(num_cols) #weights
        self.b = 0.0 #bias

        for _ in range(self.num_iterations):
            z = X @ self.w + self.b
            y_pred = self.sigmoid(z)
            error = y_pred - y
            dw = (1 / num_rows) * (X.T @ error)
            db = (1 / num_rows) * np.sum(error)

            #update weights and bias
            self.w -= self.lr * dw
            self.b -= self.lr * db
        return self

    
    def predict_proba(self, X):
        z = X @ self.w + self.b
        return self.sigmoid(z)
    
    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

class GaussianNaiveBayesModel:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
    def fit(self, X, y):
        self.classes = np.unique(y) #creates class labels 0,1
        avoid_division_by_zero = self.var_smoothing * X.var(axis=0).max()
        self.means = {}
        self.vars = {}
        self.priors = {}
        for c in self.classes:
            X_c = X[y == c]
            self.means[c] = X_c.mean(axis=0)
            self.vars[c] = X_c.var(axis=0) + avoid_division_by_zero
            self.priors[c] = X_c.shape[0] / X.shape[0]
        return self

    #Guassian log-liekihood 
    def log_score(self, X, c):
        mean = self.means[c]
        var = self.vars[c]
        log_likelihood = -0.5 * np.log(2 * np.pi * var) - ((X - mean) ** 2) / (2 * var)
        return np.log(self.priors[c]) + log_likelihood.sum(axis=1) #log prior + fetaures to score per patient 



    def predict_proba(self, X):
        no_disease_score = self.log_score(X, 0)
        disease_score = self.log_score(X, 1)
        return 1 / (1 + np.exp(np.clip(no_disease_score - disease_score, -250, 250))) # puts P(disase) between 0 and 1


    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int) #applys threshold for classification

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature 
        self.threshold = threshold 
        self.value = value
        self.left = left
        self.right = right
        


    def is_leaf(self):
        return self.value is not None
class DecisionTreeModel:
    def __init__(self, max_depth=5, min_samples_split=10, max_features=None, random_gen=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        #values below for random forest implementation
        self.max_features = max_features
        self.random_gen = random_gen

#measure impurity
    def gini(self, y):
        p = y.mean() #percentage of positive class
        return 1 - p**2 - (1 - p)**2

#find the best questions to ask to split the data
    def best_split(self, X, y):
        best_feature = None
        best_threshold = None
        best_score = float('inf')


        #EDIT: added max_features to allow for random forest implementation
        n_features = X.shape[1]
        if self.max_features is None:
            features  = range(n_features) #rty all features 
        else:
            features = self.random_gen.choice(n_features, self.max_features, replace=False) #random forest subset

        
        for feature in features:
            for threshold in np.unique(X[:, feature]):
                left = X[:, feature] <= threshold
                right  = ~left
                #deal with useles plits
                if left.sum() == 0 or right.sum() == 0:
                    continue
                #scoreed using gini impurity
                gini_score  = (left.sum() * self.gini(y[left]) + right.sum() * self.gini(y[right])) / len(y)

                # keep the best splits 
                if gini_score < best_score:
                    best_score = gini_score
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold



    def build_tree(self, X, y, depth):

        #stopping rules 
        if depth >= self.max_depth or len(y) < self.min_samples_split or len(np.unique(y)) == 1:
            return Node(value=y.mean())

        feature, threshold  = self.best_split(X, y)
        
        if feature is None:    #no valid split
            return Node(value=y.mean())
        #spit atients into left and right child nodes and grow each side 
        left = X[:, feature] <= threshold
        #build left child node
        left_child = self.build_tree(X[left], y[left], depth + 1)
        #build right child node
        right_child = self.build_tree(X[~left], y[~left], depth + 1)

        return Node(feature, threshold, left_child, right_child)


    def fit(self, X, y):
        self.root = self.build_tree(X, y, 0)
        return self


    #navigates down tree
    def predict_patient(self, x):
        node  = self.root 
        while not node.is_leaf(): 
            node = node.left if x[node.feature] <= node.threshold else node.right 
        return node.value


    def predict_proba(self, X):
        return np.array([self.predict_patient(x) for x in X]) 

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int) #applys threshold for classification


class RandomForestModel:
    def __init__(self, num_trees=100, max_depth=10, min_samples_split=5, random_state=42):
        self.num_trees = num_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state


    def fit(self, X, y):
        random_gen = np.random.default_rng(self.random_state)
        num_rows, num_features = X.shape
        max_features = int(np.sqrt(num_features))  
        self.trees = []
        for _ in range(self.num_trees):
            #bootstraping 
            index = random_gen.integers(0, num_rows, num_rows) 
            tree = DecisionTreeModel(max_depth=self.max_depth, min_samples_split=self.min_samples_split, max_features=max_features, random_gen=random_gen)

            #fit it and add to the list of trees
            tree.fit(X[index], y[index])
            self.trees.append(tree)

        return self


    def predict_proba(self, X):
        tree_preds = np.array([tree.predict_proba(X) for tree in self.trees])
        return np.mean(tree_preds, axis=0)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int) #applys threshold for classification


    

"""
1D - CNN Implmenattion goes here 
"""