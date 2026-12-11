import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay




#plot roc curve
def plot_roc(model_results, dataset_name):
  plt.figure(figsize=(10, 10))
  for model_name, (y_true, y_prob) in model_results.items():
      fpr, tpr, _ = roc_curve(y_true, y_prob)
      auc = roc_auc_score(y_true, y_prob)
      plt.plot(fpr, tpr, label=f"{model_name} (AUC = {auc:.4f})")
  plt.plot([0, 1], [0, 1], 'k--', label="Random guessing")  # Diagonal line
  plt.xlabel("Healthy pateints flagged (FP rate)")
  plt.ylabel("Sick patients caught (TP rate)")
  plt.title(f"ROC Curves: {dataset_name}")
  plt.legend(loc="lower right")
  plt.savefig(f"figures/roc_{dataset_name.replace(' ', '_')}.png", dpi=300, bbox_inches='tight')
  plt.close()






"""
Here I will add the coe to plot the confusin matrix in later devewlopment 
"""
    