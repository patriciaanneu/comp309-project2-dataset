from sklearn.tree import DecisionTreeClassifier

from DataModelling import (
    X_train_selected,
    X_test_selected,
    y_train,
    y_test
)

# Initialize the Decision Tree model
decision_tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=5,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42
)

# Train the model
decision_tree.fit(X_train_selected, y_train)

# Generate predictions
y_pred_tree = decision_tree.predict(X_test_selected)

# Display model information
print("\nDecision Tree Training Completed")
print("Tree Depth:", decision_tree.get_depth())
print("Number of Leaves:", decision_tree.get_n_leaves())
print("Training Accuracy:", decision_tree.score(X_train_selected, y_train))
print("Testing Accuracy:", decision_tree.score(X_test_selected, y_test))

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

y_prob_tree = decision_tree.predict_proba(X_test_selected)[:, 1]

print("\nDecision Tree Evaluation Results")

print("Accuracy:", round(accuracy_score(y_test, y_pred_tree), 4))
print("Precision:", round(precision_score(y_test, y_pred_tree), 4))
print("Recall:", round(recall_score(y_test, y_pred_tree), 4))
print("F1-Score:", round(f1_score(y_test, y_pred_tree), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, y_prob_tree), 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred_tree,
    target_names=["No Arrest", "Arrest Made"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_tree))

import matplotlib.pyplot as plt
import seaborn as sns

# Confusion Matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    confusion_matrix(y_test, y_pred_tree),
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["No Arrest", "Arrest Made"],
    yticklabels=["No Arrest", "Arrest Made"]
)

plt.title("Decision Tree Confusion Matrix")
plt.xlabel("Predicted Outcome")
plt.ylabel("Actual Outcome")
plt.tight_layout()

plt.savefig("DecisionTree_ConfusionMatrix.png", dpi=300)
plt.show()

from sklearn.metrics import roc_curve

fpr, tpr, thresholds = roc_curve(y_test, y_prob_tree)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr,
    tpr,
    color="#345c47",
    linewidth=2,
    label=f"Decision Tree (AUC = {roc_auc_score(y_test, y_prob_tree):.3f})"
)

plt.plot([0, 1], [0, 1], linestyle="--", color="gray")

plt.title("Decision Tree ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig("DecisionTree_ROC_Curve.png", dpi=300)
plt.show()

from sklearn.tree import plot_tree

plt.figure(figsize=(22, 12))

plot_tree(
    decision_tree,
    feature_names=X_train_selected.columns.tolist(),
    class_names=["No Arrest", "Arrest Made"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Decision Tree Model Structure")
plt.tight_layout()

plt.savefig("DecisionTree_Model.png", dpi=300)
plt.show()