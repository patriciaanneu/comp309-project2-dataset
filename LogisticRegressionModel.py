# -*- coding: utf-8 -*-
"""
Created on Wed Dec  2 15:28:43 2026

@author: patri
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)

from DataModelling import (
    X_train_selected,
    X_test_selected,
    y_train,
    y_test
)

# Initialize Logistic Regression model
logistic_model = LogisticRegression(
    solver="lbfgs",
    max_iter=1000,
    class_weight="balanced"
)

# Display Logistic Regression model parameters
print("\nLogistic Regression Parameters:")
print(logistic_model.get_params())

# Train Logistic Regression model
logistic_model.fit(X_train_selected, y_train)

# Display number of training iterations
print("\nNumber of Training Iterations:")
print(logistic_model.n_iter_[0])

# Create model coefficient summary
logistic_coefficients = pd.DataFrame({
    "Feature": X_train_selected.columns,
    "Coefficient": logistic_model.coef_[0]
})

# Sort coefficients
logistic_coefficients = logistic_coefficients.sort_values(
    by="Coefficient",
    ascending=False
)

# Display model coefficients
print("\nLogistic Regression Coefficients:")
print(logistic_coefficients.to_string(index=False))

# Display model intercept
print("\nLogistic Regression Intercept:")
print(logistic_model.intercept_[0])

# Visualize Logistic Regression coefficients
plt.figure(figsize=(10, 6))

plt.barh(
    logistic_coefficients["Feature"],
    logistic_coefficients["Coefficient"]
)

plt.axvline(x=0, color="black", linestyle="--")

plt.xlabel("Coefficient")
plt.ylabel("Feature")
plt.title("Logistic Regression Model Coefficients")

plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# Predict target values
y_pred_logistic = logistic_model.predict(X_test_selected)

# Predict target probabilities
y_prob_logistic = logistic_model.predict_proba(X_test_selected)[:, 1]

# Display Logistic Regression predictions
print("\nLogistic Regression Predictions:")
print(y_pred_logistic[:10])

# Display Logistic Regression probabilities
print("\nLogistic Regression Probabilities:")
print(y_prob_logistic[:10])

# Display actual target values
print("\nActual Target Values:")
print(y_test.head(10).to_numpy())

# Create prediction results
logistic_results = pd.DataFrame({
    "Actual": y_test.to_numpy(),
    "Predicted": y_pred_logistic,
    "Probability": y_prob_logistic
})

# Display prediction results
print("\nLogistic Regression Prediction Results:")
print(logistic_results.head(10))

# Calculate training accuracy
logistic_train_accuracy = logistic_model.score(
    X_train_selected,
    y_train
)

print("\nLogistic Regression Training Accuracy:")
print(logistic_train_accuracy)

# Calculate testing accuracy
logistic_accuracy = accuracy_score(
    y_test,
    y_pred_logistic
)

print("\nLogistic Regression Testing Accuracy:")
print(logistic_accuracy)

# Calculate precision
logistic_precision = precision_score(
    y_test,
    y_pred_logistic,
    zero_division=0
)

print("\nLogistic Regression Precision:")
print(logistic_precision)

# Calculate recall
logistic_recall = recall_score(
    y_test,
    y_pred_logistic,
    zero_division=0
)

print("\nLogistic Regression Recall:")
print(logistic_recall)

# Calculate F1-score
logistic_f1 = f1_score(
    y_test,
    y_pred_logistic,
    zero_division=0
)

print("\nLogistic Regression F1-Score:")
print(logistic_f1)

# Generate classification report
print("\nLogistic Regression Classification Report:")

print(classification_report(
    y_test,
    y_pred_logistic,
    labels=[0, 1],
    target_names=["No Arrest", "Arrest Made"],
    zero_division=0
))

# Generate confusion matrix
logistic_cm = confusion_matrix(
    y_test,
    y_pred_logistic,
    labels=[0, 1]
)

print("\nLogistic Regression Confusion Matrix:")
print(logistic_cm)

# Visualize confusion matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    logistic_cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Arrest", "Arrest Made"],
    yticklabels=["No Arrest", "Arrest Made"]
)

plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.title("Logistic Regression Confusion Matrix")
plt.tight_layout()
plt.show()

# Calculate ROC-AUC score
logistic_auc = roc_auc_score(
    y_test,
    y_prob_logistic
)

print("\nLogistic Regression AUC:")
print(logistic_auc)

# Calculate ROC curve values
fpr, tpr, thresholds = roc_curve(
    y_test,
    y_prob_logistic
)

# Visualize ROC curve
plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Logistic Regression (AUC = {logistic_auc:.2f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Logistic Regression ROC Curve")
plt.legend()
plt.tight_layout()
plt.show()

# Create Logistic Regression performance summary
logistic_performance = pd.DataFrame({
    "Metric": [
        "Training Accuracy",
        "Testing Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC"
    ],
    "Score": [
        logistic_train_accuracy,
        logistic_accuracy,
        logistic_precision,
        logistic_recall,
        logistic_f1,
        logistic_auc
    ]
})

# Display performance summary
print("\nLogistic Regression Performance Summary:")
print(logistic_performance.round(4).to_string(index=False))

# Visualize model performance
plt.figure(figsize=(10, 6))

bars = plt.bar(
    logistic_performance["Metric"],
    logistic_performance["Score"]
)

plt.bar_label(bars, fmt="%.4f", padding=3)

plt.ylim(0, 1.1)
plt.xlabel("Evaluation Metrics")
plt.ylabel("Score")
plt.title("Logistic Regression Model Performance")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()