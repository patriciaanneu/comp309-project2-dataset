# -*- coding: utf-8 -*-
"""
Created on Tue Nov 17 19:58:43 2026

@author: patri
"""

import pandas as pd
import numpy as np

#load the dataset
file = "https://raw.githubusercontent.com/patriciaanneu/comp309-project2-dataset/refs/heads/main/HATE_CRIME_OPEN_DATA_-1768225117781365955.csv"
data_hate_crimes = pd.read_csv(file, sep=",")

# Display original dataset dimensions
print("\nOriginal Dataset Shape:")
print(data_hate_crimes.shape)

# Display original dataset columns
print("\nOriginal Dataset Columns:")
print(data_hate_crimes.columns.tolist())

# Identify unnecessary columns
columns_to_drop = [
    "OBJECTID",
    "EVENT_UNIQUE_ID",
    "HOOD_158",
    "HOOD_140"
]

# Create a new dataset without unnecessary columns
data_hate_crimes_cleaned = data_hate_crimes.drop(columns=columns_to_drop)

# Display updated dataset dimensions
print("\nUpdated Dataset Shape:")
print(data_hate_crimes_cleaned.shape)

# Display remaining dataset columns
print("\nRemaining Dataset Columns:")
print(data_hate_crimes_cleaned.columns.tolist())

# Identify missing values
missing_values = data_hate_crimes_cleaned.isnull().sum()

# Calculate percentage of missing values
missing_percentage = (data_hate_crimes_cleaned.isnull().mean() * 100)

# Create missing values summary
missing_data = pd.DataFrame({
    "Missing Values": missing_values,
    "Percentage": missing_percentage.round(2)
})

# Display columns containing missing values
print("\nMissing Data Summary:")
print(missing_data[missing_data["Missing Values"] > 0])

# Identify categorical columns
categorical_columns = data_hate_crimes_cleaned.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

# Identify numerical columns
numerical_columns = data_hate_crimes_cleaned.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nCategorical Columns:")
print(categorical_columns)

print("\nNumerical Columns:")
print(numerical_columns)

# Handle missing categorical values
for var in categorical_columns:

    if var != "ARREST_MADE":

        data_hate_crimes_cleaned[var] = (
            data_hate_crimes_cleaned[var].fillna("Unknown")
        )
# Check unique values in categorical columns
for var in categorical_columns:
    print("\n", var)
    print(data_hate_crimes_cleaned[var].unique())

# Remove leading and trailing whitespace
for var in categorical_columns:
    data_hate_crimes_cleaned[var] = (
        data_hate_crimes_cleaned[var].str.strip()
    )
    
# Standardize location types
data_hate_crimes_cleaned["LOCATION_TYPE"] = (
    data_hate_crimes_cleaned["LOCATION_TYPE"].replace({
        "Government Building (Courthouse, Museums, Parliament Building, etc.)":
            "Government Building",
    })
)

# Standardize the order of race bias categories
data_hate_crimes_cleaned["RACE_BIAS"] = (
    data_hate_crimes_cleaned["RACE_BIAS"].apply(
        lambda value: ", ".join(
            sorted(value.split(", "))
        )
    )
)

# Standardize sexual orientation bias values
data_hate_crimes_cleaned["SEXUAL_ORIENTATION_BIAS"] = (
    data_hate_crimes_cleaned["SEXUAL_ORIENTATION_BIAS"]
    .replace("2Slgbtq+", "2SLGBTQ+")
)

# Standardize primary offence values
data_hate_crimes_cleaned["PRIMARY_OFFENCE"] = (
    data_hate_crimes_cleaned["PRIMARY_OFFENCE"].replace({
        "Public Incitement Of Hatred":
            "Public Incitement of Hatred"
    })
)

# Display remaining missing values
print("\nRemaining Missing Values:")
print(data_hate_crimes_cleaned.isnull().sum())

# Display total remaining missing values
print("\nTotal Remaining Missing Values:")
print(data_hate_crimes_cleaned.isnull().sum().sum())

# Display updated dataset dimensions
print("\nUpdated Dataset Shape:")
print(data_hate_crimes_cleaned.shape)

# Convert date columns to datetime
data_hate_crimes_cleaned["OCCURRENCE_DATE"] = pd.to_datetime(
    data_hate_crimes_cleaned["OCCURRENCE_DATE"],
    errors="coerce"
)

data_hate_crimes_cleaned["REPORTED_DATE"] = pd.to_datetime(
    data_hate_crimes_cleaned["REPORTED_DATE"],
    errors="coerce"
)

# Extract occurrence month and day
data_hate_crimes_cleaned["OCCURRENCE_MONTH"] = (data_hate_crimes_cleaned["OCCURRENCE_DATE"].dt.month)

data_hate_crimes_cleaned["OCCURRENCE_DAY"] = (data_hate_crimes_cleaned["OCCURRENCE_DATE"].dt.day)

# Extract reported month and day
data_hate_crimes_cleaned["REPORTED_MONTH"] = (data_hate_crimes_cleaned["REPORTED_DATE"].dt.month)

data_hate_crimes_cleaned["REPORTED_DAY"] = (data_hate_crimes_cleaned["REPORTED_DATE"].dt.day)

# Convert occurrence time into minutes
data_hate_crimes_cleaned["OCCURRENCE_MINUTES"] = (
    data_hate_crimes_cleaned["OCCURRENCE_TIME"] // 100 * 60
    + data_hate_crimes_cleaned["OCCURRENCE_TIME"] % 100
)

# Convert reported time into minutes
data_hate_crimes_cleaned["REPORTED_MINUTES"] = (
    data_hate_crimes_cleaned["REPORTED_TIME"] // 100 * 60
    + data_hate_crimes_cleaned["REPORTED_TIME"] % 100
)

# Identify original date and time columns
columns_to_remove = [
    "OCCURRENCE_DATE",
    "REPORTED_DATE",
    "OCCURRENCE_TIME",
    "REPORTED_TIME"
]

# Create dataset for model development
data_hate_crimes_model = data_hate_crimes_cleaned.drop(columns=columns_to_remove)

# # Display updated dataset dimensions
# print("\nModel Dataset Shape:")
# print(data_hate_crimes_model.shape)

# # Display remaining columns
# print("\nRemaining Dataset Columns:")
# print(data_hate_crimes_model.columns.tolist())

# # Display first five records
# print("\nUpdated Dataset:")
# print(data_hate_crimes_model.head())

# # Check remaining missing values
# print("\nRemaining Missing Values:")
# print(data_hate_crimes_model.isnull().sum())

# Display unique target values
print("\nUnique Target Values:")
print(data_hate_crimes_model["ARREST_MADE"].unique())

# Display original target distribution
print("\nOriginal Target Distribution:")
print(data_hate_crimes_model["ARREST_MADE"].value_counts())

# Validate target values
if not data_hate_crimes_model["ARREST_MADE"].isin(["Yes", "No"]).all():
    raise ValueError("Invalid or missing target values")

# Convert target variable from categorical to integer
data_hate_crimes_model["ARREST_MADE"] = (data_hate_crimes_model["ARREST_MADE"] == "Yes").astype(int)

# # Display converted target values
# print("\nConverted Target Values:")
# print(data_hate_crimes_model["ARREST_MADE"].unique())

# # Display target data type
# print("\nTarget Data Type:")
# print(data_hate_crimes_model["ARREST_MADE"].dtype)

# # Display target distribution
# print("\nTarget Distribution:")
# print(data_hate_crimes_model["ARREST_MADE"].value_counts())

# Separate independent and dependent variables
X = data_hate_crimes_model.drop(columns=["ARREST_MADE"])
y = data_hate_crimes_model["ARREST_MADE"]

# Display dimensions
print("\nFeatures Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)

# Identify categorical and numerical features
categorical_columns = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()

numerical_columns = X.select_dtypes(include=["number"]).columns.tolist()

print("\nCategorical Features:")
print(categorical_columns)

print("\nNumerical Features:")
print(numerical_columns)

print("\nNumber of Categorical Features:")
print(len(categorical_columns))

print("\nNumber of Numerical Features:")
print(len(numerical_columns))

# Check missing values in features and target
print("\nMissing Values in Features:")
print(X.isnull().sum())

print("\nMissing Values in Target:")
print(y.isnull().sum())

from sklearn.model_selection import train_test_split

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display training and testing dimensions
print("\nTraining Features Shape:")
print(X_train.shape)

print("\nTesting Features Shape:")
print(X_test.shape)

print("\nTraining Target Shape:")
print(y_train.shape)

print("\nTesting Target Shape:")
print(y_test.shape)

# Create copies for dummy variable conversion
X_train_dummy = X_train.copy()
X_test_dummy = X_test.copy()

# Create dummy variables for categorical features
for var in categorical_columns:

    train_dummies = pd.get_dummies(
        X_train_dummy[var],
        prefix=var,
        dtype=int
    )

    test_dummies = pd.get_dummies(
        X_test_dummy[var],
        prefix=var,
        dtype=int
    )

    X_train_dummy = X_train_dummy.join(train_dummies)
    X_test_dummy = X_test_dummy.join(test_dummies)
    
# Remove original categorical columns
X_train_dummy = X_train_dummy.drop(columns=categorical_columns)

X_test_dummy = X_test_dummy.drop(columns=categorical_columns)

# Ensure training and testing datasets have matching columns
X_test_dummy = X_test_dummy.reindex(
    columns=X_train_dummy.columns,
    fill_value=0
)

# Display updated dataset dimensions
print("\nTraining Features Shape After Dummy Conversion:")
print(X_train_dummy.shape)

print("\nTesting Features Shape After Dummy Conversion:")
print(X_test_dummy.shape)

# Display updated feature names
print("\nUpdated Feature Columns:")
print(X_train_dummy.columns.tolist())

# Display first five records
print("\nTraining Dataset with Dummy Variables:")
print(X_train_dummy.head())

# Verify matching columns
print("\nTraining and Testing Columns Match:")
print(X_train_dummy.columns.equals(X_test_dummy.columns))

# Check for remaining categorical features
print("\nRemaining Categorical Features:")
print(
    X_train_dummy.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()
)

from sklearn.preprocessing import StandardScaler

# Create copies for standardization
X_train_scaled = X_train_dummy.copy()
X_test_scaled = X_test_dummy.copy()

# Handle remaining numerical missing values
for var in numerical_columns:

    median_value = X_train_scaled[var].median()

    X_train_scaled[var] = (
        X_train_scaled[var].fillna(median_value)
    )

    X_test_scaled[var] = (
        X_test_scaled[var].fillna(median_value)
    )
    
# Initialize StandardScaler
scaler = StandardScaler()

# Standardize training numerical features
X_train_scaled[numerical_columns] = scaler.fit_transform(X_train_scaled[numerical_columns])

# Standardize testing numerical features
X_test_scaled[numerical_columns] = scaler.transform(X_test_scaled[numerical_columns])

# Display standardized numerical features
print("\nStandardized Training Numerical Features:")
print(X_train_scaled[numerical_columns].head())

# Display descriptive statistics
print("\nStandardized Numerical Feature Statistics:")
print(X_train_scaled[numerical_columns].describe())

# Verify mean
print("\nMean of Standardized Features:")
print(X_train_scaled[numerical_columns].mean().round(4))

# Verify standard deviation
print("\nStandard Deviation of Standardized Features:")
print(X_train_scaled[numerical_columns].std(ddof=0).round(4))

# Display standardized dataset dimensions
print("\nStandardized Training Features Shape:")
print(X_train_scaled.shape)

print("\nStandardized Testing Features Shape:")
print(X_test_scaled.shape)

# Check remaining missing values
print("\nTraining Missing Values:")
print(X_train_scaled.isnull().sum().sum())

print("\nTesting Missing Values:")
print(X_test_scaled.isnull().sum().sum())

from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFE

# Initialize Logistic Regression estimator
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

# Initialize Recursive Feature Elimination
rfe = RFE(
    estimator=model,
    n_features_to_select=12
)

# Perform Recursive Feature Elimination
rfe.fit(X_train_scaled, y_train)

# Display selected feature indicators
print("\nRFE Support:")
print(rfe.support_)

# Display feature rankings
print("\nRFE Ranking:")
print(rfe.ranking_)

# Create feature selection results
feature_selection_results = pd.DataFrame({
    "Feature": X_train_scaled.columns,
    "Selected": rfe.support_,
    "Ranking": rfe.ranking_
})

# Sort features by ranking
feature_selection_results = (
    feature_selection_results.sort_values("Ranking")
)

print("\nFeature Selection Results:")
print(feature_selection_results.to_string(index=False))

# Retrieve selected feature names
selected_features = X_train_scaled.columns[rfe.support_].tolist()

print("\nSelected Features:")
for var in selected_features:
    print(var)

print("\nNumber of Selected Features:")
print(len(selected_features))

# Create training dataset with selected features
X_train_selected = X_train_scaled[selected_features].copy()

# Create testing dataset with selected features
X_test_selected = X_test_scaled[selected_features].copy()

# Display selected dataset dimensions
print("\nSelected Training Features Shape:")
print(X_train_selected.shape)

print("\nSelected Testing Features Shape:")
print(X_test_selected.shape)

# Verify matching columns
print("\nTraining and Testing Columns Match:")
print(
    X_train_selected.columns.equals(
        X_test_selected.columns
    )
)

from sklearn.utils.class_weight import compute_class_weight

# Calculate balanced class weights
classes = np.unique(y_train)

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

# Create class weight dictionary
class_weight_dict = dict(zip(classes, class_weights))

print("\nBalanced Class Weights:")
print(class_weight_dict)
