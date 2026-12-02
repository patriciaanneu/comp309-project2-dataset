# -*- coding: utf-8 -*-
"""
Created on Thu Nov 12 14:18:23 2026

@author: patri
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#load the data
file = "https://raw.githubusercontent.com/patriciaanneu/comp309-project2-dataset/refs/heads/main/HATE_CRIME_OPEN_DATA_-1768225117781365955.csv"
data_hate_crimes = pd.read_csv(file, sep=",")

# Display the first five records
print("\nFirst Five Records:")
print(data_hate_crimes.head())

# Display the last five records
print("\nLast Five Records:")
print(data_hate_crimes.tail())

# Display the dataset dimensions
print("\nDataset Shape:")
print(data_hate_crimes.shape)

# Display column names
print("\nDataset Columns:")
print(data_hate_crimes.columns.tolist())

# Display dataset information
print("\nDataset Information:")
data_hate_crimes.info()

# Identify numerical columns
numerical_columns = data_hate_crimes.select_dtypes(include=["number"]).columns.tolist()

# Identify categorical columns
categorical_columns = data_hate_crimes.select_dtypes(exclude=["number"]).columns.tolist()

print("\nNumerical Columns:")
print(numerical_columns)

print("\nCategorical Columns:")
print(categorical_columns)

print("\nNumber of Numerical Columns:")
print(len(numerical_columns))

print("\nNumber of Categorical Columns:")
print(len(categorical_columns))

# Display descriptive statistics for numerical columns
print("\nNumerical Descriptive Statistics:")
print(data_hate_crimes.describe())

# Display descriptive statistics for categorical columns
print("\nCategorical Descriptive Statistics:")
print(data_hate_crimes[categorical_columns].describe())

# Display the number of unique values
print("\nNumber of Unique Values:")
print(data_hate_crimes.nunique())

# Display unique values and frequencies
selected_columns = [
    "DIVISION",
    "LOCATION_TYPE",
    "AGE_BIAS",
    "MENTAL_OR_PHYSICAL_DISABILITY",
    "RACE_BIAS",
    "ETHNICITY_BIAS",
    "LANGUAGE_BIAS",
    "RELIGION_BIAS",
    "SEXUAL_ORIENTATION_BIAS",
    "GENDER_BIAS",
    "MULTIPLE_BIAS",
    "PRIMARY_OFFENCE",
    "ARREST_MADE"
]

for column in selected_columns:
    print("\nValue Counts for", column)
    print(data_hate_crimes[column].value_counts(dropna=False))
    
# Identify missing values
missing_values = data_hate_crimes.isnull().sum()

# Calculate the percentage of missing values
missing_percentage = (data_hate_crimes.isnull().mean() * 100)

# Create a missing data summary
missing_data = pd.DataFrame({
    "Missing Values": missing_values,
    "Percentage": missing_percentage.round(2)
})

# Display columns containing missing values
print("\nMissing Data Summary:")
print(
    missing_data[missing_data["Missing Values"] > 0]
    .sort_values(by="Percentage", ascending=False)
)

# Plot missing values
plt.figure(figsize=(12, 6))

missing_percentage[missing_percentage > 0].sort_values().plot(kind="barh", color="coral")

plt.title("Percentage of Missing Values by Column")
plt.xlabel("Missing Values (%)")
plt.ylabel("Columns")
plt.tight_layout()
plt.show()

# Check for duplicate records
duplicate_records = data_hate_crimes.duplicated().sum()

print("\nNumber of Duplicate Records:")
print(duplicate_records)

# Check for repeated incident identifiers
print("\nRepeated Event IDs:")
print(data_hate_crimes["EVENT_UNIQUE_ID"].duplicated().sum())

# Display target variable distribution
arrest_counts = data_hate_crimes["ARREST_MADE"].value_counts()

print("\nArrest Made Distribution:")
print(arrest_counts)

# Display percentage distribution
print("\nArrest Made Percentage:")
print(data_hate_crimes["ARREST_MADE"].value_counts(normalize=True) * 100)

# Plot arrest distribution
plt.figure(figsize=(8, 6))

arrest_counts.plot(kind="bar", color=["steelblue", "coral"])

plt.title("Arrest Made Distribution")
plt.xlabel("Arrest Made")
plt.ylabel("Number of Incidents")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Plot percentage distribution
plt.figure(figsize=(7, 7))

arrest_counts.plot(
    kind="pie",
    autopct="%1.1f%%",
    colors=["steelblue", "coral"],
    startangle=90
)

plt.title("Percentage of Hate Crime Arrest Outcomes")
plt.ylabel("")
plt.show()

# Select numerical columns
numerical_data = data_hate_crimes.select_dtypes(include=["number"])

# Remove record identifier
numerical_data = numerical_data.drop(columns=["OBJECTID"])

# Calculate correlation matrix
correlation_matrix = numerical_data.corr()

print("\nCorrelation Matrix:")
print(correlation_matrix)

# Visualize correlation matrix
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()

# Calculate incidents by occurrence year
yearly_counts = (
    data_hate_crimes["OCCURRENCE_YEAR"]
    .value_counts()
    .sort_index()
)

print("\nHate Crime Incidents by Year:")
print(yearly_counts)

# Plot yearly incidents
plt.figure(figsize=(12, 6))

yearly_counts.plot(
    kind="line",
    marker="o",
    color="steelblue"
)

plt.title("Hate Crime Incidents by Year")
plt.xlabel("Occurrence Year")
plt.ylabel("Number of Incidents")
plt.xticks(yearly_counts.index, rotation=45)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# Calculate incidents by police division
division_counts = (data_hate_crimes["DIVISION"].value_counts())

print("\nHate Crime Incidents by Division:")
print(division_counts)

# Plot incidents by division
plt.figure(figsize=(12, 6))

division_counts.plot(kind="bar")

plt.title("Hate Crime Incidents by Police Division")
plt.xlabel("Police Division")
plt.ylabel("Number of Incidents")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Display the ten most common offences
offence_counts = (
    data_hate_crimes["PRIMARY_OFFENCE"]
    .value_counts()
    .head(10)
)

print("\nTop 10 Primary Offences:")
print(offence_counts)

# Plot most common offences
plt.figure(figsize=(12, 7))

offence_counts.sort_values().plot(kind="barh")

plt.title("Top 10 Primary Offences")
plt.xlabel("Number of Incidents")
plt.ylabel("Primary Offence")
plt.tight_layout()
plt.show()

# Identify the most common locations
location_counts = (
    data_hate_crimes["LOCATION_TYPE"]
    .value_counts()
    .head(10)
)

print("\nTop 10 Location Types:")
print(location_counts)

# Plot incidents by location type
plt.figure(figsize=(12, 7))

location_counts.sort_values().plot(kind="barh")

plt.title("Top 10 Hate Crime Location Types")
plt.xlabel("Number of Incidents")
plt.ylabel("Location Type")
plt.tight_layout()
plt.show()

# Identify the top ten neighbourhoods
neighbourhood_counts = (
    data_hate_crimes["NEIGHBOURHOOD_158"]
    .value_counts()
    .head(10)
)

print("\nTop 10 Neighbourhoods:")
print(neighbourhood_counts)

# Plot incidents by neighbourhood
plt.figure(figsize=(12, 7))

neighbourhood_counts.sort_values().plot(kind="barh")

plt.title("Top 10 Neighbourhoods by Recorded Hate Crimes")
plt.xlabel("Number of Incidents")
plt.ylabel("Neighbourhood")
plt.tight_layout()
plt.show()

# Extract the occurrence hour from HHMM
occurrence_hour = (data_hate_crimes["OCCURRENCE_TIME"] // 100)

# Calculate incidents by hour
hourly_counts = (
    occurrence_hour.value_counts()
    .reindex(range(24), fill_value=0)
)

# Plot incidents by hour
plt.figure(figsize=(12, 6))

hourly_counts.plot(kind="bar")

plt.title("Hate Crime Incidents by Hour of Day")
plt.xlabel("Hour of Day")
plt.ylabel("Number of Incidents")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Analyze arrest outcomes by location type
arrest_by_location = pd.crosstab(
    data_hate_crimes["LOCATION_TYPE"],
    data_hate_crimes["ARREST_MADE"]
)

print("\nArrest Outcomes by Location Type:")
print(arrest_by_location)

arrest_by_location.plot(
    kind="bar",
    stacked=True,
    figsize=(13, 6)
)

plt.title("Arrest Outcomes by Location Type")
plt.xlabel("Location Type")
plt.ylabel("Number of Occurrences")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Arrest Made")
plt.tight_layout()
plt.show()

# Analyze arrest outcomes by occurrence year
arrest_by_year = pd.crosstab(
    data_hate_crimes["OCCURRENCE_YEAR"],
    data_hate_crimes["ARREST_MADE"]
)

print("\nArrest Outcomes by Occurrence Year:")
print(arrest_by_year)

arrest_by_year.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 6)
)

plt.title("Arrest Outcomes by Occurrence Year")
plt.xlabel("Occurrence Year")
plt.ylabel("Number of Occurrences")
plt.xticks(rotation=45)
plt.legend(title="Arrest Made")
plt.tight_layout()
plt.show()

# Analyze arrest outcomes by primary offence
arrest_percentage_by_offence = pd.crosstab(
    data_hate_crimes["PRIMARY_OFFENCE"],
    data_hate_crimes["ARREST_MADE"],
    normalize="index"
) * 100

print("\nArrest Outcome Percentage by Primary Offence:")
print(arrest_percentage_by_offence.round(2))

arrest_percentage_by_offence.plot(
    kind="bar",
    stacked=True,
    figsize=(13, 6)
)

plt.title("Arrest Outcome Percentage by Primary Offence")
plt.xlabel("Primary Offence")
plt.ylabel("Percentage (%)")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Arrest Made")
plt.tight_layout()
plt.show()

# Calculate arrest percentage by primary offence
arrest_percentage = pd.crosstab(
    data_hate_crimes["PRIMARY_OFFENCE"],
    data_hate_crimes["ARREST_MADE"],
    normalize="index"
) * 100

# Select arrest percentage
arrest_percentage = arrest_percentage[["Yes"]]

# Rename column
arrest_percentage = arrest_percentage.rename(
    columns={"Yes": "Arrest Percentage (%)"}
)

# Include total number of incidents
arrest_percentage["Total Incidents"] = (
    data_hate_crimes["PRIMARY_OFFENCE"].value_counts()
)

# Sort by arrest percentage
arrest_percentage = arrest_percentage.sort_values(
    by="Arrest Percentage (%)",
    ascending=False
)

print("\nArrest Percentage by Primary Offence:")
print(arrest_percentage.round(2))

# Horizontal bar chart
plt.figure(figsize=(13, 10))

bars = plt.barh(
    arrest_percentage.index,
    arrest_percentage["Arrest Percentage (%)"]
)

# Add percentage labels beside each bar
for bar in bars:
    width = bar.get_width()

    plt.text(
        width + 1,
        bar.get_y() + bar.get_height() / 2,
        f"{width:.2f}%",
        va="center",
        fontsize=8
    )

plt.title("Arrest Percentage by Primary Offence", fontsize=14)
plt.xlabel("Arrest Percentage (%)")
plt.ylabel("Primary Offence")

plt.xlim(0, 115)
plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()