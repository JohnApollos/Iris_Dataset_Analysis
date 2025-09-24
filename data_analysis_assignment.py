import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ====================================================================
# Task 1: Load and Explore the Dataset
# ====================================================================

print("--- Task 1: Data Loading and Exploration ---")
print("Loading the Iris dataset...\n")

# Use a try-except block for robust error handling
try:
    # Load the Iris dataset from scikit-learn
    iris = load_iris()
    
    # Create a Pandas DataFrame
    df = pd.DataFrame(data=np.c_[iris['data'], iris['target']],
                      columns=iris['feature_names'] + ['species'])

    # Map the species numbers to their names for better readability
    df['species'] = df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})

    # Display the first few rows
    print("First 5 rows of the dataset:")
    print(df.head())

    # Explore the structure and data types
    print("\nDataFrame Info:")
    df.info()

    # Check for missing values
    print("\nMissing values per column:")
    print(df.isnull().sum())

    # Clean the data (the Iris dataset is clean, so this is for demonstration)
    # If there were missing values, you could use methods like:
    # df.dropna(inplace=True)  # to drop rows with any missing values
    # df.fillna(df.mean(), inplace=True) # to fill missing values with the mean

except FileNotFoundError:
    print("Error: The dataset file was not found. Please check the file path.")
except Exception as e:
    print(f"An unexpected error occurred during data loading: {e}")

# ====================================================================
# Task 2: Basic Data Analysis
# ====================================================================

print("\n\n--- Task 2: Basic Data Analysis ---")

# Compute basic statistics for numerical columns
print("\nDescriptive statistics of the dataset:")
print(df.describe())

# Group the data by species and compute the mean of numerical columns
print("\nMean of numerical columns grouped by species:")
species_mean = df.groupby('species').mean()
print(species_mean)

# Identify a simple pattern:
print("\nKey Finding:")
print("The 'setosa' species consistently has smaller sepal and petal measurements compared to 'versicolor' and 'virginica'.")
print("The 'virginica' species generally has the largest measurements.")

# ====================================================================
# Task 3: Data Visualization
# ====================================================================

print("\n\n--- Task 3: Data Visualization ---")
print("Generating and displaying plots...")

# Set a style for the plots for better aesthetics
sns.set_style("darkgrid")

# Bar Chart: Average petal length per species
plt.figure(figsize=(8, 6))
sns.barplot(x='species', y='petal length (cm)', data=df, errorbar=None)
plt.title('Average Petal Length of Each Iris Species', fontsize=16)
plt.xlabel('Species')
plt.ylabel('Average Petal Length (cm)')
plt.show()


# Histogram: Distribution of petal length
plt.figure(figsize=(8, 6))
sns.histplot(data=df, x='petal length (cm)', hue='species', multiple='stack', bins=20)
plt.title('Distribution of Petal Lengths', fontsize=16)
plt.xlabel('Petal Length (cm)')
plt.ylabel('Count')
plt.show()


# Scatter Plot: Relationship between sepal length and petal length
plt.figure(figsize=(8, 6))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df)
plt.title('Sepal Length vs. Petal Length', fontsize=16)
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.show()


# Line Chart: (Simulated) Trend over time
# Note: The Iris dataset does not have a time component.
# This part is a simulation to fulfill the requirement.
df_sorted = df.sort_values(by='sepal length (cm)').reset_index(drop=True)
df_sorted['sepal_length_trend'] = df_sorted['sepal length (cm)'].rolling(window=10).mean()

plt.figure(figsize=(10, 6))
plt.plot(df_sorted.index, df_sorted['sepal_length_trend'], label='Sepal Length Moving Average', color='g', linestyle='--')
plt.title('Simulated Trend: Sepal Length Moving Average', fontsize=16)
plt.xlabel('Data Point Index (Simulated Time)')
plt.ylabel('Sepal Length (cm)')
plt.legend()
plt.show()


print("\nAnalysis complete. All tasks have been successfully executed.")