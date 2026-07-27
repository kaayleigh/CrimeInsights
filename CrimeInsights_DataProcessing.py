import pandas as pd
import numpy as np

# ---------------------------------------------------------
# Load raw dataset
# ---------------------------------------------------------
# Loads the original dataset before any cleaning
df = pd.read_csv("download3668973154742937579-datacleaned.csv")


# ---------------------------------------------------------
# Step 1: Remove duplicate rows
# ---------------------------------------------------------
# Stops the same data being counted twice
df = df.drop_duplicates()


# ---------------------------------------------------------
# Step 2: Remove unused columns
# ---------------------------------------------------------
# These columns aren’t needed for the analysis
columns_to_drop = [
    'FeatureCode',
    'FeatureType',
    'Measurement',
    'Units'
]

df_cleaned = df.drop(columns=columns_to_drop)


# ---------------------------------------------------------
# Step 3: Rename columns
# ---------------------------------------------------------
# Makes column names easier to understand
df_cleaned = df_cleaned.rename(columns={
    'FeatureName': 'Location',
    'DateCode': 'YearRange',
    'Value': 'CrimeCount',
    'Crime or Offence': 'CrimeType'
})


# ---------------------------------------------------------
# Step 4: Extract the year
# ---------------------------------------------------------
# YearRange looks like "2018/2019"
# Only the first year is needed
df_cleaned['Year'] = (
    df_cleaned['YearRange']
    .str.split('/')
    .str[0]
    .astype(int)
)

df_final = df_cleaned.drop(columns=['YearRange'])


# ---------------------------------------------------------
# Step 5: Filter the dataset
# ---------------------------------------------------------

# A) Removes overall summary rows like "All crimes"
df_filtered = df_final[
    ~df_final['CrimeType'].str.startswith('All ', na=False)
]

# B) Removes Scotland-wide totals
df_filtered = df_filtered[
    df_filtered['Location'] != 'Scotland'
]

# C) Removes crime groups not used in this project
types_to_exclude = (
    'Offences: Group 6',
    'Offences: Group 7',
    'Offences: Group 8',
    'Crimes: Coronavirus'
)

df_filtered = df_filtered[
    ~df_filtered['CrimeType'].str.startswith(types_to_exclude, na=False)
]

# D) Removes rows with zero crimes
df_filtered = df_filtered[
    df_filtered['CrimeCount'] > 0
]


# ---------------------------------------------------------
# Step 6: Clean up crime type names
# ---------------------------------------------------------
# Keeps only the readable part of the crime name
df_filtered['CrimeType'] = (
    df_filtered['CrimeType']
    .str.split(': ')
    .str[-1]
)

df_final = df_filtered.copy()


# ---------------------------------------------------------
# Step 7: Create crime risk levels
# ---------------------------------------------------------
# Adds up total crime per location
location_totals = (
    df_final.groupby('Location')['CrimeCount']
    .sum()
    .reset_index()
)

location_totals.rename(
    columns={'CrimeCount': 'TotalCrimePerLocation'},
    inplace=True
)

# Splits locations into Low, Medium, and High risk
location_totals['CrimeRisk'] = pd.qcut(
    location_totals['TotalCrimePerLocation'],
    3,
    labels=['Low', 'Medium', 'High']
)

# Adds the risk label back into the dataset
df_final = df_final.merge(
    location_totals[['Location', 'CrimeRisk']],
    on='Location',
    how='left'
)


# ---------------------------------------------------------
# Step 8: Export cleaned data
# ---------------------------------------------------------
# Saves the cleaned dataset for the dashboard
df_final.to_csv("CrimeInsights_CleanData.csv", index=False)

print(
    f"Data processing complete. "
    f"Exported {len(df_final)} rows to 'CrimeInsights_CleanData.csv'."
)
