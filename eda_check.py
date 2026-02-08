import pandas as pd
import numpy as np

# Load data
train_path = r'd:\Documents\GitHub\Survival Detection\maritime_train.csv'
test_path = r'd:\Documents\GitHub\Survival Detection\maritime_test.csv'

df_train = pd.read_csv(train_path)
df_test = pd.read_csv(test_path)

print("--- Train Info ---")
print(df_train.info())
print("\n--- Test Info ---")
print(df_test.info())

print("\n--- Missing Values Train ---")
print(df_train.isnull().sum())
print("\n--- Missing Values Test ---")
print(df_test.isnull().sum())

print("\n--- Numerical Description Train ---")
print(df_train.describe())

print("\n--- Categorical Description Train ---")
print(df_train.describe(include=['O']))

# Check specific columns for dirty data hints
print("\n--- TicketCost Noise Check ---")
# Check if TicketCost has negative values or extreme outliers compared to TicketTier
print(df_train[['TicketTier', 'TicketCost']].groupby('TicketTier').describe())

print("\n--- Unique Values in Categorical Columns ---")
for col in ['Gender', 'BoardingPort', 'Title', 'Class']:
    if col in df_train.columns:
        print(f"\n{col}:")
        print(df_train[col].value_counts())

# Check target balance
print("\n--- Target Distribution ---")
print(df_train['Outcome'].value_counts(normalize=True))
