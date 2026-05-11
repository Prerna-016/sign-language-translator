import pandas as pd

# Load collected data
df = pd.read_csv('data/landmarks.csv', header=None)

print("Before cleaning:")
print(df[0].value_counts())

# Keep only 200 samples per letter
df_clean = df.groupby(0).head(200)

# Save cleaned data
df_clean.to_csv('data/landmarks.csv', index=False, header=False)

print("\nAfter cleaning:")
print(df_clean[0].value_counts())

print("\nData cleaned successfully!")