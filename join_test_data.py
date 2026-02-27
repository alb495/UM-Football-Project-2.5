import pandas as pd

#Load the combined test summary
combined = pd.read_csv('Combined_Test_Summary.csv', on_bad_lines='skip')

#Strip whitespace AND remove quotes from all column names
combined.columns = combined.columns.str.strip().str.replace('"', '', regex=False)

#Print first few column names
print("Columns:", combined.columns.tolist()[:10])

#Clean column values (remove quotes/spaces from string columns)
for col in combined.columns:
    if combined[col].dtype == 'object':  # string columns
        combined[col] = combined[col].astype(str).str.strip().str.replace('"', '', regex=False)

#Create composite key from NameKey, Date, Time
combined['key'] = combined['NameKey'].astype(str) + '_' + combined['Date'].astype(str) + '_' + combined['Time'].astype(str)

print("\nFirst few rows:")
print(combined[['NameKey', 'Name', 'Date', 'Time', 'key']].head(10))

#Save with the new key column
combined.to_csv('Combined_Test_Summary.csv', index=False)
print(f"\nSaved Combined_Test_Summary.csv with {len(combined)} rows")