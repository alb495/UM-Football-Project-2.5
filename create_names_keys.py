import pandas as pd

# Load both datasets
isoDf = pd.read_csv('University_of_Miami__Football-01_22_26-01_23_26-_TS_Isometric_Test.csv', on_bad_lines='skip')
cmjDF = pd.read_csv('University_of_Miami__Football-01_11_25-02_04_26-_Countermovement_Jump.csv', on_bad_lines='skip')

# Strip whitespace AND remove surrounding quotes from column names
isoDf.columns = isoDf.columns.str.strip().str.replace('"', '', regex=False)
cmjDF.columns = cmjDF.columns.str.strip().str.replace('"', '', regex=False)

# Ensure Name column values are cleaned (remove surrounding quotes/spaces) and drop empty names
isoDf['Name'] = isoDf['Name'].astype(str).str.strip().str.replace('"', '', regex=False)
cmjDF['Name'] = cmjDF['Name'].astype(str).str.strip().str.replace('"', '', regex=False)

isoDf = isoDf.replace({'': pd.NA}).dropna(subset=['Name'])
cmjDF = cmjDF.replace({'': pd.NA}).dropna(subset=['Name'])

# Build unique name key table
iso_names = isoDf['Name'].dropna().unique()
cmj_names = cmjDF['Name'].dropna().unique()
all_names = sorted(set(iso_names) | set(cmj_names))

name_key_table = pd.DataFrame({
    'NameKey': range(1, len(all_names) + 1),
    'Name': all_names
})
name_key_table.to_csv('Name_Key_Table.csv', index=False)

# Merge keys into each dataframe
isoDf_with_keys = isoDf.merge(name_key_table, on='Name', how='left')
cmjDF_with_keys = cmjDF.merge(name_key_table, on='Name', how='left')

# Drop rows that failed to match a NameKey
isoDf_with_keys = isoDf_with_keys.dropna(subset=['NameKey'])
cmjDF_with_keys = cmjDF_with_keys.dropna(subset=['NameKey'])

# Add TestType
isoDf_with_keys['TestType'] = 'Isometric'
cmjDF_with_keys['TestType'] = 'CMJ'

# Create a small combined summary (keeps prior behavior)
iso_subset = isoDf_with_keys[['NameKey', 'Name', 'Date', 'Time', 'Position', 'Type']].copy()
iso_subset['TestType'] = 'Isometric'
cmj_subset = cmjDF_with_keys[['NameKey', 'Name', 'Date', 'Time', 'Position', 'Type']].copy()
cmj_subset['TestType'] = 'CMJ'

combined_table = pd.concat([iso_subset, cmj_subset], ignore_index=True)
combined_table = combined_table.sort_values(['NameKey', 'Date']).reset_index(drop=True)
combined_table.to_csv('Combined_Test_Summary_Short.csv', index=False)

# Create a detailed combined table containing all individual test data (union of all columns)
combined_detailed = pd.concat([isoDf_with_keys.assign(Source='Isometric'),
                               cmjDF_with_keys.assign(Source='CMJ')],
                              ignore_index=True, sort=False)

# Ensure NameKey, Name, Date, Time, Position, Type, TestType are first columns
front_cols = ['NameKey', 'Name', 'Date', 'Time', 'Position', 'Type', 'TestType', 'Source']
other_cols = [c for c in combined_detailed.columns if c not in front_cols]
combined_detailed = combined_detailed[front_cols + other_cols]

# Save detailed combined CSV (this is the file now containing individual test rows)
combined_detailed.to_csv('Combined_Test_Summary.csv', index=False)

# Print short summary
print(f"Saved Name_Key_Table.csv ({len(name_key_table)} names)")
print(f"Saved Combined_Test_Summary_Short.csv ({len(combined_table)} rows)")
print(f"Saved Combined_Test_Summary.csv ({len(combined_detailed)} detailed rows)")