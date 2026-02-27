import numpy as np
import pandas as pd
compositeData = pd.read_csv('export_24-02-26.csv')
compositeData.columns = compositeData.columns.str.strip().str.replace('"', '', regex=False)

#compute z-scores for each numeric column and append as new columns with suffix '_z'
num_cols = compositeData.select_dtypes(include=[np.number]).columns
for col in num_cols:
	col_mean = compositeData[col].mean()
	col_std = compositeData[col].std(ddof=0)
	if col_std == 0 or np.isnan(col_std):
		compositeData[col + '_z'] = np.nan
	else:
		compositeData[col + '_z'] = (compositeData[col] - col_mean) / col_std


compositeData.to_csv('export_24-02-26_with_z.csv', index=False)

#create a composite variable using only selected z-score columns
#target metrics: player load, acceleration b2, acceleration b3,
#and deceleration b2, deceleration b3 (case-insensitive, robust matching)
z_cols = [c for c in compositeData.columns if c.endswith('_z')]

def _matches_target(col_name_lower: str) -> bool:
	if 'player' in col_name_lower and 'load' in col_name_lower:
		return True
	if ('accel' in col_name_lower) and ('b2' in col_name_lower or 'b3' in col_name_lower):
		return True
	if ('decel' in col_name_lower) and ('b2' in col_name_lower or 'b3' in col_name_lower):
		return True
	return False

selected_z = [c for c in z_cols if _matches_target(c.lower())]
if selected_z:
	composite_col_name = 'compositeVariable'
	compositeData[composite_col_name] = compositeData[selected_z].mean(axis=1, skipna=True)
	#sort players by the composite variable (descending) and reset the index
	compositeData = compositeData.sort_values(by=composite_col_name, ascending=False).reset_index(drop=True)
	compositeData.to_csv('export_24-02-26_with_z_sorted.csv', index=False)
else:
	print('No matching z-score columns for specified metrics; composite variable not created.')