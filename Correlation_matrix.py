import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

#Load the combined test summary
combined = pd.read_csv('Combined_Test_Summary.csv', on_bad_lines='skip')

#Strip whitespace AND remove quotes from all column names
combined.columns = combined.columns.str.strip().str.replace('"', '', regex=False)

#Clean all string values (remove quotes/spaces)
for col in combined.columns:
    if combined[col].dtype == 'object':
        combined[col] = combined[col].astype(str).str.strip().str.replace('"', '', regex=False)

#Identify numeric columns and convert them
#First, try to convert all columns to numeric (coerce non-numeric)
for col in combined.columns:
    combined[col] = pd.to_numeric(combined[col], errors='coerce')

#Drop non-numeric columns (keep only numeric data for correlation)
numeric_cols = combined.select_dtypes(include=[np.number]).columns.tolist()
combined_numeric = combined[numeric_cols].copy()

#Drop rows where all values are NaN
combined_numeric = combined_numeric.dropna(how='all')

#Drop columns where all values are NaN
combined_numeric = combined_numeric.dropna(axis=1, how='all')

#Fill remaining NaN values with column median (or drop them)
combined_numeric = combined_numeric.fillna(combined_numeric.median())

#Remove any rows with remaining NaN values
combined_numeric = combined_numeric.dropna()

#Create correlation matrix
correlation_matrix = combined_numeric.corr()

#Save correlation matrix
correlation_matrix.to_csv('Correlation_Matrix.csv')

#Save cleaned numeric data
combined_numeric.to_csv('Combined_Test_Summary_Numeric.csv', index=False)

#Print summary
print(f"Numeric columns extracted: {len(numeric_cols)}")
print(f"Rows after cleaning: {len(combined_numeric)}")
print(f"\nCorrelation Matrix shape: {correlation_matrix.shape}")
print(f"\nTop 10 numeric columns:")
print(numeric_cols[:10])
print(f"\nCorrelation Matrix (first 25x25):")
print(correlation_matrix.iloc[:25, :25])
print(f"\nSaved:")
print("  - Correlation_Matrix.csv")
print("  - Combined_Test_Summary_Numeric.csv")

# isualize: remove non-quantitative identifier and select variables with any |r|>threshold
#drop `NameKey`
if 'NameKey' in correlation_matrix.columns:
    correlation_matrix = correlation_matrix.drop(columns=['NameKey'])

#remove any rows/cols that refer to Net Impulse (not useful quantitatively here)
to_drop_netimp = [c for c in correlation_matrix.columns if 'net impulse' in c.lower()]
if to_drop_netimp:
    correlation_matrix = correlation_matrix.drop(columns=to_drop_netimp, errors='ignore')
    correlation_matrix = correlation_matrix.drop(index=to_drop_netimp, errors='ignore')

#select variables that have at least one correlation above threshold
threshold = 0.5
vars_to_keep = correlation_matrix.index[(correlation_matrix.abs() > threshold).any(axis=1)].tolist()
print(f"Variables with |r|>{threshold}: {len(vars_to_keep)}")
if len(vars_to_keep) == 0:
    print(f"No variables have |r|>{threshold}; exiting without plot.")
else:
    corr_plot = correlation_matrix.loc[vars_to_keep, vars_to_keep]

    #drop any rows/cols that are net-impulse leftovers just in case
    corr_plot = corr_plot.loc[~corr_plot.index.str.lower().str.contains('net impulse'), ~corr_plot.columns.str.lower().str.contains('net impulse')]

    #mask out cells with abs(r) < threshold so they display as empty (NaN)
    plot_matrix = corr_plot.where(corr_plot.abs() >= threshold)

    #build annotation DataFrame: format only the shown cells
    annot_vals = plot_matrix.round(2)
    if not annot_vals.empty:
        s = annot_vals.stack().map(lambda x: f"{x:.2f}")
        annot = s.unstack().reindex_like(plot_matrix).fillna("")
    else:
        annot = plot_matrix.copy()
        annot[:] = ""

    #clustering
    from scipy.spatial.distance import squareform
    from scipy.cluster.hierarchy import linkage

    n = corr_plot.shape[0]
    size_per_var = 0.38
    figsize = (min(24, max(6, n * size_per_var)), min(20, max(6, n * size_per_var)))
    annot_font_size = max(6, min(12, int(300 / max(n, 1))))

    if n == 1:
        # single variable: simple heatmap
        plt.figure(figsize=(6, 5))
        sns.heatmap(corr_plot, cmap='coolwarm', center=0, annot=annot, fmt='',
                    linewidths=0.7, linecolor='white', cbar_kws={'label': 'Pearson r'}, annot_kws={'size': annot_font_size})
        plt.title(f'Correlation (single variable)')
        plt.tight_layout()
        plt.savefig('Correlation_Matrix_Heatmap.png', dpi=200, bbox_inches='tight')
        plt.show()
    else:
        # compute clustering using absolute correlations (use full corr_plot values)
        dist_matrix = 1 - corr_plot.abs()
        condensed = squareform(dist_matrix)
        Z = linkage(condensed, method='ward')

        # derive ordering from clustering but don't draw dendrograms
        from scipy.cluster.hierarchy import leaves_list
        order = leaves_list(Z)
        ordered_index = corr_plot.index[order]

        plot_ordered = plot_matrix.loc[ordered_index, ordered_index]
        annot_ordered = annot.loc[ordered_index, ordered_index]

        # condensed figure to improve readability
        figsize = (min(18, max(6, n * 0.28)), min(14, max(6, n * 0.28)))
        plt.figure(figsize=figsize)
        sns.set(style='white')

        ax = sns.heatmap(
            plot_ordered,
            cmap='coolwarm',
            center=0,
            annot=annot_ordered,
            fmt='',
            linewidths=0.6,
            linecolor='white',
            cbar_kws={'label': 'Pearson r'},
            annot_kws={'size': annot_font_size},
            vmax=1.0,
            vmin=-1.0,
            square=True,
        )

        ax.set_title(f'Clustered Correlation Matrix (vars with any |r|>{threshold}; annotated)', fontsize=14, pad=12)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=max(6, int(10 * (14 / max(n, 10)))))
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=max(6, int(10 * (14 / max(n, 10)))))

        plt.tight_layout()
        plt.savefig('Correlation_Matrix_Heatmap.png', dpi=200, bbox_inches='tight')
        plt.show()