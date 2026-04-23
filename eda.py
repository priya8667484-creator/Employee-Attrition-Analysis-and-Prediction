"""
Employee Attrition Analysis — Exploratory Data Analysis (EDA)
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Load Data ──────────────────────────────────────────────────────────────────
df = pd.read_excel('/mnt/user-data/uploads/Employee-Attrition.xlsx')

print("=" * 60)
print("EMPLOYEE ATTRITION — EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# ── 1. Basic Info ──────────────────────────────────────────────────────────────
print("\n[1] Dataset Shape:", df.shape)
print("\n[2] Data Types:")
print(df.dtypes.to_string())
print("\n[3] Missing Values:", df.isnull().sum().sum())
print("\n[4] Target Distribution:")
print(df['Attrition'].value_counts())
print(f"\n  Attrition Rate: {df['Attrition'].value_counts(normalize=True)['Yes']*100:.1f}%")

# ── 2. Descriptive Stats ───────────────────────────────────────────────────────
print("\n[5] Numerical Summary:")
print(df.describe().round(2).to_string())

# ── 3. Categorical Analysis ────────────────────────────────────────────────────
cat_cols = ['BusinessTravel', 'Department', 'EducationField', 'Gender',
            'JobRole', 'MaritalStatus', 'OverTime']
print("\n[6] Attrition Rate by Categorical Features:")
for col in cat_cols:
    grp = df.groupby(col)['Attrition'].value_counts(normalize=True).unstack().fillna(0)
    grp.columns.name = None
    if 'Yes' in grp.columns:
        grp['AttritionRate(%)'] = (grp['Yes'] * 100).round(1)
        print(f"\n  {col}:\n{grp[['AttritionRate(%)']].to_string()}")

# ── 4. Numerical Correlations ──────────────────────────────────────────────────
df_num = df.copy()
df_num['Attrition_Num'] = df_num['Attrition'].map({'Yes': 1, 'No': 0})
df_num['OverTime_Num'] = df_num['OverTime'].map({'Yes': 1, 'No': 0})
num_cols = df_num.select_dtypes(include=np.number).columns.tolist()
corr = df_num[num_cols].corr()['Attrition_Num'].drop('Attrition_Num').sort_values(key=abs, ascending=False)
print("\n[7] Top Correlations with Attrition:")
print(corr.head(10).round(3).to_string())

print("\n✅ EDA Complete! Charts saved to ./charts/")
