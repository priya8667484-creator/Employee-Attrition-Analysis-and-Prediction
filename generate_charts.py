import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os
import sys
sys.path.append('/home/claude/employee_attrition')
from preprocess import load_and_preprocess, get_feature_target

os.makedirs('/home/claude/employee_attrition/charts', exist_ok=True)
colors = {'primary': '#2E86AB', 'danger': '#E84855', 'success': '#3BB273', 'warning': '#F4A261', 'purple': '#7B2D8B'}
palette = [colors['primary'], colors['danger'], colors['success'], colors['warning'], colors['purple']]

df_raw = pd.read_excel('/mnt/user-data/uploads/Employee-Attrition.xlsx')
df = load_and_preprocess('/mnt/user-data/uploads/Employee-Attrition.xlsx')
X, y = get_feature_target(df)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 1. Attrition Distribution Pie
fig, ax = plt.subplots(figsize=(7,5), facecolor='#f8f9fa')
counts = df_raw['Attrition'].value_counts()
wedges, texts, autotexts = ax.pie(counts, labels=['Stayed','Left'], colors=[colors['success'], colors['danger']],
    autopct='%1.1f%%', startangle=90, textprops={'fontsize':13}, wedgeprops={'edgecolor':'white','linewidth':2})
for at in autotexts: at.set_fontsize(13); at.set_fontweight('bold')
ax.set_title('Employee Attrition Distribution', fontsize=16, fontweight='bold', pad=15)
plt.tight_layout(); plt.savefig('/home/claude/employee_attrition/charts/attrition_dist.png', dpi=150, bbox_inches='tight')
plt.close()

# 2. Attrition by Department
fig, ax = plt.subplots(figsize=(9,5), facecolor='#f8f9fa')
dept_attr = df_raw.groupby('Department')['Attrition'].value_counts(normalize=True).unstack().fillna(0)*100
dept_attr['Yes'].sort_values(ascending=False).plot(kind='bar', ax=ax, color=colors['danger'], edgecolor='white', width=0.6)
ax.set_title('Attrition Rate by Department (%)', fontsize=16, fontweight='bold')
ax.set_xlabel(''); ax.set_ylabel('Attrition Rate (%)', fontsize=12)
ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha='right', fontsize=11)
for p in ax.patches: ax.annotate(f'{p.get_height():.1f}%', (p.get_x()+0.3, p.get_height()+0.3), fontsize=11, fontweight='bold')
ax.set_facecolor('#f8f9fa'); fig.patch.set_facecolor('#f8f9fa')
plt.tight_layout(); plt.savefig('/home/claude/employee_attrition/charts/dept_attrition.png', dpi=150, bbox_inches='tight')
plt.close()

# 3. Age distribution by Attrition
fig, ax = plt.subplots(figsize=(9,5), facecolor='#f8f9fa')
for val, label, col in [(0,'Stayed',colors['success']), (1,'Left',colors['danger'])]:
    subset = df_raw[df_raw['Attrition']==['No','Yes'][val]]['Age']
    ax.hist(subset, bins=15, alpha=0.7, label=label, color=col, edgecolor='white')
ax.set_title('Age Distribution by Attrition Status', fontsize=16, fontweight='bold')
ax.set_xlabel('Age', fontsize=12); ax.set_ylabel('Count', fontsize=12)
ax.legend(fontsize=12); ax.set_facecolor('#f8f9fa'); fig.patch.set_facecolor('#f8f9fa')
plt.tight_layout(); plt.savefig('/home/claude/employee_attrition/charts/age_dist.png', dpi=150, bbox_inches='tight')
plt.close()

# 4. Monthly Income vs Attrition
fig, ax = plt.subplots(figsize=(8,5), facecolor='#f8f9fa')
stayed = df_raw[df_raw['Attrition']=='No']['MonthlyIncome']
left = df_raw[df_raw['Attrition']=='Yes']['MonthlyIncome']
bp = ax.boxplot([stayed, left], labels=['Stayed','Left'], patch_artist=True,
    medianprops={'color':'white','linewidth':2})
bp['boxes'][0].set_facecolor(colors['success']); bp['boxes'][1].set_facecolor(colors['danger'])
ax.set_title('Monthly Income vs Attrition', fontsize=16, fontweight='bold')
ax.set_ylabel('Monthly Income ($)', fontsize=12); ax.set_facecolor('#f8f9fa'); fig.patch.set_facecolor('#f8f9fa')
plt.tight_layout(); plt.savefig('/home/claude/employee_attrition/charts/income_attrition.png', dpi=150, bbox_inches='tight')
plt.close()

# 5. Job Satisfaction Heatmap
fig, ax = plt.subplots(figsize=(9,5), facecolor='#f8f9fa')
job_dept = df_raw.groupby(['Department','JobSatisfaction'])['Attrition'].apply(
    lambda x: (x=='Yes').sum()/len(x)*100).unstack()
sns.heatmap(job_dept, annot=True, fmt='.1f', cmap='RdYlGn_r', ax=ax, linewidths=0.5,
    cbar_kws={'label':'Attrition Rate (%)'})
ax.set_title('Attrition Rate (%) by Dept & Job Satisfaction', fontsize=14, fontweight='bold')
ax.set_xlabel('Job Satisfaction (1=Low, 4=Very High)', fontsize=11)
plt.tight_layout(); plt.savefig('/home/claude/employee_attrition/charts/satisfaction_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()

# 6. Overtime vs Attrition
fig, ax = plt.subplots(figsize=(7,5), facecolor='#f8f9fa')
ot_attr = df_raw.groupby(['OverTime','Attrition']).size().unstack()
ot_attr_pct = ot_attr.div(ot_attr.sum(axis=1), axis=0)*100
ot_attr_pct.plot(kind='bar', ax=ax, color=[colors['success'], colors['danger']], edgecolor='white', width=0.5)
ax.set_title('Attrition Rate by Overtime Status', fontsize=15, fontweight='bold')
ax.set_xlabel('Works Overtime', fontsize=12); ax.set_ylabel('Percentage (%)', fontsize=12)
ax.set_xticklabels(['No','Yes'], rotation=0, fontsize=12)
ax.legend(['Stayed','Left'], fontsize=11)
for p in ax.patches: ax.annotate(f'{p.get_height():.1f}%', (p.get_x()+0.12, p.get_height()+0.5), fontsize=10)
ax.set_facecolor('#f8f9fa'); fig.patch.set_facecolor('#f8f9fa')
plt.tight_layout(); plt.savefig('/home/claude/employee_attrition/charts/overtime_attrition.png', dpi=150, bbox_inches='tight')
plt.close()

# 7. Feature Importance
importances = joblib.load('/home/claude/employee_attrition/models/feature_importances.pkl')
fig, ax = plt.subplots(figsize=(10,6), facecolor='#f8f9fa')
imp_sorted = importances.sort_values('Importance')
colors_bar = [colors['danger'] if i >= len(imp_sorted)-3 else colors['primary'] for i in range(len(imp_sorted))]
bars = ax.barh(imp_sorted['Feature'], imp_sorted['Importance'], color=colors_bar, edgecolor='white')
ax.set_title('Top 15 Feature Importances (Random Forest)', fontsize=15, fontweight='bold')
ax.set_xlabel('Importance Score', fontsize=12)
ax.set_facecolor('#f8f9fa'); fig.patch.set_facecolor('#f8f9fa')
plt.tight_layout(); plt.savefig('/home/claude/employee_attrition/charts/feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()

# 8. Model Comparison Bar Chart
results = joblib.load('/home/claude/employee_attrition/models/results.pkl')
model_names = list(results.keys())
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
fig, axes = plt.subplots(1, len(metrics), figsize=(18,5), facecolor='#f8f9fa')
for i, metric in enumerate(metrics):
    vals = [results[m][metric] for m in model_names]
    short_names = ['LR', 'DT', 'RF', 'GB']
    bars = axes[i].bar(short_names, vals, color=palette[:4], edgecolor='white', width=0.6)
    axes[i].set_title(metric, fontsize=12, fontweight='bold')
    axes[i].set_ylim(0, 100)
    axes[i].set_ylabel('%' if i==0 else '')
    for b in bars: axes[i].annotate(f'{b.get_height():.1f}', (b.get_x()+0.3, b.get_height()+1), fontsize=9, ha='center')
    axes[i].set_facecolor('#f8f9fa')
fig.patch.set_facecolor('#f8f9fa')
fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
plt.tight_layout(); plt.savefig('/home/claude/employee_attrition/charts/model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()

# 9. ROC Curves
fig, ax = plt.subplots(figsize=(8,6), facecolor='#f8f9fa')
scaler = joblib.load('/home/claude/employee_attrition/models/scaler.pkl')
X_test_sc = scaler.transform(X_test)
model_files = {'Logistic Regression': 'logistic_regression', 'Decision Tree':'decision_tree',
               'Random Forest':'random_forest', 'Gradient Boosting':'gradient_boosting'}
for (name, fname), col in zip(model_files.items(), palette):
    m = joblib.load(f'/home/claude/employee_attrition/models/{fname}.pkl')
    Xte = X_test_sc if name=='Logistic Regression' else X_test
    probs = m.predict_proba(Xte)[:,1]
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, label=f'{name} (AUC={roc_auc:.2f})', color=col, lw=2)
ax.plot([0,1],[0,1],'k--', lw=1, label='Random Baseline')
ax.set_title('ROC Curves - All Models', fontsize=15, fontweight='bold')
ax.set_xlabel('False Positive Rate', fontsize=12); ax.set_ylabel('True Positive Rate', fontsize=12)
ax.legend(fontsize=10); ax.set_facecolor('#f8f9fa'); fig.patch.set_facecolor('#f8f9fa')
plt.tight_layout(); plt.savefig('/home/claude/employee_attrition/charts/roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()

# 10. Confusion Matrix for best model (Gradient Boosting)
gb = joblib.load('/home/claude/employee_attrition/models/gradient_boosting.pkl')
y_pred = gb.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6,5), facecolor='#f8f9fa')
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
    xticklabels=['Stayed','Left'], yticklabels=['Stayed','Left'],
    linewidths=1, linecolor='white', cbar=False,
    annot_kws={'fontsize':16,'fontweight':'bold'})
ax.set_title('Confusion Matrix - Gradient Boosting', fontsize=14, fontweight='bold')
ax.set_xlabel('Predicted', fontsize=12); ax.set_ylabel('Actual', fontsize=12)
plt.tight_layout(); plt.savefig('/home/claude/employee_attrition/charts/confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()

print("All charts generated!")
