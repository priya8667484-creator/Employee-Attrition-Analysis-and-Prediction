import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                              f1_score, roc_auc_score, confusion_matrix, classification_report)
from sklearn.utils.class_weight import compute_class_weight
import joblib
import os
import sys
sys.path.append('/home/claude/employee_attrition')
from preprocess import load_and_preprocess, get_feature_target

os.makedirs('/home/claude/employee_attrition/models', exist_ok=True)

df = load_and_preprocess('/mnt/user-data/uploads/Employee-Attrition.xlsx')
X, y = get_feature_target(df)

# Save feature names
feature_names = X.columns.tolist()
joblib.dump(feature_names, '/home/claude/employee_attrition/models/feature_names.pkl')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)
joblib.dump(scaler, '/home/claude/employee_attrition/models/scaler.pkl')

models = {
    'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(class_weight='balanced', max_depth=6, random_state=42),
    'Random Forest': RandomForestClassifier(class_weight='balanced', n_estimators=200, max_depth=8, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42),
}

results = {}
for name, model in models.items():
    use_scaled = name in ['Logistic Regression']
    Xtr = X_train_sc if use_scaled else X_train
    Xte = X_test_sc if use_scaled else X_test
    
    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:,1]
    
    results[name] = {
        'Accuracy': round(accuracy_score(y_test, y_pred)*100, 2),
        'Precision': round(precision_score(y_test, y_pred)*100, 2),
        'Recall': round(recall_score(y_test, y_pred)*100, 2),
        'F1-Score': round(f1_score(y_test, y_pred)*100, 2),
        'AUC-ROC': round(roc_auc_score(y_test, y_prob)*100, 2),
        'Confusion Matrix': confusion_matrix(y_test, y_pred).tolist()
    }
    
    model_filename = name.lower().replace(' ', '_')
    joblib.dump(model, f'/home/claude/employee_attrition/models/{model_filename}.pkl')
    print(f"{name}: Acc={results[name]['Accuracy']}%, AUC={results[name]['AUC-ROC']}%, F1={results[name]['F1-Score']}%")

joblib.dump(results, '/home/claude/employee_attrition/models/results.pkl')

# Feature importance from best model (Random Forest)
rf = joblib.load('/home/claude/employee_attrition/models/random_forest.pkl')
importances = pd.DataFrame({'Feature': feature_names, 'Importance': rf.feature_importances_})
importances = importances.sort_values('Importance', ascending=False).head(15)
joblib.dump(importances, '/home/claude/employee_attrition/models/feature_importances.pkl')
print("\nTop features:", importances['Feature'].tolist()[:5])
print("Done!")
