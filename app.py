"""
Employee Attrition Analysis & Prediction — Streamlit App
Run: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Employee Attrition Analysis",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.main-header {
    background: linear-gradient(135deg, #2E86AB, #7B2D8B);
    padding: 2rem; border-radius: 12px; color: white;
    text-align: center; margin-bottom: 2rem;
}
.metric-card {
    background: white; padding: 1.2rem; border-radius: 10px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.12); text-align: center;
    border-left: 5px solid #2E86AB;
}
.metric-val { font-size: 2rem; font-weight: bold; color: #2E86AB; }
.metric-label { font-size: 0.9rem; color: #666; margin-top: 4px; }
.risk-high { background: #FFEBEE; border-left: 5px solid #E84855; padding: 1rem; border-radius:8px; }
.risk-low  { background: #E8F5E9; border-left: 5px solid #3BB273; padding: 1rem; border-radius:8px; }
.section-header { font-size: 1.4rem; font-weight: bold; color: #2E86AB; 
                  border-bottom: 2px solid #2E86AB; padding-bottom: 6px; margin-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)

# ── Load Resources ─────────────────────────────────────────────────────────────
DATA_PATH   = '/mnt/user-data/uploads/Employee-Attrition.xlsx'
MODELS_DIR  = os.path.join(os.path.dirname(__file__), 'models')
CHARTS_DIR  = os.path.join(os.path.dirname(__file__), 'charts')

@st.cache_data
def load_data():
    return pd.read_excel(DATA_PATH)

@st.cache_resource
def load_models():
    m = {}
    for name in ['logistic_regression', 'decision_tree', 'random_forest', 'gradient_boosting']:
        path = os.path.join(MODELS_DIR, f'{name}.pkl')
        if os.path.exists(path):
            m[name] = joblib.load(path)
    return m

@st.cache_resource
def load_artifacts():
    arts = {}
    for key in ['scaler', 'feature_names', 'feature_importances', 'results']:
        p = os.path.join(MODELS_DIR, f'{key}.pkl')
        if os.path.exists(p):
            arts[key] = joblib.load(p)
    return arts

@st.cache_data
def preprocess_data(df):
    d = df.copy()
    d.drop(columns=['EmployeeCount','EmployeeNumber','Over18','StandardHours'], inplace=True)
    d['Attrition']  = d['Attrition'].map({'Yes':1,'No':0})
    d['OverTime']   = d['OverTime'].map({'Yes':1,'No':0})
    d['Gender']     = d['Gender'].map({'Male':1,'Female':0})
    cat_cols = ['BusinessTravel','Department','EducationField','JobRole','MaritalStatus']
    d = pd.get_dummies(d, columns=cat_cols, drop_first=True)
    return d

df_raw   = load_data()
models   = load_models()
artifacts = load_artifacts()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/conference-call.png", width=80)
    st.title("Navigation")
    page = st.radio("Go to", [
        "📊 Overview & EDA",
        "🔍 Deep Dive Analysis",
        "🤖 Model Performance",
        "🎯 Predict Attrition",
        "📋 At-Risk Employees"
    ])
    st.markdown("---")
    st.info("📁 Dataset: 1,470 employees | 35 features")
    st.info("🏢 Domain: HR Analytics")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW & EDA
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview & EDA":
    st.markdown("""
    <div class="main-header">
        <h1>👥 Employee Attrition Analysis & Prediction</h1>
        <p style="font-size:1.1rem; opacity:0.9;">HR Analytics Dashboard — Powered by Machine Learning</p>
    </div>""", unsafe_allow_html=True)

    # KPIs
    total   = len(df_raw)
    left    = (df_raw['Attrition']=='Yes').sum()
    stayed  = total - left
    attr_rt = left/total*100
    avg_age = df_raw['Age'].mean()
    avg_inc = df_raw['MonthlyIncome'].mean()

    c1,c2,c3,c4,c5 = st.columns(5)
    for col, val, label, color in [
        (c1, f"{total:,}",      "Total Employees",    "#2E86AB"),
        (c2, f"{left:,}",       "Employees Left",     "#E84855"),
        (c3, f"{stayed:,}",     "Employees Stayed",   "#3BB273"),
        (c4, f"{attr_rt:.1f}%", "Attrition Rate",     "#F4A261"),
        (c5, f"${avg_inc:,.0f}","Avg Monthly Income",  "#7B2D8B"),
    ]:
        col.markdown(f"""
        <div class="metric-card">
            <div class="metric-val" style="color:{color}">{val}</div>
            <div class="metric-label">{label}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts row 1
    col1, col2 = st.columns(2)
    with col1:
        p = os.path.join(CHARTS_DIR, 'attrition_dist.png')
        if os.path.exists(p): st.image(p, use_container_width=True)
    with col2:
        p = os.path.join(CHARTS_DIR, 'dept_attrition.png')
        if os.path.exists(p): st.image(p, use_container_width=True)

    # Charts row 2
    col1, col2 = st.columns(2)
    with col1:
        p = os.path.join(CHARTS_DIR, 'age_dist.png')
        if os.path.exists(p): st.image(p, use_container_width=True)
    with col2:
        p = os.path.join(CHARTS_DIR, 'income_attrition.png')
        if os.path.exists(p): st.image(p, use_container_width=True)

    # Key Insights
    st.markdown("### 💡 Key EDA Insights")
    ins = {
        "📌 High Attrition Rate": "16.1% of employees left — above the 10% industry benchmark.",
        "🏢 Sales Dept Most Affected": "Sales has a 20.6% attrition rate, followed by HR at 19%.",
        "⏰ Overtime is Critical": "Employees working overtime leave at 30.5% vs 10.4% without overtime.",
        "💰 Income Gap": "Employees who left had significantly lower monthly incomes on average.",
        "👤 Single Employees at Risk": "Single employees have a 25.5% attrition rate vs 12.5% for married.",
        "✈️ Frequent Travelers Leave More": "Travel_Frequently group shows 24.9% attrition vs 8% for Non-Travel.",
    }
    c1, c2 = st.columns(2)
    for i, (k, v) in enumerate(ins.items()):
        target = c1 if i % 2 == 0 else c2
        target.info(f"**{k}**: {v}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: DEEP DIVE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Deep Dive Analysis":
    st.markdown('<div class="section-header">🔍 Deep Dive Analysis</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📈 Feature Analysis", "🔥 Heatmaps", "📊 Custom Explorer"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            p = os.path.join(CHARTS_DIR, 'overtime_attrition.png')
            if os.path.exists(p): st.image(p, use_container_width=True)
        with col2:
            p = os.path.join(CHARTS_DIR, 'feature_importance.png')
            if os.path.exists(p): st.image(p, use_container_width=True)

        # Table of attrition by job role
        st.markdown("#### Attrition Rate by Job Role")
        role_df = df_raw.groupby('JobRole')['Attrition'].value_counts(normalize=True).unstack().fillna(0)
        role_df['Attrition Rate (%)'] = (role_df.get('Yes', 0)*100).round(1)
        role_df['Count'] = df_raw.groupby('JobRole').size()
        st.dataframe(role_df[['Count','Attrition Rate (%)']].sort_values('Attrition Rate (%)',ascending=False),
                     use_container_width=True)

    with tab2:
        p = os.path.join(CHARTS_DIR, 'satisfaction_heatmap.png')
        if os.path.exists(p): st.image(p, use_container_width=True)

        st.markdown("#### Correlation Matrix (Numerical Features)")
        df_corr = df_raw.copy()
        df_corr['Attrition_N'] = df_corr['Attrition'].map({'Yes':1,'No':0})
        df_corr['OverTime_N']  = df_corr['OverTime'].map({'Yes':1,'No':0})
        df_corr['Gender_N']    = df_corr['Gender'].map({'Male':1,'Female':0})
        num_cols = ['Age','DailyRate','DistanceFromHome','EnvironmentSatisfaction',
                    'JobInvolvement','JobLevel','JobSatisfaction','MonthlyIncome',
                    'NumCompaniesWorked','OverTime_N','PercentSalaryHike',
                    'StockOptionLevel','TotalWorkingYears','WorkLifeBalance',
                    'YearsAtCompany','YearsInCurrentRole','YearsSinceLastPromotion',
                    'YearsWithCurrManager','Attrition_N']
        corr_mat = df_corr[num_cols].corr()
        fig, ax = plt.subplots(figsize=(14,10), facecolor='#f8f9fa')
        sns.heatmap(corr_mat, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                    ax=ax, linewidths=0.3, annot_kws={'fontsize':7})
        ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with tab3:
        st.markdown("#### Custom Feature Explorer")
        num_features = ['Age','DailyRate','DistanceFromHome','HourlyRate',
                        'JobSatisfaction','MonthlyIncome','NumCompaniesWorked',
                        'PercentSalaryHike','TotalWorkingYears','WorkLifeBalance',
                        'YearsAtCompany','YearsInCurrentRole','YearsSinceLastPromotion']
        col1, col2 = st.columns(2)
        feat_x = col1.selectbox("X-Axis Feature", num_features, index=0)
        feat_y = col2.selectbox("Y-Axis Feature", num_features, index=8)

        fig, ax = plt.subplots(figsize=(8,5), facecolor='#f8f9fa')
        for val, label, col in [('No','Stayed','#3BB273'), ('Yes','Left','#E84855')]:
            subset = df_raw[df_raw['Attrition']==val]
            ax.scatter(subset[feat_x], subset[feat_y], alpha=0.5, s=25, label=label, color=col)
        ax.set_xlabel(feat_x, fontsize=11); ax.set_ylabel(feat_y, fontsize=11)
        ax.set_title(f'{feat_x} vs {feat_y} by Attrition', fontsize=13, fontweight='bold')
        ax.legend(); ax.set_facecolor('#f8f9fa'); fig.patch.set_facecolor('#f8f9fa')
        plt.tight_layout(); st.pyplot(fig); plt.close()

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Performance":
    st.markdown('<div class="section-header">🤖 Model Performance Evaluation</div>', unsafe_allow_html=True)

    results = artifacts.get('results', {})
    if results:
        # Metrics Table
        st.markdown("#### Performance Metrics — All Models")
        metrics_df = pd.DataFrame({
            name: {k: v for k, v in vals.items() if k != 'Confusion Matrix'}
            for name, vals in results.items()
        }).T
        metrics_df.index.name = 'Model'
        # Highlight best
        st.dataframe(metrics_df.style.highlight_max(axis=0, color='#d4edda').format("{:.2f}%"),
                     use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            p = os.path.join(CHARTS_DIR, 'model_comparison.png')
            if os.path.exists(p): st.image(p, use_container_width=True)
        with col2:
            p = os.path.join(CHARTS_DIR, 'roc_curves.png')
            if os.path.exists(p): st.image(p, use_container_width=True)

        st.image(os.path.join(CHARTS_DIR, 'confusion_matrix.png'), width=450)

        st.markdown("#### 🏆 Best Model: Gradient Boosting")
        st.success("""
        **Why Gradient Boosting?**
        - Highest Accuracy (84%) and AUC-ROC (80.8%)
        - Handles class imbalance well with ensemble learning
        - Provides probability estimates for ranking at-risk employees
        - Robust against overfitting with learning rate regularization
        """)

    st.markdown("#### Model Selection Rationale")
    model_info = {
        "Logistic Regression": {"Pro": "Interpretable, fast, good baseline", "Con": "Assumes linearity", "Best for": "Quick insights"},
        "Decision Tree": {"Pro": "Visual, interpretable rules", "Con": "Prone to overfitting", "Best for": "Rule extraction"},
        "Random Forest": {"Pro": "Handles non-linearity, robust", "Con": "Less interpretable", "Best for": "Feature importance"},
        "Gradient Boosting": {"Pro": "Best accuracy & AUC", "Con": "Slower training", "Best for": "Production prediction"},
    }
    cols = st.columns(4)
    for (name, info), col in zip(model_info.items(), cols):
        col.markdown(f"""
        **{name}**
        - ✅ {info['Pro']}
        - ❌ {info['Con']}
        - 🎯 {info['Best for']}
        """)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: PREDICT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯 Predict Attrition":
    st.markdown('<div class="section-header">🎯 Employee Attrition Predictor</div>', unsafe_allow_html=True)
    st.markdown("Fill in the employee details below to predict their attrition risk.")

    feature_names = artifacts.get('feature_names', [])
    scaler        = artifacts.get('scaler')
    gb_model      = models.get('gradient_boosting')

    if not feature_names or gb_model is None:
        st.error("Models not loaded. Please train models first.")
        st.stop()

    with st.form("predict_form"):
        st.markdown("#### 👤 Demographics")
        c1, c2, c3 = st.columns(3)
        age            = c1.slider("Age", 18, 60, 35)
        gender         = c2.selectbox("Gender", ["Male", "Female"])
        marital_status = c3.selectbox("Marital Status", ["Single", "Married", "Divorced"])

        st.markdown("#### 💼 Job Details")
        c1, c2, c3 = st.columns(3)
        department   = c1.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
        job_role     = c2.selectbox("Job Role", ["Sales Executive", "Research Scientist", "Laboratory Technician",
                                                  "Manufacturing Director", "Healthcare Representative",
                                                  "Manager", "Sales Representative", "Research Director", "Human Resources"])
        job_level    = c3.slider("Job Level (1=Entry, 5=Senior)", 1, 5, 2)
        education    = c1.slider("Education (1=Below College, 5=Doctor)", 1, 5, 3)
        edu_field    = c2.selectbox("Education Field", ["Life Sciences", "Other", "Medical", "Marketing",
                                                         "Technical Degree", "Human Resources"])
        business_travel = c3.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])

        st.markdown("#### 💰 Compensation")
        c1, c2, c3 = st.columns(3)
        monthly_income   = c1.slider("Monthly Income ($)", 1000, 20000, 5000, step=500)
        daily_rate       = c2.slider("Daily Rate ($)", 100, 1500, 800)
        hourly_rate      = c3.slider("Hourly Rate ($)", 30, 100, 65)
        monthly_rate     = c1.slider("Monthly Rate ($)", 2000, 27000, 14000, step=500)
        pct_salary_hike  = c2.slider("% Salary Hike", 11, 25, 15)
        stock_option     = c3.slider("Stock Option Level (0–3)", 0, 3, 1)

        st.markdown("#### 📊 Satisfaction & Work")
        c1, c2, c3, c4 = st.columns(4)
        job_satisfaction  = c1.slider("Job Satisfaction (1–4)", 1, 4, 3)
        env_satisfaction  = c2.slider("Env. Satisfaction (1–4)", 1, 4, 3)
        rel_satisfaction  = c3.slider("Relationship Satisfaction (1–4)", 1, 4, 3)
        work_life_balance = c4.slider("Work-Life Balance (1–4)", 1, 4, 3)
        job_involvement   = c1.slider("Job Involvement (1–4)", 1, 4, 3)
        performance_rating = c2.slider("Performance Rating (1–4)", 1, 4, 3)
        overtime          = c3.selectbox("Works Overtime?", ["Yes", "No"])

        st.markdown("#### 🕐 Tenure & Experience")
        c1, c2, c3 = st.columns(3)
        years_at_company      = c1.slider("Years at Company", 0, 40, 5)
        total_working_years   = c2.slider("Total Working Years", 0, 40, 10)
        years_in_role         = c3.slider("Years in Current Role", 0, 18, 3)
        years_since_promotion = c1.slider("Years Since Last Promotion", 0, 15, 1)
        years_with_manager    = c2.slider("Years with Current Manager", 0, 17, 4)
        num_companies         = c3.slider("# Companies Worked", 0, 9, 2)
        training_times        = c1.slider("Training Times Last Year", 0, 6, 3)
        distance_from_home    = c2.slider("Distance from Home (miles)", 1, 29, 9)

        submitted = st.form_submit_button("🔮 Predict Attrition Risk", use_container_width=True)

    if submitted:
        # Build input row
        row = {f: 0 for f in feature_names}
        simple = {
            'Age': age, 'DailyRate': daily_rate, 'DistanceFromHome': distance_from_home,
            'Education': education, 'EnvironmentSatisfaction': env_satisfaction,
            'Gender': 1 if gender=='Male' else 0,
            'HourlyRate': hourly_rate, 'JobInvolvement': job_involvement,
            'JobLevel': job_level, 'JobSatisfaction': job_satisfaction,
            'MonthlyIncome': monthly_income, 'MonthlyRate': monthly_rate,
            'NumCompaniesWorked': num_companies, 'OverTime': 1 if overtime=='Yes' else 0,
            'PercentSalaryHike': pct_salary_hike, 'PerformanceRating': performance_rating,
            'RelationshipSatisfaction': rel_satisfaction, 'StockOptionLevel': stock_option,
            'TotalWorkingYears': total_working_years, 'TrainingTimesLastYear': training_times,
            'WorkLifeBalance': work_life_balance, 'YearsAtCompany': years_at_company,
            'YearsInCurrentRole': years_in_role, 'YearsSinceLastPromotion': years_since_promotion,
            'YearsWithCurrManager': years_with_manager,
        }
        for k, v in simple.items():
            if k in row: row[k] = v

        # One-hot dummies
        bt_map = {'Non-Travel':'BusinessTravel_Travel_Rarely','Travel_Rarely':'BusinessTravel_Travel_Rarely',
                  'Travel_Frequently':'BusinessTravel_Travel_Frequently'}
        dept_map = {'Research & Development':'Department_Research & Development','Sales':'Department_Sales',
                    'Human Resources':'Department_Human Resources'}
        ef_map  = {'Life Sciences':'EducationField_Life Sciences','Marketing':'EducationField_Marketing',
                   'Medical':'EducationField_Medical','Other':'EducationField_Other',
                   'Technical Degree':'EducationField_Technical Degree','Human Resources':'EducationField_Human Resources'}
        role_map = {r: f'JobRole_{r}' for r in ["Research Scientist","Laboratory Technician",
                    "Manufacturing Director","Healthcare Representative","Manager",
                    "Sales Representative","Research Director","Human Resources"]}
        ms_map   = {'Married':'MaritalStatus_Married','Single':'MaritalStatus_Single','Divorced':'MaritalStatus_Divorced'}

        for col_key, val, mapping in [
            (bt_map.get(business_travel), 1, None),
            (dept_map.get(department), 1, None),
            (ef_map.get(edu_field), 1, None),
            (role_map.get(job_role), 1, None),
            (ms_map.get(marital_status), 1, None),
        ]:
            if col_key and col_key in row: row[col_key] = 1

        X_input = pd.DataFrame([row])
        prob = gb_model.predict_proba(X_input)[0][1]
        pred = 1 if prob >= 0.5 else 0

        st.markdown("---")
        if pred == 1:
            st.markdown(f"""
            <div class="risk-high">
                <h2>⚠️ HIGH ATTRITION RISK</h2>
                <h3>Probability of Leaving: <span style="color:#E84855">{prob*100:.1f}%</span></h3>
                <p>This employee is at HIGH risk of leaving. Immediate HR intervention is recommended.</p>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="risk-low">
                <h2>✅ LOW ATTRITION RISK</h2>
                <h3>Probability of Leaving: <span style="color:#3BB273">{prob*100:.1f}%</span></h3>
                <p>This employee is likely to stay. Continue with standard engagement practices.</p>
            </div>""", unsafe_allow_html=True)

        # Gauge chart
        fig, ax = plt.subplots(figsize=(6,3), facecolor='white')
        bar_color = '#E84855' if prob > 0.5 else '#3BB273'
        ax.barh(['Risk'], [prob*100], color=bar_color, height=0.5)
        ax.barh(['Risk'], [100], color='#eee', height=0.5, zorder=0)
        ax.set_xlim(0, 100); ax.set_xlabel('Attrition Probability (%)', fontsize=12)
        ax.set_title(f'Risk Score: {prob*100:.1f}%', fontsize=14, fontweight='bold')
        ax.axvline(50, color='orange', linestyle='--', linewidth=1.5, label='Decision Threshold (50%)')
        ax.legend(loc='lower right', fontsize=9)
        plt.tight_layout(); st.pyplot(fig); plt.close()

        # Recommendations
        st.markdown("#### 💡 Recommended HR Actions")
        recs = []
        if overtime == 'Yes': recs.append("⏰ **Reduce overtime** — high overtime is the strongest predictor of attrition.")
        if job_satisfaction <= 2: recs.append("😊 **Boost job satisfaction** — schedule 1-on-1s, assign meaningful projects.")
        if monthly_income < 5000: recs.append("💰 **Review compensation** — salary below market average increases attrition risk.")
        if years_since_promotion > 3: recs.append("🚀 **Consider promotion or career growth path** — stagnation drives turnover.")
        if work_life_balance <= 2: recs.append("⚖️ **Improve work-life balance** — flexible hours or remote work options.")
        if business_travel == 'Travel_Frequently': recs.append("✈️ **Reduce travel frequency** — frequent travel correlates with attrition.")
        if not recs: recs.append("✅ Employee appears satisfied. Maintain current engagement and recognition.")
        for r in recs: st.markdown(f"- {r}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5: AT-RISK EMPLOYEES
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📋 At-Risk Employees":
    st.markdown('<div class="section-header">📋 At-Risk Employee Ranking</div>', unsafe_allow_html=True)
    st.markdown("Employees ranked by predicted probability of leaving (using Gradient Boosting model).")

    df_proc = preprocess_data(df_raw)
    X_all   = df_proc.drop(columns=['Attrition'])
    y_all   = df_proc['Attrition']

    feature_names = artifacts.get('feature_names', [])
    gb_model      = models.get('gradient_boosting')

    if gb_model is None or not feature_names:
        st.error("Model not loaded."); st.stop()

    # Align columns
    for col in feature_names:
        if col not in X_all.columns: X_all[col] = 0
    X_aligned = X_all[feature_names]

    probs = gb_model.predict_proba(X_aligned)[:, 1]
    risk_df = df_raw[['Age','Gender','Department','JobRole','MaritalStatus',
                       'MonthlyIncome','JobSatisfaction','OverTime','YearsAtCompany']].copy()
    risk_df['Attrition_Actual']  = df_raw['Attrition']
    risk_df['Attrition_Prob (%)'] = (probs * 100).round(1)
    risk_df['Risk Level'] = pd.cut(probs*100, bins=[0,30,60,100],
                                    labels=['🟢 Low','🟡 Medium','🔴 High'])
    risk_df = risk_df.sort_values('Attrition_Prob (%)', ascending=False).reset_index(drop=True)
    risk_df.index += 1  # 1-indexed

    # Filters
    col1, col2, col3 = st.columns(3)
    dept_f = col1.multiselect("Department", df_raw['Department'].unique(), default=list(df_raw['Department'].unique()))
    risk_f = col2.multiselect("Risk Level", ['🔴 High','🟡 Medium','🟢 Low'], default=['🔴 High','🟡 Medium'])
    top_n  = col3.slider("Show Top N Employees", 10, 200, 50)

    filtered = risk_df[
        (risk_df['Department'].isin(dept_f)) &
        (risk_df['Risk Level'].isin(risk_f))
    ].head(top_n)

    # Summary cards
    high   = (risk_df['Risk Level']=='🔴 High').sum()
    medium = (risk_df['Risk Level']=='🟡 Medium').sum()
    low    = (risk_df['Risk Level']=='🟢 Low').sum()
    c1, c2, c3 = st.columns(3)
    c1.metric("🔴 High Risk", high, delta=f"{high/len(risk_df)*100:.1f}% of workforce")
    c2.metric("🟡 Medium Risk", medium, delta=f"{medium/len(risk_df)*100:.1f}% of workforce")
    c3.metric("🟢 Low Risk", low, delta=f"{low/len(risk_df)*100:.1f}% of workforce")

    st.dataframe(filtered.style.background_gradient(subset=['Attrition_Prob (%)'], cmap='RdYlGn_r'),
                 use_container_width=True, height=500)

    # Risk distribution by dept
    st.markdown("#### Risk Distribution by Department")
    dept_risk = risk_df.groupby(['Department','Risk Level']).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(9,4), facecolor='#f8f9fa')
    dept_risk.plot(kind='bar', ax=ax, color=['#3BB273','#E84855','#F4A261'], edgecolor='white', width=0.6)
    ax.set_title('Employee Risk Distribution by Department', fontsize=13, fontweight='bold')
    ax.set_xlabel(''); ax.set_ylabel('Count'); ax.set_xticklabels(ax.get_xticklabels(), rotation=15)
    ax.set_facecolor('#f8f9fa'); fig.patch.set_facecolor('#f8f9fa')
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # Download button
    csv = filtered.to_csv(index=True)
    st.download_button("📥 Download At-Risk Employee List (CSV)", csv,
                       "at_risk_employees.csv", "text/csv", use_container_width=True)
