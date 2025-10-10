import os
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

st.set_page_config(page_title="Banking Client Risk Predictor (ML)", layout="wide")
st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-size: 18px !important; }
    .title { text-align:center; font-size: 46px; font-weight: 800; margin-bottom: 10px; }
    .subtle { color: #9aa4b2; font-size: 44px; text-align:center; }
    .risk-label { font-size: 56px; font-weight: 700; margin: 10px 0 8px; }
    .risk-bar { height: 28px; border-radius: 10px; background: linear-gradient(to right, #90EE90, #FFFF99, #FF6347); }
    .kv { padding: 8px 0; font-size: 22px; }
    .kv b { color: #cbd5e1; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='title'>📊 Banking Client Risk Prediction</div>", unsafe_allow_html=True)
st.markdown("<div class='subtle'>Predicts the probability of a client being **high risk for repayment** using a trained ML model.\n</div>", unsafe_allow_html=True)

EXCEL_PATH = "bankingclients.xlsx"  
if not os.path.exists(EXCEL_PATH):
    st.error(" 'bankingclients.xlsx' not found. Place it next to this app.py and rerun.")
    st.stop()

try:
    data = pd.read_excel(EXCEL_PATH, sheet_name=None)
except Exception as e:
    st.error(f" Error loading Excel: {e}")
    st.stop()

clients = data.get("banking-clients")
relationships = data.get("banking-relationships")
genders = data.get("gender")
advisors = data.get("investment-advisiors")  

missing = [name for name, df in {
    'banking-clients': clients,
    'banking-relationships': relationships,
    'gender': genders,
    'investment-advisiors': advisors,
}.items() if df is None]
if missing:
    st.error(f" Missing sheet(s): {', '.join(missing)}")
    st.stop()

rel_map = relationships.set_index("BRId")["Banking Relationship"].to_dict()
gender_map = genders.set_index("GenderId")["Gender"].to_dict()
advisor_map = advisors.set_index("IAId")["Investment Advisor"].to_dict()

clients = clients.copy()
clients["Banking Relationship"] = clients["BRId"].map(rel_map)
clients["Gender"] = clients["GenderId"].map(gender_map)
clients["Investment Advisor"] = clients["IAId"].map(advisor_map)

TARGET_COL = None
for col in ["Defaulted", "Repayment_Default", "Loan_Default", "Is_Delinquent"]:
    if col in clients.columns:
        TARGET_COL = col
        break

if TARGET_COL is None:
    if "Risk Weighting" not in clients.columns:
        st.error(" No target column and no 'Risk Weighting' available to create a proxy.")
        st.stop()
    TARGET_COL = "_HighRisk"
    clients[TARGET_COL] = (clients["Risk Weighting"].astype(float) >= 3).astype(int)


num_features = [
    c for c in [
        "Age", "Estimated Income", "Bank Loans", "Bank Deposits",
        "Checking Accounts", "Saving Accounts", "Foreign Currency Account",
        "Business Lending", "Properties Owned", "Credit Card Balance",
        "Superannuation Savings", "Amount of Credit Cards",
    ] if c in clients.columns
]

cat_features = [
    c for c in [
        "Nationality", "Occupation", "Loyalty Classification", "Fee Structure",
        "Banking Relationship", "Gender", "Investment Advisor",
    ] if c in clients.columns
]

used_cols = num_features + cat_features + ["Client ID", "Name", TARGET_COL]
model_df = clients[used_cols].dropna(subset=num_features)

X = model_df[num_features + cat_features]
y = model_df[TARGET_COL].astype(int)

if X.empty or len(np.unique(y)) < 2:
    st.error(" Not enough labeled data to train a model. Check your Excel file.")
    st.stop()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


preprocess = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
    ]
)


models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "SVM (Linear Kernel)": SVC(kernel="linear", probability=True, random_state=42)
}

results = []
trained_models = {}

for name, clf in models.items():
    pipe = Pipeline(steps=[("prep", preprocess), ("clf", clf)])
    pipe.fit(X_train, y_train)
    
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None
    
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else float("nan")
    
    results.append({"Model": name, "Accuracy": acc, "ROC-AUC": auc})
    trained_models[name] = pipe

results_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)


best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]


with st.sidebar:
    st.markdown("### Model Comparison Results")
    st.dataframe(results_df, use_container_width=True)

    st.markdown(f"✅ Best Model Selected: **{best_model_name}**")


client_ids = model_df["Client ID"].tolist()
st.markdown("""
<div class="subtle" style="margin-top:10px;">
Select a Client ID and click <b>Predict Risk</b>.
</div>
""", unsafe_allow_html=True)

client_id = st.selectbox("🔍 Select or type a Client ID", options=[""] + client_ids, index=0)

predict = st.button("🔎 Predict Risk", use_container_width=True)

def render_kv_block(title, kv_dict):
    st.markdown(f"### {title}")
    c1, c2 = st.columns(2)
    items = list(kv_dict.items())
    split = (len(items) + 1)//2
    for i, (k, v) in enumerate(items):
        col = c1 if i < split else c2
        with col:
            st.markdown(f"<div class='kv'><b>{k}:</b> {v}</div>", unsafe_allow_html=True)

if predict and client_id:
    row = model_df[model_df["Client ID"] == client_id]
    if row.empty:
        st.error("Client not found in modeling data.")
    else:
        x_row = row[num_features + cat_features]
        risk_prob = float(best_model.predict_proba(x_row)[:, 1][0])

        st.markdown(
            f"<div class='risk-label'>Predicted Risk Possibility: {(risk_prob*100):.1f}%</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            f"<div class='risk-bar' style='width:{risk_prob*100:.1f}%;'></div>",
            unsafe_allow_html=True
        )

        info_cols_left = [
            "Client ID", "Name", "Age", "Nationality", "Occupation",
            "Estimated Income", "Superannuation Savings",
            "Amount of Credit Cards", "Credit Card Balance",
        ]
        info_cols_right = [
            "Bank Loans", "Bank Deposits", "Checking Accounts", "Saving Accounts",
            "Foreign Currency Account", "Business Lending", "Properties Owned",
            "Banking Relationship", "Gender", "Investment Advisor", "Loyalty Classification", "Fee Structure"
        ]

        present_left = {k: row.iloc[0].get(k, "-") for k in info_cols_left if k in row.columns}
        present_right = {k: row.iloc[0].get(k, "-") for k in row.columns if k in info_cols_right}

        render_kv_block("🧾 Personal & Financial Info", present_left)
        render_kv_block("🏦 Banking & Advisor Info", present_right)

elif predict:
    st.warning("Please select a Client ID.")

st.markdown("---")
st.caption("Note: The app automatically compares multiple models and selects the one with highest Accuracy for predictions.")
