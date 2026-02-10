# import streamlit as st
# import pickle
# import numpy as np

# # Load model
# model = pickle.load(open("model.pkl", "rb"))

# st.set_page_config(page_title="Loan Approval Predictor", layout="centered")

# st.title("🏦 Loan Approval Prediction")
# st.markdown("### Enter applicant details")

# # Inputs
# gender = st.selectbox("Gender", ["Male", "Female"])
# education = st.selectbox("Education", ["Graduate", "Not Graduate"])
# credit = st.selectbox("Credit History", ["Yes", "No"])

# # Encoding (same as training)
# gender = 1 if gender == "Male" else 0
# education = 1 if education == "Graduate" else 0
# credit = 1 if credit == "Yes" else 0

# if st.button("Check Loan Status"):
#     prediction = model.predict([[credit, education, gender]])

#     if prediction[0] == 1:
#         st.success("✅ Loan Approved")
#     else:
#         st.error("❌ Loan Not Approved")



# import streamlit as st
# import pickle
# import numpy as np

# model = pickle.load(open("model.pkl", "rb"))

# st.title("🏦 Loan Approval Prediction")

# no_of_dependents = st.number_input("Number of Dependents", 0, 10, 0)
# education = st.selectbox("Education", ["Graduate", "Not Graduate"])
# self_employed = st.selectbox("Self Employed", ["Yes", "No"])
# income_annum = st.number_input("Annual Income", 0)
# loan_amount = st.number_input("Loan Amount", 0)
# loan_term = st.number_input("Loan Term (months)", 0)
# cibil_score = st.number_input("CIBIL Score", 300, 900, 650)
# residential_assets_value = st.number_input("Residential Assets Value", 0)
# commercial_assets_value = st.number_input("Commercial Assets Value", 0)
# luxury_assets_value = st.number_input("Luxury Assets Value", 0)
# bank_asset_value = st.number_input("Bank Asset Value", 0)

# # Encode categorical (MUST MATCH TRAINING)
# education = 1 if education == "Graduate" else 0
# self_employed = 1 if self_employed == "Yes" else 0

# if st.button("Predict"):
#     features = np.array([[
#         no_of_dependents,
#         education,
#         self_employed,
#         income_annum,
#         loan_amount,
#         loan_term,
#         cibil_score,
#         residential_assets_value,
#         commercial_assets_value,
#         luxury_assets_value,
#         bank_asset_value
#     ]])

#     prediction = model.predict(features)

#     if prediction[0] == 1:
#         st.success("✅ Loan Approved")
#     else:
#         st.error("❌ Loan Rejected")
        
#         st.write(f"Approval Probability: {prob:.2f}")



import streamlit as st
import pickle
import numpy as np

# Load model
model = pickle.load(open("model.pkl", "rb"))

st.set_page_config(page_title="Loan Approval Prediction", page_icon="🏦")

st.title("🏦 Loan Approval Prediction System")

# ---------- Inputs ----------
no_of_dependents = st.number_input("👨‍👩‍👧 Number of Dependents", 0, 10, 0)
education = st.selectbox("🎓 Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("💼 Self Employed", ["Yes", "No"])
income_annum = st.number_input("💰 Annual Income", 0)
loan_amount = st.number_input("🏦 Loan Amount", 0)
loan_term = st.number_input("⏳ Loan Term (months)", 0)
cibil_score = st.number_input("📊 CIBIL Score", 300, 900, 650)
residential_assets_value = st.number_input("🏠 Residential Assets Value", 0)
commercial_assets_value = st.number_input("🏢 Commercial Assets Value", 0)
luxury_assets_value = st.number_input("🚗 Luxury Assets Value", 0)
bank_asset_value = st.number_input("🏦 Bank Asset Value", 0)

# ---------- Encoding (must match training) ----------
education = 1 if education == "Graduate" else 0
self_employed = 1 if self_employed == "Yes" else 0

# ---------- Prediction ----------
if st.button("🔍 Predict Loan Status"):
    features = np.array([[  
        no_of_dependents,
        education,
        self_employed,
        income_annum,
        loan_amount,
        loan_term,
        cibil_score,
        residential_assets_value,
        commercial_assets_value,
        luxury_assets_value,
        bank_asset_value
    ]])

    prediction = model.predict(features)

    # Probability (ONLY if model supports predict_proba)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(features)[0][1]
        st.write(f"📈 Approval Probability: **{prob*100:.2f}%**")

    if prediction[0] == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

# ---------- Footer ----------
st.markdown("---")
st.markdown("**Developed by Arman Sharma | B.Tech CSE | Data Science Project**")