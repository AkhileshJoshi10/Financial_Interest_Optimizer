import streamlit as st
import pandas as pd
import xgboost as xgb
import json
import pickle
import numpy as np

# Set page configuration
st.set_page_config(
    page_title="Loan Default Prediction Dashboard",
    page_icon="💸",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for premium styling
st.markdown("""
<style>
    /* Global Styles */
    .stApp {
        background-color: #0e1117;
        color: #fafafa;
    }
    h1, h2, h3 {
        color: #00adb5 !important;
        font-family: 'Inter', sans-serif;
    }
    .stButton>button {
        background-color: #00adb5;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #00d2db;
        box-shadow: 0 4px 14px 0 rgba(0, 173, 181, 0.39);
        transform: translateY(-2px);
    }
    .metric-card {
        background-color: #262730;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        text-align: center;
        margin-bottom: 20px;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #00adb5;
    }
    .metric-label {
        font-size: 1rem;
        color: #aeb5bc;
    }
    div[data-testid="stSidebar"] {
        background-color: #262730;
        border-right: 1px solid #41424b;
    }
    /* Input Styling */
    .stTextInput>div>div>input {
        background-color: #1f2029; /* Darker input background */
        color: #ffffff;
        border: 1px solid #41424b;
        border-radius: 6px;
    }
    .stSelectbox>div>div>div {
        background-color: #1f2029;
        color: #ffffff;
        border: 1px solid #41424b;
        border-radius: 6px;
    }
    .stNumberInput>div>div>input {
         background-color: #1f2029;
         color: #ffffff;
         border: 1px solid #41424b;
         border-radius: 6px;
    }
</style>
""", unsafe_allow_html=True)

# Helper functions to load artifacts
@st.cache_resource
def load_model():
    try:
        model = xgb.XGBClassifier()
        model.load_model('xgb_model.json')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_resource
def load_columns():
    try:
        with open('training_columns.pkl', 'rb') as f:
            return pickle.load(f)
    except Exception as e:
        st.error(f"Error loading columns: {e}")
        return []

@st.cache_resource
def load_metrics():
    try:
        with open('model_metrics.json', 'r') as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Error loading metrics: {e}")
        return {}

# Load artifacts
model = load_model()
training_columns = load_columns()
metrics = load_metrics()

# Sidebar Navigation
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2666/2666505.png", width=100)
    st.title("Navigation")
    page = st.radio("Go to", ["Home", "Model Performance", "Prediction Demo"])
    st.markdown("---")
    st.info(" Loan Default Prediction System v1.0")

# --- Home Page ---
if page == "Home":
    st.title("💸 Loan Default Prediction Dashboard")
    st.markdown("""
    Welcome to the **Loan Default Prediction System**. This dashboard provides insights into model performance and allows for real-time risk assessment of loan applicants.
    
    ### Key Features
    - **High Accuracy**: Leveraging XGBoost for precise default prediction.
    - **Real-time Demo**: Instant probability assessment for new loan applications.
    - **Performance Metrics**: Transparent view of model evaluation scores.
    
    ### How to Use
    1. Navigate to **Model Performance** to view accuracy and ROC-AUC scores.
    2. Go to **Prediction Demo** to input applicant details and get a risk assessment.
    """)
    
    st.image("https://images.unsplash.com/photo-1554224155-8d04cb21cd6c?ixlib=rb-4.0.3&auto=format&fit=crop&w=1000&q=80", caption="Financial Risk Assessment", use_column_width=True)

# --- Model Performance Page ---
elif page == "Model Performance":
    st.title("📊 Model Performance")
    
    if metrics:
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{metrics.get('accuracy', 0):.2%}</div>
                <div class="metric-label">Accuracy Score</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{metrics.get('roc_auc', 0):.4f}</div>
                <div class="metric-label">ROC - AUC Score</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.subheader("Classification Report")
        report_df = pd.DataFrame(metrics.get('classification_report', {})).transpose()
        st.dataframe(report_df.style.background_gradient(cmap='viridis', axis=0).format("{:.2f}"))
        
        st.markdown("---")
        st.success("The XGBoost model demonstrates high predictive power, making it suitable for deployment in credit risk assessment workflows.")
    else:
        st.warning("Model metrics not found. Please ensure the model has been trained.")

# --- Prediction Demo Page ---
elif page == "Prediction Demo":
    st.title("⚡ Prediction Demo")
    st.markdown("Enter applicant details below to assess loan default risk.")
    
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("Personal Info")
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
            gender = st.selectbox("Gender", ["Male", "Female"])
            marital_status = st.selectbox("Marital Status", ["Married", "Single", "Divorced", "Widowed"])
            num_dependents = st.number_input("Dependents", min_value=0, max_value=20, value=2)
            education = st.selectbox("Education", ["High School", "Bachelor", "Master", "PhD"])
            
        with col2:
            st.subheader("Financial Info")
            employment_type = st.selectbox("Employment", ["Salaried", "Self-Employed", "Unemployed", "Student"])
            monthly_income = st.number_input("Monthly Income ($)", min_value=0, value=50000, step=1000)
            credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=750)
            debt_to_income = st.number_input("Debt-to-Income Ratio", min_value=0.0, max_value=1.0, value=0.54, step=0.01)
            
        with col3:
            st.subheader("Loan Details")
            loan_amount = st.number_input("Loan Amount ($)", min_value=1000, value=200000, step=1000)
            loan_term = st.number_input("Loan Term (Months)", min_value=12, max_value=360, value=60)
            interest_rate = st.number_input("Interest Rate (%)", min_value=1.0, max_value=30.0, value=15.0, step=0.1)
            num_existing_loans = st.number_input("Existing Loans", min_value=0, value=1)
            late_payments = st.number_input("Late Payments (12m)", min_value=0, value=0)
            prev_default = st.selectbox("Previous Default?", ["No", "Yes"])
            city_tier = st.selectbox("City Tier", ["Tier1", "Tier2", "Tier3"])
            region = st.selectbox("Region", ["North", "South", "East", "West"])
            
        submit_btn = st.form_submit_button("Detailed Risk Assessment")
        
    if submit_btn:
        if model and training_columns:
            # Prepare input data
            input_data = {
                'age': age,
                'gender': gender,
                'marital_status': marital_status,
                'num_dependents': num_dependents,
                'education': education,
                'employment_type': employment_type,
                'monthly_income': monthly_income,
                'credit_score': credit_score,
                'num_existing_loans': num_existing_loans,
                'num_late_payments_12m': late_payments,
                'has_previous_default': 1 if prev_default == "Yes" else 0,
                'debt_to_income_ratio': debt_to_income,
                'loan_term_months': loan_term,
                'city_tier': city_tier,
                'region': region,
                'loan_amount': loan_amount,
                'interest_rate': interest_rate,
                'customer_id': 0 # Dummy ID
            }
            
            # Convert to DataFrame
            df_input = pd.DataFrame([input_data])
            
            # Preprocessing
            # Identify categorical columns that were One-Hot Encoded during training
            # We need to apply get_dummies and then reindex to match training columns
            
            # Ensure consistent encoding
            # Note: In production, use a saved encoder (e.g. sklearn OneHotEncoder)
            # Here we follow the notebook's approach using get_dummies and reindexing
            
            df_encoded = pd.get_dummies(df_input, drop_first=True)
            df_final = df_encoded.reindex(columns=training_columns, fill_value=0)
            
            # Prediction
            # Note: Ensure the order of columns matches the training data by reindexing
            # XGBoost is sensitive to column order if feature names are not used correctly, 
            # but dataframe input usually handles this if names match.
            # Reindexing handles both missing columns (fills 0) and order.
            
            try:
                prob_default = model.predict_proba(df_final.values)[:, 1][0]
                prediction = model.predict(df_final.values)[0]
                
                # Display Results
                st.markdown("---")
                st.subheader("Assessment Result")
                
                col_res1, col_res2 = st.columns(2)
                
                with col_res1:
                    risk_color = "#ff4b4b" if prediction == 1 else "#09ab3b"
                    risk_label = "HIGH RISK (Default)" if prediction == 1 else "LOW RISK (Approved)"
                    
                    st.markdown(f"""
                    <div style="background-color: {risk_color}33; padding: 20px; border-radius: 10px; border: 2px solid {risk_color}; text-align: center;">
                        <h2 style="color: {risk_color} !important; margin: 0;">{risk_label}</h2>
                    </div>
                    """, unsafe_allow_html=True)
                    
                with col_res2:
                    st.metric("Default Probability", f"{prob_default:.2%}")
                    st.progress(float(prob_default), text=f"Risk Score: {int(prob_default*100)}/100")
                
                if prediction == 1:
                    st.error("⚠️ This application is flagged as high risk based on the provided details.")
                else:
                    st.balloons()
                    st.success("✅ This application meets the criteria for approval.")

                # --- Optimization Section ---
                st.markdown("---")
                st.subheader("📈 Interest Rate Optimization")
                st.markdown("Exploring how changing the interest rate affects the default probability for this specific applicant.")

                # Range of interest rates to test
                rates_to_test = np.arange(max(1.0, interest_rate - 5.0), min(30.0, interest_rate + 5.1), 0.25)
                opt_results = []

                # Copy for iteration
                df_opt_base = df_final.copy()

                for r_val in rates_to_test:
                    # Update interest rate in the encoded dataframe
                    # In our encoding, 'interest_rate' is a direct column (numerical)
                    df_opt_base['interest_rate'] = r_val
                    prob = model.predict_proba(df_opt_base.values)[:, 1][0]
                    opt_results.append({'Rate': r_val, 'Probability': prob})

                opt_df = pd.DataFrame(opt_results)

                # Visualize
                import plotly.express as px
                fig = px.line(opt_df, x='Rate', y='Probability', 
                             title='Default Probability vs. Interest Rate',
                             labels={'Rate': 'Interest Rate (%)', 'Probability': 'Default Probability'},
                             markers=True)
                
                # Add a threshold line (e.g., 50%)
                fig.add_hline(y=0.5, line_dash="dash", line_color="red", annotation_text="Risk Threshold (50%)")
                
                # Highlight current rate
                fig.add_vline(x=interest_rate, line_dash="dot", line_color="orange", annotation_text="Selected Rate")

                st.plotly_chart(fig, use_container_width=True)

                # Find "Max Safe Rate"
                safe_threshold = 0.5
                safe_rates = opt_df[opt_df['Probability'] < safe_threshold]
                
                if not safe_rates.empty:
                    max_safe_rate = safe_rates['Rate'].max()
                    st.info(f"💡 **Optimization Insight**: For this applicant, the maximum interest rate that stays below the 50% risk threshold is **{max_safe_rate:.2f}%**.")
                else:
                    st.warning("⚠️ **Alert**: No tested interest rate keeps this applicant's risk below 50%. Consider declining or requesting further documentation.")

            except Exception as e:
                st.error(f"Prediction Error: {e}")
        else:
            st.error("Model or training columns not loaded. Please check if training script was run successfully.")
