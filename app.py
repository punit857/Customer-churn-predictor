import streamlit as st
import pandas as pd
import pickle
import plotly.graph_objects as go

# --- PAGE CONFIG ---
st.set_page_config(page_title="Churn_Prediction", layout="wide")

# --- LOAD ASSETS ---
@st.cache_resource
def load_assets():
    with open('churn_model.pkl', 'rb') as m:
        model = pickle.load(m)
    with open('scaler.pkl', 'rb') as s:
        scaler = pickle.load(s)
    return model, scaler

model, scaler = load_assets()

# --- LUXURY GLASSMORPHISM CSS ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        background-color: #0e1117;
    }

    .stApp {
        background: radial-gradient(circle at top right, #1e293b, #0f172a);
    }

    /* Glass Card Effect */
    .glass-card {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 16px;
        padding: 25px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        backdrop-filter: blur(10px);
        margin-bottom: 20px;
    }

    .takeaway-card {
        background: rgba(56, 189, 248, 0.05);
        border-left: 4px solid #38bdf8;
        padding: 15px;
        border-radius: 0 10px 10px 0;
        margin-bottom: 10px;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(0, 0, 0, 0.3);
    }

    /* Button Gradient */
    .stButton>button {
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 100%);
        color: white;
        border: none;
        padding: 10px 20px;
        border-radius: 8px;
        font-weight: 600;
        width: 100%;
        transition: 0.3s;
    }

    .stButton>button:hover {
        opacity: 0.9;
        transform: scale(1.02);
    }
    </style>
    """, unsafe_allow_html=True)

# --- MAIN CONTENT ---
st.markdown("<h1 style='text-align: center; color: white;'>CHURN<span style='color: #38bdf8;'>Predictor</span> AI</h1>", unsafe_allow_html=True)

st.write("---")

# Layout: 3 Columns
left_col, mid_col, right_col = st.columns([1.2, 2, 1.2])



# --- SIDEBAR: INPUTS ---
with st.sidebar:
    st.markdown("### Profile Details")
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
    st.divider()
    monthly = st.number_input("Monthly Charges ($)", value=60.0)
    total = st.number_input("Total Charges ($)", value=700.0)
    st.divider()
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    
    predict_btn = st.button("Generate Prediction")

# --- CENTER COLUMN: PREDICTION & GAUGE ---
with mid_col:
    if predict_btn:
        # 1. Feature Mapping
        input_df = pd.DataFrame(0, index=[0], columns=model.get_booster().feature_names)
        input_df['tenure'] = tenure
        input_df['MonthlyCharges'] = monthly
        input_df['TotalCharges'] = total
        input_df[['tenure', 'MonthlyCharges', 'TotalCharges']] = scaler.transform(input_df[['tenure', 'MonthlyCharges', 'TotalCharges']])
        
        if contract == "One year": input_df['Contract_One year'] = 1
        elif contract == "Two year": input_df['Contract_Two year'] = 1
        if internet == "Fiber optic": input_df['InternetService_Fiber optic'] = 1
        elif internet == "No": input_df['InternetService_No'] = 1
        if tech_support == "Yes": input_df['TechSupport_Yes'] = 1

        prob = model.predict_proba(input_df)[0][1]

        # 2. Gauge Plot
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prob * 100,
            number = {'suffix': "%", 'font': {'color': 'white'}},
            gauge = {
                'axis': {'range': [None, 100], 'tickcolor': "white"},
                'bar': {'color': "#38bdf8"},
                'bgcolor': "rgba(0,0,0,0)",
                'steps': [
                    {'range': [0, 30], 'color': 'rgba(34, 197, 94, 0.2)'},
                    {'range': [30, 70], 'color': 'rgba(234, 179, 8, 0.2)'},
                    {'range': [70, 100], 'color': 'rgba(239, 68, 68, 0.2)'}
                ],
            }
        ))
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', height=350, margin=dict(t=0, b=0))
        st.plotly_chart(fig, use_container_width=True)
        
        # Status Label
        if prob > 0.5:
            st.markdown(f"<div style='text-align: center; padding: 10px; background: rgba(239, 68, 68, 0.2); border-radius: 8px; border: 1px solid #ef4444;'><strong>Status:</strong> High Risk Customer</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div style='text-align: center; padding: 10px; background: rgba(34, 197, 94, 0.2); border-radius: 8px; border: 1px solid #22c55e;'><strong>Status:</strong> Healthy Account</div>", unsafe_allow_html=True)
    else:
        st.markdown("<br><br><p style='text-align: center; color: #475569;'>Run the simulation from the sidebar to view results.</p>", unsafe_allow_html=True)

# --- RIGHT COLUMN: STRATEGY ---
with right_col:
    st.markdown("### Strategy")
    if 'prob' in locals():
        if prob > 0.7:
            st.error(" **Immediate Action**\nCustomer is in the 'Danger Zone'. Issue a 20% discount voucher or direct call.")
        elif prob > 0.4:
            st.warning(" **Retention Alert**\nHighlight 1-year contract benefits to lock in the user.")
        else:
            st.success(" **Loyalty Path**\nCustomer is stable. Good candidate for premium service upselling.")
    else:
        st.write("Results will appear here after analysis.")