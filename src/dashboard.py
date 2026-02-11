import streamlit as st
import pandas as pd
import plotly.express as px
import google.generativeai as genai
from pathlib import Path

# Page Config
st.set_page_config(page_title="Retail VIP Dashboard", layout="wide")

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
SEGMENTATION_PATH = BASE_DIR / "data" / "processed" / "final_customer_segmentation.csv"

# --- SIDEBAR ---
st.sidebar.title("🔧 Configuration")
api_key = st.sidebar.text_input("Google Gemini API Key", type="password")
st.sidebar.info("Get your key at: aistudio.google.com")

# --- MAIN APP ---
st.title("📊 Customer Retention Commander")
st.markdown("Identify at-risk VIPs and ask AI for retention strategies.")

# 1. Load Data
@st.cache_data
def load_data():
    if not SEGMENTATION_PATH.exists():
        return None
    df = pd.read_csv(SEGMENTATION_PATH)
    return df

df = load_data()

if df is None:
    st.error("Data not found! Please run the pipeline (product_segmentation.py) first.")
else:
    # 2. KPI Metrics
    st.divider()
    col1, col2, col3, col4 = st.columns(4)
    
    total_customers = len(df)
    vips_danger = df[df['Customer_Segment'] == "🚨 VIP in Danger"]
    loyal_vips = df[df['Customer_Segment'] == "💎 Loyal VIP"]
    lost_causes = df[df['Customer_Segment'] == "🔻 Lost Cause"]

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("🚨 VIPs in Danger", f"{len(vips_danger)}")
    col3.metric("💎 Loyal VIPs", f"{len(loyal_vips)}")
    col4.metric("🔻 Lost Causes", f"{len(lost_causes)}")

    # 3. The "Action List"
    st.subheader("📋 Action Required: High-Risk VIPs")
    st.markdown("These customers have high future value but are showing signs of churn.")
    
    st.dataframe(
        vips_danger[['Customer ID', 'churn_probability', 'predicted_clv_3m', 'Recency', 'Monetary']]
        .style.format({"churn_probability": "{:.2%}", "predicted_clv_3m": "£{:.2f}", "Monetary": "£{:.2f}"})
    )
    
    # Download Button
    csv = vips_danger.to_csv(index=False).encode('utf-8')
    st.download_button(
        "Download High-Risk List (CSV)",
        csv,
        "vips_in_danger.csv",
        "text/csv",
        key='download-csv'
    )

    # 4. Interactive Visualization
    st.subheader("📈 Risk vs. Value Matrix")
    
    fig = px.scatter(
        df, 
        x="churn_probability", 
        y="predicted_clv_3m", 
        color="Customer_Segment",
        hover_data=["Customer ID", "Recency", "Monetary"],
        log_y=True, # Log scale helps visualize the 'whales' better
        title="Customer Segmentation Matrix (Log Scale)"
    )
    st.plotly_chart(fig, use_container_width=True)

    # 5. AI Chatbot (Gemini)
    st.divider()
    st.subheader("🤖 AI Retention Assistant")
    
    if api_key:
        genai.configure(api_key=api_key)
        
        # Chat Interface
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # User Input
        if prompt := st.chat_input("Ask about strategy (e.g., 'Draft an email for VIPs in Danger')"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Generate Response
            with st.chat_message("assistant"):
                try:
                    # Prepare Context
                    context = f"""
                    You are a Senior Retention Strategist.
                    Current Data Context:
                    - We have {len(vips_danger)} VIP customers at high risk of churning.
                    - Their average CLV is £{vips_danger['predicted_clv_3m'].mean():.2f}.
                    - Their average recency is {vips_danger['Recency'].mean():.0f} days.
                    
                    User Question: {prompt}
                    
                    Provide a specific, actionable business response.
                    """
                    
                    model = genai.GenerativeModel('gemini-2.5-flash-lite')
                    response = model.generate_content(context)
                    st.markdown(response.text)
                    st.session_state.messages.append({"role": "assistant", "content": response.text})
                except Exception as e:
                    st.error(f"Error: {e}")
    else:
        st.warning("⚠️ Please enter your Google API Key in the sidebar to use the AI Chatbot.")