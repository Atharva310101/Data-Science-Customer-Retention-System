import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import google.generativeai as genai
from pathlib import Path
import warnings

# --- 1. SUPPRESS WARNINGS ---
# Suppress the "google.generativeai" deprecation warning and others
warnings.filterwarnings('ignore')
import os
os.environ["GRPC_VERBOSITY"] = "ERROR" # Suppress GRPC logs

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Retention & CLV System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .stApp { background-color: #0E1117; color: #E0E0E0; }
    div[data-testid="stMetric"] { background-color: #161B22; border: 1px solid #30363D; padding: 20px; border-radius: 4px; }
    div[data-testid="stMetricValue"] { color: #FFFFFF; font-size: 28px; font-weight: 600; }
    h1, h2, h3 { font-family: 'Inter', sans-serif; color: #F0F6FC; }
    section[data-testid="stSidebar"] { background-color: #010409; border-right: 1px solid #30363D; }
    </style>
    """, unsafe_allow_html=True)

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
SCALED_PATH = BASE_DIR / "data" / "processed" / "final_customer_segmentation_scaled.csv"
DEFAULT_PATH = BASE_DIR / "data" / "processed" / "final_customer_segmentation.csv"
SEGMENTATION_PATH = SCALED_PATH if SCALED_PATH.exists() else DEFAULT_PATH
RULES_PATH = BASE_DIR / "data" / "processed" / "product_association_rules.csv"

# --- SIDEBAR ---
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Gemini API Key", type="password")
    st.caption("v2.8.1 Production Build")

# --- MAIN APP ---
st.title("End-to-End Customer Retention & CLV System")

# 1. Load Data
@st.cache_data
def load_data():
    if not SEGMENTATION_PATH.exists(): return None
    df = pd.read_csv(SEGMENTATION_PATH)
    cluster_map = {0: "Dormant", 1: "Top Performers", 2: "Anomalies", 3: "Recent Activations", 4: "Negative Value"}
    if 'Cluster' in df.columns: df['Persona'] = df['Cluster'].map(cluster_map)
    if 'uplift_score' not in df.columns: df['uplift_score'] = 0
    return df

@st.cache_data
def load_rules():
    if not RULES_PATH.exists(): return None
    return pd.read_csv(RULES_PATH)

df = load_data()
rules_df = load_rules()

if df is None:
    st.error("Data artifacts not found. Please run the training pipeline.")
else:
    # Colors
    status_colors = {
        "Top Performers": "#2ECC71", "Recent Activations": "#F1C40F", "Dormant": "#95A5A6", 
        "Negative Value": "#C0392B", "Anomalies": "#34495E"
    }

    # 2. KPI Row
    col1, col2, col3, col4 = st.columns(4)
    persuadables = df[df['uplift_score'] > 0.3]
    vips_danger = df[df['Customer_Segment'] == "🚨 VIP in Danger"]
    risk_label = "VIPs in Danger" if len(vips_danger) > 0 else "VIP Watchlist"
    
    col1.metric("Total Customers", f"{len(df):,}")
    col2.metric(risk_label, f"{len(vips_danger)}")
    col3.metric("Persuadable Targets", f"{len(persuadables)}")
    col4.metric("Est. Incremental Revenue", f"${persuadables['predicted_clv_3m'].sum() * 0.1:,.0f}")

    st.markdown("---")

    # 3. VISUALIZATION GRID
    c1, c2, c3 = st.columns([1, 2, 1])
    
    with c1:
        st.subheader("Value Hierarchy")
        sunburst_df = df[df['predicted_clv_3m'] > 0]
        if not sunburst_df.empty:
            fig_sun = px.sunburst(sunburst_df, path=['Persona', 'Customer_Segment'], values='predicted_clv_3m', color='Persona', color_discrete_map=status_colors, template="plotly_dark", height=400)
            # FIX: width="stretch" replaces use_container_width=True
            st.plotly_chart(fig_sun, width="stretch")

    with c2:
        st.subheader("Causal Targeting Matrix")
        plot_df = df.copy()
        
        # --- CRITICAL FIX FOR CRASH ---
        # 1. Fill NaNs
        plot_df['Monetary'] = plot_df['Monetary'].fillna(0)
        # 2. Clip negatives to 0 before log
        plot_df['Size_Ref'] = np.log1p(plot_df['Monetary'].clip(lower=0)) * 4
        # 3. Handle any new NaNs and enforce min size
        plot_df['Size_Ref'] = plot_df['Size_Ref'].fillna(5).clip(lower=5)
        
        fig_scatter = px.scatter(plot_df, x="uplift_score", y="predicted_clv_3m", color="Persona", size="Size_Ref", color_discrete_map=status_colors, hover_data=["Customer ID", "Recency"], template="plotly_dark", height=400, opacity=0.7)
        
        max_clv = plot_df['predicted_clv_3m'].max()
        # Fallback if max_clv is NaN
        if pd.isna(max_clv): max_clv = 1000
            
        fig_scatter.add_shape(type="rect", x0=0.3, y0=0, x1=1.0, y1=max_clv * 1.05, line=dict(color="#2ECC71", width=2, dash="dot"), fillcolor="rgba(46, 204, 113, 0.1)")
        fig_scatter.add_annotation(x=0.65, y=max_clv, text="TARGET ZONE", showarrow=False, font=dict(color="#2ECC71"))
        fig_scatter.update_layout(xaxis_title="Uplift Score", yaxis_title="Predicted CLV", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        
        # FIX: width="stretch" replaces use_container_width=True
        st.plotly_chart(fig_scatter, width="stretch")

    with c3:
        st.subheader("Customer Composition")
        pie_df = df.copy()
        pie_df['Monetary_Abs'] = pie_df['Monetary'].abs()
        fig_donut = px.pie(pie_df, names='Persona', values='Monetary_Abs', hole=0.5, color='Persona', color_discrete_map=status_colors, template="plotly_dark", height=400)
        fig_donut.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.2), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        # FIX: width="stretch" replaces use_container_width=True
        st.plotly_chart(fig_donut, width="stretch")

    # --- ROW B: STRATEGY & RECOMMENDATIONS ---
    c_b1, c_b2 = st.columns([1, 1])
    
    with c_b1:
        st.subheader("Marketing Sensitivity")
        uplift_agg = df.groupby('Persona')[['uplift_score']].mean().reset_index().sort_values('uplift_score')
        bar_colors = [status_colors.get(p, "#BDC3C7") for p in uplift_agg['Persona']]
        fig_bar = px.bar(uplift_agg, x="uplift_score", y="Persona", orientation='h', text_auto='.2f', template="plotly_dark", height=300)
        fig_bar.update_traces(marker_color=bar_colors)
        fig_bar.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        # FIX: width="stretch" replaces use_container_width=True
        st.plotly_chart(fig_bar, width="stretch")

    # --- NEW: INTEGRATED PRODUCT RULES + AI ---
    with c_b2:
        st.subheader("AI Strategy & Product Rules")
        
        # 1. SHOW TOP ASSOCIATION RULE
        top_product_context = ""
        if rules_df is not None and not rules_df.empty:
            top_rule = rules_df.iloc[0]
            
            # SIMPLIFIED: No more 'eval()'. Just read the string.
            ant = top_rule['antecedents']
            con = top_rule['consequents']
            
            st.info(f"💡 **Cross-Sell Insight:** Customers who buy **{ant}** are **{top_rule['confidence']:.0%} likely** to buy **{con}**.")
            
            with st.expander("View Top Product Associations"):
                # Clean Table Display
                display_rules = rules_df[['antecedents', 'consequents', 'confidence', 'lift']].head(5)
                # Format percentages for display
                display_rules['confidence'] = display_rules['confidence'].map('{:.1%}'.format)
                display_rules['lift'] = display_rules['lift'].map('{:.2f}'.format)
                
                st.dataframe(display_rules, width="stretch")
            
            top_product_context = f"Cross-Sell Insight: Users buying {ant} are highly likely to buy {con}."
        else:
            st.warning("No Product Association Rules found. Run product_recommender.py first.")

        # 2. AI CHAT INTERFACE
        if api_key:
            genai.configure(api_key=api_key)
            if "messages" not in st.session_state: st.session_state.messages = []
            
            prompt = st.chat_input("Ask: 'Draft a cross-sell email for Top Performers'")
            
            if prompt:
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"): st.write(prompt)
                
                with st.chat_message("assistant"):
                    try:
                        context = f"""
                        Role: Lead Data Scientist.
                        Customer Data: {len(df)} users. 
                        Top Persona: {uplift_agg.iloc[-1]['Persona']}.
                        {top_product_context}
                        User Query: {prompt}
                        """
                        model = genai.GenerativeModel('gemini-2.5-flash-lite')
                        response = model.generate_content(context)
                        st.write(response.text)
                        st.session_state.messages.append({"role": "assistant", "content": response.text})
                    except Exception as e: st.error(f"System Error: {e}")
        else:
            st.info("Enter Google API Key in Sidebar to enable AI Agent.")

    st.markdown("---")
    if len(vips_danger) > 0:
        target = vips_danger
        table_title = "High Priority Risks"
    else:
        target = df[df['Customer_Segment'] == "🟡 VIP Watchlist"]
        table_title = "VIP Watchlist"
    
    st.subheader(table_title)
    # FIX: width="stretch" replaces use_container_width=True
    st.dataframe(target[['Customer ID', 'Persona', 'churn_probability', 'predicted_clv_3m']].head(10).style.background_gradient(cmap="Reds", subset=["churn_probability"]), width="stretch")