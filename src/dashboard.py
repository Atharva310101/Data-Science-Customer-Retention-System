import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import google.generativeai as genai
from pathlib import Path

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Retention & CLV System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CSS (Corporate Stealth Mode) ---
st.markdown("""
    <style>
    /* Global Background - Deep Gunmetal */
    .stApp {
        background-color: #0E1117; 
        color: #E0E0E0;
    }
    
    /* Metric Cards - Minimalist Slate */
    div[data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        padding: 20px;
        border-radius: 4px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.12);
    }
    div[data-testid="stMetricLabel"] {
        color: #8B949E;
        font-size: 14px;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    div[data-testid="stMetricValue"] {
        color: #FFFFFF;
        font-size: 28px;
        font-weight: 600;
    }
    
    /* Headers - Clean Sans-Serif */
    h1, h2, h3 {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        font-weight: 500;
        color: #F0F6FC;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #010409;
        border-right: 1px solid #30363D;
    }
    
    /* Tables */
    div[data-testid="stDataFrame"] {
        border: 1px solid #30363D;
    }
    </style>
    """, unsafe_allow_html=True)

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
SEGMENTATION_PATH = BASE_DIR / "data" / "processed" / "final_customer_segmentation.csv"

# --- SIDEBAR ---
with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Gemini API Key", type="password")
    st.markdown("---")
    st.caption("v2.6.0 Production Build")

# --- MAIN APP ---
st.title("End-to-End Customer Retention & CLV System")

# 1. Load Data
@st.cache_data
def load_data():
    if not SEGMENTATION_PATH.exists(): return None
    df = pd.read_csv(SEGMENTATION_PATH)
    cluster_map = {0: "Hibernating", 1: "Champions", 2: "Outliers", 3: "Freshmen", 4: "Loss Makers"}
    if 'Cluster' in df.columns: df['Persona'] = df['Cluster'].map(cluster_map)
    if 'uplift_score' not in df.columns: df['uplift_score'] = 0
    return df

df = load_data()

if df is None:
    st.error("Data artifacts not found. Please run the training pipeline.")
else:
    # --- COLOR PALETTE (Traffic Light Logic) ---
    status_colors = {
        "Champions": "#2ECC71",      # Emerald Green (Success)
        "Freshmen": "#F1C40F",       # Sunflower Yellow (Opportunity)
        "Hibernating": "#95A5A6",    # Concrete Grey (Inactive)
        "Loss Makers": "#C0392B",    # Dark Red (Warning)
        "Outliers": "#34495E",       # Dark Blue Grey (Neutral)
        "Loyal VIP": "#2ECC71",
        "Potential Loyalist": "#F1C40F",
        "VIP Watchlist": "#E67E22",  # Orange (Caution)
        "VIP in Danger": "#E74C3C",  # Red (Danger)
        "General": "#BDC3C7",
        "Lost Cause": "#7F8C8D"
    }

    # 2. KPI Row
    col1, col2, col3, col4 = st.columns(4)
    
    persuadables = df[df['uplift_score'] > 0.3]
    vips_danger = df[df['Customer_Segment'] == "🚨 VIP in Danger"]
    
    risk_metric = len(vips_danger) if len(vips_danger) > 0 else len(df[df['Customer_Segment'] == "🟡 VIP Watchlist"])
    risk_label = "VIPs in Danger" if len(vips_danger) > 0 else "VIP Watchlist"
    
    col1.metric("Total Customers", f"{len(df):,}")
    col2.metric(risk_label, f"{risk_metric}")
    col3.metric("Persuadable Targets", f"{len(persuadables)}")
    col4.metric("Est. Incremental Revenue", f"£{persuadables['predicted_clv_3m'].sum() * 0.1:,.0f}")

    st.markdown("---")

    # 3. VISUALIZATION GRID
    
    # ROW A: Sunburst | Scatter Matrix | Donut
    # Use a 1:2:1 ratio to give the middle chart prominence
    c1, c2, c3 = st.columns([1, 2, 1])
    
    # --- LEFT: Sunburst ---
    with c1:
        st.subheader("Value Hierarchy")
        sunburst_df = df[df['predicted_clv_3m'] > 0] # Filter positive value
        fig_sun = px.sunburst(
            sunburst_df,
            path=['Persona', 'Customer_Segment'],
            values='predicted_clv_3m',
            color='Persona',
            color_discrete_map=status_colors,
            template="plotly_dark",
            height=400
        )
        fig_sun.update_layout(margin=dict(t=10, l=10, r=10, b=10), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_sun, use_container_width=True)

    # --- MIDDLE: Causal Targeting Matrix (Scatter) ---
    with c2:
        st.subheader("Causal Targeting Matrix")
        plot_df = df.copy()
        # Ensure minimum size for visibility on zoom
        plot_df['Size_Ref'] = plot_df['Monetary'].apply(lambda x: max(x, 5))
        
        fig_scatter = px.scatter(
            plot_df, 
            x="uplift_score", 
            y="predicted_clv_3m", 
            color="Persona",
            size="Size_Ref",
            color_discrete_map=status_colors,
            hover_data=["Customer ID", "Recency"],
            template="plotly_dark",
            height=400
        )
        
        # Add Dotted Green Box for Target Zone
        # We define a rectangle from x=0.3 to x=1.0 (max uplift)
        max_clv = plot_df['predicted_clv_3m'].max() * 1.05 # go slightly above max
        fig_scatter.add_shape(
            type="rect",
            x0=0.3, y0=0, x1=1.0, y1=max_clv,
            line=dict(color="#2ECC71", width=2, dash="dot"),
            fillcolor="rgba(46, 204, 113, 0.05)" # Very subtle green fill
        )
        fig_scatter.add_annotation(x=0.65, y=max_clv, text="TARGET ZONE (High Uplift)", showarrow=False, font=dict(color="#2ECC71"))
        
        fig_scatter.update_layout(
            xaxis_title="Uplift Score (Responsiveness)",
            yaxis_title="Predicted CLV (3 Months)",
            legend=dict(orientation="h", y=-0.2),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=30, b=10)
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
        
    # --- RIGHT: Composition (Donut) ---
    with c3:
        st.subheader("Customer Composition")
        fig_donut = px.pie(
            df, 
            names='Persona', 
            values='Monetary', 
            hole=0.5,
            color='Persona',
            color_discrete_map=status_colors,
            template="plotly_dark",
            height=400
        )
        fig_donut.update_layout(
            showlegend=True, 
            legend=dict(orientation="h", y=-0.2),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
             margin=dict(t=10, l=10, r=10, b=10)
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    # ROW B: Strategy (Bar) + AI
    c_b1, c_b2 = st.columns([1, 1])
    
    with c_b1:
        st.subheader("Marketing Sensitivity Rank")
        uplift_agg = df.groupby('Persona')[['uplift_score']].mean().reset_index().sort_values('uplift_score')
        bar_colors = [status_colors.get(p, "#BDC3C7") for p in uplift_agg['Persona']]

        fig_bar = px.bar(
            uplift_agg, 
            x="uplift_score", 
            y="Persona", 
            orientation='h',
            text_auto='.2f',
            template="plotly_dark",
            height=300
        )
        fig_bar.update_traces(marker_color=bar_colors)
        fig_bar.update_layout(
            xaxis_title="Avg Uplift Score", 
            yaxis_title="",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with c_b2:
        st.subheader("AI Strategy Agent")
        if api_key:
            genai.configure(api_key=api_key)
            if "messages" not in st.session_state: st.session_state.messages = []
            
            prompt = st.chat_input("Ask: 'Draft a re-engagement email for Hibernating users'")
            
            if prompt:
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"): st.write(prompt)
                
                with st.chat_message("assistant"):
                    try:
                        context = f"Context: {len(df)} customers. Top Persona: {uplift_agg.iloc[-1]['Persona']}. User: {prompt}"
                        model = genai.GenerativeModel('gemini-pro')
                        response = model.generate_content(context)
                        st.write(response.text)
                        st.session_state.messages.append({"role": "assistant", "content": response.text})
                    except Exception as e: st.error(f"System Error: {e}")
        else:
            st.info("Enter API Key in Settings to enable AI Strategy.")

    # 4. DATA TABLE
    st.markdown("---")
    
    if len(vips_danger) > 0:
        target = vips_danger
        table_title = "High Priority Risks"
    else:
        target = df[df['Customer_Segment'] == "🟡 VIP Watchlist"]
        table_title = "VIP Watchlist"
        
    st.subheader(table_title)
    
    st.dataframe(
        target[['Customer ID', 'Persona', 'churn_probability', 'predicted_clv_3m', 'Recency']]
        .sort_values('churn_probability', ascending=False)
        .head(10)
        .style.format({"churn_probability": "{:.1%}", "predicted_clv_3m": "£{:.0f}"})
        .background_gradient(cmap="Reds", subset=["churn_probability"]),
        use_container_width=True
    )