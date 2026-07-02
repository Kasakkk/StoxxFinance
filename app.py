import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# 1. Page Configuration
st.set_page_config(
    page_title="AlphaQuant Elite Dashboard", 
    layout="wide", 
    page_icon="⚡",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium UI Metric Cards
st.markdown("""
<style>
    .metric-card {
        background-color: #1e293b;
        padding: 20px;
        border-radius: 10px;
        border: 1px solid #334155;
        margin-bottom: 10px;
    }
    .metric-title {
        color: #94a3b8;
        font-size: 14px;
        font-weight: 600;
        text-transform: uppercase;
    }
    .metric-value {
        color: #f8fafc;
        font-size: 28px;
        font-weight: 700;
        margin-top: 5px;
    }
</style>
""", unsafe_allow_html=True)

st.title("⚡ AlphaQuant Elite Dashboard")
st.caption("Predictive Machine Learning Pipeline & Interactive Market Sandbox")
st.markdown("---")

# 2. ⚡ IN-MEMORY CORE TRAINING ENGINE (No .pkl file upload required!)
@st.cache_resource
def get_trained_pipeline():
    # If the files exist locally, just load them
    if os.path.exists('model.pkl') and os.path.exists('scaler.pkl'):
        try:
            return joblib.load('model.pkl'), joblib.load('scaler.pkl')
        except:
            pass # Version mismatch? Fallback to native training below
            
    # If missing or mismatched, train instantly in the cloud memory space
    with st.spinner("🧠 Training machine learning pipeline components directly on server..."):
        df_train = pd.read_csv("stocks.csv")
        df_train.columns = df_train.columns.str.strip().str.lower()
        
        if 'close' not in df_train.columns and 'adj close' in df_train.columns:
            df_train['close'] = df_train['adj close']
            
        # Feature Engineering Pipeline
        df_train['return'] = df_train['close'].pct_change()
        df_train['high_low'] = df_train['high'] - df_train['low']
        df_train['open_close'] = df_train['open'] - df_train['close']
        df_train['vol_change'] = df_train['volume'].pct_change()
        df_train['ma5'] = df_train['close'].rolling(5).mean()
        df_train['ma10'] = df_train['close'].rolling(10).mean()
        df_train['std5'] = df_train['close'].rolling(5).std()
        df_train['std10'] = df_train['close'].rolling(10).std()
        df_train['target'] = (df_train['close'].shift(-1) > df_train['close']).astype(int)
        
        df_train.dropna(inplace=True)
        
        features_list = ['return', 'high_low', 'open_close', 'vol_change', 'ma5', 'ma10', 'std5', 'std10']
        X = df_train[features_list]
        y = df_train['target']
        
        scaler_obj = StandardScaler()
        X_scaled = scaler_obj.fit_transform(X)
        
        model_obj = RandomForestClassifier(n_estimators=100, random_state=42)
        model_obj.fit(X_scaled, y)
        
        # Save them locally on the server for subsequent fast page loads
        joblib.dump(model_obj, "model.pkl")
        joblib.dump(scaler_obj, "scaler.pkl")
        
        return model_obj, scaler_obj

@st.cache_data
def load_stock_data():
    df = pd.read_csv('stocks.csv')
    df.columns = df.columns.str.strip().str.lower()
    df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y')
    return df.sort_values('date').reset_index(drop=True)

# Initialize pipeline and data
model, scaler = get_trained_pipeline()
df_stocks = load_stock_data()

# --- SIDEBAR: DATE SELECTION ---
st.sidebar.header("🎯 Context Engine")
available_dates = df_stocks['date'].dt.strftime('%Y-%m-%d').unique()

selected_date_str = st.sidebar.selectbox(
    "Select Baseline Date Context:", 
    available_dates, 
    index=len(available_dates)-1
)

target_idx = df_stocks[df_stocks['date'] == pd.to_datetime(selected_date_str)].index[0]

if target_idx < 11:
    st.sidebar.warning("Insufficient history on this date context for rolling feature calculations.")
    st.stop()

df_slice = df_stocks.iloc[:target_idx + 1].copy()
current_row = df_slice.iloc[-1]

# --- SIDEBAR: WHAT-IF MARKET SIMULATOR ---
st.sidebar.markdown("---")
st.sidebar.header("🛠️ 'What-If' Parameter Sandbox")

sim_close = st.sidebar.slider("Simulated Close Price ($)", float(current_row['close']*0.8), float(current_row['close']*1.2), float(current_row['close']))
sim_open = st.sidebar.slider("Simulated Open Price ($)", float(current_row['open']*0.8), float(current_row['open']*1.2), float(current_row['open']))
sim_high = st.sidebar.slider("Simulated High Price ($)", float(current_row['high']*0.8), float(current_row['high']*1.2), float(current_row['high']))
sim_low = st.sidebar.slider("Simulated Low Price ($)", float(current_row['low']*0.8), float(current_row['low']*1.2), float(current_row['low']))
sim_vol = st.sidebar.number_input("Simulated Volume", value=int(current_row['volume']), step=100000)

df_slice.loc[df_slice.index[-1], ['open', 'high', 'low', 'close', 'volume']] = [sim_open, sim_high, sim_low, sim_close, sim_vol]

# --- LIVE FEATURE ENGINEERING ---
df_slice['return'] = df_slice['close'].pct_change()
df_slice['high_low'] = df_slice['high'] - df_slice['low']
df_slice['open_close'] = df_slice['open'] - df_slice['close']
df_slice['vol_change'] = df_slice['volume'].pct_change()
df_slice['ma5'] = df_slice['close'].rolling(5).mean()
df_slice['ma10'] = df_slice['close'].rolling(10).mean()
df_slice['std5'] = df_slice['close'].rolling(5).std()
df_slice['std10'] = df_slice['close'].rolling(10).std()

features = ['return', 'high_low', 'open_close', 'vol_change', 'ma5', 'ma10', 'std5', 'std10']
inference_row = df_slice.iloc[-1:][features]

# --- MAIN INTERFACE: ROW 1 (PREDICTIVE ENGINE) ---
st.subheader("🔮 Machine Learning Inference Node")
scaled_inputs = scaler.transform(inference_row)
prediction = model.predict(scaled_inputs)[0]
probabilities = model.predict_proba(scaled_inputs)[0]

col_pred_1, col_pred_2 = st.columns([1, 2])

with col_pred_1:
    if prediction == 1:
        st.markdown(f"""
        <div class="metric-card" style="border-left: 5px solid #22c55e;">
            <div class="metric-title">Next-Day Directional Forecast</div>
            <div class="metric-value" style="color: #22c55e;">📈 BULLISH DIRECTION</div>
            <p style="color: #94a3b8; font-size: 14px; margin-top: 10px;">Model Confidence: {probabilities[1]*100:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="metric-card" style="border-left: 5px solid #ef4444;">
            <div class="metric-title">Next-Day Directional Forecast</div>
            <div class="metric-value" style="color: #ef4444;">📉 BEARISH / FLAT</div>
            <p style="color: #94a3b8; font-size: 14px; margin-top: 10px;">Model Confidence: {probabilities[0]*100:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)

with col_pred_2:
    st.markdown("<br>", unsafe_allow_html=True)
    st.progress(float(probabilities[1]))
    st.caption("🎯 **System Interpretation Spectrum:** Adjusting the sidebar sandbox values recalculates the pipeline inputs seamlessly, allowing real-time scenario simulation.")

# --- MAIN INTERFACE: ROW 2 (KPI STRIPS) ---
st.markdown("<br>", unsafe_allow_html=True)
st.subheader("📊 Quantitative Snapshot")
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

kpi1.markdown(f'<div class="metric-card"><div class="metric-title">Close Price ($)</div><div class="metric-value">${sim_close:,.2f}</div></div>', unsafe_allow_html=True)
kpi2.markdown(f'<div class="metric-card"><div class="metric-title">1-Day Metric Return</div><div class="metric-value">{inference_row["return"].iloc[-1]*100:+.2f}%</div></div>', unsafe_allow_html=True)
kpi3.markdown(f'<div class="metric-card"><div class="metric-title">Intraday High-Low Spread</div><div class="metric-value">${inference_row["high_low"].iloc[-1]:.2f}</div></div>', unsafe_allow_html=True)
kpi4.markdown(f'<div class="metric-card"><div class="metric-title">5-Day Rolling Volatility</div><div class="metric-value">${inference_row["std5"].iloc[-1]:.2f}</div></div>', unsafe_allow_html=True)

# --- MAIN INTERFACE: ROW 3 (INTERACTIVE CHART) ---
st.markdown("<br>", unsafe_allow_html=True)
st.subheader("📈 Interactive Candlestick Visualization")

chart_df = df_slice.tail(60)

fig = go.Figure()
fig.add_trace(go.Candlestick(
    x=chart_df['date'],
    open=chart_df['open'], high=chart_df['high'],
    low=chart_df['low'], close=chart_df['close'],
    name="Candlestick Price"
))
fig.add_trace(go.Scatter(x=chart_df['date'], y=chart_df['ma5'], name="MA (5-Day)", line=dict(color='#38bdf8', width=1.5)))
fig.add_trace(go.Scatter(x=chart_df['date'], y=chart_df['ma10'], name="MA (10-Day)", line=dict(color='#fbbf24', width=1.5)))

fig.update_layout(
    template="plotly_dark",
    xaxis_rangeslider_visible=False,
    margin=dict(l=20, r=20, t=20, b=20),
    height=450,
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)'
)

st.plotly_chart(fig, use_container_width=True)
