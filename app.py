import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as gr

# Page styling and initialization
st.set_page_config(
    page_title="AlphaQuant Pro Dashboard", 
    layout="wide", 
    page_icon="⚡",
    initial_sidebar_state="expanded"
)

# Custom CSS for custom metric card styling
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
st.caption("Industrial-grade Predictive Machine Learning Pipeline & Interactive Market Sandbox")
st.markdown("---")

@st.cache_resource
def load_pipeline():
    try:
        return joblib.load('model.pkl'), joblib.load('scaler.pkl')
    except:
        return None, None

@st.cache_data
def load_stock_data():
    df = pd.read_csv('stocks.csv')
    df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y')
    return df.sort_values('date').reset_index(drop=True)

clf, scaler = load_pipeline()
df_stocks = load_stock_data()

if clf is None:
    st.error("⚠️ Pipeline components missing. Run `train.py` first to generate your model artifacts.")
    st.stop()

# --- SIDEBAR: CONTROLS & HISTORICAL BASELINE ---
st.sidebar.header("🎯 Context Engine")
available_dates = df_stocks['date'].dt.strftime('%Y-%m-%d').unique()

# Smart default setting to the latest historical entry
selected_date_str = st.sidebar.selectbox(
    "Select Baseline Date Context:", 
    available_dates, 
    index=len(available_dates)-1
)

target_idx = df_stocks[df_stocks['date'] == pd.to_datetime(selected_date_str)].index[0]

if target_idx < 15:
    st.sidebar.warning("Insufficient history on this date context for RSI initialization.")
    st.stop()

# Extract a dataframe slice up to the chosen date
df_slice = df_stocks.iloc[:target_idx + 1].copy()
current_row = df_slice.iloc[-1]

# --- SIDEBAR: WHAT-IF MARKET SIMULATOR ---
st.sidebar.markdown("---")
st.sidebar.header("🛠️ 'What-If' Parameter Simulator")
st.sidebar.caption("Override the baseline market figures to evaluate stress test scenarios in real time:")

# Prefill input sliders with the actual historical data of that day
sim_close = st.sidebar.slider("Simulated Close Price ($)", float(current_row['close']*0.8), float(current_row['close']*1.2), float(current_row['close']))
sim_open = st.sidebar.slider("Simulated Open Price ($)", float(current_row['open']*0.8), float(current_row['open']*1.2), float(current_row['open']))
sim_high = st.sidebar.slider("Simulated High Price ($)", float(current_row['high']*0.8), float(current_row['high']*1.2), float(current_row['high']))
sim_low = st.sidebar.slider("Simulated Low Price ($)", float(current_row['low']*0.8), float(current_row['low']*1.2), float(current_row['low']))
sim_vol = st.sidebar.number_input("Simulated Volume", value=int(current_row['volume']), step=100000)

# Inject simulated inputs into our feature engineering sequence
df_slice.loc[df_slice.index[-1], ['open', 'high', 'low', 'close', 'volume']] = [sim_open, sim_high, sim_low, sim_close, sim_vol]

# --- LIVE FEATURE ENGINEERING PIPELINE ---
df_slice['hl_ratio'] = df_slice['high'] / (df_slice['low'] + 1e-8)
df_slice['co_ratio'] = df_slice['close'] / (df_slice['open'] + 1e-8)
df_slice['return_1d'] = df_slice['close'].pct_change(1)
df_slice['return_3d'] = df_slice['close'].pct_change(3)

df_slice['ma_5'] = df_slice['close'].rolling(5).mean()
df_slice['ma_10'] = df_slice['close'].rolling(10).mean()
df_slice['close_to_ma5'] = df_slice['close'] / (df_slice['ma_5'] + 1e-8)
df_slice['close_to_ma10'] = df_slice['close'] / (df_slice['ma_10'] + 1e-8)
df_slice['std_5'] = df_slice['close'].rolling(5).std() / (df_slice['ma_5'] + 1e-8)

df_slice['volume_ma5'] = df_slice['volume'].rolling(5).mean()
df_slice['volume_ratio'] = df_slice['volume'] / (df_slice['volume_ma5'] + 1e-8)

delta = df_slice['close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
df_slice['rsi_14'] = 100 - (100 / (1 + (gain / (loss + 1e-8))))

features = ['hl_ratio', 'co_ratio', 'return_1d', 'return_3d', 'close_to_ma5', 'close_to_ma10', 'std_5', 'volume_ratio', 'rsi_14']
inference_row = df_slice.iloc[-1:][features]

# --- MAIN INTERFACE: ROW 1 (PREDICTIVE ENGINE) ---
st.subheader("🔮 Machine Learning Inference Node")
scaled_inputs = scaler.transform(inference_row)
prediction = clf.predict(scaled_inputs)[0]
probabilities = clf.predict_proba(scaled_inputs)[0]

col_pred_1, col_pred_2 = st.columns([1, 2])

with col_pred_1:
    if prediction == 1:
        st.markdown(f"""
        <div class="metric-card" style="border-left: 5px solid #22c55e;">
            <div class="metric-title">Next-Day Directional Forecast</div>
            <div class="metric-value" style="color: #22c55e;">📈 BULLISH SIGNAL</div>
            <p style="color: #94a3b8; font-size: 14px; margin-top: 10px;">Model Confidence: {probabilities[1]*100:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="metric-card" style="border-left: 5px solid #ef4444;">
            <div class="metric-title">Next-Day Directional Forecast</div>
            <div class="metric-value" style="color: #ef4444;">📉 BEARISH/FLAT</div>
            <p style="color: #94a3b8; font-size: 14px; margin-top: 10px;">Model Confidence: {probabilities[0]*100:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)

with col_pred_2:
    st.markdown("<br>", unsafe_allow_html=True)
    st.progress(float(probabilities[1]))
    st.caption("🎯 **System Interpretation Spectrum:** Shifting sliders or changing the target baseline date recalibrates features instantaneously. Play with the sidebar to see exactly what threshold forces the model to shift gears.")

# --- MAIN INTERFACE: ROW 2 (KPI STRIPS) ---
st.markdown("<br>", unsafe_allow_html=True)
st.subheader("📊 Dynamic Quantitative Analytics")
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

rsi_val = df_slice['rsi_14'].iloc[-1]
rsi_status = "⚡ Overbought" if rsi_val >= 70 else "📉 Oversold" if rsi_val <= 30 else "Neutral"

kpi1.markdown(f'<div class="metric-card"><div class="metric-title">Simulated Close</div><div class="metric-value">${sim_close:,.2f}</div></div>', unsafe_allow_html=True)
kpi2.markdown(f'<div class="metric-card"><div class="metric-title">RSI (14-Period)</div><div class="metric-value">{rsi_val:.1f} <span style="font-size:14px; color:#94a3b8;">({rsi_status})</span></div></div>', unsafe_allow_html=True)
kpi3.markdown(f'<div class="metric-card"><div class="metric-title">Daily Volatility Span</div><div class="metric-value">{((sim_high/sim_low)-1)*100:.2f}%</div></div>', unsafe_allow_html=True)
kpi4.markdown(f'<div class="metric-card"><div class="metric-title">Volume Velocity (Ratio)</div><div class="metric-value">{df_slice["volume_ratio"].iloc[-1]:.2f}x</div></div>', unsafe_allow_html=True)

# --- MAIN INTERFACE: ROW 3 (INTERACTIVE GRAPHICS) ---
st.markdown("<br>", unsafe_allow_html=True)
st.subheader("📈 Technical Chart Matrix")

# Show trailing 60 trading days for pristine visual clarity
chart_df = df_slice.tail(60)

fig = gr.Figure()
# Add Candlestick Layer
fig.add_trace(gr.Candlestick(
    x=chart_df['date'],
    open=chart_df['open'], high=chart_df['high'],
    low=chart_df['low'], close=chart_df['close'],
    name="Market Price"
))
# Add 5-Day Fast MA Tracking Vector
fig.add_trace(gr.Scatter(x=chart_df['date'], y=chart_df['ma_5'], name="Fast MA (5D)", line=dict(color='#38bdf8', width=1.5)))
# Add 10-Day Slow MA Tracking Vector
fig.add_trace(gr.Scatter(x=chart_df['date'], y=chart_df['ma_10'], name="Slow MA (10D)", line=dict(color='#fbbf24', width=1.5)))

fig.update_layout(
    template="plotly_dark",
    xaxis_rangeslider_visible=False,
    margin=dict(l=20, r=20, t=20, b=20),
    height=450,
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)'
)

st.plotly_chart(fig, use_container_width=True)