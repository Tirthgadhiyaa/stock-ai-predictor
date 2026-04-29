import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import plotly.graph_objects as go
from datetime import datetime, timedelta

# --- PAGE CONFIG ---
st.set_page_config(page_title="Indian Stock Predictor AI", layout="wide")

st.markdown("""
<style>
    .main { background-color: #0e1117; color: white; }
    .stMetric { background-color: #1e2227; padding: 15px; border-radius: 10px; border: 1px solid #30363d; }
</style>
""", unsafe_allow_html=True)

st.title("📈 Indian Stock Market Predictor (LSTM)")
st.markdown("### Predicting Nifty 50, Bank Nifty, and Sensex using Deep Learning")

# --- SIDEBAR ---
ticker_map = {
    "Nifty 50": "^NSEI",
    "Bank Nifty": "^NSEBANK",
    "Sensex": "^BSESN"
}

selected_index = st.sidebar.selectbox("Select Market Index", list(ticker_map.keys()))
ticker = ticker_map[selected_index]

years = st.sidebar.slider("Years of Historical Data", 1, 10, 5)
prediction_days = st.sidebar.slider("Prediction Horizon (Days)", 1, 30, 1)

# --- DATA FETCHING & FEATURE ENGINEERING ---
@st.cache_data
def fetch_data(ticker, years):
    end_date = datetime.now()
    start_date = end_date - timedelta(days=years*365)
    df = yf.download(ticker, start=start_date, end=end_date)
    return df

def add_technical_indicators(df):
    # 1-2. SMA
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_50'] = df['Close'].rolling(window=50).mean()
    
    # 3-4. EMA
    df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()
    
    # 5. RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # 6-8. MACD
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    # 9. ATR
    high_low = df['High'] - df['Low']
    high_close = np.abs(df['High'] - df['Close'].shift())
    low_close = np.abs(df['Low'] - df['Close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = np.max(ranges, axis=1)
    df['ATR'] = true_range.rolling(14).mean()
    
    # 10-11. Bollinger Bands
    df['BB_Mid'] = df['Close'].rolling(window=20).mean()
    df['BB_Std'] = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = df['BB_Mid'] + (df['BB_Std'] * 2)
    df['BB_Lower'] = df['BB_Mid'] - (df['BB_Std'] * 2)
    
    # 12. OBV
    df['OBV'] = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()
    
    # 13. Daily Returns
    df['Returns'] = df['Close'].pct_change()
    
    # 14. Volatility (Rolling Std of Returns)
    df['Volatility'] = df['Returns'].rolling(window=20).std()
    
    # 15. Price Lag
    df['Lag_1'] = df['Close'].shift(1)
    
    return df.dropna()

# --- APP LOGIC ---
df_raw = fetch_data(ticker, years)
df = add_technical_indicators(df_raw.copy())

st.subheader(f"Historical Data: {selected_index}")
st.line_chart(df['Close'])

# --- MODEL TRAINING ---
if st.button("🚀 Train & Predict"):
    with st.spinner("Preparing data and training LSTM model..."):
        # Select Features
        features = ['Close', 'SMA_20', 'SMA_50', 'EMA_20', 'RSI', 'MACD', 'ATR', 'BB_Upper', 'BB_Lower', 'OBV', 'Returns', 'Volatility', 'Lag_1']
        data = df[features].values
        
        # Scale Data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)
        
        # Prepare Sequences
        X, y = [], []
        window_size = 60
        for i in range(window_size, len(scaled_data)):
            X.append(scaled_data[i-window_size:i])
            y.append(scaled_data[i, 0]) # Target is 'Close' price
            
        X, y = np.array(X), np.array(y)
        
        # Split
        train_size = int(len(X) * 0.8)
        X_train, X_test = X[:train_size], X[train_size:]
        y_train, y_test = y[:train_size], y[train_size:]
        
        # LSTM Model Architecture
        model = Sequential([
            LSTM(units=50, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
            Dropout(0.2),
            LSTM(units=50, return_sequences=False),
            Dropout(0.2),
            Dense(units=25),
            Dense(units=1)
        ])
        
        model.compile(optimizer='adam', loss='mean_squared_error')
        model.fit(X_train, y_train, batch_size=32, epochs=10, verbose=0)
        
        # Predictions
        predictions = model.predict(X_test)
        
        # Inverse Transform (Rescale back to original prices)
        # Note: Scaler expects 13 features, we only predicted 1. We'll pad with zeros to inverse.
        dummy = np.zeros((len(predictions), len(features)))
        dummy[:, 0] = predictions.flatten()
        inv_predictions = scaler.inverse_transform(dummy)[:, 0]
        
        dummy_actual = np.zeros((len(y_test), len(features)))
        dummy_actual[:, 0] = y_test
        inv_actual = scaler.inverse_transform(dummy_actual)[:, 0]
        
        # --- PLOTTING ---
        st.subheader("Model Performance (Test Set)")
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=inv_actual, name="Actual Price", line=dict(color='cyan')))
        fig.add_trace(go.Scatter(y=inv_predictions, name="LSTM Prediction", line=dict(color='orange')))
        fig.update_layout(template="plotly_dark", xaxis_title="Days", yaxis_title="Price")
        st.plotly_chart(fig, use_container_width=True)
        
        # Future Prediction
        last_60_days = scaled_data[-60:]
        current_batch = last_60_days.reshape(1, 60, len(features))
        future_pred = model.predict(current_batch)
        
        dummy_future = np.zeros((1, len(features)))
        dummy_future[0, 0] = future_pred[0, 0]
        final_pred = scaler.inverse_transform(dummy_future)[0, 0]
        
        st.success(f"Prediction for Next Trading Day: **₹{final_pred:.2f}**")
        
        # Interview Tip
        st.info("💡 **Interview Tip:** LSTM models are great for capturing long-term dependencies in time-series data. Here we used 13 features including Trend, Momentum, and Volatility indicators to help the model understand the market state better than just using price alone.")

else:
    st.info("Click 'Train & Predict' to see AI in action.")
