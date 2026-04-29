# 📈 Indian Stock Market Predictor (LSTM) - Interview Guide

This project is a high-performance deep learning application designed to predict the closing prices of major Indian market indices: **Nifty 50, Bank Nifty, and Sensex**.

---

## 🧠 Technical Features Explanation (15+ Indicators)
During your interview, you can explain that instead of just feeding the model "Price," you provided it with "Market Context" using these features:

### 1. Trend Indicators (SMA & EMA)
- **SMA (Simple Moving Average):** The average price over a specific period (20 & 50 days). It smoothes out price noise.
- **EMA (Exponential Moving Average):** Similar to SMA but gives more weight to recent prices. It helps the model react faster to recent market shifts.

### 2. Momentum Indicators (RSI & MACD)
- **RSI (Relative Strength Index):** Measures if a stock is "Overbought" (>70) or "Oversold" (<30). It tells the model if a reversal is likely.
- **MACD (Moving Average Convergence Divergence):** Shows the relationship between two EMAs. When the MACD line crosses the Signal line, it's a strong momentum signal.
- **OBV (On-Balance Volume):** Adds volume on "up days" and subtracts on "down days." It confirms if a price move is backed by strong volume.

### 3. Volatility Indicators (ATR & Bollinger Bands)
- **ATR (Average True Range):** Measures how much an asset moves on average. High ATR = High Volatility.
- **Bollinger Bands:** Consist of a middle SMA and two outer bands (Standard Deviations). Prices staying near the upper band suggest a strong uptrend.

### 4. Statistical Features
- **Daily Returns:** The percentage change from the previous day.
- **Rolling Volatility:** The standard deviation of returns over 20 days. It helps the LSTM understand the "riskiness" of the current period.
- **Price Lags:** We provide the model with the closing price of the previous day (Lag_1) so it has a direct reference point for current price levels.

---

## 🤖 Why LSTM? (Interview Q&A)
**Q: Why use LSTM instead of a standard Linear Regression?**
*A: Stock data is a "Time Series." Linear regression assumes each day is independent. LSTM (Long Short-Term Memory) has a "Memory Cell" that allows it to remember patterns from 60 days ago and decide which information is important to keep or forget.*

**Q: What is the "Vanishing Gradient" problem?**
*A: In old RNNs, as you go further back in time, the signal (gradient) becomes so small that the model "forgets" distant data. LSTMs solve this using **Gates** (Input, Forget, and Output gates) that control the flow of information.*

**Q: How did you handle Data Scaling?**
*A: I used **MinMaxScaler** to squash all values (Price, RSI, Volume) between 0 and 1. Neural networks perform much better when all input features are on the same scale.*

---

## 🚀 How to Run
1. Install dependencies: `pip install streamlit yfinance pandas numpy scikit-learn tensorflow plotly`
2. Run the app: `streamlit run stock_predictor.py`

---

## 📊 Project Logic Flow
1. **Data Ingestion:** Fetch 5-10 years of data from Yahoo Finance.
2. **Feature Engineering:** Calculate 15+ technical indicators.
3. **Preprocessing:** Scale data and create "Sliding Windows" (60 days of data to predict 1 day).
4. **Modeling:** Two LSTM layers with Dropout (to prevent overfitting).
5. **Prediction:** Inverse-transform the scaled output to get the actual Rupee (₹) value.
