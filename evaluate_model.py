import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
import math
import warnings
warnings.filterwarnings('ignore')

# Fetch data for Nifty 50
ticker = "^NSEI"
df = yf.download(ticker, start="2018-01-01", end="2024-04-29")

# Ensure we only have 1D series for calculations
close_series = df['Close'].squeeze()
high_series = df['High'].squeeze()
low_series = df['Low'].squeeze()
vol_series = df['Volume'].squeeze()

# Feature Engineering
df['SMA_20'] = close_series.rolling(window=20).mean()
df['SMA_50'] = close_series.rolling(window=50).mean()
df['EMA_20'] = close_series.ewm(span=20, adjust=False).mean()
df['EMA_50'] = close_series.ewm(span=50, adjust=False).mean()

delta = close_series.diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
df['RSI'] = 100 - (100 / (1 + gain / loss))

exp1 = close_series.ewm(span=12, adjust=False).mean()
exp2 = close_series.ewm(span=26, adjust=False).mean()
df['MACD'] = exp1 - exp2

high_low = high_series - low_series
high_close = np.abs(high_series - close_series.shift())
low_close = np.abs(low_series - close_series.shift())
df['ATR'] = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1).rolling(14).mean()

df['BB_Mid'] = close_series.rolling(window=20).mean()
df['BB_Std'] = close_series.rolling(window=20).std()
df['BB_Upper'] = df['BB_Mid'] + (df['BB_Std'] * 2)
df['BB_Lower'] = df['BB_Mid'] - (df['BB_Std'] * 2)

df['OBV'] = (np.sign(close_series.diff()) * vol_series).fillna(0).cumsum()
df['Returns'] = close_series.pct_change()
df['Volatility'] = df['Returns'].rolling(window=20).std()
df['Lag_1'] = close_series.shift(1)

df.dropna(inplace=True)

# Select Features
features = ['Close', 'SMA_20', 'SMA_50', 'EMA_20', 'RSI', 'MACD', 'ATR', 'BB_Upper', 'BB_Lower', 'OBV', 'Returns', 'Volatility', 'Lag_1']
data = df[features].values
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

# Prepare Sequences
X, y = [], []
window_size = 60
for i in range(window_size, len(scaled_data)):
    X.append(scaled_data[i-window_size:i])
    y.append(scaled_data[i, 0])
X, y = np.array(X), np.array(y)

# Split
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Model
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
    Dropout(0.2),
    LSTM(50),
    Dropout(0.2),
    Dense(25),
    Dense(1)
])
model.compile(optimizer='adam', loss='mean_squared_error')
model.fit(X_train, y_train, batch_size=32, epochs=10, verbose=0)

# Evaluate
predictions = model.predict(X_test)
dummy = np.zeros((len(predictions), len(features)))
dummy[:, 0] = predictions.flatten()
inv_predictions = scaler.inverse_transform(dummy)[:, 0]

dummy_actual = np.zeros((len(y_test), len(features)))
dummy_actual[:, 0] = y_test
inv_actual = scaler.inverse_transform(dummy_actual)[:, 0]

mape = mean_absolute_percentage_error(inv_actual, inv_predictions)
rmse = math.sqrt(mean_squared_error(inv_actual, inv_predictions))

# Directional Accuracy
diff_actual = np.diff(inv_actual)
diff_pred = np.diff(inv_predictions.flatten()[:-1])
# We need to compare prediction for day t with actual for day t relative to t-1
# inv_predictions[i] is prediction for day t, based on data up to t-1.
# actual[i] is actual for day t.
# Directional accuracy: sign(actual[i] - actual[i-1]) == sign(inv_predictions[i] - actual[i-1])
directional_correct = 0
for i in range(1, len(inv_actual)):
    if np.sign(inv_actual[i] - inv_actual[i-1]) == np.sign(inv_predictions[i] - inv_actual[i-1]):
        directional_correct += 1
dir_acc = directional_correct / (len(inv_actual) - 1)

print(f"MAPE: {mape:.4f}")
print(f"RMSE: {rmse:.2f}")
print(f"Directional Accuracy: {dir_acc:.2%}")
print(f"Accuracy Score (1-MAPE): {(1-mape):.2%}")
