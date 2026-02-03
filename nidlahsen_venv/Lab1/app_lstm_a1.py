# SSL Certificate workaround
import os
import ssl
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['CURL_CA_BUNDLE'] = ''
ssl._create_default_https_context = ssl._create_unverified_context

import numpy as np
import pandas as pd
import plotly.express as px
import yfinance as yf
import streamlit as st
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

st.set_page_config(page_title="LSTM Stock Predictor", layout="wide")

# ---------------- UI STYLE ----------------
def style():
    st.markdown(
        """
        <style>
        /* Dark blue theme */
        .stApp {
            background: linear-gradient(135deg, #0a1628 0%, #1a2d4a 100%);
        }
        
        /* Main title */
        h1 {
            background: linear-gradient(90deg, #00d4ff, #00a8cc);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 700;
        }
        
        /* Metrics */
        .metric-row {display:grid;grid-template-columns:repeat(4,1fr);gap:1rem}
        @media (max-width:1000px){.metric-row{grid-template-columns:1fr 1fr}}
        
        /* Cards */
        .section-card {
            background: rgba(13, 31, 60, 0.9);
            border: 1px solid rgba(0, 212, 255, 0.3);
            border-radius: 14px;
            padding: 18px;
        }
        
        /* Tabs - Dark blue with cyan accent */
        .stTabs [data-baseweb="tab-list"] {
            gap: 10px;
            background: rgba(13, 31, 60, 0.8);
            padding: 10px;
            border-radius: 15px;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 12px 20px;
            border-radius: 10px;
            background: rgba(0, 168, 204, 0.2);
            color: #00d4ff;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #00a8cc, #00d4ff);
            color: #0a1628 !important;
        }
        
        /* Sidebar */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0d1f3c 0%, #1a2d4a 100%);
            border-right: 1px solid rgba(0, 212, 255, 0.2);
        }
        [data-testid="stSidebar"] h2 {
            color: #00d4ff;
        }
        
        /* Buttons */
        .stButton > button {
            background: linear-gradient(135deg, #00a8cc, #00d4ff);
            color: #0a1628;
            border: none;
            font-weight: 600;
            border-radius: 20px;
        }
        .stButton > button:hover {
            box-shadow: 0 5px 20px rgba(0, 212, 255, 0.4);
        }
        
        /* Info text */
        .peek {font-size:12px;color:#6eb5ff}
        
        /* Metric cards */
        [data-testid="stMetric"] {
            background: rgba(0, 168, 204, 0.1);
            border: 1px solid rgba(0, 212, 255, 0.3);
            border-radius: 10px;
            padding: 15px;
        }
        [data-testid="stMetricLabel"] {
            color: #00d4ff;
        }
        [data-testid="stMetricValue"] {
            color: white;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# --------------- HELPERS -----------------
def sequences(x, win):
    X, y = [], []
    for i in range(win, len(x)):
        X.append(x[i - win:i, 0])
        y.append(x[i, 0])
    X, y = np.array(X), np.array(y)
    return X.reshape((X.shape[0], X.shape[1], 1)), y

def build_model(win, units, dropout):
    m = Sequential()
    m.add(LSTM(units, return_sequences=True, input_shape=(win, 1)))
    m.add(Dropout(dropout))
    m.add(LSTM(units))
    m.add(Dropout(dropout))
    m.add(Dense(1))
    m.compile(optimizer="adam", loss="mse")
    return m

def _flatten_single_ticker_columns(df):
    if isinstance(df.columns, pd.MultiIndex):
        new_cols, seen = [], set()
        for c in df.columns:
            name = c[0] if len(c) > 0 else str(c)
            if name in seen:
                suffix = c[1] if len(c) > 1 else "X"
                name = f"{name}_{suffix}"
            seen.add(name)
            new_cols.append(name)
        df.columns = new_cols
    return df

@st.cache_data(show_spinner=False)
def load_prices(symbol, period, interval):
    df = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
    if df.empty:
        return df
    df.index = pd.to_datetime(df.index)
    df = _flatten_single_ticker_columns(df)
    df = df.rename_axis("Date")
    return df

def kpis(df, col):
    ret = df[col].pct_change().dropna()
    if len(df) == 0:
        return {"Dernier prix":"N/A","Variation 1D":"N/A","Volatilité 30D":"N/A","Perf YTD":"N/A"}
    try:
        same_year = df.index.year == df.index[-1].year
        perf_ytd = (
            (df[col].iloc[-1] / df.loc[same_year, col].iloc[0] - 1) * 100
            if same_year.any() else np.nan
        )
        perf_ytd_str = f"{perf_ytd:.2f}%" if pd.notna(perf_ytd) else "N/A"
    except Exception:
        perf_ytd_str = "N/A"
    d = {
        "Dernier prix": f"{df[col].iloc[-1]:.2f}",
        "Variation 1D": f"{(ret.iloc[-1]*100):.2f}%" if len(ret) else "N/A",
        "Volatilité 30D": f"{(ret.tail(30).std()*np.sqrt(252)*100):.2f}%" if len(ret) else "N/A",
        "Perf YTD": perf_ytd_str,
    }
    return d

def rmse_score(y_true, y_pred):
    try:
        return mean_squared_error(y_true, y_pred, squared=False)
    except TypeError:
        from math import sqrt
        return sqrt(mean_squared_error(y_true, y_pred))

# --------------- SIDEBAR -----------------
style()
with st.sidebar:
    st.header("Paramètres")
    ticker = st.text_input("Ticker (ex: AAPL)", "AAPL").strip().upper()
    period = st.selectbox("Période", ["1y", "2y", "5y", "10y", "max"], index=2)
    interval = st.selectbox("Intervalle", ["1d", "1wk"], index=0)
    feature = st.selectbox("Colonne", ["Close", "Open", "High", "Low"], index=0)
    st.divider()
    window = st.slider("Fenêtre (lookback)", 20, 200, 60, 5)
    horizon = st.slider("Horizon de prévision (jours)", 1, 60, 15, 1)
    units = st.slider("Neurones LSTM", 16, 256, 64, 16)
    dropout = st.slider("Dropout", 0.0, 0.6, 0.2, 0.05)
    epochs = st.number_input("Epochs", 1, 300, 20, 1)
    batch = st.select_slider("Batch size", options=[16, 32, 64, 96, 128, 256], value=64)
    st.divider()
    auto_train = st.toggle("Auto-entraînement après chargement", False)
    train_btn = st.button("Entraîner le modèle", use_container_width=True)

# --------------- LOAD DATA -----------------
st.title("LSTM Stock Price Prediction")
st.caption("Chargement des données Yahoo Finance, entraînement LSTM et prévisions multi-jours.")

data = load_prices(ticker, period, interval)
if data.empty:
    st.warning("Aucune donnée. Vérifiez le ticker ou la période.")
    st.stop()

effective_feature = feature
if effective_feature not in data.columns and f"{feature}_{ticker}" in data.columns:
    effective_feature = f"{feature}_{ticker}"

tabs = st.tabs(["Données", "Entraînement", "Prévision", "Export"])

with tabs[0]:
    st.subheader(f"Série historique — {ticker}")
    df_plot = data.reset_index()
    if effective_feature not in df_plot.columns:
        st.error(f"La colonne '{feature}' est introuvable. Colonnes dispo : {list(data.columns)}")
        st.stop()
    fig = px.line(df_plot, x="Date", y=effective_feature, labels={"x": "Date", effective_feature: effective_feature})
    st.plotly_chart(fig, use_container_width=True, theme="streamlit")
    km = kpis(data, effective_feature)
    st.markdown('<div class="metric-row">', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dernier prix", km["Dernier prix"])
    col2.metric("Variation 1D", km["Variation 1D"])
    col3.metric("Volatilité 30D", km["Volatilité 30D"])
    col4.metric("Perf YTD", km["Perf YTD"])
    st.markdown('</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="peek">Échantillons: {len(data):,} | Période: {data.index.min().date()} → {data.index.max().date()}</div>',
        unsafe_allow_html=True
    )

# --------------- PREPARE DATA -----------------
if effective_feature not in data.columns:
    st.error(f"La colonne '{effective_feature}' est introuvable dans les données.")
    st.stop()

series = data[[effective_feature]].dropna().values
scaler = MinMaxScaler((0, 1))
scaled = scaler.fit_transform(series)

split = int(len(scaled) * 0.8)
train, test = scaled[:split], scaled[split:]
if len(train) <= window or len(test) <= 0:
    st.warning("Fenêtre trop grande ou série test trop courte pour la taille de la série.")
    st.stop()

X_train, y_train = sequences(train, window)
X_test, y_test = sequences(np.concatenate([train[-window:], test], axis=0), window)

# --------------- TRAIN -----------------
if "model" not in st.session_state or auto_train or train_btn:
    with st.spinner("Entraînement du modèle..."):
        model = build_model(window, units, dropout)
        model.fit(X_train, y_train, epochs=epochs, batch_size=int(batch), verbose=0)
        st.session_state.model = model

with tabs[1]:
    st.subheader("Performance sur l’échantillon test")
    model = st.session_state.model
    y_pred_scaled = model.predict(X_test, verbose=0)
    y_pred = scaler.inverse_transform(y_pred_scaled).flatten()
    y_true = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    n = min(len(y_true), len(y_pred))
    y_true, y_pred = y_true[:n], y_pred[:n]
    test_index = data.index[split : split + n]

    df_eval = pd.DataFrame({"Date": test_index, "Réel": y_true, "Prédit": y_pred})
    fig2 = px.line(df_eval, x="Date", y=["Réel", "Prédit"], labels={"value": "Prix", "variable": ""})
    st.plotly_chart(fig2, use_container_width=True, theme="streamlit")

    mae = mean_absolute_error(y_true, y_pred)
    rmse = rmse_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{mae:.4f}")
    c2.metric("RMSE", f"{rmse:.4f}")
    c3.metric("MAPE", f"{mape:.2f}%")

with tabs[2]:
    st.subheader("Prévisions")
    last_window = scaled[-window:].reshape(1, window, 1)
    path = []
    cur = last_window.copy()
    for _ in range(horizon):
        nxt = st.session_state.model.predict(cur, verbose=0)[0][0]
        path.append(nxt)
        seq = np.append(cur[0, 1:, 0], nxt).reshape(1, window, 1)
        cur = seq
    future = scaler.inverse_transform(np.array(path).reshape(-1, 1)).flatten()

    last_date = data.index[-1]
    future_idx = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon)

    forecast = pd.Series(future, index=future_idx, name="Forecast")
    hist_tail = data[[effective_feature]].iloc[-max(120, window):].rename(columns={effective_feature: "History"})
    combo = pd.concat([hist_tail, forecast.to_frame()], axis=0)
    combo["Date"] = combo.index
    fig3 = px.line(combo, x="Date", y=["History", "Forecast"], labels={"value": "Prix", "variable": ""})
    st.plotly_chart(fig3, use_container_width=True, theme="streamlit")
    cA, cB = st.columns(2)
    cA.metric("Dernier prix observé", f"{hist_tail['History'].iloc[-1]:.2f}")
    cB.metric(f"Prévision J+{horizon}", f"{forecast.iloc[-1]:.2f}")
    st.dataframe(forecast.to_frame(), use_container_width=True)

with tabs[3]:
    st.subheader("Export")
    csv_hist = data.to_csv().encode()
    try:
        csv_fc = forecast.to_frame().to_csv().encode()
    except Exception:
        csv_fc = pd.DataFrame(columns=["Forecast"]).to_csv().encode()

    st.download_button("Télécharger données historiques (CSV)", csv_hist, file_name=f"{ticker}_history.csv", mime="text/csv")
    st.download_button("Télécharger prévisions (CSV)", csv_fc, file_name=f"{ticker}_forecast.csv", mime="text/csv")
    try:
        tmp_path = "lstm_model.h5"
        st.session_state.model.save(tmp_path, include_optimizer=False)
        with open(tmp_path, "rb") as f:
            st.download_button("Télécharger le modèle (.h5)", f, file_name=f"{ticker}_lstm.h5", mime="application/octet-stream")
    except Exception as e:
        st.caption(f"Export modèle indisponible: {e}")
