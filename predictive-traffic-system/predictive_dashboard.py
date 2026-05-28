import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from tensorflow.keras.models import load_model
import joblib
from datetime import datetime, timedelta
import os

# Page configuration
st.set_page_config(
    page_title="Predictive Traffic System",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Predictive Traffic Management System")
st.markdown("*Real-time vehicle detection + AI-powered traffic forecasting*")

# Load the trained model and scaler (NO KERAS ERROR - using .keras format)
@st.cache_resource
def load_trained_model():
    if os.path.exists('traffic_lstm_model.keras'):
        return load_model('traffic_lstm_model.keras')
    return None

@st.cache_resource
def load_scaler():
    if os.path.exists('scaler.pkl'):
        return joblib.load('scaler.pkl')
    return None

model = load_trained_model()
scaler = load_scaler()

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    prediction_minutes = st.slider("Predict ahead (minutes)", 5, 30, 15, step=5)
    st.divider()
    
    st.header("📊 Model Status")
    if model:
        st.success("✅ LSTM Model Loaded (.keras format)")
    else:
        st.warning("⚠️ No trained model found. Run 'python train_lstm.py' first")
    
    st.divider()
    st.header("📈 About")
    st.info("""
    **System Features:**
    - Real-time vehicle detection (YOLOv8)
    - Traffic flow prediction (LSTM)
    - Historical data analysis
    - Congestion forecasting
    
    **How it works:**
    - Analyzes last 10 minutes of traffic
    - Predicts next 15-30 minutes
    - Updates in real-time
    """)

# Main layout
col1, col2 = st.columns([2, 1])

# Real-time detection placeholder
with col1:
    st.subheader("📹 Live Traffic Feed")
    st.info("💡 Run 'python monitor.py' in another terminal to collect live traffic data")
    
    # Display current stats if data exists
    if os.path.exists('traffic_data.csv'):
        df_stats = pd.read_csv('traffic_data.csv')
        total_col = [c for c in df_stats.columns if 'total' in c.lower()]
        if total_col:
            st.metric("Total Records Collected", len(df_stats))

# Prediction panel
with col2:
    st.subheader("🔮 Traffic Prediction")
    
    # Load historical data
    try:
        if os.path.exists('traffic_data.csv'):
            df = pd.read_csv('traffic_data.csv')
            
            # Handle column name with space
            total_col = None
            for col in df.columns:
                if 'total' in col.lower():
                    total_col = col
                    break
            
            if total_col and len(df) >= 12 and model and scaler:
                # Get last 12 readings
                recent = df[total_col].values[-12:].reshape(-1, 1)
                
                # Normalize using saved scaler
                recent_scaled = scaler.transform(recent)
                
                # Predict
                X_input = recent_scaled.reshape(1, 12, 1)
                predictions = model.predict(X_input, verbose=False)
                predictions = scaler.inverse_transform(predictions)[0]
                
                # Create forecast
                future_times = [(datetime.now() + timedelta(minutes=3*(i+1))).strftime('%H:%M') 
                               for i in range(len(predictions))]
                
                # Display prediction
                pred_df = pd.DataFrame({
                    'Time': future_times,
                    'Predicted Vehicles': predictions
                })
                
                fig = px.line(pred_df, x='Time', y='Predicted Vehicles', 
                             title=f'Forecast - Next {len(predictions)*3} minutes',
                             markers=True)
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
                # Congestion level
                current_level = df[total_col].iloc[-1] if len(df) > 0 else 0
                predicted_level = predictions[-1]
                
                col_a, col_b = st.columns(2)
                with col_a:
                    delta_current = df[total_col].iloc[-1] - df[total_col].iloc[-2] if len(df) > 1 else 0
                    st.metric("Current Traffic", f"{int(current_level)} veh/min", 
                             delta=f"{int(delta_current)}")
                with col_b:
                    delta_pred = predicted_level - current_level
                    st.metric(f"Predicted ({prediction_minutes}min)", f"{int(predicted_level)} veh/min",
                             delta=f"{'+' if delta_pred > 0 else ''}{int(delta_pred)}")
                
                # Congestion warning
                if predicted_level > current_level * 1.3:
                    st.warning("⚠️ Congestion expected in next 15 minutes!")
                elif predicted_level > current_level:
                    st.info("📈 Traffic expected to increase")
                else:
                    st.success("✅ Traffic expected to remain stable or decrease")
            elif len(df) < 12:
                st.info(f"Need 12+ data points for prediction. Current: {len(df)}")
            elif not model:
                st.warning("Train the model first: python train_lstm.py")
        else:
            st.info("No historical data yet. Run 'python monitor.py' to collect data.")
    except Exception as e:
        st.error(f"Error: {e}")

# Historical trends
st.subheader("📈 Historical Traffic Patterns")

if os.path.exists('traffic_data.csv'):
    try:
        df = pd.read_csv('traffic_data.csv')
        
        total_col = None
        for col in df.columns:
            if 'total' in col.lower():
                total_col = col
                break
        
        if total_col and len(df) > 0:
            # Convert timestamp
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                
                tab1, tab2 = st.tabs(["📊 Time Series", "📅 Hourly Pattern"])
                
                with tab1:
                    fig = px.line(df.tail(100), x='timestamp', y=total_col, 
                                 title='Vehicle Count Over Time',
                                 labels={total_col: 'Vehicles per minute', 'timestamp': 'Time'})
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
                
                with tab2:
                    if len(df) > 0:
                        df['hour'] = df['timestamp'].dt.hour
                        hourly_avg = df.groupby('hour')[total_col].mean().reset_index()
                        fig2 = px.bar(hourly_avg, x='hour', y=total_col, 
                                      title='Average Traffic by Hour of Day')
                        fig2.update_layout(height=300)
                        st.plotly_chart(fig2, use_container_width=True)
            
            # Summary stats
            st.subheader("📊 Summary Statistics")
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Total Records", len(df))
            with c2:
                st.metric("Avg Vehicles/Min", f"{df[total_col].mean():.1f}")
            with c3:
                st.metric("Max Vehicles/Min", f"{df[total_col].max():.1f}")
            with c4:
                st.metric("Min Vehicles/Min", f"{df[total_col].min():.1f}")
    except Exception as e:
        st.error(f"Error loading data: {e}")
else:
    st.info("No data file found. Run 'python monitor.py' to start collecting data.")

# Instructions
st.divider()
st.markdown("""
### 🚀 How to Use This System

1. **Collect Data:** Run `python monitor.py` to collect live traffic data (10+ minutes minimum)
2. **Train Model:** Run `python train_lstm.py` to train the LSTM prediction model
3. **Launch Dashboard:** Run `streamlit run predictive_dashboard.py` to see predictions

### 📊 Understanding the Dashboard

- **Live Traffic Feed:** Shows current camera feed (run monitor.py separately)
- **Traffic Prediction:** LSTM model forecasts traffic for the next 15-30 minutes
- **Historical Trends:** View traffic patterns over time
- **Congestion Alerts:** Automatic warnings when traffic is expected to increase

### 🔧 System Requirements

- Webcam for live data collection
- At least 10 minutes of historical data
- Trained LSTM model (run train_lstm.py first)
""")