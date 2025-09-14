# app.py - Streamlit UI for real-time display + ML classification
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import json
from datetime import datetime

st.set_page_config(page_title="Portable Waterborne Pathogen Detector", layout="wide")
st.title("Portable Waterborne Pathogen Detector — Prototype")

st.sidebar.header("Data input")
mode = st.sidebar.radio("Input mode", ["Serial (Arduino)", "Upload CSV"])

# Load model
@st.cache_resource
def load_model(path="model.joblib"):
    try:
        model = joblib.load(path)
        return model
    except Exception as e:
        st.error(f"Could not load model.joblib: {e}")
        return None

model = load_model()

log_file = "streamlit_log.csv"
# initialize log file header
try:
    open(log_file,'a').close()
    df_existing = pd.read_csv(log_file)
except Exception:
    with open(log_file,'w') as f:
        f.write("datetime,ph_voltage,ph,turbidity_v,temperature_c,particles,label,pred_prob\n")

# Utility parser for Arduino JSON lines
def parse_json_line(line):
    try:
        j = json.loads(line)
        # ensure keys exist
        return {
            "datetime": datetime.utcnow().isoformat(),
            "ph_voltage": float(j.get("ph_voltage", np.nan)),
            "ph": float(j.get("ph", np.nan)),
            "turbidity_v": float(j.get("turbidity_v", np.nan)),
            "temperature_c": float(j.get("temperature_c", np.nan)),
            "particles": float(j.get("particles", 0.0))
        }
    except Exception as e:
        return None

# Section: Serial mode
if mode == "Serial (Arduino)":
    st.sidebar.markdown("Enter serial port details")
    port = st.sidebar.text_input("Serial port (e.g., COM3 or /dev/ttyUSB0)", value="COM3")
    baud = st.sidebar.number_input("Baudrate", value=115200, step=1)
    use_serial = st.sidebar.button("Start reading serial")

    serial_container = st.empty()
    chart_ph = st.line_chart()
    chart_turb = st.line_chart()
    chart_temp = st.line_chart()
    last_preds = st.empty()
    import threading, queue
    data_q = queue.Queue()

    if use_serial:
        st.info("Starting serial read. Make sure Arduino is connected.")
        # Attempt to import pyserial and read
        try:
            import serial
            ser = serial.Serial(port, baud, timeout=1)
            st.success(f"Opened serial {port} @ {baud}")
            # Non-blocking reader thread
            def reader_thread(ser, q):
                while True:
                    try:
                        line = ser.readline().decode('utf-8').strip()
                        if not line:
                            continue
                        # optionally ignore status messages
                        if line.startswith('{'):
                            parsed = parse_json_line(line)
                            if parsed:
                                q.put(parsed)
                    except Exception:
                        pass
            t = threading.Thread(target=reader_thread, args=(ser,data_q), daemon=True)
            t.start()
            st.write("Reading... (close app to stop)")
        except Exception as e:
            st.error(f"pyserial error: {e}")
            st.write("Install pyserial: pip install pyserial and ensure correct port.")

    # Display loop: gather data from queue and update charts
    buffer = []
    max_points = 200
    while True:
        if not data_q.empty():
            rec = data_q.get()
            buffer.append(rec)
            if len(buffer) > max_points:
                buffer.pop(0)
            # display charts
            df_buf = pd.DataFrame(buffer)
            if not df_buf.empty:
                chart_ph.add_rows(df_buf[['ph']].rename(columns={'ph':'pH'}).tail(1))
                chart_turb.add_rows(df_buf[['turbidity_v']].rename(columns={'turbidity_v':'Turbidity V'}).tail(1))
                chart_temp.add_rows(df_buf[['temperature_c']].rename(columns={'temperature_c':'Temp C'}).tail(1))
                # ML prediction
                if model is not None:
                    X = df_buf[['ph','turbidity_v','temperature_c','particles']].tail(1)
                    pred = model.predict(X)[0]
                    probs = model.predict_proba(X)[0]
                    label_map = {0:"Safe",1:"Bacteria-like",2:"Virus-like",3:"Protozoa-like"}
                    label = label_map.get(pred, str(pred))
                    prob = np.max(probs)
                    last_preds.subheader(f"Prediction: {label} ({prob:.2f})")
                    # Append to log file
                    latest = df_buf.tail(1).iloc[0]
                    with open(log_file,'a') as f:
                        f.write(f"{datetime.utcnow().isoformat()},{latest['ph_voltage']},{latest['ph']},{latest['turbidity_v']},{latest['temperature_c']},{latest.get('particles',0)},{label},{prob:.3f}\n")
        else:
            time.sleep(0.1)
        # break condition for Streamlit re-run: check if user toggled something
        if st.button("Stop reading (re-run will reset)"):
            break

# Section: Upload CSV mode
else:
    uploaded = st.file_uploader("Upload CSV log from Arduino (or select sample)", type=['csv'])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.dataframe(df.tail(20))
        if model is not None:
            X = df[['ph','turbidity_v','temperature_c']].copy()
            if 'particles' not in df.columns:
                X['particles'] = 0.0
            preds = model.predict(X)
            probs = model.predict_proba(X).max(axis=1)
            label_map = {0:"Safe",1:"Bacteria-like",2:"Virus-like",3:"Protozoa-like"}
            df['pred_label'] = [label_map.get(p, p) for p in preds]
            df['pred_prob'] = probs
            st.write("Predictions (last 20 rows):")
            st.dataframe(df.tail(20))
            st.download_button("Download annotated CSV", df.to_csv(index=False), file_name="annotated_log.csv")
        # Simple plots
        st.line_chart(df[['ph','temperature_c']].rename(columns={'ph':'pH','temperature_c':'Temp C'}))
        st.line_chart(df[['turbidity_v']].rename(columns={'turbidity_v':'Turbidity V'}))
