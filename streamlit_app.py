import streamlit as st
import time
import random
import pandas as pd

st.title("💧 Portable Waterborne Pathogen Detector (Simulation Mode)")

st.write("Simulated sensor data (pH, Turbidity, Temperature)")

placeholder = st.empty()
data_log = []

for i in range(50):  # 50 test points
    data = {
        "time": time.strftime("%H:%M:%S"),
        "ph": round(random.uniform(6.5, 8.0), 2),
        "turbidity_v": round(random.uniform(0.5, 3.0), 2),
        "temperature_c": round(random.uniform(20, 35), 2),
    }
    data_log.append(data)
    df = pd.DataFrame(data_log)

    with placeholder.container():
        st.metric("pH", f"{data['ph']}")
        st.metric("Turbidity (V)", f"{data['turbidity_v']}")
        st.metric("Temperature (°C)", f"{data['temperature_c']}")
        st.line_chart(df.set_index("time")[["ph", "turbidity_v", "temperature_c"]])

    time.sleep(1)
