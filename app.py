import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import os

# ตั้งค่าหน้าเว็บ
st.set_page_config(page_title="Electrical Fault Detection AI", page_icon="⚡")

st.title("⚡ ระบบตรวจจับความผิดปกติในระบบไฟฟ้า")
st.write("อัปโหลดไฟล์ข้อมูล PSpice (.txt) เพื่อให้ AI วิเคราะห์สถานการณ์")

# โหลดโมเดล
model_path = os.path.join(os.path.dirname(__file__), 'electrical_fault_ai.h5')

@st.cache_resource
def load_ai_model():
    return load_model(model_path)

model = load_ai_model()

# อัปโหลดไฟล์
uploaded_file = st.file_uploader("เลือกไฟล์ .txt", type=['txt'])

if uploaded_file is not None:
    # อ่านและประมวลผลไฟล์
    df = pd.read_csv(uploaded_file, sep='\s+', header=0)
    df = df.apply(pd.to_numeric, errors='coerce').fillna(0)
    features = df.iloc[:, 1:4].values

    if len(features) >= 500:
        features = features[:500, :]
        X = np.array([features])

        # ทำนายผล
        prediction = model.predict(X)
        class_idx = np.argmax(prediction[0])
        confidence = prediction[0][class_idx] * 100

        labels = {
            0: ("✅ ระบบทำงานปกติ (Normal)", "green"),
            1: ("⚠️ เกิด Line-to-Ground Fault (L-G)", "orange"),
            2: ("🚨 เกิด Line-to-Line Fault (L-L)", "red")
        }

        label_text, color = labels[class_idx]

        st.divider()
        st.subheader("📊 ผลการวิเคราะห์")
        st.markdown(f"### :{color}[{label_text}]")
        st.metric("ความมั่นใจของโมเดล (Confidence)", f"{confidence:.2f}%")

        # แสดงกราฟ
        st.divider()
        st.subheader("📈 กราฟแรงดันไฟฟ้า")
        chart_df = pd.DataFrame(features, columns=['Phase A', 'Phase B', 'Phase C'])
        st.line_chart(chart_df)

    else:
        st.error("ไฟล์มีข้อมูลน้อยเกินไป (ต้องการอย่างน้อย 500 จุด)")