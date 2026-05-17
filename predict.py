import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model

# 1. กำหนดไฟล์ที่เราต้องการให้ AI ตรวจสอบ 
# ใช้ชื่อตัวแปรว่า test_file และเปลี่ยนที่อยู่ไฟล์ด้านหลังเป็น normal_2.txt
test_file = r'C:\Users\khita\Downloads\bot1\Ai EE\normal_2.txt' 
model_path = r'C:\Users\khita\Downloads\bot1\Ai EE\electrical_fault_ai.h5'

# 2. โหลดสมอง AI ที่เราเทรนไว้
print("กำลังปลุกสมอง AI...")
model = load_model(model_path)

# 3. โหลดและเตรียมข้อมูลไฟล์ใหม่ให้รูปแบบตรงกับตอนเทรน
df = pd.read_csv(test_file, sep='\s+', header=0)
df = df.apply(pd.to_numeric, errors='coerce').fillna(0)
features = df.iloc[:, 1:4].values # ดึงแรงดัน 3 เฟส

# ตัดให้เหลือ 500 จุด และแปลงรูปร่างให้ตรงกับ Input ของ 1D CNN
if len(features) >= 500:
    features = features[:500, :]
features_reshaped = np.expand_dims(features, axis=0) # เพิ่มมิติให้เป็น (1, 500, 3)

# 4. สั่งให้ AI ทำนายผล!
print("กำลังวิเคราะห์รูปคลื่นแรงดัน...")
prediction = model.predict(features_reshaped)
predicted_class = np.argmax(prediction) # หาคลาสที่ความน่าจะเป็นสูงสุด

# 5. แปลงตัวเลขเป็นข้อความให้คนอ่านเข้าใจ
class_names = {
    0: "✅ ระบบทำงานปกติ (Normal)",
    1: "⚠️ อันตราย! ตรวจพบ Line-to-Ground (L-G) Fault",
    2: "🔥 อันตราย! ตรวจพบ Line-to-Line (L-L) Fault"
}

print("\n==================================")
print(f"ผลการวิเคราะห์ไฟล์: {test_file}")
print(f"คำตัดสินของ AI: {class_names[predicted_class]}")
print(f"ความมั่นใจ (Confidence): {np.max(prediction)*100:.2f}%")
print("==================================")