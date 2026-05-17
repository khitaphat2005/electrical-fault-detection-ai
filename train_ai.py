import pandas as pd
import numpy as np
import glob
import os
import matplotlib.pyplot as plt  # ย้ายขึ้นมาบนสุด
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense

folder_path = r'C:\Users\khita\Downloads\bot1\Ai EE'

def load_data(folder):
    X_list = []
    y_list = []
    all_files = glob.glob(os.path.join(folder, '*.txt'))
    
    for file in all_files:
        filename = os.path.basename(file).lower()
        if 'normal' in filename:
            label = 0
        elif 'lg_fault' in filename:
            label = 1
        elif 'll_fault' in filename:
            label = 2
        else:
            continue
            
        df = pd.read_csv(file, sep='\s+', header=0)
        df = df.apply(pd.to_numeric, errors='coerce').fillna(0)
        features = df.iloc[:, 1:4].values
        
        if len(features) >= 500:
            features = features[:500, :]
            X_list.append(features)
            y_list.append(label)
            
    return np.array(X_list), np.array(y_list)

print("กำลังโหลดและจัดเตรียมข้อมูล...")
X, y = load_data(folder_path)
print(f"โหลดข้อมูลสำเร็จจำนวน {len(X)} ไฟล์")

if len(X) > 0:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = Sequential([
        Conv1D(filters=16, kernel_size=3, activation='relu', input_shape=(X.shape[1], X.shape[2])),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(32, activation='relu'),
        Dense(3, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    print("กำลังเริ่มต้นการฝึกสอน (Training)...")
    history = model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))
    
    print("==================================")
    print("🎉 เทรน AI สำหรับใส่เรซูเม่เสร็จสมบูรณ์แล้ว!")

    # พล็อตกราฟ
    print("กำลังสร้างกราฟสรุปผลการเรียนรู้...")
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy', color='blue')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='cyan', linestyle='--')
    plt.title('AI Accuracy over time')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss', color='red')
    plt.plot(history.history['val_loss'], label='Validation Loss', color='orange', linestyle='--')
    plt.title('AI Loss over time')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    model.save(os.path.join(folder_path, 'electrical_fault_ai.keras'))
print(f"💾 บันทึกสมอง AI สำเร็จ! ไฟล์อยู่ที่: {folder_path}\\electrical_fault_ai.keras")

else:
    print("หาไฟล์ไม่เจอ หรือดึงข้อมูลไม่ได้ครับ รบกวนเช็ค folder_path และชื่อไฟล์อีกครั้ง")