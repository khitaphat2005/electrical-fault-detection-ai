import pandas as pd
import matplotlib.pyplot as plt

# 1. โหลดไฟล์ข้อมูล (row แรกเป็น header)
df = pd.read_csv('ll_fault_run1.txt', sep='\s+', header=0)

# แปลงทุกคอลัมน์เป็นตัวเลข
df = df.apply(pd.to_numeric, errors='coerce')

# 2. พล็อตกราฟ
plt.figure(figsize=(12, 5))
plt.plot(df['Time'], df['V(L1:2)'], label='V(L1:2)', color='green')
plt.plot(df['Time'], df['V(L2:2)'], label='V(L2:2)', color='red')
plt.title('Line-to-Line Fault Validation in Python')
plt.xlabel('Time (s)')
plt.ylabel('Voltage (V)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
