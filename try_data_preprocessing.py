import numpy as np
import matplotlib.pyplot as plt

# 1. Tải file
X = np.load('processed_dataset/X_train.npy')
y = np.load('processed_dataset/y_train.npy')

print("--- THÔNG TIN FILE ---")
print(f"Shape của X (Hình ảnh): {X.shape}") # Ví dụ: (1000, 128, 128, 1)
print(f"Shape của y (Nhãn):     {y.shape}") # Ví dụ: (1000,)

# 2. Xem thử mẫu đầu tiên
print("\n--- MẪU SỐ 0 ---")
print(f"Nhãn (Đáp án): {y[0]}") # In ra số (ví dụ: 0)

# 3. Vẽ hình ảnh spectrogram của mẫu số 0
plt.imshow(X[0].squeeze(), cmap='viridis') # .squeeze() để bỏ chiều số 1 đi (128,128,1) -> (128,128)
plt.title(f"Spectrogram mẫu số 0 - Nhãn: {y[0]}")
plt.colorbar()
plt.show()