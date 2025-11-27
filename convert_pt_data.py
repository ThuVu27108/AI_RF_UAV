import torch
import numpy as np
import os
import cv2
from scipy import signal
from tqdm import tqdm

# ==============================================================================
# CẤU HÌNH (Cần khớp với Code cũ)
# ==============================================================================
CONFIG = {
    'PT_FILE_PATH': './dataset.pt',         # Đường dẫn đến file bro tải về
    'OUTPUT_PATH': './processed_dataset/',  # Nơi lưu kết quả để Train
    'SAMPLE_RATE': 20e6,                    # Tần số mẫu (check lại mô tả dataset trên Kaggle)
    'N_FFT': 256,
    'IMG_SIZE': (128, 128)
}

if not os.path.exists(CONFIG['OUTPUT_PATH']):
    os.makedirs(CONFIG['OUTPUT_PATH'])

# ==============================================================================
# TÁI SỬ DỤNG HÀM XỬ LÝ (Copy từ code trước)
# ==============================================================================
def iq_to_spectrogram(iq_samples, sample_rate, n_fft=256, target_size=(128, 128)):
    f, t, Zxx = signal.stft(iq_samples, fs=sample_rate, nperseg=n_fft, return_onesided=False)
    Zxx = np.fft.fftshift(Zxx, axes=0)
    spectrogram = 10 * np.log10(np.abs(Zxx)**2 + 1e-10)
    spectrogram_resized = cv2.resize(spectrogram, target_size, interpolation=cv2.INTER_LINEAR)
    
    # Chuẩn hóa Min-Max
    min_val = np.min(spectrogram_resized)
    max_val = np.max(spectrogram_resized)
    if max_val - min_val == 0:
        return spectrogram_resized
    return (spectrogram_resized - min_val) / (max_val - min_val)

# ==============================================================================
# CHƯƠNG TRÌNH CHUYỂN ĐỔI
# ==============================================================================
def main():
    print(f"📂 Đang tải file PyTorch: {CONFIG['PT_FILE_PATH']}...")
    try:
        # Load dữ liệu từ file .pt
        # map_location='cpu' để tránh lỗi nếu máy bro ko có GPU rời như server tạo file
        data = torch.load(CONFIG['PT_FILE_PATH'], map_location=torch.device('cpu'))
    except Exception as e:
        print(f"❌ Lỗi tải file: {e}")
        return

    # Kiểm tra cấu trúc (Thường dataset này có key 'samples' và 'labels')
    # Lưu ý: Tùy phiên bản dataset, key có thể khác. Bro có thể print(data.keys()) để check
    if isinstance(data, dict):
        # Trường hợp 1: File là dictionary
        raw_samples = data['samples'].numpy() # Chuyển từ Tensor sang Numpy
        raw_labels = data['labels'].numpy()
    elif isinstance(data, tuple) or isinstance(data, list):
         # Trường hợp 2: File là tuple (samples, labels)
        raw_samples = data[0].numpy()
        raw_labels = data[1].numpy()
    else:
        print("❌ Không nhận diện được cấu trúc file .pt")
        return

    print(f"✅ Đã tải xong! Kích thước dữ liệu gốc: {raw_samples.shape}")
    # Shape thường là (N, 2, Length) hoặc (N, Length, 2)
    
    X_data = []
    y_labels = []
    
    print("🚀 Bắt đầu chuyển đổi sang Spectrogram...")
    
    for i in tqdm(range(len(raw_samples))):
        sample = raw_samples[i]
        label = raw_labels[i]
        
        # Xử lý I/Q: Chuyển về dạng số phức (Complex)
        # Nếu shape là (2, Length) -> Kênh 0 là I, Kênh 1 là Q
        if sample.shape[0] == 2: 
            iq_complex = sample[0] + 1j * sample[1]
        # Nếu shape là (Length, 2)
        elif sample.shape[1] == 2:
            iq_complex = sample[:, 0] + 1j * sample[:, 1]
        else:
            # Trường hợp 1 chiều (đã là complex - hiếm gặp trong .pt)
            iq_complex = sample
            
        # Tạo Spectrogram
        spec = iq_to_spectrogram(iq_complex, CONFIG['SAMPLE_RATE'], 
                                 n_fft=CONFIG['N_FFT'], 
                                 target_size=CONFIG['IMG_SIZE'])
        
        X_data.append(spec)
        y_labels.append(label)

    # Lưu kết quả
    print("💾 Đang lưu file .npy...")
    X_array = np.array(X_data, dtype=np.float32)
    y_array = np.array(y_labels, dtype=np.int32)
    
    # Thêm chiều Channel
    X_array = np.expand_dims(X_array, axis=-1)
    
    np.save(os.path.join(CONFIG['OUTPUT_PATH'], 'X_train.npy'), X_array)
    np.save(os.path.join(CONFIG['OUTPUT_PATH'], 'y_train.npy'), y_array)
    
    print(f"🎉 Xong! Bro có thể chạy file 'train_model.py' ngay bây giờ.")
    print(f"Shape X: {X_array.shape}")
    print(f"Shape y: {y_array.shape}")

if __name__ == "__main__":
    main()