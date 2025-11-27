import numpy as np
import os
from scipy import signal
import cv2  # Dùng OpenCV để resize ma trận nhanh chóng
from tqdm import tqdm
import glob

# ==============================================================================
# CẤU HÌNH HỆ THỐNG
# ==============================================================================
CONFIG = {
    # Cấu hình xử lý tín hiệu (DSP)
    'SAMPLE_RATE': 100e6,    # Cần khớp với dataset
    'N_FFT': 256,           # Kích thước FFT (Chiều cao spectrogram)
    'HOP_LENGTH': 128,      # Độ dịch chuyển cửa sổ (Overlap)
    
    # Cấu hình đầu ra cho Model AI
    'IMG_SIZE': (128, 128), # Kích thước ma trận đầu ra (128x128)
    
    'DRONE_DATA_PATH': './Dataset/UAV/', # Thư mục chứa file các lớp Drone
    'NOISE_DATA_PATH': './Dataset/Noise/',        # Thư mục chứa file Nhiễu nền
    
    'OUTPUT_PATH': './processed_dataset/'
}

# Tạo thư mục output (nếu chưa có)
if not os.path.exists(CONFIG['OUTPUT_PATH']):
    os.makedirs(CONFIG['OUTPUT_PATH'])

# ==============================================================================
# HÀM ĐỌC DỮ LIỆU I/Q
# ==============================================================================
def read_iq_file(filepath, file_format='dat'):
    """
    Đọc dữ liệu I/Q từ file raw.
    Hỗ trợ định dạng binary interleaved (I, Q, I, Q...)
    """
    try:
        # Giả sử dữ liệu là float32 (định dạng phổ biến của GNU Radio / Dataset)
        # Nếu dataset dùng int16 (như HackRF raw), hãy đổi thành np.int16
        data = np.fromfile(filepath, dtype=np.float32)
        
        # Tách I và Q (Interleaved: số chẵn là I, số lẻ là Q)
        # Tạo thành số phức: I + jQ
        iq_data = data[0::2] + 1j * data[1::2]
        
        return iq_data
    except Exception as e:
        print(f"❌ Lỗi đọc file {filepath}: {e}")
        return None

# ==============================================================================
# HÀM CHUYỂN ĐỔI I/Q -> MA TRẬN SPECTROGRAM
# ==============================================================================
def iq_to_spectrogram(iq_samples, sample_rate, n_fft=256, target_size=(128, 128)):
    """
    Biến đổi chuỗi I/Q thành ma trận Spectrogram chuẩn hóa.
    Output: Ma trận 2D (128, 128) giá trị thực.
    """
    
    # 1. Thực hiện STFT
    # return_onesided=False để lấy cả tần số âm
    f, t, Zxx = signal.stft(iq_samples, fs=sample_rate, nperseg=n_fft, return_onesided=False)
    
    # 2. Shift tần số (FFT Shift)
    # Đưa tần số 0 (DC) vào giữa ma trận, tần số âm sang trái, dương sang phải
    Zxx = np.fft.fftshift(Zxx, axes=0)
    
    # 3. Tính Mật độ phổ công suất (PSD) & Chuyển sang dB
    # Công thức: 10 * log10(|Zxx|^2)
    # Thêm 1e-10 để tránh lỗi log(0)
    spectrogram = 10 * np.log10(np.abs(Zxx)**2 + 1e-10)
    
    # 4. Resize ma trận về kích thước mong muốn (128x128)
    # Dùng nội suy INTER_AREA (tốt nhất khi thu nhỏ ảnh) hoặc INTER_LINEAR
    spectrogram_resized = cv2.resize(spectrogram, target_size, interpolation=cv2.INTER_LINEAR)
    
    return spectrogram_resized

# ==============================================================================
# HÀM CHUẨN HÓA DỮ LIỆU
# ==============================================================================
def normalize_matrix(matrix):
    """
    Chuẩn hóa Min-Max Scaling về khoảng [0, 1].
    Giúp Model AI hội tụ nhanh hơn.
    """
    min_val = np.min(matrix)
    max_val = np.max(matrix)
    
    if max_val - min_val == 0:
        return matrix # Tránh chia cho 0 nếu ma trận phẳng
        
    normalized = (matrix - min_val) / (max_val - min_val)
    return normalized

# ==============================================================================
# HÀM CHÍNH: XỬ LÝ TOÀN BỘ BỘ DỮ LIỆU
# ==============================================================================
def process_dataset():
    X_data = [] 
    y_labels = [] 
    
    CLASSES = {
        'DJI MAVIC3 PRO': 0,   
        'SIYI MK32': 1,         
        'YUNZHUO H16': 2,      
        'FLYSKY FS I6X': 3,
        
        
        'Background_Noise': 99  # Lớp nhiễu
    }
    
    print("🚀 BẮT ĐẦU XỬ LÝ DỮ LIỆU RFUAV...")
    
    # --- BƯỚC 1: XỬ LÝ DỮ LIỆU DRONE ---
    print("\n--- Đang quét dữ liệu Drone ---")
    
    for class_folder_name, label_id in CLASSES.items():
        if class_folder_name == 'Background_Noise': continue 
        
        # Đường dẫn đến thư mục cha (VD: ./raw_data/RFUAV/DJI MAVIC3 PRO)
        folder_path = os.path.join(CONFIG['DRONE_DATA_PATH'], class_folder_name)
        
        # Tìm file .iq trong cả các thư mục con
        # Dùng **/*.iq và recursive=True
        search_pattern = os.path.join(folder_path, '**', '*.iq')
        files = glob.glob(search_pattern, recursive=True)
        
        if not files:
            print(f"⚠️ Cảnh báo: Không tìm thấy file .iq nào trong {folder_path}")
            continue
            
        print(f"-> Đang xử lý lớp: {class_folder_name} (ID: {label_id}) - Tìm thấy {len(files)} files")
        
        for file in tqdm(files):
            # 1. Đọc I/Q
            iq_data = read_iq_file(file)
            if iq_data is None: continue
            
            # 2. Chia nhỏ dữ liệu
            samples_per_spec = CONFIG['IMG_SIZE'][1] * CONFIG['HOP_LENGTH']
            
            # Vì file RFUAV có thể rất lớn, ta giới hạn số mẫu mỗi file để tránh tràn RAM
            # có thể lấy hết nếu máy mạnh.
            MAX_SPECS_PER_FILE = 100 
            
            num_segments = len(iq_data) // samples_per_spec
            # Giới hạn số lượng
            num_segments = min(num_segments, MAX_SPECS_PER_FILE)
            
            for i in range(num_segments):
                start = i * samples_per_spec
                end = start + samples_per_spec
                segment = iq_data[start:end]
                
                # 3. Tạo Spectrogram
                spec = iq_to_spectrogram(segment, CONFIG['SAMPLE_RATE'], 
                                         n_fft=CONFIG['N_FFT'], 
                                         target_size=CONFIG['IMG_SIZE'])
                
                # 4. Chuẩn hóa & Thêm vào list
                spec_norm = normalize_matrix(spec)
                X_data.append(spec_norm)
                y_labels.append(label_id)

    # --- BƯỚC 2: XỬ LÝ DỮ LIỆU NHIỄU ---
    print("\n--- Đang xử lý Dữ liệu Nhiễu nền (DroneRF) ---")
    noise_files = glob.glob(os.path.join(CONFIG['NOISE_DATA_PATH'], '*.dat')) # Tìm file nhiễu
    
    if noise_files:
        for file in tqdm(noise_files):
            iq_data = read_iq_file(file)
            if iq_data is None: continue
            
            # Logic cắt nhỏ tương tự như trên
            samples_per_spec = CONFIG['IMG_SIZE'][1] * CONFIG['HOP_LENGTH']
            num_segments = len(iq_data) // samples_per_spec
            
            # Giới hạn số lượng mẫu nhiễu để cân bằng dataset (tùy chọn)
            limit_noise = 2000 
            count = 0
            
            for i in range(num_segments):
                if count >= limit_noise: break
                
                segment = iq_data[i*samples_per_spec : (i+1)*samples_per_spec]
                spec = iq_to_spectrogram(segment, CONFIG['SAMPLE_RATE'], 
                                         n_fft=CONFIG['N_FFT'], 
                                         target_size=CONFIG['IMG_SIZE'])
                spec_norm = normalize_matrix(spec)
                
                X_data.append(spec_norm)
                y_labels.append(CLASSES['Background_Noise'])
                count += 1
    else:
         print(f"⚠️ Cảnh báo: Không tìm thấy file nhiễu trong {CONFIG['NOISE_DATA_PATH']}")

    # --- BƯỚC 3: CHUYỂN ĐỔI SANG NUMPY & LƯU FILE ---
    print("\n💾 Đang lưu bộ dữ liệu cuối cùng...")
    X_array = np.array(X_data, dtype=np.float32)
    y_array = np.array(y_labels, dtype=np.int32)
    
    # Thêm chiều kênh (Channel) cho phù hợp với CNN (Height, Width, 1)
    X_array = np.expand_dims(X_array, axis=-1)
    
    print(f"✅ Shape X: {X_array.shape}")
    print(f"✅ Shape y: {y_array.shape}")
    
    np.save(os.path.join(CONFIG['OUTPUT_PATH'], 'X_train.npy'), X_array)
    np.save(os.path.join(CONFIG['OUTPUT_PATH'], 'y_train.npy'), y_array)
    
    print(f"🎉 HOÀN TẤT! Dữ liệu đã được lưu tại {CONFIG['OUTPUT_PATH']}")

if __name__ == "__main__":
    process_dataset()