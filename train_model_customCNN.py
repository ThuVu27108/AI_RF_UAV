import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# ==============================================================================
# 1. CẤU HÌNH & KHỞI TẠO
# ==============================================================================
CONFIG = {
    'DATA_PATH': './processed_dataset/',  # Phải khớp với OUTPUT_PATH của script trước
    'MODEL_SAVE_PATH': './models/',       # Nơi lưu model
    'IMG_SIZE': (128, 128, 1),            # Kích thước đầu vào (Height, Width, Channel)
    'BATCH_SIZE': 32,                     # Số lượng ảnh học 1 lần (tùy VRAM GPU)
    'EPOCHS': 50,                         # Số vòng lặp tối đa
    'LEARNING_RATE': 0.001,               # Tốc độ học khởi điểm
    'TEST_SIZE': 0.2,                     # 20% dữ liệu để kiểm tra
    'VAL_SIZE': 0.1                       # 10% dữ liệu để validation
}

# Tạo thư mục lưu model nếu chưa có
if not os.path.exists(CONFIG['MODEL_SAVE_PATH']):
    os.makedirs(CONFIG['MODEL_SAVE_PATH'])

# Định nghĩa lại tên lớp (Khớp với script tiền xử lý)
CLASS_NAMES = {
    0: 'DJI_Mavic',
    1: 'DJI_Phantom',
    2: 'Parrot',
    3: 'FPV_Analog',
    4: 'WiFi_Drone',
    5: 'Other_Drone',
    6: 'Background_Noise'
}
NUM_CLASSES = len(CLASS_NAMES)

# ==============================================================================
# 2. HÀM XÂY DỰNG MODEL (CUSTOM CNN)
# ==============================================================================
def build_custom_cnn(input_shape, num_classes):
    """
    Kiến trúc CNN tùy chỉnh:
    - 3 Block tích chập (Conv -> BN -> ReLU -> Pool)
    - Flatten -> Dense -> Dropout -> Output
    """
    model = Sequential([
        # --- Input ---
        Input(shape=input_shape),
        
        # --- Block 1: Đặc trưng mức thấp (Cạnh, đường nét) ---
        Conv2D(32, (3, 3), padding='same', activation='relu'),
        BatchNormalization(), # Giúp model hội tụ nhanh và ổn định hơn
        MaxPooling2D((2, 2)),
        
        # --- Block 2: Đặc trưng mức trung bình (Hình dạng) ---
        Conv2D(64, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # --- Block 3: Đặc trưng mức cao (Mẫu phổ phức tạp) ---
        Conv2D(128, (3, 3), padding='same', activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        
        # --- Classifier ---
        Flatten(),
        Dense(256, activation='relu'), # Tăng lên 256 để học tốt hơn
        Dropout(0.5), # Tắt 50% neuron để chống Overfitting (Học vẹt)
        
        # --- Output ---
        Dense(num_classes, activation='softmax') # Softmax cho phân loại đa lớp
    ])
    
    optimizer = Adam(learning_rate=CONFIG['LEARNING_RATE'])
    
    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

# ==============================================================================
# 3. CHƯƠNG TRÌNH CHÍNH
# ==============================================================================
def main():
    print("🚀 BẮT ĐẦU QUÁ TRÌNH HUẤN LUYỆN MODEL...")
    
    # --- BƯỚC 1: TẢI DỮ LIỆU ---
    print(f"\n📂 Đang tải dữ liệu từ {CONFIG['DATA_PATH']}...")
    try:
        X = np.load(os.path.join(CONFIG['DATA_PATH'], 'X_train.npy'))
        y = np.load(os.path.join(CONFIG['DATA_PATH'], 'y_train.npy'))
        print(f"✅ Đã tải xong! Tổng số mẫu: {X.shape[0]}")
    except FileNotFoundError:
        print("❌ Lỗi: Không tìm thấy file dữ liệu. Hãy chạy script tiền xử lý trước!")
        return

    # --- BƯỚC 2: CHIA TẬP TRAIN / VAL / TEST ---
    # Chia lần 1: Tách ra tập Test (để dành đánh giá cuối cùng)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=CONFIG['TEST_SIZE'], random_state=42, stratify=y
    )
    
    # Chia lần 2: Tách tập Train thành Train và Validation
    # Validation dùng để chỉnh sửa model trong lúc train
    val_split = CONFIG['VAL_SIZE'] / (1 - CONFIG['TEST_SIZE']) # Điều chỉnh tỷ lệ
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_split, random_state=42, stratify=y_train_val
    )
    
    print(f"📊 Dữ liệu Huấn luyện (Train): {X_train.shape[0]} mẫu")
    print(f"📊 Dữ liệu Kiểm định (Val):   {X_val.shape[0]} mẫu")
    print(f"📊 Dữ liệu Kiểm tra (Test):   {X_test.shape[0]} mẫu")

    # One-hot Encoding cho nhãn (Ví dụ: 2 -> [0, 0, 1, 0...])
    y_train_cat = to_categorical(y_train, NUM_CLASSES)
    y_val_cat = to_categorical(y_val, NUM_CLASSES)
    y_test_cat = to_categorical(y_test, NUM_CLASSES)

    # --- BƯỚC 3: KHỞI TẠO MODEL ---
    model = build_custom_cnn(CONFIG['IMG_SIZE'], NUM_CLASSES)
    model.summary()

    # --- BƯỚC 4: THIẾT LẬP CALLBACKS (CHIẾN THUẬT HUẤN LUYỆN) ---
    callbacks = [
        # 1. Chỉ lưu model có Val Accuracy cao nhất -> File .h5 tốt nhất
        ModelCheckpoint(
            filepath=os.path.join(CONFIG['MODEL_SAVE_PATH'], 'best_drone_cnn.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        # 2. Dừng train nếu Val Loss không giảm trong 10 epochs liên tiếp (Tránh lãng phí)
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        # 3. Giảm Learning Rate nếu model bị kẹt (không cải thiện Val Loss trong 3 epochs)
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5, # Giảm một nửa tốc độ học
            patience=3,
            verbose=1
        )
    ]

    # --- BƯỚC 5: HUẤN LUYỆN (TRAINING) ---
    print("\n🏋️ Bắt đầu Huấn luyện...")
    history = model.fit(
        X_train, y_train_cat,
        epochs=CONFIG['EPOCHS'],
        batch_size=CONFIG['BATCH_SIZE'],
        validation_data=(X_val, y_val_cat),
        callbacks=callbacks,
        verbose=1
    )

    # --- BƯỚC 6: ĐÁNH GIÁ KẾT QUẢ (EVALUATION) ---
    print("\n🧪 Đang đánh giá trên tập Test độc lập...")
    # Load lại model tốt nhất đã lưu
    best_model = tf.keras.models.load_model(os.path.join(CONFIG['MODEL_SAVE_PATH'], 'best_drone_cnn.h5'))
    
    test_loss, test_acc = best_model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"🏆 Test Accuracy: {test_acc * 100:.2f}%")
    
    # Dự đoán để vẽ Ma trận nhầm lẫn
    y_pred_probs = best_model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # --- BƯỚC 7: TRỰC QUAN HÓA ---
    
    # 7.1 Vẽ đồ thị Loss và Accuracy
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(CONFIG['MODEL_SAVE_PATH'], 'training_history.png'))
    print("📸 Đã lưu biểu đồ huấn luyện.")
    
    # 7.2 Vẽ Confusion Matrix (Ma trận nhầm lẫn)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES.values(), 
                yticklabels=CLASS_NAMES.values())
    plt.xlabel('Dự đoán (Predicted)')
    plt.ylabel('Thực tế (True)')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(CONFIG['MODEL_SAVE_PATH'], 'confusion_matrix.png'))
    print("📸 Đã lưu Confusion Matrix.")
    
    # 7.3 In báo cáo chi tiết (Precision, Recall, F1-score)
    print("\n📄 Báo cáo chi tiết:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES.values()))

if __name__ == "__main__":
    main()