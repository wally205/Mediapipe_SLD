# Hand Gesture Recognition - MediaPipe + ML

## Cài Đặt thư viện

```bash
pip install -r requirements.txt
```

## Huấn Luyện Model

Huấn luyện model với file `train.ipynb`.

Nguồn dataset: https://www.kaggle.com/datasets/ayuraj/asl-dataset

Sau đó lưu lại trọng số model và đưa vào folder `model` để inference.

## Chạy Demo

### Demo Console

```bash
python demo.py
```

Demo với 10 class (0-9) như trong ảnh train để predict.

**Phím tắt:**
- `Ctrl + C` - Thoát

# Web Inference Demo


--
## 📁 Cấu Trúc

```
Inference/
├── index.html          # Web client (MediaPipe JS)
├── server.py           # FastAPI backend server
├── requirements.txt    # Python dependencies


## 🚀 Cài Đặt và Chạy

### Bước 1: Cài đặt dependencies

```bash
cd Inference
pip install -r requirements.txt
```

### Bước 2: Đảm bảo có model

Đặt file model đã train vào thư mục `../model/xgboost.joblib` (hoặc sửa đường dẫn trong `server.py`)

```
Mediapipe_SLD/
├── model/
│   └── xgboost.joblib   # Model đã train
└── Inference/
    ├── server.py
    └── index.html
```

### Bước 3: Chạy backend server

**Option 1: Python trực tiếp**
```bash
python server.py
```

Server sẽ chạy tại:
- API: `http://localhost:5000`
- Swagger Docs: `http://localhost:5000/docs`

### Bước 4: Mở web client

Mở file `index.html` trong trình duyệt hoặc dùng Live Server.



## 🎯 Cách Sử Dụng

1. **Chạy backend server**
2. **Mở index.html** trong browser
3. **Nhấn "Test Backend"** để kiểm tra kết nối
4. **Nhấn "Bật Camera"** để bắt đầu
5. **Đưa tay vào khung hình** - landmarks sẽ tự động được gửi đến server để predict

---

## 🔧 Cấu Hình

### Thay đổi API URL (nếu cần)

Trong `index.html`, sửa dòng:

```javascript
const API_URL = 'http://localhost:5000/predict';
```

### Thay đổi đường dẫn model

Trong `server.py`, sửa dòng:

```python
MODEL_PATH = '../model/xgboost.joblib'
```

### Thay đổi số classes

Nếu model của bạn có nhiều hơn 10 classes, sửa trong `server.py`:

```python
# Thay đổi từ 0-9 sang 0-9, A-Z
unique_labels = [str(i) for i in range(10)] + [chr(i) for i in range(ord('a'), ord('z')+1)]
```

---


