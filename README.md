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
