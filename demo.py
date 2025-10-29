"""
Vietnamese Sign Language Recognition - Webcam Demo
(Safe camera initialization version)
"""

import sys
import os
import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import time
import logging

# ============== CONFIGURATION ==============
WINDOW_SIZE = 100
HIDDEN_DIM = 128
INPUT_FEATURES = 144  
TOT_ACTION_CLASSES = 5
MODEL_PATH = "model/lstm_attn.pth"
SMOOTHING_ALPHA = 0.5 
CAMERA_ID = 0  

CONFIDENCE_THRESHOLD = 0.6  # Chỉ hiển thị khi confidence >= 60%
PREDICTION_HISTORY_SIZE = 10  # Số predictions gần nhất để lọc nhiễu
STABLE_ACTION_THRESHOLD = 0.5  # 50% predictions phải giống nhau mới đổi action

# Class mapping (có dấu - dùng cho model)
LABELS = [
    'bản_thân',     # 0 - myself/self
    'cha_mẹ',       # 1 - parents
    'nhà',          # 2 - house/home
    'tên',          # 3 - name
    'ông'           # 4 - grandfather
]

LABELS_DISPLAY = [
    'ban than',    
    'cha me',    
    'nha',          
    'ten',          
    'ong'          
]

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

POSE_LANDMARKS = [
    mp_holistic.PoseLandmark.LEFT_SHOULDER,
    mp_holistic.PoseLandmark.LEFT_ELBOW,
    mp_holistic.PoseLandmark.LEFT_WRIST,
    mp_holistic.PoseLandmark.RIGHT_SHOULDER,
    mp_holistic.PoseLandmark.RIGHT_ELBOW,
    mp_holistic.PoseLandmark.RIGHT_WRIST,
]


# ============== MODEL DEFINITION ==============
class LSTMClassifier(nn.Module):
    def __init__(self, input_size=144, hidden_size=128, num_layers=2, num_classes=10):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, bidirectional=True, dropout=0.2
        )
        self.layernorm = nn.LayerNorm(hidden_size * 2)
        self.attn = nn.Linear(hidden_size * 2, 1)
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.layernorm(out)
        attn_weights = torch.softmax(self.attn(out), dim=1)
        out = (attn_weights * out).sum(dim=1)
        out = self.dropout(out)
        return self.fc(out)


# ============== CAMERA HELPER ==============
def safe_open_camera(primary_id=0, retries=3, delay=1.5, target_fps=30):
    """
    Thử mở webcam an toàn, fallback qua nhiều ID (0, 1, 2).
    - retries: số lần thử lại mỗi ID
    - delay: thời gian nghỉ giữa các lần thử
    - target_fps: FPS mục tiêu (default: 30)
    """
    for cam_id in [primary_id, 1, 2]:
        for i in range(retries):
            print(f"📷 Đang thử mở camera ID {cam_id} (lần {i+1}/{retries})...")
            cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)
            time.sleep(0.5)
            if cap.isOpened():
                # kiểm tra xem có đọc được frame thật không
                ret, _ = cap.read()
                if ret:
                    # ✅ Chuẩn hóa FPS về 30
                    cap.set(cv2.CAP_PROP_FPS, target_fps)
                    
                    # Đọc FPS thực tế sau khi set
                    actual_fps = cap.get(cv2.CAP_PROP_FPS)
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    
                    print(f"✅ Mở camera thành công (ID {cam_id})!")
                    print(f"📹 Resolution: {width}x{height}")
                    print(f"🎬 FPS: {actual_fps:.1f} (target: {target_fps})")
                    return cap
                else:
                    print(f"⚠️ Camera ID {cam_id} mở được nhưng không đọc được frame.")
                    cap.release()
            else:
                print(f"⚠️ Không mở được camera ID {cam_id}, thử lại sau {delay}s...")
                cap.release()
                time.sleep(delay)

    print(" Không thể mở camera sau nhiều lần thử.")
    print(" Gợi ý:")
    print("   - Kiểm tra quyền truy cập camera trong Settings > Privacy > Camera.")
    print("   - Đảm bảo không có ứng dụng nào khác đang dùng camera (Zoom, OBS, Teams...).")
    print("   - Thử khởi động lại máy hoặc đổi cổng USB nếu dùng webcam rời.")
    return None


# ============== MODEL & FEATURE EXTRACTION ==============
def load_lstm_model(model_path, device="cpu"):
    model = LSTMClassifier(
        input_size=INPUT_FEATURES,
        hidden_size=HIDDEN_DIM,
        num_layers=2,
        num_classes=TOT_ACTION_CLASSES
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    print(f"✅ Model loaded: {model_path}")
    return model


def extract_frame_keypoints(results, prev_arm, prev_left, prev_right, alpha=0.5):
    """
    Trích xuất keypoints từ pose (arm) và hands - GIỐNG HỆT CODE TRAINING
    """
    # --- Arm (6 landmarks) ---
    arm_points = np.zeros((6, 3))
    if results.pose_landmarks:
        pose = results.pose_landmarks.landmark
        for i, lm_idx in enumerate(POSE_LANDMARKS):
            lm = pose[lm_idx.value]
            arm_points[i] = [lm.x, lm.y, lm.z]
        if prev_arm is not None:
            arm_points = alpha * arm_points + (1 - alpha) * prev_arm
        prev_arm = arm_points
    elif prev_arm is not None:
        arm_points = prev_arm

    # --- Hands (21 landmarks × 2) ---
    def get_hand_landmarks(hand_lms, prev):
        if hand_lms:
            arr = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms.landmark])
            if prev is not None:
                arr = alpha * arr + (1 - alpha) * prev
            return arr
        elif prev is not None:
            return prev
        else:
            return np.zeros((21, 3))

    left = get_hand_landmarks(results.left_hand_landmarks, prev_left)
    right = get_hand_landmarks(results.right_hand_landmarks, prev_right)
    prev_left, prev_right = left, right

    # Concatenate: arm (6×3) + left hand (21×3) + right hand (21×3) = 144 features
    frame_kp = np.concatenate([arm_points, left, right]).flatten()
    return frame_kp, prev_arm, prev_left, prev_right


def draw_landmarks_on_frame(frame, results):
    """
    Chỉ vẽ 6 điểm ARM (vai, khuỷu tay, cổ tay) và HAND landmarks.
    KHÔNG vẽ face landmarks và các pose landmarks khác (chân, thân, đầu).
    """
    if results.pose_landmarks:
        # Chỉ vẽ 6 điểm arm - KHÔNG vẽ toàn bộ pose
        pose = results.pose_landmarks.landmark
        h, w, _ = frame.shape
        
        # Vẽ các điểm arm
        for lm_idx in POSE_LANDMARKS:
            lm = pose[lm_idx.value]
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
        
        # Vẽ các đường nối arm
        def draw_line(idx1, idx2):
            lm1 = pose[POSE_LANDMARKS[idx1].value]
            lm2 = pose[POSE_LANDMARKS[idx2].value]
            pt1 = (int(lm1.x * w), int(lm1.y * h))
            pt2 = (int(lm2.x * w), int(lm2.y * h))
            cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
        
        # Left arm: shoulder -> elbow -> wrist
        draw_line(0, 1)  # LEFT_SHOULDER -> LEFT_ELBOW
        draw_line(1, 2)  # LEFT_ELBOW -> LEFT_WRIST
        
        # Right arm: shoulder -> elbow -> wrist
        draw_line(3, 4)  # RIGHT_SHOULDER -> RIGHT_ELBOW
        draw_line(4, 5)  # RIGHT_ELBOW -> RIGHT_WRIST
    
    # Vẽ hand landmarks
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.left_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style()
        )
    
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.right_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style()
        )


# ============== MAIN INFERENCE LOOP ==============
def run_webcam_inference():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lstm_model = load_lstm_model(MODEL_PATH, device=device)

    # ✅ Mở camera với FPS chuẩn hóa 30 FPS
    cap = safe_open_camera(CAMERA_ID, retries=3, delay=1.2, target_fps=30)
    if cap is None:
        return

    # ✅ Khởi tạo Holistic GIỐNG CODE TRAINING
    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=2,  # Giống code training
        min_detection_confidence=0.6,  # Giống code training
        min_tracking_confidence=0.7,  # Giống code training
        enable_segmentation=False,
        refine_face_landmarks=False
    )

    buffer_queue = deque(maxlen=WINDOW_SIZE)
    prev_arm = prev_left = prev_right = None
    
    # Prediction smoothing - lưu lại N predictions gần nhất
    prediction_history = deque(maxlen=PREDICTION_HISTORY_SIZE)
    
    # Stable action - action hiện tại đang hiển thị
    stable_action = None
    stable_confidence = 0.0
    
    frame_count = 0
    
    # ✅ Khởi tạo biến FPS tracking
    fps_frame_count = 0
    fps_start_time = time.time()
    real_fps = 0.0

    print("\n============================")
    print("Vietnamese Sign Language Recognition")
    print("Press 'q' to quit | 'r' to reset buffer")
    print("============================\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Không đọc được frame từ camera.")
            break

        frame_count += 1
        fps_frame_count += 1
        
        # ✅ Tính FPS thực tế mỗi 30 frames
        if fps_frame_count >= 30:
            fps_elapsed = time.time() - fps_start_time
            real_fps = 30 / fps_elapsed
            fps_start_time = time.time()
            fps_frame_count = 0
        
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)

        # Extract keypoints và thêm vào buffer
        frame_kp, prev_arm, prev_left, prev_right = extract_frame_keypoints(
            results, prev_arm, prev_left, prev_right, alpha=SMOOTHING_ALPHA
        )
        buffer_queue.append(frame_kp)

        # Predict khi buffer đã đầy
        if len(buffer_queue) == WINDOW_SIZE:
            model_input = torch.tensor(np.array(buffer_queue, dtype=np.float32)).unsqueeze(0).to(device)
            with torch.no_grad():
                y_pred = lstm_model(model_input)
                prob = F.softmax(y_pred, dim=1)
                pred_idx = prob.argmax(dim=1).item()
                pred_confidence = prob.max().item()
            
            # Chỉ thêm vào history nếu confidence đủ cao
            if pred_confidence >= CONFIDENCE_THRESHOLD:
                predicted_label = LABELS[pred_idx]
                prediction_history.append((predicted_label, pred_confidence))
            
            # Áp dụng majority voting để làm mượt prediction
            if len(prediction_history) >= 5:  # Cần ít nhất 5 predictions
                # Đếm số lần xuất hiện của mỗi action
                action_counts = {}
                total_confidence = {}
                
                for action, conf in prediction_history:
                    action_counts[action] = action_counts.get(action, 0) + 1
                    total_confidence[action] = total_confidence.get(action, 0) + conf
                
                # Tìm action xuất hiện nhiều nhất
                most_common_action = max(action_counts, key=action_counts.get)
                occurrence_ratio = action_counts[most_common_action] / len(prediction_history)
                avg_confidence = total_confidence[most_common_action] / action_counts[most_common_action]
                
                # Chỉ cập nhật stable_action nếu:
                # 1. Action mới xuất hiện >= 50% trong history
                # 2. HOẶC chưa có stable_action
                if occurrence_ratio >= STABLE_ACTION_THRESHOLD or stable_action is None:
                    stable_action = most_common_action
                    stable_confidence = avg_confidence
                    
                    # ✅ Reset buffer sau khi predict ra label
                    print(f"✅ Predicted: {stable_action} (conf: {stable_confidence:.2%}) - Resetting buffer...")
                    buffer_queue.clear()
                    prediction_history.clear()
                    prev_arm = prev_left = prev_right = None

        draw_landmarks_on_frame(frame, results)

        # ✅ Hiển thị FPS trên màn hình
        y_offset = 30
        cv2.putText(frame, f'Buffer: {len(buffer_queue)}/{WINDOW_SIZE} | FPS: {real_fps:.1f}', (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        y_offset += 30

        if stable_action and len(buffer_queue) == WINDOW_SIZE:
            # Màu xanh nếu confidence cao, vàng nếu trung bình
            color = (0, 255, 0) if stable_confidence > 0.75 else (0, 255, 255)
            
            # ✅ Hiển thị tên không dấu
            # Tìm index của action trong LABELS, rồi lấy tên không dấu từ LABELS_DISPLAY
            action_idx = LABELS.index(stable_action) if stable_action in LABELS else -1
            display_name = LABELS_DISPLAY[action_idx].upper() if action_idx >= 0 else stable_action.upper()
            
            cv2.putText(frame, f'Action: {display_name}', (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            y_offset += 30
            cv2.putText(frame, f'Confidence: {stable_confidence*100:.1f}%', (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        else:
            status_text = 'Status: Filling buffer...' if len(buffer_queue) < WINDOW_SIZE else 'Status: Analyzing...'
            cv2.putText(frame, status_text, (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        cv2.imshow("Vietnamese Sign Language Recognition", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("👋 Exiting...")
            break
        elif key == ord('r'):
            buffer_queue.clear()
            prediction_history.clear()
            prev_arm = prev_left = prev_right = None
            stable_action = None
            stable_confidence = 0.0
            print("🔄 Buffer reset!")

    cap.release()
    cv2.destroyAllWindows()
    holistic.close()
    print("Done!")


if __name__ == "__main__":
    run_webcam_inference()
