import cv2
import mediapipe as mp
import joblib
from collections import deque, Counter

#  Load model đã huấn luyện
loaded_model = joblib.load("model/xgboost.joblib")

# Tập nhãn: chữ số 0-9 và chữ cái a-z
unique_labels = [str(i) for i in range(10)] + [chr(i) for i in range(ord('a'), ord('z') + 1)]

# Khởi tạo Mediapipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Khởi tạo camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Không mở được camera")
    exit()

# Khởi tạo bộ nhớ làm mượt
recent_predictions = deque(maxlen=7)  # lưu 7 frame gần nhất để voting

# Vòng lặp đọc frame
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Không đọc được frame từ camera")
        break

    # Lật ngược để giống gương (tùy chọn)
    frame = cv2.flip(frame, 1)

    # Chuyển sang RGB cho Mediapipe
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    prediction = None
    handedness_label = None  # Lưu thông tin tay trái/phải

    # Nếu phát hiện bàn tay
    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            # Lấy thông tin tay trái/phải
            handedness_label = handedness.classification[0].label  # "Left" hoặc "Right"
            score = handedness.classification[0].score

            # Lấy 21 điểm (x, y)
            landmark_coords = []
            for lm in hand_landmarks.landmark:
                landmark_coords.append(lm.x)
                landmark_coords.append(lm.y)

            #Chuẩn hoá toạ độ
            if len(landmark_coords) == 42:
                x_coords = landmark_coords[::2]
                y_coords = landmark_coords[1::2]
                min_x, max_x = min(x_coords), max(x_coords)
                min_y, max_y = min(y_coords), max(y_coords)

                norm_x = [(x - min_x) / (max_x - min_x + 1e-6) for x in x_coords]
                norm_y = [(y - min_y) / (max_y - min_y + 1e-6) for y in y_coords]
                landmark_coords = [val for pair in zip(norm_x, norm_y) for val in pair]

                # Dự đoán và làm mượt
                pred_label = loaded_model.predict([landmark_coords])[0]
                recent_predictions.append(pred_label)
                prediction = Counter(recent_predictions).most_common(1)[0][0]

            # Vẽ landmark bàn tay
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Hiển thị kết quả
    if prediction is not None:
        text = f"{handedness_label or '?'} hand | Pred: {prediction}"
        cv2.putText(frame, text, (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    cv2.imshow("Hand Sign Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
