import sys
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from PyQt6.QtCore import QThread, pyqtSignal, Qt, pyqtSlot
from PyQt6.QtGui import QImage, QPixmap, QFont, QColor
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, 
    QVBoxLayout, QHBoxLayout, QFrame, QGraphicsDropShadowEffect
)

# --- Standard MediaPipe Hand Connection Map ---
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (9, 10), (10, 11), (11, 12),           # Middle
    (13, 14), (14, 15), (15, 16),          # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17)              # Palm Base
]

# --- Background Worker Thread for Hand Tracking ---
class HandTrackingWorker(QThread):
    image_signal = pyqtSignal(QImage)
    translation_signal = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.running = True
        
        # Configure the modern MediaPipe Hand Landmarker Task
        hand_options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path='hand_landmarker.task'),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1
        )
        self.hand_detector = vision.HandLandmarker.create_from_options(hand_options)

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        while self.running:
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            hand_result = self.hand_detector.detect(mp_image)

            detected_state = "IDLE"

            if hand_result.hand_landmarks:
                for landmarks in hand_result.hand_landmarks:
                    coords = {}
                    for idx, lm in enumerate(landmarks):
                        cx, cy = int(lm.x * 640), int(lm.y * 480)
                        coords[idx] = (cx, cy)

                    # --- Open/Closed Finger Classification Logic ---
                    fingers = [
                        (8, 6),   # Index
                        (12, 10), # Middle
                        (16, 14), # Ring
                        (20, 18)  # Pinky
                    ]
                    
                    open_fingers_count = 0
                    for tip, base in fingers:
                        if coords[tip][1] < coords[base][1]: # Tip is above the base knuckle
                            open_fingers_count += 1
                    
                    # If fingers are curled down, it's a closed fist (STOP)
                    if open_fingers_count <= 1:
                        detected_state = "STOP"
                        skeleton_color = (0, 0, 239) # Red skeleton
                    else:
                        detected_state = "HELLO NABHAN"
                        skeleton_color = (56, 189, 248) # Cyan skeleton

                    # Draw Connected Skeleton Bones
                    for connection in HAND_CONNECTIONS:
                        start_idx, end_idx = connection
                        if start_idx in coords and end_idx in coords:
                            cv2.line(frame, coords[start_idx], coords[end_idx], (200, 200, 200), 2, cv2.LINE_AA)

                    # Draw Joint Dots
                    for idx, pt in coords.items():
                        dot_color = (243, 180, 56) if idx in [4, 8, 12, 16, 20] else skeleton_color
                        cv2.circle(frame, pt, 5, dot_color, -1, cv2.LINE_AA)

            self.translation_signal.emit(detected_state)

            h, w, ch = frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            self.image_signal.emit(qt_image.scaled(560, 420, Qt.AspectRatioMode.KeepAspectRatio))

        cap.release()

    def stop(self):
        self.running = False
        self.wait()


# --- Minimalist Two-Frame Interface Window ---
class ProfessionalSignGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Real-Time Translation Terminal")
        self.setMinimumSize(950, 480)
        
        self.setStyleSheet("""
            QMainWindow {
                background-color: #090d16;
            }
            QLabel {
                font-family: 'Segoe UI', Arial, sans-serif;
            }
        """)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(24, 24, 24, 24)
        main_layout.setSpacing(24)

        # ----------------- FRAME 1: Camera Input Panel -----------------
        self.camera_viewport = QLabel()
        self.camera_viewport.setFixedSize(560, 420)
        self.camera_viewport.setStyleSheet("""
            background-color: #020617; 
            border-radius: 16px; 
            border: 2px solid #1e293b;
        """)
        self.camera_viewport.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Subtle Drop Shadow Effect
        shadow1 = QGraphicsDropShadowEffect()
        shadow1.setBlurRadius(20)
        shadow1.setColor(QColor(0, 0, 0, 120))
        shadow1.setOffset(0, 6)
        self.camera_viewport.setGraphicsEffect(shadow1)
        
        main_layout.addWidget(self.camera_viewport)

        # ----------------- FRAME 2: Translation Output Panel -----------------
        self.output_card = QFrame()
        self.output_card.setObjectName("OutputCard")
        self.output_card.setFixedSize(340, 420)
        
        card_layout = QVBoxLayout(self.output_card)
        card_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        status_tag = QLabel("TRANSLATION")
        status_tag.setStyleSheet("color: #9ca3af; font-weight: 800; font-size: 12px; letter-spacing: 1.5px;")
        card_layout.addWidget(status_tag, alignment=Qt.AlignmentFlag.AlignCenter)

        self.word_display = QLabel("STARTING...")
        self.word_display.setFont(QFont("Segoe UI", 28, QFont.Weight.Bold))
        self.word_display.setStyleSheet("color: #f3f4f6; margin-top: 15px;")
        card_layout.addWidget(self.word_display, alignment=Qt.AlignmentFlag.AlignCenter)
        
        # Subtle Drop Shadow Effect
        shadow2 = QGraphicsDropShadowEffect()
        shadow2.setBlurRadius(20)
        shadow2.setColor(QColor(0, 0, 0, 120))
        shadow2.setOffset(0, 6)
        self.output_card.setGraphicsEffect(shadow2)
        
        main_layout.addWidget(self.output_card)

        # Apply default fallback stylesheet
        self.reset_card_style()

        # Start background hardware thread
        self.worker = HandTrackingWorker()
        self.worker.image_signal.connect(self.update_camera_feed)
        self.worker.translation_signal.connect(self.update_word_output)
        self.worker.start()

    def reset_card_style(self):
        self.output_card.setStyleSheet("""
            QFrame#OutputCard {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #111827, stop:1 #1f2937);
                border-radius: 16px; 
                border: 1px solid #374151;
            }
        """)

    @pyqtSlot(QImage)
    def update_camera_feed(self, image):
        self.camera_viewport.setPixmap(QPixmap.fromImage(image))

    @pyqtSlot(str)
    def update_word_output(self, translation):
        self.word_display.setText(translation)
        
        if translation == "HELLO NABHAN":
            # Extended Hand State: Emerald Green Gradient
            self.output_card.setStyleSheet("""
                QFrame#OutputCard {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #064e3b, stop:1 #022c22);
                    border-radius: 16px; 
                    border: 2px solid #10b981;
                }
            """)
            self.word_display.setStyleSheet("color: #34d399;")
            
        elif translation == "STOP":
            # Closed Fist State: Deep Crimson Red Gradient
            self.output_card.setStyleSheet("""
                QFrame#OutputCard {
                    background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #7f1d1d, stop:1 #450a0a);
                    border-radius: 16px; 
                    border: 2px solid #ef4444;
                }
            """)
            self.word_display.setStyleSheet("color: #f87171;")
            
        else:
            # Idle Default State
            self.reset_card_style()
            self.word_display.setStyleSheet("color: #9ca3af;")

    def closeEvent(self, event):
        self.worker.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ProfessionalSignGUI()
    window.show()
    sys.exit(app.exec())
