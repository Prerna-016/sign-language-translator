import cv2
import mediapipe as mp
import numpy as np
import csv
import os
import time

# Initialize MediaPipe Hands module
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)

# Create data directory if it doesn't exist
os.makedirs("data", exist_ok=True)
DATA_FILE = "data/landmarks.csv"

# Define target ASL letters and sample count per letter
LETTERS = ['THUMBSUP', 'THUMBSDOWN', 'CALL', 'ROCK', 'STOP']
SAMPLES_PER_LETTER = 200

# Initialize webcam
cap = cv2.VideoCapture(0)

for letter in LETTERS:
    # Prompt user to prepare hand gesture for current letter
    print(f"\n{'='*40}")
    print(f"  Current Letter: '{letter}'")
    print(f"  Position your hand in '{letter}' gesture")
    print(f"  Press ENTER when ready to start recording...")
    print(f"{'='*40}")
    input()

    print(f"Recording started! Keep your hand stable...")
    count = 0

    while count < SAMPLES_PER_LETTER:
        ret, frame = cap.read()
        if not ret:
            break

        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]

            # Draw hand landmarks with green color
            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),
                mp_draw.DrawingSpec(color=(0, 200, 0), thickness=2)
            )

            # Extract 21 landmarks (x, y, z) = 63 features per sample
            row = [letter]
            for lm in hand.landmark:
                row.extend([lm.x, lm.y, lm.z])

            # Append extracted features to CSV file
            with open(DATA_FILE, 'a', newline='') as f:
                csv.writer(f).writerow(row)
            count += 1

        # Display progress bar on screen
        progress = int((count / SAMPLES_PER_LETTER) * 100)
        bar = "█" * (progress // 5) + "░" * (20 - progress // 5)

        cv2.putText(frame, f"Letter: {letter}",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.putText(frame, f"Samples: {count}/{SAMPLES_PER_LETTER} ({progress}%)",
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"[{bar}]",
                    (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        cv2.putText(frame, "Press Q to skip current letter",
                    (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 255), 1)

        cv2.imshow("Sign Language Data Collection", frame)

        # Press Q to skip current letter
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print(f"  Letter '{letter}' skipped!")
            break

    print(f"Letter '{letter}' completed — {count} samples saved!")

# Release resources
cap.release()
cv2.destroyAllWindows()
print("\n" + "="*40)
print("All data collected successfully!")
print("Next step: py -3.10 2_train_model.py")
print("="*40)