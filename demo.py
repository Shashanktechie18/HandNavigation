# demo.py

import os
# Suppress TensorFlow / Mediapipe warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import logging
logging.getLogger('absl').setLevel(logging.ERROR)

import cv2
import time

# Import your modules
from handTrackingModule import HandDetector
from eyetracking import EyeTracker
from mousepointercontroller import MouseController
from poseTrackingModule import PoseDetector

def main():
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open webcam")
        return

    # Initialize modules
    hand_detector = HandDetector()
    eye_tracker = EyeTracker()
    mouse_controller = MouseController()
    pose_detector = PoseDetector()

    pTime = 0

    while True:
        success, img = cap.read()
        if not success:
            print("Failed to grab frame")
            break

        # --- Hand Tracking ---
        img = hand_detector.findHands(img)
        hand_lm_list = hand_detector.findPosition(img)

        # --- Eye Tracking ---
        eyes_info = eye_tracker.trackEyes(img)

        # --- Pose Tracking ---
        img = pose_detector.findPose(img)
        pose_lm_list = pose_detector.findPosition(img)

        # --- Mouse Control ---
        if hand_lm_list:
            mouse_controller.controlMouse(hand_lm_list, eyes_info)

        # --- Display FPS ---
        cTime = time.time()
        fps = 1 / (cTime - pTime) if cTime != pTime else 0
        pTime = cTime
        cv2.putText(img, f'FPS: {int(fps)}', (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # --- Show video feed ---
        cv2.imshow("Demo - Hand & Eye Tracking", img)

        # Exit when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
