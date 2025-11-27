# eyetracking.py

import cv2
import mediapipe as mp

class EyeTracker:
    def __init__(self, detectionCon=0.5, trackCon=0.5):
        self.mpFaceMesh = mp.solutions.face_mesh
        self.faceMesh = self.mpFaceMesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=detectionCon,
            min_tracking_confidence=trackCon
        )

    def trackEyes(self, img):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.faceMesh.process(imgRGB)
        eyes_info = {}

        if results.multi_face_landmarks:
            for faceLms in results.multi_face_landmarks:
                # For simplicity, just return landmark positions
                h, w, c = img.shape
                eyes_info['left_eye'] = [(int(faceLms.landmark[i].x*w),
                                          int(faceLms.landmark[i].y*h)) for i in range(33, 42)]
                eyes_info['right_eye'] = [(int(faceLms.landmark[i].x*w),
                                           int(faceLms.landmark[i].y*h)) for i in range(133, 142)]
        return eyes_info
