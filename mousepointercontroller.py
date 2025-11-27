# mousepointercontroller.py

import pyautogui

class MouseController:
    def __init__(self, screen_width=None, screen_height=None):
        self.screen_width, self.screen_height = pyautogui.size()
    
    def controlMouse(self, hand_lm_list, eyes_info=None):
        # Use tip of index finger (id=8) to move mouse
        if hand_lm_list:
            id, x, y = hand_lm_list[8]  # index finger tip
            # Convert webcam coordinates to screen coordinates
            screen_x = int(self.screen_width * x / 640)  # assuming webcam width=640
            screen_y = int(self.screen_height * y / 480)  # assuming webcam height=480
            pyautogui.moveTo(screen_x, screen_y)
