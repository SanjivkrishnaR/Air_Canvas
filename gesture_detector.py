from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class GestureResult:
    cursor: Optional[Tuple[int, int]]
    gesture: str
    landmarks: Optional[list]


class GestureDetector:
    def __init__(self) -> None:
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )
        self.mp_draw = mp.solutions.drawing_utils

    def process(self, frame) -> GestureResult:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)

        if not result.multi_hand_landmarks:
            return GestureResult(None, "idle", None)

        landmarks = result.multi_hand_landmarks[0]
        h, w, _ = frame.shape

        def lm(i):
            return landmarks.landmark[i]

        fingers = [
            lm(8).y < lm(6).y,    # Index
            lm(12).y < lm(10).y,  # Middle
            lm(16).y < lm(14).y,  # Ring
            lm(20).y < lm(18).y,  # Pinky
        ]

        x = int(lm(8).x * w)
        y = int(lm(8).y * h)
        cursor = (x, y)

        if fingers == [1, 0, 0, 0]:
            gesture = "blue"
        elif fingers == [1, 1, 0, 0]:
            gesture = "green"
        elif fingers == [1, 1, 1, 0]:
            gesture = "red"
        elif fingers == [0, 0, 0, 0]:
            gesture = "fist"
        elif fingers == [1, 1, 1, 1]:
            gesture = "clear"
        else:
            gesture = "idle"

        return GestureResult(cursor, gesture, landmarks)

    def draw_hand_annotations(self, frame, landmarks) -> None:
        self.mp_draw.draw_landmarks(
            frame, landmarks, self.mp_hands.HAND_CONNECTIONS
        )

    def close(self) -> None:
        self.hands.close()
