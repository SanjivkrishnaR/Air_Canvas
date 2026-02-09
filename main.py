import cv2
import numpy as np
from collections import deque

from gesture_detector import GestureDetector


# 🎨 Colors
COLORS = {
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
    "red": (0, 0, 255),
}

BRUSH_THICKNESS = 6
ERASER_THICKNESS = 35


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("Camera not accessible")
        return

    detector = GestureDetector()

    canvas = None
    prev_point = None
    draw_color = COLORS["blue"]

    history = deque(maxlen=10)  # Undo support

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            if canvas is None:
                canvas = np.zeros_like(frame)

            result = detector.process(frame)

            if result.landmarks:
                detector.draw_hand_annotations(frame, result.landmarks)

            cursor = result.cursor
            gesture = result.gesture

            # 🎨 Color selection
            if gesture in COLORS:
                draw_color = COLORS[gesture]

            # ✏️ Drawing
            if gesture in COLORS and cursor:
                if prev_point is None:
                    prev_point = cursor
                cv2.line(canvas, prev_point, cursor, draw_color, BRUSH_THICKNESS)
                prev_point = cursor
                history.append(canvas.copy())

            # 🧽 Eraser
            elif gesture == "fist" and cursor:
                if prev_point is None:
                    prev_point = cursor
                cv2.line(canvas, prev_point, cursor, (0, 0, 0), ERASER_THICKNESS)
                prev_point = cursor
                history.append(canvas.copy())

            else:
                prev_point = None

            # 🖐 Clear
            if gesture == "clear":
                canvas[:] = 0
                history.clear()

            # 🖥 Overlay
            overlay = cv2.addWeighted(frame, 0.5, canvas, 0.5, 0)

            if cursor:
                cv2.circle(overlay, cursor, 8, draw_color, -1)

            cv2.putText(
                overlay,
                f"Gesture: {gesture.upper()}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            cv2.putText(
                overlay,
                "B=Blue | G=Green | R=Red | Fist=Eraser | Palm=Clear | U=Undo | S=Save | Q=Quit",
                (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )

            cv2.imshow("Air Canvas", overlay)
            cv2.imshow("Canvas", canvas)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("u") and history:
                canvas = history.pop()
            elif key == ord("s"):
                cv2.imwrite("air_canvas_output.png", canvas)
                print("Saved as air_canvas_output.png")

    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
