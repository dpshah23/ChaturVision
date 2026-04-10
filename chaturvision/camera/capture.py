from __future__ import annotations

import cv2


class CameraCapture:
    def __init__(self, source: int | str = 0) -> None:
        self.source = source
        self.cap = cv2.VideoCapture(source)

    def read(self):
        ok, frame = self.cap.read()
        return ok, frame

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
