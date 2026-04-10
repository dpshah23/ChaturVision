from __future__ import annotations

import argparse

import cv2

from chaturvision.config.settings import PipelineSettings
from chaturvision.pipeline import ChaturVisionPipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the ChaturVision live pipeline")
    parser.add_argument("--source", default=0, help="Camera index or video path")
    parser.add_argument("--stockfish", default=None, help="Path to Stockfish executable")
    args = parser.parse_args()

    settings = PipelineSettings()
    if args.stockfish:
        settings.stockfish_path = args.stockfish

    source = int(args.source) if str(args.source).isdigit() else args.source
    capture = cv2.VideoCapture(source)
    pipeline = ChaturVisionPipeline(settings)

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        result = pipeline.process_frame(frame)
        cv2.imshow("ChaturVision", frame)
        if result.move:
            print(result.move, result.evaluation)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
