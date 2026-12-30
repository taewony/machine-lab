"""
10_object_detection / 05_yolov8_pose.py
원본 참고 / Original: 09_Object_Detection/예제 9.25~9.30 YOLOv8 모델 실습.ipynb
병합 및 수정 / Merged & Fixed:
- 중복된 3개의 VideoCapture 루프를 `--mode raw|boxes|pose` 단일 스크립트로 통합.
- `ultralytics.yolo.utils.plotting` (구버전) -> `ultralytics.utils.plotting` (최신) 경로 수정.
- `predict()`가 인자 iou/conf를 무시하고 0.7/0.25를 하드코딩하던 버그 수정.
- `capture.read()`의 `ret` 반환값 검사 추가.

필요 패키지 / Required packages:
  uv pip install ultralytics opencv-python

실행 / Run:
  uv run --no-sync python torch_lab/pytorch_step_by_step/10_object_detection/05_yolov8_pose.py --source path/to/video.mp4 --mode pose
"""

import argparse
from pathlib import Path

import torch


def draw_boxes(result, frame):
    import cv2  # type: ignore

    for box in result.boxes:
        x1, y1, x2, y2, _, _ = box.data.squeeze().cpu().numpy()
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
    return frame


def draw_keypoints(result, frame):
    import cv2  # type: ignore
    from ultralytics.utils.plotting import Annotator  # type: ignore

    annotator = Annotator(frame, line_width=1)
    if result.keypoints is None:
        return frame
    for kps in result.keypoints:
        pts = kps.data.squeeze()
        annotator.kpts(pts)
        for idx, (x, y, score) in enumerate(pts.cpu().numpy()):
            if score > 0.5:
                cv2.circle(frame, (int(x), int(y)), 3, (0, 0, 255), cv2.FILLED)
                cv2.putText(frame, str(idx), (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="yolov8m-pose.pt")
    parser.add_argument("--source", type=Path, required=True, help="Video file path")
    parser.add_argument("--mode", choices=["raw", "boxes", "pose"], default="pose")
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    import cv2  # type: ignore
    from ultralytics import YOLO  # type: ignore

    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(args.weights)
    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video source: {args.source}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if args.mode in ("boxes", "pose"):
                result = model(source=frame, device=device, iou=args.iou, conf=args.conf, verbose=False)[0]
                frame = draw_boxes(result, frame)
                if args.mode == "pose":
                    frame = draw_keypoints(result, frame)
            cv2.imshow("YOLOv8 Frame", frame)
            if cv2.waitKey(10) >= 0:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
