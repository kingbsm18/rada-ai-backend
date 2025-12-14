# backend/inference.py
import cv2
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
from pathlib import Path
import time
from ultralytics import YOLO
from collections import deque

from preset_manager import PresetManager
from utils import draw_boxes, calculate_fps, get_color_for_class


class InferenceEngine:
    """
    Real-time inference engine for RADA AI.
    Handles video input, object detection, tracking, and frame rendering.
    """

    def __init__(self, preset_manager: PresetManager):
        self.preset_manager = preset_manager
        self.model: Optional[YOLO] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_running = False
        self.fps_counter = 0
        self.last_frame_time = 0
        self.frame_queue = deque(maxlen=30)
        self.detections_buffer = deque(maxlen=30)
        self.tracker = None
        self.current_config: Dict[str, Any] = {}
        self.video_source: str = ""
        self.frame_width = 640
        self.frame_height = 480

    def load_model(self, config: Dict[str, Any]) -> bool:
        """
        Load YOLO model based on configuration.

        Args:
            config: Configuration dictionary from PresetManager

        Returns:
            True if model loaded successfully
        """
        try:
            # Resolve model path relative to backend directory
            backend_dir = Path(__file__).parent
            models_dir = backend_dir.parent / "models"
            model_filename = config["model"]
            model_path = models_dir / model_filename

            # Fallback to absolute path if relative path fails (for local dev)
            if not model_path.exists():
                fallback_path = Path(r"C:\Users\msi\Downloads\RADA AI MVP\backend\models") / model_filename
                if fallback_path.exists():
                    model_path = fallback_path

            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")

            self.model = YOLO(str(model_path))
            self.current_config = config.copy()
            self.frame_width = config.get("imgsz", 640)
            self.frame_height = int(self.frame_width * 0.75)
            
            if config.get("tracking", False):
                self._init_tracker()
            
            return True
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")

    def _init_tracker(self):
        """Initialize object tracker (simple tracking for MVP)."""
        self.tracker_id = 0
        self.tracked_objects = {}

    def start(self, video_source: str = "0") -> bool:
        """
        Start video processing pipeline.

        Args:
            video_source: Webcam index (0, 1) or RTSP URL

        Returns:
            True if started successfully
        """
        try:
            if self.is_running:
                self.stop()

            source = int(video_source) if video_source.isdigit() else video_source
            self.cap = cv2.VideoCapture(source)
            
            if not self.cap.isOpened():
                raise RuntimeError(f"Failed to open video source: {source}")

            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)

            self.video_source = video_source
            self.is_running = True
            self.last_frame_time = time.time()
            self.fps_counter = 0

            return True
        except Exception as e:
            raise RuntimeError(f"Failed to start inference: {e}")

    def stop(self):
        """Stop video processing and release resources."""
        self.is_running = False
        if self.cap:
            self.cap.release()
            self.cap = None

    def process_frame(self) -> Tuple[Optional[np.ndarray], List[Dict]]:
        """
        Process a single frame from video source.

        Returns:
            Tuple of (processed_frame, detections)
        """
        if not self.is_running or not self.cap:
            return None, []

        ret, frame = self.cap.read()
        if not ret:
            return None, []

        frame_resized = cv2.resize(frame, (self.frame_width, self.frame_height))
        current_time = time.time()
        self.fps_counter += 1
        fps = calculate_fps(current_time - self.last_frame_time, self.fps_counter)
        self.last_frame_time = current_time

        results = self.model.predict(
            frame_resized,
            conf=self.current_config.get("conf_threshold", 0.4),
            iou=self.current_config.get("iou_threshold", 0.45),
            imgsz=self.current_config.get("imgsz", 640),
            classes=self.current_config.get("classes", None),
            verbose=False
        )

        detections = []
        if len(results) > 0 and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            scores = results[0].boxes.conf.cpu().numpy()
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)

            for i, box in enumerate(boxes):
                x1, y1, x2, y2 = map(int, box)
                score = float(scores[i])
                class_id = int(class_ids[i])

                tracked_id = self._track_object(x1, y1, x2, y2, class_id, score) if self.current_config.get("tracking", False) else -1

                detection = {
                    "id": tracked_id,
                    "class_id": class_id,
                    "class_name": self.model.names[class_id],
                    "confidence": score,
                    "bbox": [x1, y1, x2, y2],
                    "timestamp": current_time
                }
                detections.append(detection)

        frame_with_boxes = frame_resized.copy()
        if detections:
            frame_with_boxes = draw_boxes(
                frame_with_boxes,
                detections,
                self.model.names,
                self.current_config.get("conf_threshold", 0.4)
            )

        cv2.putText(
            frame_with_boxes,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        latency = (time.time() - current_time) * 1000
        cv2.putText(
            frame_with_boxes,
            f"Latency: {latency:.1f}ms",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        return frame_with_boxes, detections

    def _track_object(self, x1: int, y1: int, x2: int, y2: int, class_id: int, confidence: float) -> int:
        """Simple object tracking implementation."""
        current_time = time.time()
        new_tracked_objects = {}

        for obj_id, obj_data in self.tracked_objects.items():
            obj_bbox = obj_data["bbox"]
            obj_class = obj_data["class_id"]
            obj_conf = obj_data["confidence"]
            obj_last_seen = obj_data["last_seen"]

            iou = self._calculate_iou([x1, y1, x2, y2], obj_bbox)
            
            if iou > 0.3 and class_id == obj_class and confidence > obj_conf * 0.8:
                new_tracked_objects[obj_id] = {
                    "bbox": [x1, y1, x2, y2],
                    "class_id": class_id,
                    "confidence": confidence,
                    "last_seen": current_time
                }
                return obj_id

        self.tracker_id += 1
        new_tracked_objects[self.tracker_id] = {
            "bbox": [x1, y1, x2, y2],
            "class_id": class_id,
            "confidence": confidence,
            "last_seen": current_time
        }

        for obj_id in list(new_tracked_objects.keys()):
            if current_time - new_tracked_objects[obj_id]["last_seen"] > 3.0:
                del new_tracked_objects[obj_id]

        self.tracked_objects = new_tracked_objects
        return self.tracker_id

    def _calculate_iou(self, box1: List[int], box2: List[int]) -> float:
        """Calculate Intersection over Union between two bounding boxes."""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2

        x1_int = max(x1_1, x1_2)
        y1_int = max(y1_1, y1_2)
        x2_int = min(x2_1, x2_2)
        y2_int = min(y2_1, y2_2)

        if x1_int >= x2_int or y1_int >= y2_int:
            return 0.0

        intersection_area = (x2_int - x1_int) * (y2_int - y1_int)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = area1 + area2 - intersection_area

        return intersection_area / union_area

    def get_stats(self) -> Dict[str, Any]:
        """Get current inference statistics."""
        return {
            "is_running": self.is_running,
            "video_source": self.video_source,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "fps": calculate_fps(time.time() - self.last_frame_time, self.fps_counter),
            "tracked_objects": len(self.tracked_objects),
            "config": self.current_config
        }