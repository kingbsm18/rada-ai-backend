# backend/utils.py
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple
import time
import random


def draw_boxes(
    frame: np.ndarray, 
    detections: List[Dict], 
    class_names: List[str], 
    conf_threshold: float = 0.4
) -> np.ndarray:
    """
    Draw bounding boxes and labels on frame.
    
    Args:
        frame: Input frame
        detections: List of detection dictionaries
        class_names: List of class names
        conf_threshold: Minimum confidence threshold for drawing
    
    Returns:
        Frame with drawn boxes and labels
    """
    for detection in detections:
        if detection["confidence"] < conf_threshold:
            continue
            
        bbox = detection["bbox"]
        class_id = detection["class_id"]
        class_name = class_names[class_id]
        confidence = detection["confidence"]
        
        # Get color for this class
        color = get_color_for_class(class_id)
        
        # Draw bounding box
        cv2.rectangle(
            frame, 
            (bbox[0], bbox[1]), 
            (bbox[2], bbox[3]), 
            color, 
            2
        )
        
        # Draw label
        label = f"{class_name}: {confidence:.2f}"
        if "id" in detection and detection["id"] != -1:
            label = f"ID{detection['id']}: {label}"
            
        cv2.putText(
            frame,
            label,
            (bbox[0], bbox[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA
        )
    
    return frame


def get_color_for_class(class_id: int) -> Tuple[int, int, int]:
    """Generate consistent color for given class ID."""
    # Use a deterministic color scheme based on class ID
    random.seed(class_id)
    color = (
        random.randint(0, 255),
        random.randint(0, 255),
        random.randint(0, 255)
    )
    random.seed()  # Reset seed for other uses
    return color


def calculate_fps(elapsed_time: float, frame_count: int) -> float:
    """Calculate frames per second."""
    if elapsed_time <= 0:
        return 0.0
    return frame_count / elapsed_time


def get_video_info(cap: cv2.VideoCapture) -> Dict[str, Any]:
    """Get video capture information."""
    if not cap.isOpened():
        return {}
    
    return {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "codec": int(cap.get(cv2.CAP_PROP_FOURCC)),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    }


def resize_with_aspect_ratio(
    image: np.ndarray, 
    target_width: int, 
    target_height: int
) -> np.ndarray:
    """Resize image while maintaining aspect ratio."""
    h, w = image.shape[:2]
    scale = min(target_width / w, target_height / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Create black canvas and paste resized image in center
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    y_offset = (target_height - new_h) // 2
    x_offset = (target_width - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    
    return canvas


def encode_image_to_base64(image: np.ndarray) -> str:
    """Encode OpenCV image to base64 string."""
    _, buffer = cv2.imencode('.jpg', image)
    return base64.b64encode(buffer).decode('utf-8')


def decode_base64_to_image(base64_str: str) -> np.ndarray:
    """Decode base64 string to OpenCV image."""
    image_data = base64.b64decode(base64_str)
    np_array = np.frombuffer(image_data, np.uint8)
    return cv2.imdecode(np_array, cv2.IMREAD_COLOR)