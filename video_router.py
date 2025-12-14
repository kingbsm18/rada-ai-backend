# backend/video_router.py
from fastapi import APIRouter, HTTPException, Depends
from typing import Dict, Any
import base64
import cv2
import numpy as np

from inference import InferenceEngine
from preset_manager import PresetManager

router = APIRouter(prefix="/video", tags=["video"])

# Global inference engine instance
inference_engine = None
preset_manager = PresetManager()


def get_inference_engine():
    """Dependency to get the inference engine instance."""
    global inference_engine
    if inference_engine is None:
        inference_engine = InferenceEngine(preset_manager)
    return inference_engine


@router.post("/start")
async def start_video_processing(
    mode: str, 
    tier: str, 
    video_source: str = "0"
) -> Dict[str, Any]:
    """
    Start video processing with specified preset.
    
    Args:
        mode: One of ['school', 'restaurant', 'surveillance', 'construction']
        tier: One of ['standard', 'premium']
        video_source: Webcam index (0, 1) or RTSP URL
    
    Returns:
        Status and configuration
    """
    try:
        # Get preset configuration
        config = preset_manager.get_preset(mode, tier)
        
        # Initialize inference engine
        engine = get_inference_engine()
        engine.load_model(config)
        
        # Start video processing
        success = engine.start(video_source)
        if not success:
            raise HTTPException(status_code=500, detail="Failed to start video processing")
        
        return {
            "status": "started",
            "config": config,
            "video_source": video_source,
            "stats": engine.get_stats()
        }
    except KeyError as e:
        raise HTTPException(status_code=404, detail=f"Config not found: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/stop")
async def stop_video_processing() -> Dict[str, Any]:
    """Stop video processing."""
    try:
        engine = get_inference_engine()
        engine.stop()
        return {"status": "stopped"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/frame")
async def get_processed_frame() -> Dict[str, Any]:
    """
    Get processed frame with detections.
    
    Returns:
        Base64 encoded image and detection data
    """
    try:
        engine = get_inference_engine()
        if not engine.is_running:
            raise HTTPException(status_code=400, detail="Inference engine not running")
        
        frame, detections = engine.process_frame()
        if frame is None:
            raise HTTPException(status_code=400, detail="No frame available")
        
        # Encode frame as JPEG
        _, buffer = cv2.imencode('.jpg', frame)
        frame_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return {
            "status": "success",
            "frame": frame_base64,
            "detections": detections,
            "stats": engine.get_stats()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stats")
async def get_inference_stats() -> Dict[str, Any]:
    """Get current inference statistics."""
    try:
        engine = get_inference_engine()
        return engine.get_stats()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))