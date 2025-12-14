# backend/api.py
import logging
from typing import Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from preset_manager import PresetManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RADA AI Backend API",
    description="Local API for RADA AI computer vision security platform",
    version="0.1.0"
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Vite default
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize preset manager
preset_manager = PresetManager()


class ConfigUpdateRequest(BaseModel):
    mode: str
    tier: str
    updates: Dict[str, Any]


class StartInferenceRequest(BaseModel):
    mode: str
    tier: str
    overrides: Dict[str, Any] = {}


@app.get("/config/{mode}/{tier}", response_model=Dict[str, Any])
async def get_config(mode: str, tier: str):
    """
    Retrieve preset configuration for given mode and tier.
    """
    try:
        config = preset_manager.get_preset(mode, tier)
        return config
    except KeyError as e:
        raise HTTPException(status_code=404, detail=f"Config not found: {e}")


@app.post("/config/update")
async def update_config(request: ConfigUpdateRequest):
    """
    Update in-memory preset configuration (non-persistent).
    """
    try:
        success = preset_manager.update_preset(
            request.mode, request.tier, request.updates
        )
        if not success:
            raise HTTPException(status_code=400, detail="Failed to update preset")
        return {"status": "success"}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected error updating config: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/start")
async def start_inference(request: StartInferenceRequest):
    """
    Placeholder endpoint for starting inference engine.
    Actual implementation will be added in next phase.
    """
    try:
        config = preset_manager.get_preset(request.mode, request.tier)
        config.update(request.overrides)
        
        # TODO: Initialize and start inference engine with config
        logger.info(f"Starting inference with config: {config}")
        
        return {
            "status": "started",
            "config": config
        }
    except KeyError as e:
        raise HTTPException(status_code=404, detail=f"Config not found: {e}")
    except Exception as e:
        logger.error(f"Failed to start inference: {e}")
        raise HTTPException(status_code=500, detail="Failed to start inference")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy"}