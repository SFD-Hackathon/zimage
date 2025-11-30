#!/usr/bin/env python3
"""
Production FastAPI server for Z-Image-Turbo image generation.
"""

import asyncio
import base64
import io
import json
import logging
import os
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from generate import load_pipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Global pipeline instance
pipe = None
generation_queue = asyncio.Queue()
is_generating = False

# Simple rate limiting (requests per IP per minute)
RATE_LIMIT = int(os.getenv("RATE_LIMIT", "10"))
rate_limit_store: dict[str, list[float]] = defaultdict(list)


# ============== Request/Response Models ==============

class GenerationRequest(BaseModel):
    """Request model for image generation."""
    prompt: Optional[str] = None
    width: int = Field(default=1024, ge=256, le=2048)
    height: int = Field(default=1024, ge=256, le=2048)
    steps: int = Field(default=8, ge=1, le=50)
    seed: Optional[int] = None

    class Config:
        extra = "allow"  # Allow extra fields like prompt_description

    def get_prompt_text(self) -> str:
        """Get prompt - either direct string or JSON stringified."""
        if self.prompt:
            return self.prompt

        # Check for any extra fields (like prompt_description)
        extra_data = {k: v for k, v in self.__dict__.items()
                      if k not in ('prompt', 'width', 'height', 'steps', 'seed')
                      and not k.startswith('_')}

        if extra_data:
            # Pass the JSON directly as a string to test model understanding
            return json.dumps(extra_data, indent=2)

        raise ValueError("No prompt provided")


class GenerationResponse(BaseModel):
    """Response model for image generation."""
    success: bool = True
    id: str
    prompt: str
    image_base64: str
    image_url: str
    generation_time: float
    width: int
    height: int
    steps: int
    seed: int
    timestamp: str


class StatusResponse(BaseModel):
    """Response model for server status."""
    status: str
    model: str
    model_loaded: bool
    is_generating: bool
    queue_length: int
    gpu_info: Optional[dict] = None


class ErrorResponse(BaseModel):
    """Response model for errors."""
    success: bool = False
    error: str
    detail: Optional[str] = None


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    timestamp: str


# ============== Helpers ==============

def get_gpu_info() -> Optional[dict]:
    """Get GPU memory info."""
    if torch.cuda.is_available():
        return {
            "name": torch.cuda.get_device_name(0),
            "memory_allocated_gb": round(torch.cuda.memory_allocated(0) / 1024**3, 2),
            "memory_reserved_gb": round(torch.cuda.memory_reserved(0) / 1024**3, 2),
            "memory_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        }
    return None


def check_rate_limit(client_ip: str) -> bool:
    """Check if client is within rate limit."""
    now = time.time()
    minute_ago = now - 60

    # Clean old entries
    rate_limit_store[client_ip] = [t for t in rate_limit_store[client_ip] if t > minute_ago]

    if len(rate_limit_store[client_ip]) >= RATE_LIMIT:
        return False

    rate_limit_store[client_ip].append(now)
    return True


def get_client_ip(request: Request) -> str:
    """Get client IP, considering proxies."""
    # Check for Cloudflare headers first
    if "cf-connecting-ip" in request.headers:
        return request.headers["cf-connecting-ip"]
    if "x-forwarded-for" in request.headers:
        return request.headers["x-forwarded-for"].split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# ============== App Setup ==============

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model on startup."""
    global pipe
    logger.info("Starting Z-Image-Turbo API server...")
    logger.info("Loading model (this may take a minute)...")

    try:
        pipe = load_pipeline(use_flash_attn=True, compile_model=False)
        logger.info("Model loaded successfully!")
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"VRAM: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB allocated")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

    yield

    # Cleanup
    logger.info("Shutting down...")
    pipe = None
    torch.cuda.empty_cache()


app = FastAPI(
    title="Z-Image-Turbo API",
    description="""
## Z-Image-Turbo Image Generation API

Generate high-quality images using the Z-Image-Turbo model.

### Features
- Text-to-image generation
- Supports both plain text and structured JSON prompts
- Configurable resolution (256-2048px)
- Adjustable inference steps
- Reproducible results with seed control

### Rate Limiting
- 10 requests per minute per IP (configurable)
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (gallery)
gallery_path = Path(__file__).parent / "gallery"
gallery_path.mkdir(exist_ok=True)
app.mount("/gallery", StaticFiles(directory=str(gallery_path), html=True), name="gallery")


# ============== Exception Handlers ==============

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": exc.detail},
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"success": False, "error": "Internal server error"},
    )


# ============== Endpoints ==============

@app.get("/", include_in_schema=False)
async def root():
    """Serve the gallery UI."""
    return FileResponse(gallery_path / "index.html")


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint for monitoring."""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
    )


@app.get("/api/status", response_model=StatusResponse, tags=["System"])
async def get_status():
    """Get detailed server status including GPU info."""
    return StatusResponse(
        status="ready" if pipe is not None and not is_generating else "busy" if is_generating else "loading",
        model="Z-Image-Turbo (Tongyi-MAI)",
        model_loaded=pipe is not None,
        is_generating=is_generating,
        queue_length=generation_queue.qsize(),
        gpu_info=get_gpu_info(),
    )


@app.get("/api/gallery", tags=["Gallery"])
async def get_gallery():
    """Get all generated images in the gallery."""
    gallery_json = gallery_path / "gallery.json"
    if gallery_json.exists():
        with open(gallery_json) as f:
            return json.load(f)
    return {"images": [], "total_images": 0}


@app.get("/api/gallery/{image_id}", tags=["Gallery"])
async def get_image_details(image_id: str):
    """Get details of a specific image by ID."""
    gallery_json = gallery_path / "gallery.json"
    if not gallery_json.exists():
        raise HTTPException(status_code=404, detail="Gallery not found")

    with open(gallery_json) as f:
        data = json.load(f)

    for img in data.get("images", []):
        if img["id"] == image_id:
            return {"success": True, "image": img}

    raise HTTPException(status_code=404, detail="Image not found")


@app.get("/i/{image_id}", tags=["Gallery"], include_in_schema=False)
async def get_image_page(image_id: str, req: Request):
    """Serve a standalone page for a single image."""
    gallery_json = gallery_path / "gallery.json"
    if not gallery_json.exists():
        raise HTTPException(status_code=404, detail="Gallery not found")

    with open(gallery_json) as f:
        data = json.load(f)

    image_data = None
    for img in data.get("images", []):
        if img["id"] == image_id:
            image_data = img
            break

    if not image_data:
        raise HTTPException(status_code=404, detail="Image not found")

    # Generate a standalone HTML page for this image
    base_url = str(req.base_url).rstrip("/")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Z-Image: {image_data['id']}</title>
    <meta property="og:title" content="Z-Image Generated Art">
    <meta property="og:description" content="{image_data['prompt'][:200]}">
    <meta property="og:image" content="{base_url}/gallery/{image_data['image_path']}">
    <meta property="og:type" content="website">
    <meta name="twitter:card" content="summary_large_image">
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
            min-height: 100vh;
            color: #fff;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 2rem;
        }}
        .container {{
            max-width: 900px;
            width: 100%;
        }}
        .header {{
            text-align: center;
            margin-bottom: 2rem;
        }}
        .header h1 {{
            font-size: 1.5rem;
            background: linear-gradient(90deg, #00d4ff, #7b2cbf);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }}
        .header a {{
            color: #00d4ff;
            text-decoration: none;
        }}
        .image-card {{
            background: rgba(255,255,255,0.05);
            border-radius: 16px;
            overflow: hidden;
            border: 1px solid rgba(255,255,255,0.1);
        }}
        .image-card img {{
            width: 100%;
            display: block;
        }}
        .info {{
            padding: 1.5rem;
        }}
        .meta {{
            display: flex;
            gap: 1rem;
            flex-wrap: wrap;
            margin-bottom: 1rem;
        }}
        .meta span {{
            background: rgba(255,255,255,0.1);
            padding: 0.4rem 0.8rem;
            border-radius: 6px;
            font-size: 0.85rem;
        }}
        .prompt-label {{
            color: #00d4ff;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }}
        .prompt {{
            background: rgba(0,0,0,0.3);
            padding: 1rem;
            border-radius: 8px;
            font-size: 0.9rem;
            line-height: 1.6;
            color: #ccc;
            white-space: pre-wrap;
            word-break: break-word;
        }}
        .actions {{
            margin-top: 1rem;
            display: flex;
            gap: 1rem;
        }}
        .btn {{
            flex: 1;
            padding: 0.75rem 1rem;
            border-radius: 8px;
            text-align: center;
            text-decoration: none;
            font-weight: 600;
            transition: all 0.3s;
        }}
        .btn-primary {{
            background: linear-gradient(90deg, #00d4ff, #7b2cbf);
            color: #fff;
        }}
        .btn-secondary {{
            background: rgba(255,255,255,0.1);
            color: #fff;
            border: 1px solid rgba(255,255,255,0.2);
        }}
        .btn:hover {{ transform: translateY(-2px); }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Z-Image-Turbo</h1>
            <a href="/">← Back to Gallery</a>
        </div>
        <div class="image-card">
            <img src="/gallery/{image_data['image_path']}" alt="Generated image">
            <div class="info">
                <div class="meta">
                    <span>{image_data['width']}x{image_data['height']}</span>
                    <span>{image_data['generation_time']}s</span>
                    <span>{image_data['steps']} steps</span>
                    <span>Seed: {image_data.get('seed', 'N/A')}</span>
                </div>
                <p class="prompt-label">Prompt</p>
                <p class="prompt">{image_data['prompt']}</p>
                <div class="actions">
                    <a href="/gallery/{image_data['image_path']}" download class="btn btn-primary">Download</a>
                    <a href="/" class="btn btn-secondary">Generate New</a>
                </div>
            </div>
        </div>
    </div>
</body>
</html>"""

    from fastapi.responses import HTMLResponse
    return HTMLResponse(content=html)


@app.post(
    "/api/generate",
    response_model=GenerationResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
        503: {"model": ErrorResponse, "description": "Model not ready"},
    },
    tags=["Generation"],
)
async def generate_image(request: GenerationRequest, req: Request):
    """
    Generate an image from a text prompt.

    **Request Body:**
    - `prompt`: Text description of the image (or use structured JSON in request body)
    - `width`: Image width (256-2048, default: 1024)
    - `height`: Image height (256-2048, default: 1024)
    - `steps`: Inference steps (1-50, default: 8)
    - `seed`: Random seed for reproducibility (optional)

    **Example with plain prompt:**
    ```json
    {
        "prompt": "A cyberpunk city at night with neon lights",
        "width": 1024,
        "height": 1024,
        "steps": 8
    }
    ```

    **Example with structured prompt:**
    ```json
    {
        "prompt_description": {
            "subject": "A young artist",
            "environment": "Studio with paintings",
            "style": "Digital illustration"
        }
    }
    ```
    """
    global is_generating

    # Get client IP for rate limiting and logging
    client_ip = get_client_ip(req)

    # Check rate limit
    if not check_rate_limit(client_ip):
        logger.warning(f"Rate limit exceeded for {client_ip}")
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Maximum {RATE_LIMIT} requests per minute.",
        )

    if pipe is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please wait for initialization.",
        )

    # Get the prompt text
    try:
        prompt_text = request.get_prompt_text()
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    logger.info(f"[{client_ip}] Generation request: {request.width}x{request.height}, {request.steps} steps")
    logger.info(f"[{client_ip}] Prompt: {prompt_text[:200]}{'...' if len(prompt_text) > 200 else ''}")

    # Wait if another generation is in progress
    wait_start = time.time()
    while is_generating:
        if time.time() - wait_start > 300:  # 5 minute timeout
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Server busy. Please try again later.",
            )
        await asyncio.sleep(0.1)

    is_generating = True

    try:
        # Set up generator
        seed = request.seed if request.seed is not None else torch.randint(0, 2**32 - 1, (1,)).item()
        generator = torch.Generator("cuda").manual_seed(seed)

        # Generate
        start_time = time.time()

        loop = asyncio.get_event_loop()
        image = await loop.run_in_executor(
            None,
            lambda: pipe(
                prompt=prompt_text,
                height=request.height,
                width=request.width,
                num_inference_steps=request.steps,
                guidance_scale=0.0,
                generator=generator,
            ).images[0]
        )

        generation_time = time.time() - start_time
        logger.info(f"[{client_ip}] Generated in {generation_time:.2f}s")

        # Convert to base64
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        image_base64 = base64.b64encode(buffer.getvalue()).decode()

        # Generate unique ID
        image_id = str(uuid.uuid4())[:8]

        # Save to gallery
        image_filename = f"generated_{image_id}.png"
        image_path = gallery_path / image_filename
        image.save(image_path)

        # Update gallery.json
        await update_gallery_json(
            image_id=image_id,
            prompt=prompt_text,
            image_path=image_filename,
            generation_time=generation_time,
            width=request.width,
            height=request.height,
            steps=request.steps,
            seed=seed,
        )

        return GenerationResponse(
            success=True,
            id=image_id,
            prompt=prompt_text,
            image_base64=image_base64,
            image_url=f"/gallery/{image_filename}",
            generation_time=round(generation_time, 2),
            width=request.width,
            height=request.height,
            steps=request.steps,
            seed=seed,
            timestamp=datetime.now().isoformat(),
        )

    except Exception as e:
        logger.exception(f"[{client_ip}] Generation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Generation failed: {str(e)}",
        )

    finally:
        is_generating = False


async def update_gallery_json(
    image_id: str,
    prompt: str,
    image_path: str,
    generation_time: float,
    width: int,
    height: int,
    steps: int,
    seed: int,
):
    """Update gallery.json with new image."""
    gallery_json_path = gallery_path / "gallery.json"

    if gallery_json_path.exists():
        with open(gallery_json_path) as f:
            data = json.load(f)
    else:
        data = {
            "model": "Z-Image-Turbo",
            "total_images": 0,
            "total_time": 0,
            "avg_time_per_image": 0,
            "images_per_minute": 0,
            "resolution": f"{width}x{height}",
            "steps": steps,
            "generated_at": datetime.now().isoformat(),
            "images": [],
        }

    new_image = {
        "id": image_id,
        "prompt": prompt,
        "category": "Generated",
        "image_path": image_path,
        "generation_time": round(generation_time, 2),
        "width": width,
        "height": height,
        "steps": steps,
        "seed": seed,
        "timestamp": datetime.now().isoformat(),
    }

    data["images"].insert(0, new_image)
    data["total_images"] = len(data["images"])

    total_time = sum(img.get("generation_time", 0) for img in data["images"])
    data["total_time"] = round(total_time, 2)
    if data["total_images"] > 0:
        data["avg_time_per_image"] = round(total_time / data["total_images"], 2)
        data["images_per_minute"] = round(60 / data["avg_time_per_image"], 2) if data["avg_time_per_image"] > 0 else 0

    with open(gallery_json_path, "w") as f:
        json.dump(data, f, indent=2)


@app.post("/api/gallery/validate", tags=["Gallery"])
async def validate_gallery():
    """
    Validate gallery integrity - remove entries for missing image files.
    Returns list of removed entries and current valid count.
    """
    gallery_json_path = gallery_path / "gallery.json"

    if not gallery_json_path.exists():
        return {"success": True, "removed": [], "valid_count": 0}

    with open(gallery_json_path) as f:
        data = json.load(f)

    original_count = len(data.get("images", []))
    removed = []
    valid_images = []

    for img in data.get("images", []):
        image_file = gallery_path / img["image_path"]
        if image_file.exists():
            valid_images.append(img)
        else:
            removed.append({
                "id": img["id"],
                "image_path": img["image_path"],
                "prompt": img.get("prompt", "")[:100]
            })
            logger.info(f"Removing stale gallery entry: {img['id']} ({img['image_path']})")

    if removed:
        data["images"] = valid_images
        data["total_images"] = len(valid_images)

        if valid_images:
            total_time = sum(img.get("generation_time", 0) for img in valid_images)
            data["total_time"] = round(total_time, 2)
            data["avg_time_per_image"] = round(total_time / len(valid_images), 2)
            data["images_per_minute"] = round(60 / data["avg_time_per_image"], 2) if data["avg_time_per_image"] > 0 else 0
        else:
            data["total_time"] = 0
            data["avg_time_per_image"] = 0
            data["images_per_minute"] = 0

        with open(gallery_json_path, "w") as f:
            json.dump(data, f, indent=2)

    return {
        "success": True,
        "removed": removed,
        "removed_count": len(removed),
        "valid_count": len(valid_images),
        "original_count": original_count
    }


@app.get("/api/gallery/{image_id}/exists", tags=["Gallery"])
async def check_image_exists(image_id: str):
    """Check if a specific image file exists."""
    gallery_json_path = gallery_path / "gallery.json"

    if not gallery_json_path.exists():
        raise HTTPException(status_code=404, detail="Gallery not found")

    with open(gallery_json_path) as f:
        data = json.load(f)

    for img in data.get("images", []):
        if img["id"] == image_id:
            image_file = gallery_path / img["image_path"]
            exists = image_file.exists()
            return {
                "id": image_id,
                "exists": exists,
                "image_path": img["image_path"],
                "file_size": image_file.stat().st_size if exists else None
            }

    raise HTTPException(status_code=404, detail="Image not found in gallery")


@app.delete("/api/gallery/{image_id}", tags=["Gallery"])
async def delete_image(image_id: str):
    """Delete an image from the gallery."""
    gallery_json_path = gallery_path / "gallery.json"

    if not gallery_json_path.exists():
        raise HTTPException(status_code=404, detail="Gallery not found")

    with open(gallery_json_path) as f:
        data = json.load(f)

    image_to_delete = None
    for i, img in enumerate(data["images"]):
        if img["id"] == image_id:
            image_to_delete = data["images"].pop(i)
            break

    if image_to_delete is None:
        raise HTTPException(status_code=404, detail="Image not found")

    image_file = gallery_path / image_to_delete["image_path"]
    if image_file.exists():
        image_file.unlink()

    data["total_images"] = len(data["images"])
    if data["total_images"] > 0:
        total_time = sum(img.get("generation_time", 0) for img in data["images"])
        data["total_time"] = round(total_time, 2)
        data["avg_time_per_image"] = round(total_time / data["total_images"], 2)
        data["images_per_minute"] = round(60 / data["avg_time_per_image"], 2) if data["avg_time_per_image"] > 0 else 0

    with open(gallery_json_path, "w") as f:
        json.dump(data, f, indent=2)

    return {"success": True, "deleted": image_id}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")

    logger.info(f"Starting server on {host}:{port}")

    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
        access_log=True,
    )
