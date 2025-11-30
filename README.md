# Z-Image-Turbo

A high-performance AI image generation server powered by the Z-Image-Turbo model (Tongyi-MAI). Features a modern web gallery interface for generating, viewing, and managing AI-generated images.

## Features

- **Fast Generation**: ~3 seconds per 1024x1024 image on modern GPUs
- **Web Gallery**: Beautiful, responsive gallery UI with dark theme
- **Real-time Generation**: Generate images directly from the browser
- **Image Management**: View, download, share, and delete generated images
- **Structured Prompts**: Supports both plain text and JSON-structured prompts
- **Robust Image Loading**: Automatic retry, error handling, and placeholder fallbacks
- **Gallery Validation**: Automatic cleanup of stale/missing image references
- **Rate Limiting**: Configurable per-IP rate limiting
- **API Documentation**: Interactive Swagger UI at `/docs`

## Requirements

- Python 3.10+
- CUDA-capable GPU (8GB+ VRAM recommended)
- [uv](https://github.com/astral-sh/uv) package manager (recommended)

## Installation

```bash
# Clone the repository
cd /path/to/zimage

# Install dependencies with uv
uv sync

# Or with pip
pip install -r requirements.txt
```

## Usage

### Start the Server

```bash
# With uv
uv run python server.py

# Or directly
python server.py
```

The server starts on `http://localhost:8000` by default.

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HOST` | `0.0.0.0` | Server bind address |
| `PORT` | `8000` | Server port |
| `RATE_LIMIT` | `10` | Max requests per IP per minute |

### Web Interface

- **Home** (`/`): Gallery UI with Generate and Gallery tabs
- **Generate Tab**: Create new images with customizable settings
- **Gallery Tab**: Browse, filter, and manage generated images
- **Image Page** (`/i/{id}`): Shareable standalone page for each image

### API Endpoints

#### Generation

```bash
# Generate an image
curl -X POST http://localhost:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A cyberpunk city at night with neon lights",
    "width": 1024,
    "height": 1024,
    "steps": 8
  }'
```

#### Gallery

```bash
# List all images
curl http://localhost:8000/api/gallery

# Get image details
curl http://localhost:8000/api/gallery/{image_id}

# Check if image exists
curl http://localhost:8000/api/gallery/{image_id}/exists

# Delete an image
curl -X DELETE http://localhost:8000/api/gallery/{image_id}

# Validate gallery (remove stale entries)
curl -X POST http://localhost:8000/api/gallery/validate
```

#### System

```bash
# Health check
curl http://localhost:8000/health

# Server status (GPU info, queue status)
curl http://localhost:8000/api/status
```

### Structured Prompts

The API supports structured JSON prompts for detailed image descriptions:

```json
{
  "prompt_description": {
    "subject": {
      "demographics": "Young female artist",
      "facial_features": "Focused expression",
      "hair": "Auburn hair in messy bun"
    },
    "environment": {
      "location": "Art studio",
      "lighting": "Natural daylight from skylights"
    },
    "style": {
      "medium": "Digital illustration",
      "aesthetic": "Anime-influenced"
    }
  }
}
```

## Project Structure

```
zimage/
├── server.py          # FastAPI server
├── generate.py        # Image generation pipeline
├── gallery/
│   ├── index.html     # Web gallery UI
│   ├── gallery.json   # Image metadata
│   └── *.png          # Generated images
├── pyproject.toml     # Project dependencies
└── README.md
```

## API Documentation

Interactive API documentation is available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Error Handling

The gallery UI includes robust error handling for images:

1. **Loading States**: Spinner and blur effect while images load
2. **Automatic Retry**: Failed loads retry up to 3 times with exponential backoff
3. **Placeholder Fallback**: Shows placeholder with retry button for unavailable images
4. **Gallery Validation**: Automatically removes stale entries on page load

## Running as a Service

Create a systemd service for production deployment:

```bash
# Copy the service file
sudo cp zimage.service /etc/systemd/system/

# Enable and start
sudo systemctl enable zimage
sudo systemctl start zimage

# Check status
sudo systemctl status zimage
```

## License

MIT
