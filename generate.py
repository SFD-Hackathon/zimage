#!/usr/bin/env python3
"""
Z-Image-Turbo inference script optimized for RTX 5090.
"""

import argparse
import torch
from diffusers import ZImagePipeline
from pathlib import Path


def load_pipeline(use_flash_attn: bool = True, compile_model: bool = False):
    """Load the Z-Image-Turbo pipeline with optimizations."""
    print("Loading Z-Image-Turbo pipeline...")

    pipe = ZImagePipeline.from_pretrained(
        "Tongyi-MAI/Z-Image-Turbo",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=False,
    )
    pipe.to("cuda")

    # Enable flash attention for faster inference (RTX 5090 supports this)
    if use_flash_attn:
        try:
            pipe.transformer.set_attention_backend("flash")
            print("Flash attention enabled")
        except Exception as e:
            print(f"Flash attention not available: {e}")

    # Optional: compile model for faster repeated inference
    if compile_model:
        print("Compiling model (first run will be slower)...")
        pipe.transformer.compile()

    return pipe


def generate_image(
    pipe,
    prompt: str,
    width: int = 1024,
    height: int = 1024,
    num_steps: int = 8,
    seed: int = None,
    output_path: str = "output.png",
):
    """Generate an image from a text prompt."""

    generator = None
    if seed is not None:
        generator = torch.Generator("cuda").manual_seed(seed)
        print(f"Using seed: {seed}")

    print(f"Generating image: {width}x{height}, {num_steps} steps")
    print(f"Prompt: {prompt}")

    image = pipe(
        prompt=prompt,
        height=height,
        width=width,
        num_inference_steps=num_steps,
        guidance_scale=0.0,  # Must be 0.0 for Turbo variant
        generator=generator,
    ).images[0]

    image.save(output_path)
    print(f"Image saved to: {output_path}")

    return image


def main():
    parser = argparse.ArgumentParser(description="Generate images with Z-Image-Turbo")
    parser.add_argument("prompt", type=str, help="Text prompt for image generation")
    parser.add_argument("--width", type=int, default=1024, help="Image width (default: 1024)")
    parser.add_argument("--height", type=int, default=1024, help="Image height (default: 1024)")
    parser.add_argument("--steps", type=int, default=8, help="Number of inference steps (default: 8)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--output", "-o", type=str, default="output.png", help="Output file path")
    parser.add_argument("--no-flash", action="store_true", help="Disable flash attention")
    parser.add_argument("--compile", action="store_true", help="Compile model for faster repeated inference")

    args = parser.parse_args()

    # Ensure output directory exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pipe = load_pipeline(
        use_flash_attn=not args.no_flash,
        compile_model=args.compile,
    )

    generate_image(
        pipe,
        prompt=args.prompt,
        width=args.width,
        height=args.height,
        num_steps=args.steps,
        seed=args.seed,
        output_path=str(output_path),
    )


if __name__ == "__main__":
    main()
