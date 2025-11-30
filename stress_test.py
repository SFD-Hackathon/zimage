#!/usr/bin/env python3
"""
Stress test for Z-Image-Turbo with complex prompts.
Generates images and saves metadata for the showcase website.
"""

import argparse
import json
import time
from pathlib import Path
from datetime import datetime

import torch

from generate import load_pipeline

# Complex prompts to stress test the model
COMPLEX_PROMPTS = [
    {
        "id": "cyberpunk_city",
        "prompt": "A sprawling cyberpunk megacity at night, neon signs in Japanese and Chinese characters reflecting off rain-slicked streets, flying cars weaving between towering skyscrapers covered in holographic advertisements, steam rising from street vendors, a lone figure in a glowing LED jacket walking through the crowd, ultra detailed, cinematic lighting, 8k",
        "category": "Sci-Fi"
    },
    {
        "id": "fantasy_library",
        "prompt": "An ancient magical library inside a hollow mountain, thousands of floating books with glowing pages orbiting around a central crystal that pulses with arcane energy, wooden spiral staircases connecting impossible platforms, elderly wizards in ornate robes studying ancient tomes, dust motes sparkling in beams of light from crystal skylights, fantasy art style, intricate details",
        "category": "Fantasy"
    },
    {
        "id": "underwater_temple",
        "prompt": "A forgotten underwater temple of an ancient civilization, massive stone columns covered in bioluminescent coral and sea anemones, schools of exotic tropical fish swimming through broken stained glass windows, shafts of sunlight penetrating the deep blue water, a giant sea turtle resting near a statue of a forgotten deity, photorealistic, volumetric lighting",
        "category": "Nature"
    },
    {
        "id": "steampunk_workshop",
        "prompt": "A Victorian-era inventor's workshop filled with impossible steampunk contraptions, brass gears and copper pipes everywhere, a massive difference engine clicking and whirring in the corner, blueprints and sketches pinned to every wall, glass tubes filled with bubbling colored liquids, an eccentric inventor with goggles examining a clockwork automaton, warm gaslight illumination, highly detailed",
        "category": "Steampunk"
    },
    {
        "id": "alien_landscape",
        "prompt": "An alien planet with crystalline mountains that emit harmonic frequencies, twin suns setting on the horizon casting purple and orange shadows, strange bioluminescent flora pulsing in the twilight, a massive ringed gas giant dominating the sky, silicon-based lifeforms grazing on mineral deposits, scientific expedition camp in the foreground, concept art style, NASA visualization quality",
        "category": "Sci-Fi"
    },
    {
        "id": "japanese_garden",
        "prompt": "A serene traditional Japanese garden during cherry blossom season, petals floating on a koi pond with ornate orange and white fish, a red wooden bridge arching over gentle stream, perfectly manicured bonsai trees, a stone lantern covered in moss, Mount Fuji visible in the misty distance, golden hour lighting, zen atmosphere, photorealistic, 8k resolution",
        "category": "Nature"
    },
    {
        "id": "post_apocalyptic",
        "prompt": "A post-apocalyptic cityscape where nature has reclaimed civilization, skyscrapers covered in vines and trees growing through broken windows, deer grazing on grass-covered highways, a rusted school bus converted into a greenhouse, dramatic storm clouds parting to reveal a rainbow, birds nesting in traffic lights, melancholic yet hopeful atmosphere, cinematic composition",
        "category": "Post-Apocalyptic"
    },
    {
        "id": "dragon_forge",
        "prompt": "A massive dragon forge inside a volcanic mountain, ancient dragon smiths breathing precise streams of fire onto mythical weapons, rivers of molten gold flowing through carved channels, apprentice dragons sorting gemstones and rare metals, walls lined with legendary swords and armor, smoke and sparks filling the air, epic fantasy art, dramatic lighting from the lava below",
        "category": "Fantasy"
    },
    {
        "id": "art_deco_future",
        "prompt": "A retrofuturistic art deco space station orbiting Saturn, elegant curved architecture with gold and chrome finishes, massive observation windows showing the rings of Saturn, well-dressed passengers in 1930s inspired space suits sipping cocktails, robot waiters with streamlined designs, palm trees in pressurized gardens, luxury cruise ship aesthetic, Syd Mead inspired",
        "category": "Retro-Future"
    },
    {
        "id": "microscopic_world",
        "prompt": "A microscopic world inside a water droplet, bacteria and microorganisms reimagined as fantastical creatures with personalities, a paramecium village with tiny houses built on protein structures, viruses depicted as menacing but beautiful geometric entities, DNA strands forming bridges between cellular structures, scientific illustration meets fantasy art, vibrant colors, extreme macro photography style",
        "category": "Abstract"
    },
    {
        "id": "witch_cottage",
        "prompt": "A cozy witch's cottage in an enchanted forest at dusk, crooked chimney puffing purple smoke, a garden of magical herbs and glowing mushrooms, black cats lounging on windowsills, spell books stacked by the door, a cauldron bubbling outside, fireflies dancing around hanging lanterns, autumn leaves scattered on the path, Ghibli inspired, warm and inviting atmosphere",
        "category": "Fantasy"
    },
    {
        "id": "arctic_research",
        "prompt": "A futuristic arctic research station during the northern lights, geodesic domes connected by heated walkways, scientists in advanced cold-weather gear studying ice cores, autonomous drones mapping the aurora borealis, a polar bear family observing from a safe distance, the Milky Way visible beyond the dancing green and purple lights, cinematic wide shot, National Geographic quality",
        "category": "Sci-Fi"
    },
]


def run_stress_test(
    pipe,
    output_dir: Path,
    prompts: list = None,
    width: int = 1024,
    height: int = 1024,
    steps: int = 8,
):
    """Run stress test with complex prompts and collect metrics."""

    if prompts is None:
        prompts = COMPLEX_PROMPTS

    results = []
    total_start = time.time()

    for i, prompt_data in enumerate(prompts):
        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(prompts)}] Generating: {prompt_data['id']}")
        print(f"Category: {prompt_data['category']}")
        print(f"{'='*60}")

        # Generate with timing
        start_time = time.time()

        generator = torch.Generator("cuda").manual_seed(42 + i)

        image = pipe(
            prompt=prompt_data["prompt"],
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=0.0,
            generator=generator,
        ).images[0]

        end_time = time.time()
        generation_time = end_time - start_time

        # Save image
        image_path = output_dir / f"{prompt_data['id']}.png"
        image.save(image_path)

        # Collect metrics
        result = {
            "id": prompt_data["id"],
            "prompt": prompt_data["prompt"],
            "category": prompt_data["category"],
            "image_path": str(image_path.name),
            "generation_time": round(generation_time, 2),
            "width": width,
            "height": height,
            "steps": steps,
            "timestamp": datetime.now().isoformat(),
        }
        results.append(result)

        print(f"Generated in {generation_time:.2f}s")
        print(f"Saved to: {image_path}")

    total_time = time.time() - total_start

    # Summary
    summary = {
        "model": "Z-Image-Turbo",
        "total_images": len(results),
        "total_time": round(total_time, 2),
        "avg_time_per_image": round(total_time / len(results), 2),
        "images_per_minute": round(60 / (total_time / len(results)), 2),
        "resolution": f"{width}x{height}",
        "steps": steps,
        "generated_at": datetime.now().isoformat(),
        "images": results,
    }

    # Save metadata
    metadata_path = output_dir / "gallery.json"
    with open(metadata_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print("STRESS TEST SUMMARY")
    print(f"{'='*60}")
    print(f"Total images: {len(results)}")
    print(f"Total time: {total_time:.2f}s")
    print(f"Average time per image: {total_time/len(results):.2f}s")
    print(f"Throughput: {60/(total_time/len(results)):.2f} images/minute")
    print(f"Metadata saved to: {metadata_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Stress test Z-Image-Turbo")
    parser.add_argument("--output-dir", "-o", type=str, default="gallery", help="Output directory")
    parser.add_argument("--width", type=int, default=1024, help="Image width")
    parser.add_argument("--height", type=int, default=1024, help="Image height")
    parser.add_argument("--steps", type=int, default=8, help="Inference steps")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of prompts")
    parser.add_argument("--no-flash", action="store_true", help="Disable flash attention")
    parser.add_argument("--compile", action="store_true", help="Compile model")

    args = parser.parse_args()

    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load pipeline
    pipe = load_pipeline(
        use_flash_attn=not args.no_flash,
        compile_model=args.compile,
    )

    # Select prompts
    prompts = COMPLEX_PROMPTS[:args.limit] if args.limit else COMPLEX_PROMPTS

    # Run test
    run_stress_test(
        pipe,
        output_dir,
        prompts=prompts,
        width=args.width,
        height=args.height,
        steps=args.steps,
    )


if __name__ == "__main__":
    main()
