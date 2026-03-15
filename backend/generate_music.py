"""
Generate mood music tracks using ElevenLabs Eleven Music API.

Pre-generates one 60-second instrumental track per mood and saves
them as MP3 files in public/music/. Skips moods that already have
a file on disk (idempotent).

Usage:
    cd backend && source venv/bin/activate
    pip install -r requirements.txt
    python generate_music.py
"""

import os
import sys
import time
import logging

from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("generate-music")

ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
MUSIC_DIR = os.path.join(os.path.dirname(__file__), "..", "public", "music")
TRACK_DURATION_MS = 60_000  # 60 seconds

MOOD_PROMPTS = {
    "calm": (
        "Peaceful ambient instrumental music with soft piano melodies, "
        "gentle synthesizer pads, light atmospheric textures, and subtle "
        "nature-inspired sounds. Slow tempo around 70 BPM. Serene, meditative, "
        "and deeply relaxing. Perfect for contemplating quiet landscapes."
    ),
    "energetic": (
        "High-energy upbeat electronic instrumental music with a driving four-on-the-floor "
        "beat, punchy synthesizer leads, energetic bassline, and bright arpeggios. "
        "Fast tempo around 128 BPM. Vibrant, exciting, and full of momentum. "
        "Perfect for action scenes and lively moments."
    ),
    "dramatic": (
        "Cinematic orchestral instrumental music with intense string sections, "
        "powerful brass crescendos, thundering timpani drums, and sweeping dynamics. "
        "Bold and grand with dramatic tension and release. Epic film score feel. "
        "Perfect for powerful landscapes and intense moments."
    ),
    "romantic": (
        "Soft romantic instrumental music with warm saxophone melodies, gentle "
        "piano accompaniment, subtle brushed drums, and a smooth upright bass. "
        "Intimate jazz ballad feel at a slow tempo around 75 BPM. Tender, warm, "
        "and emotionally touching. Perfect for love stories and tender moments."
    ),
    "nostalgic": (
        "Lo-fi vintage instrumental music with warm analog textures, mellow "
        "electric guitar, soft Rhodes piano, gentle tape hiss and vinyl crackle. "
        "Dreamy and wistful with a bittersweet melody. Medium-slow tempo around "
        "80 BPM. Perfect for old memories and sentimental moments."
    ),
    "adventurous": (
        "Epic adventure instrumental soundtrack with soaring violin melodies, "
        "bold French horn fanfares, rhythmic percussion, and triumphant brass. "
        "Uplifting and heroic with a sense of discovery and wonder. Medium-fast "
        "tempo around 110 BPM. Perfect for travel and exploration."
    ),
    "mysterious": (
        "Dark atmospheric ambient instrumental music with eerie synthesizer pads, "
        "subtle tension drones, deep bass pulses, and sparse haunting piano notes. "
        "Enigmatic and suspenseful with an otherworldly quality. Slow tempo around "
        "65 BPM. Perfect for foggy scenes and unknown places."
    ),
    "joyful": (
        "Bright happy instrumental pop music with an uplifting acoustic guitar "
        "melody, cheerful ukulele strumming, light hand claps, warm marimba, "
        "and a bouncy rhythm. Sunny and optimistic at around 120 BPM. Full of "
        "positive energy. Perfect for celebrations and happy moments."
    ),
}


def main():
    if not ELEVENLABS_API_KEY:
        log.error("ELEVENLABS_API_KEY not set in .env")
        sys.exit(1)

    os.makedirs(MUSIC_DIR, exist_ok=True)

    client = ElevenLabs(api_key=ELEVENLABS_API_KEY)

    total = len(MOOD_PROMPTS)
    generated = 0
    skipped = 0

    for i, (mood, prompt) in enumerate(MOOD_PROMPTS.items(), 1):
        filepath = os.path.join(MUSIC_DIR, f"{mood}.mp3")

        if os.path.exists(filepath) and os.path.getsize(filepath) > 1000:
            log.info("[%d/%d] %s — already exists, skipping", i, total, mood)
            skipped += 1
            continue

        log.info("[%d/%d] Generating '%s' track...", i, total, mood)
        t0 = time.time()

        try:
            track = client.music.compose(
                prompt=prompt,
                music_length_ms=TRACK_DURATION_MS,
                force_instrumental=True,
            )

            with open(filepath, "wb") as f:
                for chunk in track:
                    f.write(chunk)

            size_kb = os.path.getsize(filepath) / 1024
            elapsed = time.time() - t0
            log.info(
                "  Saved %s (%.0f KB, %.1fs)",
                filepath, size_kb, elapsed,
            )
            generated += 1

        except Exception as e:
            log.error("  Failed to generate '%s': %s", mood, e)

    log.info(
        "Done! Generated: %d | Skipped: %d | Total: %d",
        generated, skipped, total,
    )


if __name__ == "__main__":
    main()
