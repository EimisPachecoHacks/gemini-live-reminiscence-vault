"""
Generate texture atlas images from Elasticsearch thumbnails.

Each atlas = 4096x4096 JPEG containing 32x32 = 1024 thumbnails at 128x128 each.
Also produces an atlas_manifest.json mapping image IDs to atlas/row/col.

Usage:
    cd backend && source venv/bin/activate && python generate_atlas.py
"""
import base64
import io
import json
import logging
import math
import os

from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from PIL import Image

load_dotenv()
log = logging.getLogger("atlas")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)

ELASTIC_URL = os.getenv("ELASTIC_URL", "")
ELASTIC_API_KEY = os.getenv("ELASTIC_API_KEY", "")
ES_INDEX = os.getenv("ES_INDEX", "reminiscence-vault-images")

THUMB_SIZE = 256  # pixels per thumbnail in atlas
ATLAS_GRID = 32  # 32x32 = 1024 thumbnails per atlas
ATLAS_DIM = THUMB_SIZE * ATLAS_GRID  # 8192
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "public", "atlas")


def get_es_client():
    kwargs = {"hosts": [ELASTIC_URL]}
    if ELASTIC_API_KEY:
        kwargs["api_key"] = ELASTIC_API_KEY
    kwargs["verify_certs"] = True
    kwargs["request_timeout"] = 120
    return Elasticsearch(**kwargs)


def fetch_all_thumbs(es_client):
    """Fetch the 1,000 most recent ready images (matching /api/images/recent)."""
    results = []
    resp = es_client.search(
        index=ES_INDEX,
        body={
            "query": {"term": {"status": "ready"}},
            "size": 1000,
            "sort": [{"metadata.date": {"order": "desc", "missing": "_last"}}],
        },
        source_includes=["id", "base64_thumb"],
    )
    for hit in resp["hits"]["hits"]:
        src = hit["_source"]
        results.append({"id": src["id"], "b64": src.get("base64_thumb", "")})
    return results


def center_crop_square(img):
    """Center-crop an image to a square."""
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def build_atlases(thumbs):
    """Build atlas images and manifest."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    per_atlas = ATLAS_GRID * ATLAS_GRID
    num_atlases = math.ceil(len(thumbs) / per_atlas)
    manifest = {
        "thumbSize": THUMB_SIZE,
        "atlasGrid": ATLAS_GRID,
        "atlasDim": ATLAS_DIM,
        "totalImages": len(thumbs),
        "atlases": [],
    }

    for atlas_idx in range(num_atlases):
        start = atlas_idx * per_atlas
        end = min(start + per_atlas, len(thumbs))
        batch = thumbs[start:end]

        canvas = Image.new("RGB", (ATLAS_DIM, ATLAS_DIM), (0, 0, 0))
        atlas_entry = {"file": f"atlas_{atlas_idx}.jpg", "images": []}

        for i, item in enumerate(batch):
            row = i // ATLAS_GRID
            col = i % ATLAS_GRID

            try:
                img_data = base64.b64decode(item["b64"])
                img = Image.open(io.BytesIO(img_data)).convert("RGB")
                img = center_crop_square(img)
                img = img.resize((THUMB_SIZE, THUMB_SIZE), Image.LANCZOS)
            except Exception:
                img = Image.new("RGB", (THUMB_SIZE, THUMB_SIZE), (64, 64, 64))

            x = col * THUMB_SIZE
            y = row * THUMB_SIZE
            canvas.paste(img, (x, y))

            atlas_entry["images"].append(
                {
                    "id": item["id"],
                    "atlas": atlas_idx,
                    "row": row,
                    "col": col,
                    "u": col / ATLAS_GRID,
                    "v": row / ATLAS_GRID,
                    "uSize": 1.0 / ATLAS_GRID,
                    "vSize": 1.0 / ATLAS_GRID,
                }
            )

        atlas_path = os.path.join(OUTPUT_DIR, atlas_entry["file"])
        canvas.save(atlas_path, "JPEG", quality=92)
        size_kb = os.path.getsize(atlas_path) // 1024
        log.info("Saved %s (%d images, %d KB)", atlas_path, len(batch), size_kb)
        manifest["atlases"].append(atlas_entry)

    manifest_path = os.path.join(OUTPUT_DIR, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f)
    log.info("Saved manifest: %s", manifest_path)
    return manifest


if __name__ == "__main__":
    es = get_es_client()
    thumbs = fetch_all_thumbs(es)
    log.info("Fetched %d thumbnails from Elasticsearch", len(thumbs))
    if not thumbs:
        log.warning("No thumbnails found. Run precompute.py first.")
    else:
        build_atlases(thumbs)
        log.info("Done!")
