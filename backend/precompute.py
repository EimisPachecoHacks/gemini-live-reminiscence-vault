"""
Precompute & Index — Migrate images into Elasticsearch.

This script:
1. Lists ALL images in the source bucket
2. Checks which images are already indexed in Elasticsearch
3. For each new image:
   a. Downloads + resizes to 512px thumbnail
   b. Extracts EXIF metadata (date, camera, GPS, dimensions)
   c. Embeds image with Vertex AI multimodalembedding@001 (1408-dim)
   d. Generates description + mood with Gemini Flash
4. Bulk-indexes everything into Elasticsearch (semantic_text fields
   are embedded automatically by ES Serverless)

Usage:
    cd backend && source venv/bin/activate
    python precompute.py --catalog        # Quick EXIF scan all images (no AI)
    python precompute.py                  # Process top 1,000 cataloged by date (or full S3 migration)
    python precompute.py --backfill-status  # Tag existing docs as status=ready
    python precompute.py --enrich         # Re-enrich metadata (geocoding)
    python precompute.py --reindex        # Delete index + re-process all

Prerequisites:
    - Source image bucket with images
    - Elasticsearch Serverless instance (URL + API key in .env)
    - Google Cloud credentials for Vertex AI + Gemini
"""

import asyncio
import base64
import io
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timedelta

import boto3
import httpx
from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk
from google import genai
from google.genai import types
from google.oauth2 import service_account
from google.auth.transport.requests import Request as AuthRequest
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
from pillow_heif import register_heif_opener

register_heif_opener()  # Enable HEIC/HEIF image support in PIL

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("precompute")

# Source image bucket (for one-time migration)
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
SOURCE_BUCKET = os.getenv("S3_BUCKET", "nvdia-images-hackathon-2026-ep")

# Elasticsearch (destination)
ELASTIC_URL = os.getenv("ELASTIC_URL", "")
ELASTIC_API_KEY = os.getenv("ELASTIC_API_KEY", "")
ES_INDEX = os.getenv("ES_INDEX", "reminiscence-vault-images")

# Google Cloud
GOOGLE_CREDENTIALS_PATH = os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "")
GCP_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "crafty-cairn-469222-a8")
GCP_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
GEMINI_FLASH_MODEL = os.getenv("GEMINI_FLASH_MODEL", "gemini-2.5-flash")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

BATCH_SIZE = 5  # Smaller batches to avoid API rate limits

# Well-known places → country mapping (for location parsing)
KNOWN_PLACES_TO_COUNTRY = {
    # Japan
    "shibuya": "Japan", "shinjuku": "Japan", "akihabara": "Japan",
    "harajuku": "Japan", "ginza": "Japan", "roppongi": "Japan",
    "asakusa": "Japan", "ueno": "Japan", "ikebukuro": "Japan",
    "odaiba": "Japan", "tsukiji": "Japan", "akasaka": "Japan",
    "kiyomizu-dera": "Japan", "kiyomizu": "Japan", "fushimi inari": "Japan",
    "arashiyama": "Japan", "nara": "Japan", "osaka": "Japan",
    "kyoto": "Japan", "tokyo": "Japan", "hiroshima": "Japan",
    "fuji": "Japan", "mount fuji": "Japan", "mt fuji": "Japan",
    "yamanakako": "Japan", "hakone": "Japan", "kamakura": "Japan",
    "narita": "Japan", "haneda": "Japan", "senso-ji": "Japan",
    "meiji shrine": "Japan", "tsukiji market": "Japan",
    "golden pavilion": "Japan", "kinkaku-ji": "Japan",
    "bamboo grove": "Japan", "dotonbori": "Japan",
    # Peru
    "machu picchu": "Peru", "cusco": "Peru", "cuzco": "Peru",
    "lima": "Peru", "sacred valley": "Peru", "ollantaytambo": "Peru",
    "aguas calientes": "Peru", "huacachina": "Peru", "nazca": "Peru",
    "arequipa": "Peru", "titicaca": "Peru", "colca canyon": "Peru",
    # Argentina
    "buenos aires": "Argentina", "palermo": "Argentina",
    "recoleta": "Argentina", "la boca": "Argentina",
    "san telmo": "Argentina", "puerto madero": "Argentina",
    "barrio norte": "Argentina", "belgrano": "Argentina",
    "patagonia": "Argentina", "iguazu": "Argentina",
    "mendoza": "Argentina", "bariloche": "Argentina",
    "ushuaia": "Argentina", "el calafate": "Argentina",
    "el chalten": "Argentina", "salta": "Argentina",
    # Chile
    "santiago": "Chile", "valparaiso": "Chile", "vina del mar": "Chile",
    "atacama": "Chile", "torres del paine": "Chile",
    "easter island": "Chile", "san pedro de atacama": "Chile",
    # Costa Rica
    "san jose": "Costa Rica", "monteverde": "Costa Rica",
    "arenal": "Costa Rica", "manuel antonio": "Costa Rica",
    "tamarindo": "Costa Rica", "la fortuna": "Costa Rica",
    "tortuguero": "Costa Rica", "guanacaste": "Costa Rica",
}

# Known countries (for validation)
KNOWN_COUNTRIES = {
    "Japan", "Peru", "Argentina", "Chile", "Costa Rica", "Brazil",
    "Colombia", "Mexico", "United States", "Canada", "Spain", "France",
    "Italy", "Germany", "United Kingdom", "Australia", "New Zealand",
    "Thailand", "Vietnam", "Indonesia", "India", "China", "South Korea",
    "Ecuador", "Bolivia", "Uruguay", "Paraguay", "Panama", "Honduras",
    "Guatemala", "Nicaragua", "El Salvador", "Cuba", "Dominican Republic",
}

# Vertex AI multimodal embedding endpoint
VERTEX_EMBED_URL = (
    f"https://{GCP_LOCATION}-aiplatform.googleapis.com/v1/"
    f"projects/{GCP_PROJECT}/locations/{GCP_LOCATION}/"
    f"publishers/google/models/multimodalembedding@001:predict"
)


# ---------------------------------------------------------------------------
# Google Cloud auth
# ---------------------------------------------------------------------------
_credentials = None


def _get_credentials():
    global _credentials
    if _credentials is None and GOOGLE_CREDENTIALS_PATH:
        _credentials = service_account.Credentials.from_service_account_file(
            GOOGLE_CREDENTIALS_PATH,
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )
    if _credentials and not _credentials.valid:
        _credentials.refresh(AuthRequest())
    return _credentials


def get_access_token() -> str:
    creds = _get_credentials()
    return creds.token


# ---------------------------------------------------------------------------
# Source bucket helpers (for one-time migration)
# ---------------------------------------------------------------------------
def get_source_client():
    """Create a boto3 client for the source image bucket."""
    return boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
    )


def list_all_images(client, bucket: str) -> list[str]:
    """List ALL image keys in the bucket."""
    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".heic")):
                keys.append(key)
    return sorted(keys)


def download_image_raw(client, bucket: str, key: str) -> bytes:
    resp = client.get_object(Bucket=bucket, Key=key)
    return resp["Body"].read()


def resize_to_b64(raw_bytes: bytes, max_dim: int = 512) -> str:
    """Resize image and return base64-encoded JPEG."""
    img = Image.open(io.BytesIO(raw_bytes))
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# EXIF metadata extraction
# ---------------------------------------------------------------------------
def extract_exif_metadata(raw_bytes: bytes, key: str) -> dict:
    """Extract EXIF metadata from raw image bytes."""
    metadata = {"filename": key.split("/")[-1]}
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        metadata["dimensions"] = list(img.size)

        exif_data = img.getexif()
        if not exif_data:
            return metadata

        # Date taken
        for tag_id in (36867, 36868, 306):
            val = exif_data.get(tag_id)
            if val:
                try:
                    dt = datetime.strptime(str(val), "%Y:%m:%d %H:%M:%S")
                    metadata["date"] = dt.isoformat()
                except ValueError:
                    metadata["date"] = str(val)
                break

        # Camera make + model
        make = exif_data.get(271, "")
        model = exif_data.get(272, "")
        if model:
            if make and make not in model:
                metadata["camera"] = f"{make} {model}".strip()
            else:
                metadata["camera"] = model.strip()

        # GPS coordinates
        gps_ifd = exif_data.get_ifd(0x8825)
        if gps_ifd:
            lat = _parse_gps_coord(gps_ifd.get(2), gps_ifd.get(1))
            lng = _parse_gps_coord(gps_ifd.get(4), gps_ifd.get(3))
            if lat is not None and lng is not None:
                metadata["gps"] = [round(lat, 6), round(lng, 6)]

    except Exception as e:
        log.debug("EXIF extraction failed for %s: %s", key, e)

    # Fallback: parse date from filename if EXIF had no date.
    # Handles WhatsApp (strips all EXIF), Huawei EFFECTS, screenshots, etc.
    if "date" not in metadata:
        fn = metadata["filename"]
        m = re.match(r"IMG-(\d{4})(\d{2})(\d{2})-WA", fn)          # WhatsApp
        if not m:
            m = re.match(r"IMG_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", fn)  # Android
        if not m:
            m = re.match(r"Screenshot_(\d{4})(\d{2})(\d{2})", fn)   # Screenshots
        if m:
            g = m.groups()
            y, mo, d = int(g[0]), int(g[1]), int(g[2])
            if 2000 <= y <= 2030 and 1 <= mo <= 12 and 1 <= d <= 31:
                if len(g) >= 6:
                    metadata["date"] = (
                        f"{y}-{mo:02d}-{d:02d}T{int(g[3]):02d}:{int(g[4]):02d}:{int(g[5]):02d}"
                    )
                else:
                    metadata["date"] = f"{y}-{mo:02d}-{d:02d}T00:00:00"

    return metadata


def _parse_gps_coord(coord_tuple, ref: str) -> float | None:
    if not coord_tuple or not ref:
        return None
    try:
        degrees = float(coord_tuple[0])
        minutes = float(coord_tuple[1])
        seconds = float(coord_tuple[2])
        decimal = degrees + minutes / 60.0 + seconds / 3600.0
        if ref in ("S", "W"):
            decimal = -decimal
        return decimal
    except (TypeError, IndexError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Vertex AI multimodal embeddings (image + text)
# ---------------------------------------------------------------------------
async def embed_image_vertex(client: httpx.AsyncClient, b64_image: str) -> list[float]:
    """Embed an image using Vertex AI multimodalembedding@001. Returns 1408-dim vector."""
    token = get_access_token()
    resp = await client.post(
        VERTEX_EMBED_URL,
        json={"instances": [{"image": {"bytesBase64Encoded": b64_image}}]},
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        timeout=60.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["predictions"][0]["imageEmbedding"]


# ---------------------------------------------------------------------------
# Gemini Flash — image description + mood
# ---------------------------------------------------------------------------
_gemini_client = None


def get_gemini_client() -> genai.Client:
    """Build Gemini client using Vertex AI auth (service account)."""
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(
            vertexai=True,
            project=GCP_PROJECT,
            location=GCP_LOCATION,
        )
    return _gemini_client


async def describe_image_gemini(b64_image: str) -> str:
    """Generate a rich, searchable description for an image using Gemini Flash."""
    client = get_gemini_client()
    resp = await client.aio.models.generate_content(
        model=GEMINI_FLASH_MODEL,
        contents=[
            types.Part.from_bytes(
                data=base64.b64decode(b64_image), mime_type="image/jpeg"
            ),
            (
                "Describe this image in detail for a searchable photo database. "
                "Write a single paragraph (3-5 sentences) covering ALL of the following categories that apply:\n"
                "- SUBJECT: Who or what is the main subject (people, animals, objects, landmarks)\n"
                "- ACTIVITY: What is happening, any actions or events\n"
                "- SETTING: Indoor/outdoor, location type (beach, mountain, city, park, restaurant, home)\n"
                "- TIME: Time of day (sunrise, morning, afternoon, golden hour, sunset, night) and season if visible\n"
                "- WEATHER: Sky conditions, lighting (sunny, cloudy, rainy, foggy, snowy)\n"
                "- COLORS: Dominant colors and color palette\n"
                "- OBJECTS: Notable objects, food, vehicles, buildings, plants, clothing\n"
                "- STYLE: Photo style (portrait, landscape, macro, aerial, selfie, group photo, candid)\n"
                "- MOOD: Emotional feeling (joyful, peaceful, romantic, dramatic, nostalgic, adventurous, mysterious, energetic)\n"
                "- NATURE: Any natural elements (water, trees, flowers, mountains, sky, animals)\n\n"
                "Be specific and use natural language. Mention concrete details like 'golden retriever' not just 'dog', "
                "'red brick building' not just 'building'. This description will be used for semantic search."
            ),
        ],
        config=types.GenerateContentConfig(
            max_output_tokens=512,
            temperature=0.3,
        ),
    )
    return (resp.text or "No description available.").strip()


async def classify_mood_gemini(b64_image: str) -> str:
    """Classify an image's mood using Gemini Flash. Used for music matching."""
    client = get_gemini_client()
    resp = await client.aio.models.generate_content(
        model=GEMINI_FLASH_MODEL,
        contents=[
            types.Part.from_bytes(
                data=base64.b64decode(b64_image), mime_type="image/jpeg"
            ),
            (
                "You are assigning a mood to this image to match it with background music. "
                "Consider the colors, lighting, subject, activity, and overall atmosphere. "
                "Choose exactly ONE mood from this list:\n"
                "- calm: peaceful, serene, quiet, still, meditative scenes\n"
                "- energetic: action, sports, parties, vibrant crowds, fast movement\n"
                "- dramatic: storms, intense contrasts, powerful landscapes, bold compositions\n"
                "- romantic: couples, soft light, flowers, intimate moments, warm tones\n"
                "- nostalgic: vintage, old photos, childhood, faded colors, memories\n"
                "- adventurous: travel, hiking, exploration, exotic places, wide landscapes\n"
                "- mysterious: fog, shadows, night, abstract, dark tones, unusual angles\n"
                "- joyful: laughter, celebrations, bright colors, happy moments, sunshine\n\n"
                "Reply with ONLY the single mood word, nothing else."
            ),
        ],
        config=types.GenerateContentConfig(
            max_output_tokens=256,
            temperature=0.2,
        ),
    )
    raw = (resp.text or "").strip().lower()
    valid = {
        "calm", "energetic", "dramatic", "romantic",
        "nostalgic", "adventurous", "mysterious", "joyful",
    }
    for word in valid:
        if word in raw:
            return word
    return raw.split()[0] if raw else "calm"


# ---------------------------------------------------------------------------
# Reverse geocoding
# ---------------------------------------------------------------------------
GEOCODE_CACHE: dict[str, str] = {}


async def reverse_geocode(
    client: httpx.AsyncClient, lat: float, lng: float
) -> str:
    """Reverse geocode GPS coordinates to a location name."""
    cache_key = f"{round(lat, 3)},{round(lng, 3)}"
    if cache_key in GEOCODE_CACHE:
        return GEOCODE_CACHE[cache_key]

    if GOOGLE_API_KEY:
        try:
            resp = await client.get(
                "https://maps.googleapis.com/maps/api/geocode/json",
                params={"latlng": f"{lat},{lng}", "key": GOOGLE_API_KEY},
                timeout=10.0,
            )
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results", [])
            if results:
                place_name = neighborhood = city = country = ""
                for result in results:
                    for comp in result.get("address_components", []):
                        t = comp.get("types", [])
                        name = comp.get("long_name", "")
                        if ("point_of_interest" in t or "establishment" in t) and not place_name:
                            place_name = name
                        if ("neighborhood" in t or "sublocality_level_1" in t) and not neighborhood:
                            neighborhood = name
                        if "locality" in t and not city:
                            city = name
                        if "administrative_area_level_1" in t and not city:
                            city = name
                        if "country" in t and not country:
                            country = name
                parts = [p for p in [place_name, neighborhood, city, country] if p]
                location = ", ".join(parts) if parts else ""
                GEOCODE_CACHE[cache_key] = location
                return location
        except Exception as e:
            log.debug("Google geocode failed: %s", e)

    # Fallback to Nominatim
    try:
        resp = await client.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"lat": lat, "lon": lng, "format": "json", "zoom": 10},
            headers={"User-Agent": "ThinkingSpace-Hackathon/1.0"},
            timeout=10.0,
        )
        resp.raise_for_status()
        data = resp.json()
        addr = data.get("address", {})
        city = addr.get("city") or addr.get("town") or addr.get("village") or addr.get("state", "")
        country = addr.get("country", "")
        location = f"{city}, {country}".strip(", ") if city or country else ""
        GEOCODE_CACHE[cache_key] = location
        return location
    except Exception as e:
        log.debug("Nominatim geocode failed: %s", e)
        return ""


# ---------------------------------------------------------------------------
# Elasticsearch
# ---------------------------------------------------------------------------
INDEX_MAPPING = {
    "mappings": {
        "properties": {
            "id": {"type": "integer"},
            "source_key": {"type": "keyword"},
            "description": {"type": "semantic_text"},
            "mood": {"type": "keyword"},
            "metadata": {
                "properties": {
                    "location": {"type": "semantic_text"},
                    "camera": {"type": "keyword"},
                    "date": {"type": "keyword"},
                    "gps": {"type": "float"},
                    "dimensions": {"type": "integer"},
                    "filename": {"type": "keyword"},
                }
            },
            "image_embedding": {
                "type": "dense_vector",
                "dims": 1408,
                "index": True,
                "similarity": "cosine",
            },
            "base64_thumb": {
                "type": "binary",
            },
            "status": {
                "type": "keyword",
            },
        }
    },
}


def get_es_client() -> Elasticsearch:
    kwargs: dict = {"hosts": [ELASTIC_URL]}
    if ELASTIC_API_KEY:
        kwargs["api_key"] = ELASTIC_API_KEY
    kwargs["verify_certs"] = True
    kwargs["request_timeout"] = 120
    return Elasticsearch(**kwargs)


def ensure_index(es_client: Elasticsearch):
    """Create the ES index with proper mapping if it doesn't exist."""
    if es_client.indices.exists(index=ES_INDEX):
        log.info("Index '%s' already exists", ES_INDEX)
        return
    log.info("Creating index '%s' with dense_vector mapping...", ES_INDEX)
    es_client.indices.create(index=ES_INDEX, body=INDEX_MAPPING)
    log.info("Index created.")


def get_existing_keys(es_client: Elasticsearch) -> set[str]:
    """Get all source_key values already indexed in ES."""
    keys = set()
    resp = es_client.search(
        index=ES_INDEX,
        body={"query": {"match_all": {}}, "size": 10000},
        source_includes=["source_key"],
    )
    for hit in resp["hits"]["hits"]:
        keys.add(hit["_source"]["source_key"])
    return keys


async def backfill_status():
    """Set status='ready' on all existing docs that don't have a status field."""
    es_client = get_es_client()

    # Ensure mapping has the status field
    try:
        es_client.indices.put_mapping(
            index=ES_INDEX,
            body={"properties": {"status": {"type": "keyword"}}},
        )
        log.info("Ensured 'status' field in index mapping")
    except Exception as e:
        log.info("Status field mapping update: %s", e)

    # Set status='ready' on all docs missing the field
    resp = es_client.update_by_query(
        index=ES_INDEX,
        body={
            "query": {"bool": {"must_not": {"exists": {"field": "status"}}}},
            "script": {
                "source": "ctx._source.status = 'ready'",
                "lang": "painless",
            },
        },
        refresh=True,
        request_timeout=300,
    )
    log.info(
        "Backfill status: updated %d docs (took %dms)",
        resp.get("updated", 0),
        resp.get("took", 0),
    )


def cosine_similarity(a, b) -> float:
    """Cosine similarity between two vectors."""
    import numpy as np
    a, b = np.array(a), np.array(b)
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(dot / norm) if norm > 0 else 0.0


# ---------------------------------------------------------------------------
# Location enrichment helpers
# ---------------------------------------------------------------------------
def parse_location_string(location: str) -> dict:
    """Parse a flat location string into structured {country, city, place}.

    Examples:
        "Barrio Norte, Buenos Aires, Argentina" → {country: "Argentina", city: "Buenos Aires", place: "Barrio Norte"}
        "Shibuya, Tokyo, Japan" → {country: "Japan", city: "Tokyo", place: "Shibuya"}
        "Yamanakako, Japan" → {country: "Japan", city: "", place: "Yamanakako"}
    """
    if not location:
        return {}

    parts = [p.strip() for p in location.split(",") if p.strip()]
    if not parts:
        return {}

    result = {}

    # Check if last part is a known country
    last = parts[-1]
    if last in KNOWN_COUNTRIES:
        result["country"] = last
        if len(parts) >= 3:
            result["city"] = parts[-2]
            result["place"] = ", ".join(parts[:-2])
        elif len(parts) == 2:
            result["city"] = parts[0]
        return result

    # Check if any part matches a known place
    location_lower = location.lower()
    for place_key, country in KNOWN_PLACES_TO_COUNTRY.items():
        if place_key in location_lower:
            result["country"] = country
            # Try to extract city from parts
            if len(parts) >= 3:
                result["city"] = parts[-2]
                result["place"] = parts[0]
            elif len(parts) >= 2:
                result["city"] = parts[-1] if parts[-1] != country else ""
                result["place"] = parts[0]
            else:
                result["place"] = parts[0]
            return result

    # Fallback: assume last part is country-like if we have 2+ parts
    if len(parts) >= 2:
        result["country"] = parts[-1]
        result["city"] = parts[-2] if len(parts) >= 3 else parts[0]
        if len(parts) >= 3:
            result["place"] = ", ".join(parts[:-2])
    else:
        # Single part — could be a city or place name
        result["place"] = parts[0]

    return result


def infer_locations_by_proximity(docs: list[tuple[str, dict]]) -> int:
    """Infer locations for images without GPS/location using nearby images by date.

    Two-phase approach:
    1. Same-day inference: inherit from the last image on the same calendar date
    2. 48h fallback: for cross-day trips, use nearest image within 48 hours

    Args:
        docs: List of (doc_id, doc_source) tuples. Modified in-place.

    Returns:
        Number of images that had their location inferred.
    """
    # Build list of (date, doc_id, doc) sorted by date
    dated_docs = []
    for doc_id, doc in docs:
        date_str = doc.get("metadata", {}).get("date", "")
        if date_str:
            try:
                dt = datetime.fromisoformat(date_str)
                dated_docs.append((dt, doc_id, doc))
            except (ValueError, TypeError):
                pass

    dated_docs.sort(key=lambda x: x[0])
    if not dated_docs:
        return 0

    inferred = 0

    def _assign_location(meta, source_meta):
        for field in ("country", "city", "place"):
            val = source_meta.get(field)
            if val:
                meta[field] = val

    # Phase 1: Same-day inference (prefer images from the exact same date)
    for pass_num in range(3):
        pass_inferred = 0
        for i, (dt, doc_id, doc) in enumerate(dated_docs):
            meta = doc.get("metadata", {})
            if meta.get("country"):
                continue

            best_gap = None
            best_meta = None

            # Search backward (same day only)
            for j in range(i - 1, -1, -1):
                other_dt, _, other_doc = dated_docs[j]
                if other_dt.date() != dt.date():
                    break
                other_meta = other_doc.get("metadata", {})
                if other_meta.get("country"):
                    gap = abs(dt - other_dt)
                    if best_gap is None or gap < best_gap:
                        best_gap = gap
                        best_meta = other_meta
                    break

            # Search forward (same day only)
            for j in range(i + 1, len(dated_docs)):
                other_dt, _, other_doc = dated_docs[j]
                if other_dt.date() != dt.date():
                    break
                other_meta = other_doc.get("metadata", {})
                if other_meta.get("country"):
                    gap = abs(dt - other_dt)
                    if best_gap is None or gap < best_gap:
                        best_gap = gap
                        best_meta = other_meta
                    break

            if best_meta:
                _assign_location(meta, best_meta)
                inferred += 1
                pass_inferred += 1

        if pass_inferred == 0:
            break
        log.info("  Same-day pass %d: %d images inferred", pass_num + 1, pass_inferred)

    # Phase 2: 48h fallback for cross-day trips
    max_gap = timedelta(hours=48)
    for pass_num in range(3):
        pass_inferred = 0
        for i, (dt, doc_id, doc) in enumerate(dated_docs):
            meta = doc.get("metadata", {})
            if meta.get("country"):
                continue

            best_gap = None
            best_meta = None

            # Search backward
            for j in range(i - 1, -1, -1):
                other_dt, _, other_doc = dated_docs[j]
                gap = abs(dt - other_dt)
                if gap > max_gap:
                    break
                other_meta = other_doc.get("metadata", {})
                if other_meta.get("country"):
                    if best_gap is None or gap < best_gap:
                        best_gap = gap
                        best_meta = other_meta
                    break

            # Search forward
            for j in range(i + 1, len(dated_docs)):
                other_dt, _, other_doc = dated_docs[j]
                gap = abs(dt - other_dt)
                if gap > max_gap:
                    break
                other_meta = other_doc.get("metadata", {})
                if other_meta.get("country"):
                    if best_gap is None or gap < best_gap:
                        best_gap = gap
                        best_meta = other_meta
                    break

            if best_meta:
                _assign_location(meta, best_meta)
                inferred += 1
                pass_inferred += 1

        if pass_inferred == 0:
            break
        log.info("  48h fallback pass %d: %d images inferred", pass_num + 1, pass_inferred)

    return inferred


async def infer_location_from_description(description: str) -> dict:
    """Use Gemini Flash to infer geographic info from an image description.

    Returns dict with country/city/place (or empty dict if nothing found).
    """
    client = get_gemini_client()
    try:
        resp = await client.aio.models.generate_content(
            model=GEMINI_FLASH_MODEL,
            contents=(
                "Extract geographic location information from this image description. "
                "If the description mentions or strongly implies a specific country, city, or place, "
                "extract them. If the location cannot be determined, return empty values.\n\n"
                f"Description: {description}\n\n"
                "Reply with ONLY a JSON object (no markdown, no backticks) with these fields:\n"
                '{"country": "...", "city": "...", "place": "..."}\n'
                "Use null for fields you cannot determine. Use proper capitalization for place names."
            ),
            config=types.GenerateContentConfig(
                max_output_tokens=128,
                temperature=0.1,
            ),
        )
        raw = (resp.text or "").strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        data = json.loads(raw)
        result = {}
        for field in ("country", "city", "place"):
            val = data.get(field)
            if val and val != "null" and val.lower() != "null":
                result[field] = val
        return result
    except Exception as e:
        log.debug("Gemini location inference failed: %s", e)
        return {}


async def enrich_locations():
    """Enrich all images with structured location hierarchy (country/city/place).

    Pipeline:
    1. Update ES mapping with new keyword fields
    2. Parse existing location strings
    3. Infer from chronological proximity
    4. Use Gemini Flash for remaining unknowns
    5. Bulk update ES
    """
    start_time = time.time()
    es_client = get_es_client()

    # Step 1: Update mapping
    log.info("Updating ES mapping with country/city/place fields...")
    es_client.indices.put_mapping(
        index=ES_INDEX,
        body={
            "properties": {
                "metadata": {
                    "properties": {
                        "country": {"type": "keyword"},
                        "city": {"type": "keyword"},
                        "place": {"type": "keyword"},
                    }
                }
            }
        },
    )
    log.info("Mapping updated.")

    # Step 2: Load all docs
    resp = es_client.search(
        index=ES_INDEX,
        body={"query": {"match_all": {}}, "size": 10000},
        source_excludes=["base64_thumb", "image_embedding"],
    )
    docs = [(hit["_id"], hit["_source"]) for hit in resp["hits"]["hits"]]
    log.info("Loaded %d documents for location enrichment", len(docs))

    # Step 2b: Backfill missing dates from filenames
    dates_fixed = 0
    for doc_id, doc in docs:
        meta = doc.get("metadata", {})
        if meta.get("date"):
            continue
        fn = meta.get("filename", "")
        if not fn:
            continue
        m = re.match(r"IMG-(\d{4})(\d{2})(\d{2})-WA", fn)
        if not m:
            m = re.match(r"IMG_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", fn)
        if not m:
            m = re.match(r"Screenshot_(\d{4})(\d{2})(\d{2})", fn)
        if m:
            g = m.groups()
            y, mo, d = int(g[0]), int(g[1]), int(g[2])
            if 2000 <= y <= 2030 and 1 <= mo <= 12 and 1 <= d <= 31:
                if len(g) >= 6:
                    meta["date"] = f"{y}-{mo:02d}-{d:02d}T{int(g[3]):02d}:{int(g[4]):02d}:{int(g[5]):02d}"
                else:
                    meta["date"] = f"{y}-{mo:02d}-{d:02d}T00:00:00"
                dates_fixed += 1
    log.info("Filename date backfill: %d images fixed", dates_fixed)

    # Step 3: Parse existing location strings
    parsed_count = 0
    for doc_id, doc in docs:
        meta = doc.get("metadata", {})
        location = meta.get("location", "")
        # Handle semantic_text field (may be string or dict)
        if isinstance(location, dict):
            location = location.get("text", "")
        if location and not meta.get("country"):
            parsed = parse_location_string(location)
            if parsed.get("country"):
                for field in ("country", "city", "place"):
                    if parsed.get(field):
                        meta[field] = parsed[field]
                parsed_count += 1

    log.info("Parsed location strings: %d images enriched", parsed_count)

    # Step 4: Proximity inference
    proximity_count = infer_locations_by_proximity(docs)
    log.info("Proximity inference: %d images enriched", proximity_count)

    # Step 5: Gemini inference for remaining unknowns
    gemini_count = 0
    remaining = [(doc_id, doc) for doc_id, doc in docs if not doc.get("metadata", {}).get("country")]
    if remaining:
        log.info("Running Gemini inference for %d remaining images...", len(remaining))
        for idx, (doc_id, doc) in enumerate(remaining):
            description = doc.get("description", "")
            if isinstance(description, dict):
                description = description.get("text", "")
            if not description:
                continue
            result = await infer_location_from_description(description)
            if result.get("country"):
                meta = doc.get("metadata", {})
                for field in ("country", "city", "place"):
                    if result.get(field):
                        meta[field] = result[field]
                gemini_count += 1
            # Rate limit
            if (idx + 1) % 10 == 0:
                log.info("  Gemini inference: %d / %d", idx + 1, len(remaining))
                await asyncio.sleep(1.0)
            else:
                await asyncio.sleep(0.2)

    log.info("Gemini inference: %d images enriched", gemini_count)

    # Step 6: Count final stats
    with_country = sum(1 for _, doc in docs if doc.get("metadata", {}).get("country"))
    without_country = len(docs) - with_country

    # Step 7: Bulk update ES
    actions = []
    for doc_id, doc in docs:
        meta = doc.get("metadata", {})
        update_fields = {}
        for field in ("country", "city", "place", "date"):
            if meta.get(field):
                update_fields[field] = meta[field]
        if update_fields:
            actions.append({
                "_op_type": "update",
                "_index": ES_INDEX,
                "_id": doc_id,
                "doc": {"metadata": update_fields},
            })

    if actions:
        success, errors = bulk(
            es_client.options(request_timeout=300),
            actions,
            raise_on_error=False,
            refresh="wait_for",
        )
        log.info("Bulk updated %d docs (%d errors)", success, len(errors) if errors else 0)
        if errors:
            for err in errors[:3]:
                log.error("  %s", err)

    elapsed = time.time() - start_time
    log.info(
        "Location enrichment complete in %.1fs\n"
        "  Total: %d | With country: %d | Unknown: %d\n"
        "  Via parsing: %d | Via proximity: %d | Via Gemini: %d",
        elapsed, len(docs), with_country, without_country,
        parsed_count, proximity_count, gemini_count,
    )


# ---------------------------------------------------------------------------
# Stage 1 filters — free (no API calls)
# ---------------------------------------------------------------------------
def is_screenshot(filename: str) -> bool:
    """Check if filename matches known screenshot patterns."""
    fn_lower = filename.lower()
    patterns = [
        "screenshot_", "screen_", "screen shot",
        "_screenshot", "captura de pantalla", "captura_",
    ]
    return any(p in fn_lower for p in patterns)


def filter_bursts(
    batch_data: list[tuple],
    prev_dt: datetime | None = None,
    prev_camera: str | None = None,
) -> tuple[list[tuple], datetime | None, str | None]:
    """Remove burst photos (same camera, <2s apart). Keep first of each burst.

    Returns (filtered_data, last_dt, last_camera) for cross-batch continuity.
    """
    if not batch_data:
        return batch_data, prev_dt, prev_camera

    # Parse dates and sort within batch
    def _parse_dt(meta):
        date_str = meta.get("date", "")
        if date_str:
            try:
                return datetime.fromisoformat(date_str)
            except (ValueError, TypeError):
                pass
        return None

    dated = [(item, _parse_dt(item[2])) for item in batch_data]
    dated.sort(key=lambda x: x[1] or datetime.max)

    kept = []
    last_dt = prev_dt
    last_cam = prev_camera

    for item, dt in dated:
        camera = item[2].get("camera", "")
        if dt and last_dt and camera and camera == last_cam:
            gap = abs((dt - last_dt).total_seconds())
            if gap < 2.0:
                log.info("  Skipping %s: burst (%.1fs gap)", item[0], gap)
                continue
        kept.append(item)
        if dt:
            last_dt = dt
            last_cam = camera

    return kept, last_dt, last_cam


# ---------------------------------------------------------------------------
# Stage 2 filter — Gemini Flash content classification
# ---------------------------------------------------------------------------
async def classify_image_content(b64_image: str) -> str:
    """Classify image content using Gemini Flash. Returns category string."""
    client = get_gemini_client()
    try:
        resp = await client.aio.models.generate_content(
            model=GEMINI_FLASH_MODEL,
            contents=[
                types.Part.from_bytes(
                    data=base64.b64decode(b64_image), mime_type="image/jpeg"
                ),
                (
                    "Classify this image into exactly ONE category:\n"
                    "- PHOTO: A real photograph of people, places, nature, events, travel, food, pets, activities\n"
                    "- SCREENSHOT: A capture of a phone/computer screen, app interface, chat, social media\n"
                    "- DOCUMENT: A ticket, receipt, coupon, QR code, boarding pass, invoice, menu, sign with text\n"
                    "- OBJECT: A photo of ONLY a product box, packaging, device, single item on a plain surface\n"
                    "- INAPPROPRIATE: Nudity, explicit content, dating app profiles/screenshots\n"
                    "- OTHER: Anything that doesn't fit above categories\n\n"
                    "Reply with ONLY the category word."
                ),
            ],
            config=types.GenerateContentConfig(
                max_output_tokens=256,
                temperature=0.2,
            ),
        )
        raw = (resp.text or "").strip().upper()
        valid = {"PHOTO", "SCREENSHOT", "DOCUMENT", "OBJECT", "INAPPROPRIATE", "OTHER"}
        for cat in valid:
            if cat in raw:
                return cat
        return "OTHER"
    except Exception as e:
        log.warning("Classification failed for image: %s", e)
        return "PHOTO"  # Default to keeping on error


# ---------------------------------------------------------------------------
# Catalog — quick EXIF scan (no AI calls)
# ---------------------------------------------------------------------------
async def catalog_all():
    """Quick EXIF scan: index all S3 images with metadata + thumbnail only (no AI calls).

    For each un-indexed image:
    1. Download + extract EXIF metadata (pure local)
    2. Free filters: no camera → skip, screenshot filename → skip
    3. Resize to thumbnail
    4. Index minimal doc: {id, source_key, status="cataloged", metadata, base64_thumb}

    Uses concurrent S3 downloads (10 at a time) for speed.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    start_time = time.time()
    s3_client = get_source_client()
    es_client = get_es_client()
    ensure_index(es_client)

    log.info("Listing all images in source bucket '%s'...", SOURCE_BUCKET)
    all_keys = list_all_images(s3_client, SOURCE_BUCKET)
    log.info("Found %d total images in source", len(all_keys))

    if not all_keys:
        log.error("No images found in source bucket!")
        return

    existing_keys = get_existing_keys(es_client)
    new_keys = [k for k in all_keys if k not in existing_keys]
    log.info(
        "Already indexed: %d | New to catalog: %d",
        len(existing_keys), len(new_keys),
    )

    if not new_keys:
        log.info("All images already indexed. Nothing to catalog!")
        return

    next_id = len(existing_keys)
    cataloged = 0
    skipped = 0
    failed = 0
    documents: list[dict] = []

    def _download_and_process(key):
        """Download from S3, extract EXIF, resize — all in one thread."""
        raw = download_image_raw(s3_client, SOURCE_BUCKET, key)
        meta = extract_exif_metadata(raw, key)
        if not meta.get("camera"):
            return key, None, meta, "no_camera"
        if is_screenshot(meta["filename"]):
            return key, None, meta, "screenshot"
        b64 = resize_to_b64(raw)
        return key, b64, meta, "ok"

    BATCH = 50
    for batch_start in range(0, len(new_keys), BATCH):
        batch_keys = new_keys[batch_start: batch_start + BATCH]

        with ThreadPoolExecutor(max_workers=10) as pool:
            futures = {
                pool.submit(_download_and_process, k): k for k in batch_keys
            }
            for fut in as_completed(futures):
                key = futures[fut]
                try:
                    _, b64, meta, status = fut.result()
                    if status != "ok":
                        skipped += 1
                        continue
                    doc = {
                        "id": next_id,
                        "source_key": key,
                        "status": "cataloged",
                        "metadata": meta,
                        "base64_thumb": b64,
                    }
                    documents.append(doc)
                    next_id += 1
                    cataloged += 1
                except Exception as e:
                    log.error("Failed to catalog %s: %s", key, e)
                    failed += 1

        # Bulk index after each batch
        if documents:
            _bulk_index(es_client, documents)
            documents.clear()

        total_done = batch_start + len(batch_keys)
        log.info(
            "  Scanned %d / %d (%.0f%%) — cataloged: %d, skipped: %d",
            total_done, len(new_keys),
            total_done / len(new_keys) * 100,
            cataloged, skipped,
        )

    elapsed = time.time() - start_time
    log.info(
        "Catalog complete in %.1fs: cataloged=%d, skipped=%d, failed=%d",
        elapsed, cataloged, skipped, failed,
    )


def get_cataloged_by_date(
    es_client: Elasticsearch, limit: int = 1000
) -> list[tuple[str, dict]]:
    """Get the most recent cataloged (not yet fully processed) docs sorted by date.

    Returns list of (source_key, full_doc) tuples.
    """
    resp = es_client.search(
        index=ES_INDEX,
        body={
            "query": {"term": {"status": "cataloged"}},
            "sort": [{"metadata.date": {"order": "desc", "missing": "_last"}}],
            "size": limit,
        },
    )
    return [
        (hit["_source"]["source_key"], hit["_source"])
        for hit in resp["hits"]["hits"]
    ]


async def process_from_catalog(es_client: Elasticsearch, cataloged_docs: list[tuple[str, dict]]):
    """Process cataloged docs through the full AI pipeline (classify → embed → dedup → describe → mood).

    Each doc already has base64_thumb and metadata from the catalog step.
    Updates surviving docs to status='ready' with description, mood, and image_embedding.
    """
    start_time = time.time()
    log.info("Processing %d cataloged images through AI pipeline...", len(cataloged_docs))

    # Load existing embeddings for visual dedup
    log.info("Loading existing embeddings for visual dedup...")
    existing_emb_resp = es_client.search(
        index=ES_INDEX,
        body={
            "query": {"bool": {"must": [{"term": {"status": "ready"}}]}},
            "size": 10000,
        },
        source_includes=["image_embedding"],
    )
    seen_embeddings = [
        hit["_source"]["image_embedding"]
        for hit in existing_emb_resp["hits"]["hits"]
        if hit["_source"].get("image_embedding")
    ]
    log.info("Loaded %d existing embeddings", len(seen_embeddings))

    processed = 0
    failed = 0
    skipped_not_photo = 0
    skipped_burst = 0
    skipped_duplicate = 0
    documents: list[dict] = []

    # Burst detection state
    last_burst_ts = None
    last_burst_cam = None

    async with httpx.AsyncClient() as http_client:
        for batch_start in range(0, len(cataloged_docs), BATCH_SIZE):
            batch_slice = cataloged_docs[batch_start: batch_start + BATCH_SIZE]
            log.info(
                "Batch %d-%d / %d  (%.0f%%)",
                batch_start + 1,
                batch_start + len(batch_slice),
                len(cataloged_docs),
                (batch_start / max(len(cataloged_docs), 1)) * 100,
            )

            # Build batch_data from cataloged docs (already have b64 + metadata)
            batch_data = []
            for source_key, doc in batch_slice:
                b64 = doc.get("base64_thumb", "")
                meta = doc.get("metadata", {})
                if not b64:
                    log.warning("  Skipping %s: no thumbnail in catalog", source_key)
                    failed += 1
                    continue
                batch_data.append((source_key, b64, meta))

            if not batch_data:
                continue

            # Burst detection
            before_burst = len(batch_data)
            batch_data, last_burst_ts, last_burst_cam = filter_bursts(
                batch_data, last_burst_ts, last_burst_cam
            )
            skipped_burst += before_burst - len(batch_data)

            if not batch_data:
                continue

            # Gemini Flash content classification
            classify_tasks = [
                classify_image_content(b64) for _, b64, _ in batch_data
            ]
            classifications = await asyncio.gather(*classify_tasks)

            filtered_batch = []
            for (k, b64, meta), cls in zip(batch_data, classifications):
                if cls == "PHOTO":
                    filtered_batch.append((k, b64, meta))
                else:
                    log.info("  Skipping %s: classified as %s", k, cls)
                    skipped_not_photo += 1
            batch_data = filtered_batch

            if not batch_data:
                continue

            # Reverse geocode GPS coordinates
            for key, b64, meta in batch_data:
                gps = meta.get("gps")
                if gps and not meta.get("location"):
                    location = await reverse_geocode(http_client, gps[0], gps[1])
                    if location:
                        meta["location"] = location

            # Embed + visual deduplication
            embed_tasks = [
                embed_image_vertex(http_client, b64) for _, b64, _ in batch_data
            ]
            embed_results = await asyncio.gather(*embed_tasks, return_exceptions=True)

            deduped_batch = []
            for idx, (key, b64, meta) in enumerate(batch_data):
                emb = embed_results[idx]
                if isinstance(emb, Exception):
                    log.error("  Embedding failed for %s: %s", key, emb)
                    failed += 1
                    continue
                is_dup = False
                for existing_emb in seen_embeddings:
                    if cosine_similarity(emb, existing_emb) > 0.95:
                        is_dup = True
                        break
                if is_dup:
                    log.info("  Skipping %s: visual duplicate", key)
                    skipped_duplicate += 1
                    continue
                seen_embeddings.append(emb)
                deduped_batch.append((key, b64, meta, emb))

            if not deduped_batch:
                continue

            # Describe + mood
            desc_tasks = [
                describe_image_gemini(b64) for _, b64, _, _ in deduped_batch
            ]
            mood_tasks = [
                classify_mood_gemini(b64) for _, b64, _, _ in deduped_batch
            ]
            desc_results = await asyncio.gather(*desc_tasks, return_exceptions=True)
            mood_results = await asyncio.gather(*mood_tasks, return_exceptions=True)

            # Build complete docs (replaces the cataloged doc in ES)
            for idx, (key, b64, meta, emb) in enumerate(deduped_batch):
                desc = desc_results[idx]
                mood = mood_results[idx]

                if isinstance(desc, Exception):
                    log.warning("  Description failed for %s: %s", key, desc)
                    desc = "No description available."
                if isinstance(mood, Exception):
                    log.warning("  Mood failed for %s: %s", key, mood)
                    mood = "calm"

                # Find the original doc to preserve id
                orig_doc = next(
                    (d for sk, d in cataloged_docs if sk == key), {}
                )
                doc = {
                    "id": orig_doc.get("id", 0),
                    "source_key": key,
                    "status": "ready",
                    "description": desc,
                    "mood": mood,
                    "metadata": meta,
                    "image_embedding": emb,
                    "base64_thumb": b64,
                }
                documents.append(doc)
                processed += 1

            # Bulk index every 50 documents
            if len(documents) >= 50:
                _bulk_index(es_client, documents)
                documents.clear()

            # Rate limit between batches
            if batch_start + BATCH_SIZE < len(cataloged_docs):
                await asyncio.sleep(1.0)

    if documents:
        _bulk_index(es_client, documents)

    elapsed = time.time() - start_time
    log.info(
        "Catalog processing done! Processed: %d | Failed: %d | Time: %.1fs\n"
        "  Filter stats:\n"
        "    Bursts: %d | Not a photo: %d | Visual duplicates: %d",
        processed, failed, elapsed,
        skipped_burst, skipped_not_photo, skipped_duplicate,
    )


# ---------------------------------------------------------------------------
# Main — full migration
# ---------------------------------------------------------------------------
async def main():
    start_time = time.time()
    es_client = get_es_client()

    # Ensure index exists
    ensure_index(es_client)

    # Check for cataloged docs — process by date
    process_limit = 10000 if "--all" in sys.argv else 1000
    cataloged_docs = get_cataloged_by_date(es_client, limit=process_limit)
    if cataloged_docs:
        log.info(
            "Found %d cataloged images — processing top %d by date",
            len(cataloged_docs), len(cataloged_docs),
        )
        await process_from_catalog(es_client, cataloged_docs)
        return

    log.info("No cataloged images found — falling back to direct S3 processing")

    client = get_source_client()

    # 1. List all images in source bucket
    log.info("Listing all images in source bucket '%s' ...", SOURCE_BUCKET)
    all_keys = list_all_images(client, SOURCE_BUCKET)
    log.info("Found %d total images in source", len(all_keys))

    if not all_keys:
        log.error("No images found in source bucket!")
        return

    # 2. Check which are already in ES
    existing_keys = get_existing_keys(es_client)
    new_keys = [k for k in all_keys if k not in existing_keys]
    log.info(
        "Already indexed: %d | New to process: %d",
        len(all_keys) - len(new_keys), len(new_keys),
    )

    if not new_keys:
        log.info("All images already indexed. Nothing to do!")
        return

    # 3. Load existing embeddings for visual dedup
    log.info("Loading existing embeddings for visual dedup...")
    existing_emb_resp = es_client.search(
        index=ES_INDEX,
        body={"query": {"match_all": {}}, "size": 10000},
        source_includes=["image_embedding"],
    )
    seen_embeddings = [
        hit["_source"]["image_embedding"]
        for hit in existing_emb_resp["hits"]["hits"]
        if hit["_source"].get("image_embedding")
    ]
    log.info("Loaded %d existing embeddings", len(seen_embeddings))

    # 4. Process new images in batches with multi-stage filter pipeline
    processed = 0
    failed = 0
    skipped_no_camera = 0
    skipped_screenshot = 0
    skipped_burst = 0
    skipped_not_photo = 0
    skipped_duplicate = 0
    documents: list[dict] = []

    # Assign IDs starting after the max existing ID
    next_id = len(existing_keys)

    # Burst detection state (carries across batches)
    last_burst_ts = None
    last_burst_cam = None

    async with httpx.AsyncClient() as http_client:
        for batch_start in range(0, len(new_keys), BATCH_SIZE):
            batch_keys = new_keys[batch_start: batch_start + BATCH_SIZE]
            log.info(
                "Batch %d-%d / %d  (%.0f%%)",
                batch_start + 1,
                batch_start + len(batch_keys),
                len(new_keys),
                (batch_start / max(len(new_keys), 1)) * 100,
            )

            # ── Stage 1: Download + EXIF + free filters ──
            batch_data = []
            for key in batch_keys:
                try:
                    raw = download_image_raw(client, SOURCE_BUCKET, key)
                    meta = extract_exif_metadata(raw, key)

                    # FILTER: No camera metadata → skip (WhatsApp, downloads, memes)
                    if not meta.get("camera"):
                        log.info("  Skipping %s: no camera metadata", key)
                        skipped_no_camera += 1
                        continue

                    # FILTER: Screenshot filename → skip
                    if is_screenshot(meta["filename"]):
                        log.info("  Skipping %s: screenshot filename", key)
                        skipped_screenshot += 1
                        continue

                    b64 = resize_to_b64(raw)
                    batch_data.append((key, b64, meta))
                except Exception as e:
                    log.error("  Failed to process %s: %s", key, e)
                    failed += 1

            if not batch_data:
                continue

            # ── Stage 1b: Burst detection (same camera, <2s apart) ──
            before_burst = len(batch_data)
            batch_data, last_burst_ts, last_burst_cam = filter_bursts(
                batch_data, last_burst_ts, last_burst_cam
            )
            skipped_burst += before_burst - len(batch_data)

            if not batch_data:
                continue

            # ── Stage 2: Gemini Flash content classification ──
            classify_tasks = [
                classify_image_content(b64) for _, b64, _ in batch_data
            ]
            classifications = await asyncio.gather(*classify_tasks)

            filtered_batch = []
            for (k, b64, meta), cls in zip(batch_data, classifications):
                if cls == "PHOTO":
                    filtered_batch.append((k, b64, meta))
                else:
                    log.info("  Skipping %s: classified as %s", k, cls)
                    skipped_not_photo += 1
            batch_data = filtered_batch

            if not batch_data:
                continue

            # Reverse geocode GPS coordinates
            for key, b64, meta in batch_data:
                gps = meta.get("gps")
                if gps and not meta.get("location"):
                    location = await reverse_geocode(http_client, gps[0], gps[1])
                    if location:
                        meta["location"] = location

            # ── Stage 3: Embed + visual deduplication ──
            embed_tasks = [
                embed_image_vertex(http_client, b64) for _, b64, _ in batch_data
            ]
            embed_results = await asyncio.gather(*embed_tasks, return_exceptions=True)

            # Check for visual duplicates (cosine > 0.95)
            deduped_batch = []
            for idx, (key, b64, meta) in enumerate(batch_data):
                emb = embed_results[idx]
                if isinstance(emb, Exception):
                    log.error("  Embedding failed for %s: %s", key, emb)
                    failed += 1
                    continue
                is_dup = False
                for existing_emb in seen_embeddings:
                    if cosine_similarity(emb, existing_emb) > 0.95:
                        is_dup = True
                        break
                if is_dup:
                    log.info("  Skipping %s: visual duplicate", key)
                    skipped_duplicate += 1
                    continue
                seen_embeddings.append(emb)
                deduped_batch.append((key, b64, meta, emb))

            if not deduped_batch:
                continue

            # ── Stage 4: Describe + mood (only for surviving images) ──
            desc_tasks = [
                describe_image_gemini(b64) for _, b64, _, _ in deduped_batch
            ]
            mood_tasks = [
                classify_mood_gemini(b64) for _, b64, _, _ in deduped_batch
            ]
            desc_results = await asyncio.gather(*desc_tasks, return_exceptions=True)
            mood_results = await asyncio.gather(*mood_tasks, return_exceptions=True)

            # Build documents from results
            for idx, (key, b64, meta, emb) in enumerate(deduped_batch):
                desc = desc_results[idx]
                mood = mood_results[idx]

                if isinstance(desc, Exception):
                    log.warning("  Description failed for %s: %s", key, desc)
                    desc = "No description available."
                if isinstance(mood, Exception):
                    log.warning("  Mood failed for %s: %s", key, mood)
                    mood = "calm"

                doc = {
                    "id": next_id,
                    "source_key": key,
                    "status": "ready",
                    "description": desc,
                    "mood": mood,
                    "metadata": meta,
                    "image_embedding": emb,
                    "base64_thumb": b64,
                }
                documents.append(doc)
                next_id += 1
                processed += 1

            # Bulk index every 50 documents
            if len(documents) >= 50:
                _bulk_index(es_client, documents)
                documents.clear()

            # Rate limit between batches
            if batch_start + BATCH_SIZE < len(new_keys):
                await asyncio.sleep(1.0)

    # Final bulk index
    if documents:
        _bulk_index(es_client, documents)

    elapsed = time.time() - start_time
    log.info(
        "Done! Processed: %d | Failed: %d | Total indexed: %d | Time: %.1fs\n"
        "  Filter stats:\n"
        "    No camera: %d | Screenshots: %d | Bursts: %d\n"
        "    Not a photo: %d | Visual duplicates: %d",
        processed, failed, len(existing_keys) + processed, elapsed,
        skipped_no_camera, skipped_screenshot, skipped_burst,
        skipped_not_photo, skipped_duplicate,
    )


def _bulk_index(es_client: Elasticsearch, documents: list[dict]):
    """Bulk index documents into Elasticsearch Serverless.

    Uses refresh='wait_for' so semantic_text embeddings are computed
    before the call returns, and a longer timeout for the ML model.
    """
    actions = [
        {
            "_index": ES_INDEX,
            "_id": doc["source_key"],
            "_source": doc,
        }
        for doc in documents
    ]
    success, errors = bulk(
        es_client.options(request_timeout=300),
        actions,
        raise_on_error=False,
        refresh="wait_for",
    )
    log.info("  Bulk indexed %d docs (%d errors)", success, len(errors) if errors else 0)
    if errors:
        for err in errors[:3]:
            log.error("    %s", err)


# ---------------------------------------------------------------------------
# Enrich — re-geocode and re-embed metadata for existing docs
# ---------------------------------------------------------------------------
async def enrich():
    """Re-enrich metadata: geocode GPS, rebuild metadata embeddings."""
    start_time = time.time()
    es_client = get_es_client()

    # Load all docs
    resp = es_client.search(
        index=ES_INDEX,
        body={"query": {"match_all": {}}, "size": 10000},
        source_excludes=["base64_thumb"],
    )
    docs = {hit["_id"]: hit["_source"] for hit in resp["hits"]["hits"]}
    log.info("Loaded %d documents for enrichment", len(docs))

    async with httpx.AsyncClient() as http_client:
        # Geocode GPS → location
        needs_geocode = [
            (doc_id, doc) for doc_id, doc in docs.items()
            if doc.get("metadata", {}).get("gps")
            and not doc.get("metadata", {}).get("location")
        ]
        if needs_geocode:
            log.info("Geocoding %d images...", len(needs_geocode))
            for idx, (doc_id, doc) in enumerate(needs_geocode):
                gps = doc["metadata"]["gps"]
                location = await reverse_geocode(http_client, gps[0], gps[1])
                if location:
                    doc["metadata"]["location"] = location
                await asyncio.sleep(0.5)
                if (idx + 1) % 50 == 0:
                    log.info("  geocoded %d / %d", idx + 1, len(needs_geocode))

    # Bulk update — ES Serverless will re-embed semantic_text fields automatically
    actions = []
    for doc_id, doc in docs.items():
        update_body = {}
        if doc.get("metadata"):
            update_body["metadata"] = doc["metadata"]
        if update_body:
            actions.append({
                "_op_type": "update",
                "_index": ES_INDEX,
                "_id": doc_id,
                "doc": update_body,
            })
    if actions:
        success, errors = bulk(es_client, actions, raise_on_error=False)
        log.info("Updated %d docs (%d errors)", success, len(errors) if errors else 0)

    elapsed = time.time() - start_time
    log.info("Enrichment done in %.1fs", elapsed)


# ---------------------------------------------------------------------------
# Reindex — force re-process all images
# ---------------------------------------------------------------------------
async def reindex():
    """Delete index and re-process all images from source."""
    es_client = get_es_client()
    if es_client.indices.exists(index=ES_INDEX):
        log.info("Deleting existing index '%s'...", ES_INDEX)
        es_client.indices.delete(index=ES_INDEX)
    await main()


# ---------------------------------------------------------------------------
# Deduplicate — remove near-duplicate images
# ---------------------------------------------------------------------------
async def deduplicate():
    """Remove near-duplicate images (cosine similarity > 0.95)."""
    es_client = get_es_client()
    resp = es_client.search(
        index=ES_INDEX,
        body={"query": {"match_all": {}}, "size": 10000},
        source_includes=["id", "source_key", "image_embedding"],
    )
    docs = [(hit["_id"], hit["_source"]) for hit in resp["hits"]["hits"]]
    log.info("Checking %d images for duplicates...", len(docs))

    to_delete = []
    seen_embeddings = []
    for doc_id, doc in docs:
        emb = doc.get("image_embedding")
        if not emb:
            continue
        is_dup = False
        for existing in seen_embeddings:
            if cosine_similarity(emb, existing) > 0.95:
                is_dup = True
                break
        if is_dup:
            to_delete.append(doc_id)
        else:
            seen_embeddings.append(emb)

    log.info("Found %d duplicates to remove", len(to_delete))
    if to_delete:
        actions = [
            {"_op_type": "delete", "_index": ES_INDEX, "_id": did}
            for did in to_delete
        ]
        success, _ = bulk(es_client, actions, raise_on_error=False)
        log.info("Deleted %d duplicate docs", success)


# ---------------------------------------------------------------------------
# Cleanup ready — burst detection + visual dedup on existing ready images
# ---------------------------------------------------------------------------
async def cleanup_ready():
    """Run burst detection + visual dedup on existing 'ready' images.

    The original batch of images was indexed before burst detection and
    visual deduplication existed. This cleans them up by rejecting
    burst photos and near-duplicates.
    """
    start_time = time.time()
    es_client = get_es_client()

    # Load all ready docs with metadata + embeddings
    resp = es_client.search(
        index=ES_INDEX,
        body={
            "query": {"term": {"status": "ready"}},
            "size": 10000,
            "sort": [{"metadata.date": {"order": "asc", "missing": "_last"}}],
        },
        source_includes=["source_key", "metadata", "image_embedding"],
    )
    docs = [(hit["_id"], hit["_source"]) for hit in resp["hits"]["hits"]]
    log.info("Loaded %d 'ready' images for cleanup", len(docs))

    if not docs:
        log.info("No ready images to clean up.")
        return

    # --- Phase 1: Burst detection ---
    log.info("Phase 1: Burst detection...")
    burst_reject_ids = []
    last_dt = None
    last_cam = None

    for doc_id, doc in docs:
        meta = doc.get("metadata", {})
        date_str = meta.get("date", "")
        camera = meta.get("camera", "")
        dt = None
        if date_str:
            try:
                dt = datetime.fromisoformat(date_str)
            except (ValueError, TypeError):
                pass

        if dt and last_dt and camera and camera == last_cam:
            gap = abs((dt - last_dt).total_seconds())
            if gap < 2.0:
                log.info("  Burst: %s (%.1fs gap, camera=%s)", doc.get("source_key", doc_id), gap, camera)
                burst_reject_ids.append(doc_id)
                continue  # Don't update last_dt/last_cam for rejected

        if dt:
            last_dt = dt
            last_cam = camera

    log.info("Burst detection: %d images to reject", len(burst_reject_ids))

    # --- Phase 2: Visual dedup ---
    log.info("Phase 2: Visual deduplication...")
    # Exclude burst-rejected from dedup
    burst_set = set(burst_reject_ids)
    dedup_reject_ids = []
    seen_embeddings = []

    for doc_id, doc in docs:
        if doc_id in burst_set:
            continue
        emb = doc.get("image_embedding")
        if not emb:
            continue
        is_dup = False
        for existing in seen_embeddings:
            if cosine_similarity(emb, existing) > 0.95:
                is_dup = True
                break
        if is_dup:
            log.info("  Visual dup: %s", doc.get("source_key", doc_id))
            dedup_reject_ids.append(doc_id)
        else:
            seen_embeddings.append(emb)

    log.info("Visual dedup: %d images to reject", len(dedup_reject_ids))

    # --- Bulk reject ---
    all_reject = burst_reject_ids + dedup_reject_ids
    if all_reject:
        actions = [
            {
                "_op_type": "update",
                "_index": ES_INDEX,
                "_id": did,
                "doc": {"status": "rejected"},
            }
            for did in all_reject
        ]
        success, errors = bulk(
            es_client.options(request_timeout=300),
            actions,
            raise_on_error=False,
            refresh="wait_for",
        )
        log.info("Rejected %d docs (%d errors)", success, len(errors) if errors else 0)

    elapsed = time.time() - start_time
    remaining = len(docs) - len(all_reject)
    log.info(
        "Cleanup complete in %.1fs: kept=%d, bursts=%d, visual_dups=%d",
        elapsed, remaining, len(burst_reject_ids), len(dedup_reject_ids),
    )


# ---------------------------------------------------------------------------
# Reclassify — re-run Gemini classification on existing "ready" images
# ---------------------------------------------------------------------------
async def reclassify_ready():
    """Re-classify existing 'ready' images through Gemini Flash.

    Images that were indexed before the classification pipeline existed
    may include tickets, screenshots, documents, etc. This command runs
    them through Stage 2 (Gemini classification) and rejects non-photos.
    """
    start_time = time.time()
    es_client = get_es_client()

    # Load all ready docs with thumbnails
    resp = es_client.search(
        index=ES_INDEX,
        body={
            "query": {"term": {"status": "ready"}},
            "size": 10000,
        },
        source_includes=["source_key", "base64_thumb"],
    )
    docs = [(hit["_id"], hit["_source"]) for hit in resp["hits"]["hits"]]
    log.info("Loaded %d 'ready' images for reclassification", len(docs))

    if not docs:
        log.info("No ready images to reclassify.")
        return

    rejected = 0
    kept = 0
    failed = 0

    for batch_start in range(0, len(docs), BATCH_SIZE):
        batch = docs[batch_start: batch_start + BATCH_SIZE]

        # Classify each image in the batch
        tasks_with_ids = []
        for doc_id, doc in batch:
            b64 = doc.get("base64_thumb", "")
            if not b64:
                log.warning("  Skipping %s: no thumbnail", doc_id)
                failed += 1
                continue
            tasks_with_ids.append((doc_id, classify_image_content(b64)))

        if not tasks_with_ids:
            continue

        results = await asyncio.gather(
            *[task for _, task in tasks_with_ids],
            return_exceptions=True,
        )

        reject_ids = []
        for (doc_id, _), cls in zip(tasks_with_ids, results):
            if isinstance(cls, Exception):
                log.warning("  Classification failed for %s: %s", doc_id, cls)
                failed += 1
                continue
            if cls != "PHOTO":
                log.info("  Rejecting %s: classified as %s", doc_id, cls)
                reject_ids.append(doc_id)
                rejected += 1
            else:
                kept += 1

        # Bulk update rejected docs
        if reject_ids:
            actions = [
                {
                    "_op_type": "update",
                    "_index": ES_INDEX,
                    "_id": did,
                    "doc": {"status": "rejected"},
                }
                for did in reject_ids
            ]
            bulk(
                es_client.options(request_timeout=300),
                actions,
                raise_on_error=False,
                refresh="wait_for",
            )

        total_done = batch_start + len(batch)
        log.info(
            "  Reclassified %d / %d (kept: %d, rejected: %d)",
            total_done, len(docs), kept, rejected,
        )

        # Rate limit between batches
        if batch_start + BATCH_SIZE < len(docs):
            await asyncio.sleep(1.0)

    elapsed = time.time() - start_time
    log.info(
        "Reclassification complete in %.1fs: kept=%d, rejected=%d, failed=%d",
        elapsed, kept, rejected, failed,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if "--backfill-status" in sys.argv:
        asyncio.run(backfill_status())
    elif "--catalog" in sys.argv:
        asyncio.run(catalog_all())
    elif "--reclassify" in sys.argv:
        asyncio.run(reclassify_ready())
    elif "--cleanup" in sys.argv:
        asyncio.run(cleanup_ready())
    elif "--enrich-locations" in sys.argv:
        asyncio.run(enrich_locations())
    elif "--enrich" in sys.argv:
        asyncio.run(enrich())
    elif "--reindex" in sys.argv:
        asyncio.run(reindex())
    elif "--deduplicate" in sys.argv:
        asyncio.run(deduplicate())
    else:
        asyncio.run(main())
