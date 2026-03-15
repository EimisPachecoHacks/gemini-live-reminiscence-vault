"""
Reminiscence Vault Backend — Elasticsearch + Gemini

Voice-controlled 3D photo visualization.

Stack:
  - Elasticsearch Serverless: image storage, semantic_text search, kNN vector search
  - Gemini Live API (Vertex AI): real-time voice agent (native ASR + LLM + TTS)
  - Vertex AI multimodalembedding@001: image embeddings for visual search
  - Gemini Flash: search commentary

Run: cd backend && pip install -r requirements.txt && python server.py
"""

import asyncio
import base64
import calendar
import io
import json
import logging
import os
import re
import wave
from contextlib import asynccontextmanager, suppress

import boto3
import httpx
import uvicorn
from dotenv import load_dotenv
from elasticsearch import AsyncElasticsearch
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from google import genai
from google.genai import types
from google.oauth2 import service_account
from google.auth.transport.requests import Request as AuthRequest
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("reminiscence-vault")

# Elasticsearch
ELASTIC_URL = os.getenv("ELASTIC_URL", "")
ELASTIC_API_KEY = os.getenv("ELASTIC_API_KEY", "")
ES_INDEX = os.getenv("ES_INDEX", "reminiscence-vault-images")

# Kibana / Agent Builder
# Auto-derive Kibana URL from ES URL (replace .es. with .kb.) if not set
KIBANA_URL = os.getenv("KIBANA_URL", "")
if not KIBANA_URL and ELASTIC_URL:
    KIBANA_URL = ELASTIC_URL.replace(".es.", ".kb.")
AGENT_BUILDER_AGENT_ID = "reminiscence-vault-agent"

# Google Cloud / Vertex AI
GOOGLE_CREDENTIALS_PATH = os.getenv(
    "GOOGLE_APPLICATION_CREDENTIALS", ""
)
GCP_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "crafty-cairn-469222-a8")
GCP_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")

# Gemini (all via Vertex AI — uses service account, no API key needed)
GEMINI_LIVE_MODEL = os.getenv(
    "GEMINI_LIVE_MODEL", "gemini-2.0-flash-live-preview-04-09"
)
GEMINI_FLASH_MODEL = os.getenv("GEMINI_FLASH_MODEL", "gemini-2.5-flash")

# Source image bucket (for full-resolution image serving)
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
SOURCE_BUCKET = os.getenv("S3_BUCKET", "")

BACKEND_PORT = int(os.getenv("BACKEND_PORT", "8100"))

# ---------------------------------------------------------------------------
# Elasticsearch client
# ---------------------------------------------------------------------------
es: AsyncElasticsearch | None = None


def _build_es_client() -> AsyncElasticsearch:
    kwargs: dict = {"hosts": [ELASTIC_URL]}
    if ELASTIC_API_KEY:
        kwargs["api_key"] = ELASTIC_API_KEY
    kwargs["verify_certs"] = True
    kwargs["request_timeout"] = 60
    return AsyncElasticsearch(**kwargs)


# ---------------------------------------------------------------------------
# Google Cloud auth (for Vertex AI multimodal embeddings)
# ---------------------------------------------------------------------------
_gcp_credentials = None


def _get_gcp_credentials():
    global _gcp_credentials
    if _gcp_credentials is None and GOOGLE_CREDENTIALS_PATH:
        _gcp_credentials = service_account.Credentials.from_service_account_file(
            GOOGLE_CREDENTIALS_PATH,
            scopes=["https://www.googleapis.com/auth/cloud-platform"],
        )
    if _gcp_credentials and not _gcp_credentials.valid:
        _gcp_credentials.refresh(AuthRequest())
    return _gcp_credentials


async def _get_access_token() -> str:
    creds = await asyncio.to_thread(_get_gcp_credentials)
    return creds.token


# ---------------------------------------------------------------------------
# Gemini client (via Vertex AI — uses service account for everything)
# ---------------------------------------------------------------------------
gemini_client: genai.Client | None = None


def _build_gemini_client() -> genai.Client:
    """Build Gemini client using Vertex AI auth (service account).
    No separate GEMINI_API_KEY needed — everything goes through GCP."""
    return genai.Client(
        vertexai=True,
        project=GCP_PROJECT,
        location=GCP_LOCATION,
    )


# ---------------------------------------------------------------------------
# Helpers — Vertex AI multimodal embedding (text→image vector for kNN)
# ---------------------------------------------------------------------------
VERTEX_EMBED_URL = (
    f"https://{GCP_LOCATION}-aiplatform.googleapis.com/v1/"
    f"projects/{GCP_PROJECT}/locations/{GCP_LOCATION}/"
    f"publishers/google/models/multimodalembedding@001:predict"
)


async def embed_text_vertex(text: str) -> list[float]:
    """Embed a text query using Vertex AI multimodalembedding@001.

    Returns a 1408-dim vector in the same space as image embeddings,
    used for kNN search on the image_embedding dense_vector field.
    """
    token = await _get_access_token()
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            VERTEX_EMBED_URL,
            json={"instances": [{"text": text}]},
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["predictions"][0]["textEmbedding"]


# ---------------------------------------------------------------------------
# On-demand processing — pipeline functions
# ---------------------------------------------------------------------------
_processing_lock: set[str] = set()  # source_keys currently being processed

VERTEX_EMBED_IMAGE_URL = VERTEX_EMBED_URL  # same endpoint for image embeddings


async def _od_embed_image(b64_image: str) -> list[float]:
    """Embed an image using Vertex AI multimodalembedding@001. Returns 1408-dim vector."""
    token = await _get_access_token()
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            VERTEX_EMBED_IMAGE_URL,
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


async def _od_classify(b64_image: str) -> str:
    """Classify image content using Gemini Flash. Returns category string."""
    if not gemini_client:
        return "PHOTO"
    try:
        resp = await gemini_client.aio.models.generate_content(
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
        log.warning("On-demand classification failed: %s", e)
        return "PHOTO"


async def _od_describe(b64_image: str) -> str:
    """Generate a rich, searchable description using Gemini Flash."""
    if not gemini_client:
        return "No description available."
    try:
        resp = await gemini_client.aio.models.generate_content(
            model=GEMINI_FLASH_MODEL,
            contents=[
                types.Part.from_bytes(
                    data=base64.b64decode(b64_image), mime_type="image/jpeg"
                ),
                (
                    "Describe this image in detail for a searchable photo database. "
                    "Write a single paragraph (3-5 sentences) covering ALL of the following categories that apply:\n"
                    "- SUBJECT: Who or what is the main subject\n"
                    "- ACTIVITY: What is happening\n"
                    "- SETTING: Indoor/outdoor, location type\n"
                    "- TIME: Time of day and season if visible\n"
                    "- WEATHER: Sky conditions, lighting\n"
                    "- COLORS: Dominant colors\n"
                    "- OBJECTS: Notable objects\n"
                    "- STYLE: Photo style\n"
                    "- MOOD: Emotional feeling\n"
                    "- NATURE: Natural elements\n\n"
                    "Be specific and use natural language."
                ),
            ],
            config=types.GenerateContentConfig(
                max_output_tokens=512,
                temperature=0.3,
            ),
        )
        return (resp.text or "No description available.").strip()
    except Exception as e:
        log.warning("On-demand description failed: %s", e)
        return "No description available."


async def _od_mood(b64_image: str) -> str:
    """Classify image mood using Gemini Flash."""
    if not gemini_client:
        return "calm"
    try:
        resp = await gemini_client.aio.models.generate_content(
            model=GEMINI_FLASH_MODEL,
            contents=[
                types.Part.from_bytes(
                    data=base64.b64decode(b64_image), mime_type="image/jpeg"
                ),
                (
                    "Choose exactly ONE mood for this image:\n"
                    "calm, energetic, dramatic, romantic, nostalgic, adventurous, mysterious, joyful\n\n"
                    "Reply with ONLY the single mood word."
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
    except Exception as e:
        log.warning("On-demand mood classification failed: %s", e)
        return "calm"


async def find_matching_cataloged(parsed: dict, limit: int = 50) -> list[str]:
    """Find cataloged (not yet processed) docs matching date/location filters.

    Returns list of source_keys for docs that match but haven't been fully processed.
    """
    must_clauses: list[dict] = [{"term": {"status": "cataloged"}}]

    if parsed.get("country"):
        must_clauses.append({"term": {"metadata.country": parsed["country"]}})
    if parsed.get("city"):
        must_clauses.append({"term": {"metadata.city": parsed["city"]}})
    if parsed.get("date_from") and parsed.get("date_to"):
        must_clauses.append(
            {"range": {"metadata.date": {
                "gte": parsed["date_from"],
                "lte": parsed["date_to"] + "T23:59:59",
            }}}
        )

    # Only search if we have at least one meaningful filter beyond status
    if len(must_clauses) < 2:
        return []

    try:
        resp = await es.search(
            index=ES_INDEX,
            body={
                "query": {"bool": {"must": must_clauses}},
                "size": limit,
                "sort": [{"metadata.date": {"order": "desc", "missing": "_last"}}],
            },
            source_includes=["source_key"],
        )
        return [hit["_source"]["source_key"] for hit in resp["hits"]["hits"]]
    except Exception as e:
        log.warning("find_matching_cataloged failed: %s", e)
        return []


async def process_on_demand_batch(source_keys: list[str]) -> list[dict]:
    """Process a batch of cataloged images through the AI pipeline.

    For each source_key:
    1. Get cataloged doc from ES (has base64_thumb)
    2. Classify → skip if not PHOTO (mark status='rejected')
    3. Embed → describe → mood
    4. Update ES doc: status='ready' + all heavy fields

    Returns list of processed image dicts.
    """
    processed_images = []

    for source_key in source_keys:
        if source_key in _processing_lock:
            continue
        _processing_lock.add(source_key)

        try:
            # Get cataloged doc from ES
            resp = await es.search(
                index=ES_INDEX,
                body={"query": {"term": {"source_key": source_key}}, "size": 1},
            )
            hits = resp["hits"]["hits"]
            if not hits:
                continue

            doc = hits[0]["_source"]
            doc_id = hits[0]["_id"]

            if doc.get("status") != "cataloged":
                continue

            b64 = doc.get("base64_thumb", "")
            if not b64:
                continue

            # Classify
            category = await _od_classify(b64)
            if category != "PHOTO":
                log.info("On-demand: %s classified as %s — rejecting", source_key, category)
                await es.update(
                    index=ES_INDEX, id=doc_id,
                    body={"doc": {"status": "rejected"}},
                )
                continue

            # Embed + describe + mood in parallel
            emb_task = _od_embed_image(b64)
            desc_task = _od_describe(b64)
            mood_task = _od_mood(b64)
            emb, desc, mood = await asyncio.gather(
                emb_task, desc_task, mood_task, return_exceptions=True
            )

            if isinstance(emb, Exception):
                log.warning("On-demand embed failed for %s: %s", source_key, emb)
                await es.update(
                    index=ES_INDEX, id=doc_id,
                    body={"doc": {"status": "rejected"}},
                )
                continue
            if isinstance(desc, Exception):
                desc = "No description available."
            if isinstance(mood, Exception):
                mood = "calm"

            # Update ES doc to ready
            update_body = {
                "status": "ready",
                "description": desc,
                "mood": mood,
                "image_embedding": emb,
            }
            await es.update(
                index=ES_INDEX, id=doc_id,
                body={"doc": update_body},
                refresh="wait_for",
                request_timeout=120,
            )

            processed_images.append({
                "id": doc.get("id"),
                "source_key": source_key,
                "description": desc,
                "metadata": doc.get("metadata", {}),
            })
            log.info("On-demand: processed %s → ready", source_key)

        except Exception as e:
            log.error("On-demand processing failed for %s: %s", source_key, e)
        finally:
            _processing_lock.discard(source_key)

    return processed_images


# ---------------------------------------------------------------------------
# Helpers — Elasticsearch queries
# ---------------------------------------------------------------------------
async def es_count() -> int:
    resp = await es.count(index=ES_INDEX)
    return resp["count"]


async def es_get_all_images() -> list[dict]:
    """Return all fully-processed image docs (without heavy fields)."""
    resp = await es.search(
        index=ES_INDEX,
        body={"query": {"bool": {"should": [
            {"term": {"status": "ready"}},
            {"bool": {"must_not": {"exists": {"field": "status"}}}},
        ], "minimum_should_match": 1}}, "size": 10000},
        source_excludes=["base64_thumb", "image_embedding", "metadata_embedding"],
    )
    hits = resp["hits"]["hits"]
    # Sort by id for stable ordering
    hits.sort(key=lambda h: h["_source"].get("id", 0))
    return [h["_source"] for h in hits]


async def es_get_image_by_id(image_id: int) -> dict | None:
    """Get a single image doc by its id field."""
    resp = await es.search(
        index=ES_INDEX,
        body={"query": {"term": {"id": image_id}}, "size": 1},
    )
    hits = resp["hits"]["hits"]
    return hits[0]["_source"] if hits else None


async def es_get_thumbnail(image_id: int) -> str | None:
    """Get base64 thumbnail for an image."""
    resp = await es.search(
        index=ES_INDEX,
        body={"query": {"term": {"id": image_id}}, "size": 1},
        source_includes=["base64_thumb"],
    )
    hits = resp["hits"]["hits"]
    if not hits:
        return None
    return hits[0]["_source"].get("base64_thumb")


async def es_get_source_key(image_id: int) -> str | None:
    """Get the source bucket key for an image."""
    resp = await es.search(
        index=ES_INDEX,
        body={"query": {"term": {"id": image_id}}, "size": 1},
        source_includes=["source_key"],
    )
    hits = resp["hits"]["hits"]
    if not hits:
        return None
    return hits[0]["_source"].get("source_key")


_query_cache: dict[str, dict] = {}

# Known locations for fast local parsing (no Gemini needed)
_COUNTRY_NAMES = {
    "japan": "Japan", "argentina": "Argentina", "chile": "Chile",
    "peru": "Peru", "costa rica": "Costa Rica", "united states": "United States",
    "brazil": "Brazil", "colombia": "Colombia", "mexico": "Mexico",
    "spain": "Spain", "france": "France", "italy": "Italy",
    "germany": "Germany", "australia": "Australia", "thailand": "Thailand",
}
_PLACE_TO_LOCATION = {
    "shibuya": {"country": "Japan", "city": "Tokyo", "place": "Shibuya"},
    "shinjuku": {"country": "Japan", "city": "Tokyo", "place": "Shinjuku"},
    "akihabara": {"country": "Japan", "city": "Tokyo", "place": "Akihabara"},
    "harajuku": {"country": "Japan", "city": "Tokyo", "place": "Harajuku"},
    "asakusa": {"country": "Japan", "city": "Tokyo", "place": "Asakusa"},
    "kiyomizu-dera": {"country": "Japan", "city": "Kyoto", "place": "Kiyomizu-dera"},
    "kiyomizu": {"country": "Japan", "city": "Kyoto", "place": "Kiyomizu-dera"},
    "arashiyama": {"country": "Japan", "city": "Kyoto", "place": "Arashiyama"},
    "fushimi inari": {"country": "Japan", "city": "Kyoto", "place": "Fushimi Inari"},
    "dotonbori": {"country": "Japan", "city": "Osaka", "place": "Dotonbori"},
    "tokyo": {"country": "Japan", "city": "Tokyo"},
    "kyoto": {"country": "Japan", "city": "Kyoto"},
    "osaka": {"country": "Japan", "city": "Osaka"},
    "yamanakako": {"country": "Japan", "city": "Yamanakako"},
    "machu picchu": {"country": "Peru", "city": "Cusco", "place": "Machu Picchu"},
    "cusco": {"country": "Peru", "city": "Cusco"},
    "lima": {"country": "Peru", "city": "Lima"},
    "buenos aires": {"country": "Argentina", "city": "Buenos Aires"},
    "santiago": {"country": "Chile", "city": "Santiago"},
    "valparaiso": {"country": "Chile", "city": "Valparaiso"},
    "san jose": {"country": "Costa Rica", "city": "San Jose"},
    "monteverde": {"country": "Costa Rica", "place": "Monteverde"},
}


_MONTH_TO_NUM = {
    "january": "01", "february": "02", "march": "03", "april": "04",
    "may": "05", "june": "06", "july": "07", "august": "08",
    "september": "09", "october": "10", "november": "11", "december": "12",
}


def _local_parse_query(query: str) -> dict | None:
    """Fast local parsing for simple queries (country/city/place names).

    Handles:
    - Simple location: "japan", "shibuya", "machu picchu"
    - Location + content: "dogs in japan", "food in peru"
    - Location + date: "japan in september 2025"

    Returns parsed dict if matched, None otherwise (falls through to Gemini).
    """
    q = query.strip().lower()

    # Exact country match
    if q in _COUNTRY_NAMES:
        return {"country": _COUNTRY_NAMES[q], "semantic_query": ""}

    # Exact place/city match
    if q in _PLACE_TO_LOCATION:
        result = dict(_PLACE_TO_LOCATION[q])
        # Keep place as semantic query too (place field may not have exact match)
        if "place" in result:
            result["semantic_query"] = q
        else:
            result["semantic_query"] = ""
        return result

    # Pattern: standalone "<month> <year>" or "<year>"
    date_match = re.match(r"^(?:photos?\s+(?:from\s+)?)?(\w+)\s+(\d{4})$", q)
    if date_match:
        month_name, year = date_match.group(1), date_match.group(2)
        month_num = _MONTH_TO_NUM.get(month_name.lower())
        if month_num:
            last_day = calendar.monthrange(int(year), int(month_num))[1]
            return {
                "date_from": f"{year}-{month_num}-01",
                "date_to": f"{year}-{month_num}-{last_day:02d}",
                "semantic_query": "",
            }
    # Pattern: standalone year "2024" or "photos from 2024"
    year_match = re.match(r"^(?:photos?\s+(?:from\s+)?)?(\d{4})$", q)
    if year_match:
        year = year_match.group(1)
        return {
            "date_from": f"{year}-01-01",
            "date_to": f"{year}-12-31",
            "semantic_query": "",
        }

    # Pattern: "<content> in <location>" or "<location> in <month> <year>"
    in_match = re.match(r"^(.+?)\s+in\s+(.+)$", q, re.IGNORECASE)
    if in_match:
        part_a, part_b = in_match.group(1).strip(), in_match.group(2).strip()

        # Check if part_b is a location: "dogs in japan"
        if part_b in _COUNTRY_NAMES:
            return {"country": _COUNTRY_NAMES[part_b], "semantic_query": part_a}
        if part_b in _PLACE_TO_LOCATION:
            result = dict(_PLACE_TO_LOCATION[part_b])
            result["semantic_query"] = part_a
            return result

        # Check if part_a is a location and part_b is a date: "japan in september 2025"
        date_match = re.match(r"(\w+)\s+(\d{4})", part_b)
        if date_match:
            month_name, year = date_match.group(1), date_match.group(2)
            month_num = _MONTH_TO_NUM.get(month_name.lower())
            if month_num:
                result = {}
                if part_a in _COUNTRY_NAMES:
                    result["country"] = _COUNTRY_NAMES[part_a]
                elif part_a in _PLACE_TO_LOCATION:
                    result.update(_PLACE_TO_LOCATION[part_a])
                if result:
                    last_day = calendar.monthrange(int(year), int(month_num))[1]
                    result["date_from"] = f"{year}-{month_num}-01"
                    result["date_to"] = f"{year}-{month_num}-{last_day:02d}"
                    result["semantic_query"] = ""
                    return result

    return None


async def parse_search_query(query: str) -> dict:
    """Parse a natural language search query into structured filters.

    Uses fast local parsing for simple location names, and Gemini Flash
    for complex queries with dates, mixed content, etc.

    Returns dict with optional keys: country, city, place, date_from, date_to, semantic_query.
    """
    if query in _query_cache:
        return _query_cache[query]

    # Fast path: simple location names
    local_result = _local_parse_query(query)
    if local_result is not None:
        _query_cache[query] = local_result
        log.info("Parsed query '%s' → %s (local)", query, local_result)
        return local_result

    # Complex queries: use Gemini Flash
    if not gemini_client:
        return {"semantic_query": query}

    for attempt in range(2):  # Retry once on failure
        try:
            resp = await gemini_client.aio.models.generate_content(
                model=GEMINI_FLASH_MODEL,
                contents=(
                    "You are a search query parser for a photo collection. Parse the user's search query "
                    "into structured filters.\n\n"
                    "Known countries in the collection: Japan, Argentina, Chile, Peru, Costa Rica\n"
                    "Known cities: Tokyo, Kyoto, Osaka, Buenos Aires, Santiago, Lima, Cusco, San Jose\n"
                    "Known places: Shibuya, Akihabara, Kiyomizu-dera, Machu Picchu, Arashiyama, etc.\n\n"
                    "Rules:\n"
                    "- If the query mentions a country name, extract it as 'country'\n"
                    "- If the query mentions a well-known place (e.g. 'Shibuya', 'Machu Picchu'), "
                    "infer the country and city\n"
                    "- If the query mentions a time period (e.g. 'september 2025', 'last year'), "
                    "extract date_from and date_to as ISO date strings (YYYY-MM-DD)\n"
                    "- Put the remaining descriptive/visual content into 'semantic_query' "
                    "(e.g. 'dogs on the beach', 'sunset', 'food')\n"
                    "- If the query is ONLY a location/date filter with no visual content, "
                    "set semantic_query to empty string\n"
                    "- If the query is ONLY visual content with no location/date, "
                    "set country/city/place/date fields to null\n\n"
                    f"Query: \"{query}\"\n\n"
                    "Reply with ONLY a JSON object (no markdown, no backticks):\n"
                    '{"country": "...", "city": "...", "place": "...", '
                    '"date_from": "YYYY-MM-DD", "date_to": "YYYY-MM-DD", '
                    '"semantic_query": "..."}\n'
                    "Use null for fields that don't apply."
                ),
                config=types.GenerateContentConfig(
                    max_output_tokens=256,
                    temperature=0.1,
                ),
            )
            raw = (resp.text or "").strip()
            # Strip markdown code fences if present
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            data = json.loads(raw)
            result = {}
            for field in ("country", "city", "place", "date_from", "date_to"):
                val = data.get(field)
                if val and val != "null" and str(val).lower() != "null":
                    result[field] = val
            # Handle semantic_query separately — empty string is a valid value
            sq = data.get("semantic_query")
            if sq is not None and str(sq).lower() != "null":
                result["semantic_query"] = str(sq)
            # Default: if no semantic_query AND no filters, use original query
            if "semantic_query" not in result and not any(
                result.get(f) for f in ("country", "city", "place", "date_from", "date_to")
            ):
                result["semantic_query"] = query
            _query_cache[query] = result
            log.info("Parsed query '%s' → %s (gemini)", query, result)
            return result
        except Exception as e:
            if attempt == 0:
                log.warning("Query parsing attempt 1 failed, retrying: %s", e)
                continue
            log.warning("Query parsing failed, falling back to raw query: %s", e)
            return {"semantic_query": query}


async def es_search_images(
    query: str, query_vector: list[float] | None = None, k: int = 50
) -> list[dict]:
    """Smart search with structured filters + semantic scoring.

    Uses Gemini Flash to parse natural language queries into:
    - Hard filters: country, city, place, date range
    - Soft scoring: semantic search on description + location, BM25 on description
    """
    # Parse the query into structured filters
    parsed = await parse_search_query(query)

    has_filters = any(parsed.get(f) for f in ("country", "city", "place", "date_from"))
    semantic_query = parsed.get("semantic_query", "")

    # If the semantic query is just a location name that's already being filtered,
    # clear it — no need for semantic scoring when filters handle it exactly.
    if semantic_query and has_filters:
        filter_values = {
            (parsed.get(f) or "").lower()
            for f in ("country", "city", "place")
        } - {""}
        if semantic_query.lower() in filter_values:
            semantic_query = ""

    # For filter-only queries, return up to 500 (all matching results)
    effective_k = k if semantic_query else max(k, 500)

    body = {
        "size": effective_k,
        "query": {
            "bool": {
                "filter": [],
                "should": [],
                "minimum_should_match": 0 if has_filters else 1,
            }
        },
    }

    bool_query = body["query"]["bool"]

    # Only return fully-processed images (status=ready or legacy docs without status)
    bool_query["filter"].append(
        {"bool": {"should": [
            {"term": {"status": "ready"}},
            {"bool": {"must_not": {"exists": {"field": "status"}}}},
        ], "minimum_should_match": 1}}
    )

    # Hard filters from parsed query
    if parsed.get("country"):
        bool_query["filter"].append(
            {"term": {"metadata.country": parsed["country"]}}
        )
    if parsed.get("city"):
        bool_query["filter"].append(
            {"term": {"metadata.city": parsed["city"]}}
        )
    # Place is NOT a hard filter — use it as semantic scoring instead.
    # The place field may not contain the exact name (e.g., "Machu Picchu"
    # might be geocoded as something different). Instead, ensure the place
    # name is part of the semantic query.
    if parsed.get("place") and not semantic_query:
        semantic_query = parsed["place"].lower()
    if parsed.get("date_from") and parsed.get("date_to"):
        bool_query["filter"].append(
            {"range": {"metadata.date": {
                "gte": parsed["date_from"],
                "lte": parsed["date_to"] + "T23:59:59",
            }}}
        )

    # Scoring signals
    if semantic_query:
        q_lower = semantic_query.lower()
        bool_query["should"].extend([
            {"semantic": {"field": "description", "query": semantic_query}},
            {"semantic": {"field": "metadata.location", "query": semantic_query, "boost": 2}},
            {"match": {"description": {"query": semantic_query, "boost": 10}}},
            {"term": {"mood": {"value": q_lower, "boost": 3}}},
            {"wildcard": {"metadata.camera": {"value": f"*{q_lower}*", "case_insensitive": True, "boost": 2}}},
            {"wildcard": {"metadata.filename": {"value": f"*{q_lower}*", "case_insensitive": True}}},
        ])

    # If only filters (e.g. "japan"), return all matching filtered results
    if not semantic_query and has_filters:
        bool_query["should"].append({"match_all": {}})

    resp = await es.search(index=ES_INDEX, body=body)
    hits = resp["hits"]["hits"]

    # Score threshold: only apply when semantic scoring is involved
    if hits and semantic_query:
        max_score = hits[0]["_score"]
        min_score = max_score * 0.4
        hits = [h for h in hits if h["_score"] >= min_score]

    log.info(
        "Search '%s': %d results (filters=%s, semantic='%s')",
        query, len(hits),
        {k: v for k, v in parsed.items() if k != "semantic_query" and v},
        semantic_query,
    )

    return [
        {
            "id": hit["_source"]["id"],
            "score": hit["_score"],
            "description": hit["_source"].get("description", ""),
            "metadata": hit["_source"].get("metadata", {}),
        }
        for hit in hits
    ]


# ---------------------------------------------------------------------------
# Helpers — audio
# ---------------------------------------------------------------------------
def pcm_to_wav(
    pcm_data: bytes,
    sample_rate: int = 24000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw PCM in a WAV container."""
    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    return wav_buf.getvalue()


# ---------------------------------------------------------------------------
# Elastic Agent Builder — tools, agent, and converse API
# ---------------------------------------------------------------------------
_agent_builder_ready = False


async def setup_agent_builder():
    """Create Agent Builder tools and agent via Kibana API.

    Runs at startup. If Kibana/Agent Builder is unavailable, the app
    continues without it — search falls back to direct ES queries.
    """
    global _agent_builder_ready
    if not KIBANA_URL or not ELASTIC_API_KEY:
        log.warning("KIBANA_URL not set — Agent Builder integration disabled")
        return

    headers = {
        "Authorization": f"ApiKey {ELASTIC_API_KEY}",
        "Content-Type": "application/json",
        "kbn-xsrf": "true",
    }

    # Tool IDs use "rv_" prefix to avoid conflicts with builtin tools
    tools = [
        {
            "id": "rv_search_photos",
            "type": "esql",
            "description": (
                "Search photos by natural language description, theme, activity, "
                "or visual content. Use this when the user wants to find specific "
                "types of photos (e.g., 'sunset photos', 'people eating food', "
                "'cherry blossoms', 'beach photos')."
            ),
            "configuration": {
                "query": (
                    f"FROM {ES_INDEX} METADATA _score "
                    "| WHERE MATCH(description, ?query) "
                    "| SORT _score DESC "
                    "| KEEP id, description, mood, metadata.country, metadata.city, metadata.date "
                    "| LIMIT 20"
                ),
                "params": {
                    "query": {
                        "type": "string",
                        "description": "Natural language search query describing what photos to find",
                    },
                },
            },
        },
        {
            "id": "rv_photos_by_country",
            "type": "esql",
            "description": (
                "Find all photos from a specific country. Use this when the user "
                "asks about photos from a location like Japan, Argentina, Peru, "
                "Chile, or Costa Rica."
            ),
            "configuration": {
                "query": (
                    f"FROM {ES_INDEX} "
                    "| WHERE metadata.country == ?country "
                    "| KEEP id, description, mood, metadata.country, metadata.city, metadata.date "
                    "| LIMIT 100"
                ),
                "params": {
                    "country": {
                        "type": "string",
                        "description": "Country name (e.g., Japan, Argentina, Peru)",
                    },
                },
            },
        },
        {
            "id": "rv_photo_stats_by_country",
            "type": "esql",
            "description": (
                "Get statistics about the photo collection grouped by country. "
                "Use this when the user asks how many photos they have, or wants "
                "a breakdown by country."
            ),
            "configuration": {
                "query": (
                    f"FROM {ES_INDEX} "
                    "| STATS photo_count = COUNT(*) BY metadata.country "
                    "| SORT photo_count DESC "
                    "| LIMIT 20"
                ),
                "params": {},
            },
        },
        {
            "id": "rv_photo_stats_by_mood",
            "type": "esql",
            "description": (
                "Get the mood distribution of the photo collection. "
                "Use this when the user asks about the overall mood or "
                "emotional tone of their photos."
            ),
            "configuration": {
                "query": (
                    f"FROM {ES_INDEX} "
                    "| STATS photo_count = COUNT(*) BY mood "
                    "| SORT photo_count DESC"
                ),
                "params": {},
            },
        },
        {
            "id": "rv_photos_by_mood",
            "type": "esql",
            "description": (
                "Find photos matching a specific mood (calm, energetic, dramatic, "
                "romantic, nostalgic, adventurous, mysterious, joyful)."
            ),
            "configuration": {
                "query": (
                    f"FROM {ES_INDEX} "
                    "| WHERE mood == ?mood "
                    "| KEEP id, description, mood, metadata.country, metadata.city "
                    "| LIMIT 50"
                ),
                "params": {
                    "mood": {
                        "type": "string",
                        "description": "Mood category: calm, energetic, dramatic, romantic, nostalgic, adventurous, mysterious, or joyful",
                    },
                },
            },
        },
    ]

    agent_config = {
        "id": AGENT_BUILDER_AGENT_ID,
        "name": "Reminiscence Vault",
        "description": "A photo exploration agent that helps users discover and explore their photo memories using natural language.",
        "configuration": {
            "instructions": (
                "You are a photo exploration assistant for Reminiscence Vault, "
                "a voice-controlled 3D photo visualization app. Help users find "
                "and explore their personal photo collection.\n\n"
                "You have tools to:\n"
                "- Search photos by description/theme (rv_search_photos)\n"
                "- Find photos from a specific country (rv_photos_by_country)\n"
                "- Get collection statistics by country or mood\n"
                "- Find photos by mood\n\n"
                "When responding:\n"
                "- Be concise (1-3 sentences) since responses may be read aloud\n"
                "- Mention the number of results found\n"
                "- Highlight interesting details from the photo descriptions\n"
                "- If a search returns no results, suggest alternative queries"
            ),
            "tools": [
                {
                    "tool_ids": [
                        "rv_search_photos",
                        "rv_photos_by_country",
                        "rv_photo_stats_by_country",
                        "rv_photo_stats_by_mood",
                        "rv_photos_by_mood",
                    ]
                }
            ],
        },
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        # Upsert tools: POST to create, PUT to update if already exists
        for tool in tools:
            tool_id = tool["id"]
            # PUT body excludes id and type (path params / immutable)
            put_body = {
                "description": tool["description"],
                "configuration": tool["configuration"],
            }
            try:
                resp = await client.post(
                    f"{KIBANA_URL}/api/agent_builder/tools",
                    headers=headers,
                    json=tool,
                )
                if resp.status_code in (200, 201):
                    log.info("Agent Builder tool '%s' created", tool_id)
                elif "already exists" in resp.text:
                    # Update existing tool via PUT to keep definition in sync
                    resp = await client.put(
                        f"{KIBANA_URL}/api/agent_builder/tools/{tool_id}",
                        headers=headers,
                        json=put_body,
                    )
                    if resp.status_code in (200, 201):
                        log.info("Agent Builder tool '%s' updated", tool_id)
                    else:
                        log.info("Agent Builder tool '%s' exists (update skipped)", tool_id)
                else:
                    log.warning(
                        "Agent Builder tool '%s' failed (%d): %s",
                        tool_id, resp.status_code, resp.text[:200],
                    )
            except Exception as e:
                log.warning("Agent Builder tool '%s' setup error: %s", tool_id, e)

        # Upsert agent: POST to create, PUT to update if already exists
        agent_put_body = {
            "name": agent_config["name"],
            "description": agent_config["description"],
            "configuration": agent_config["configuration"],
        }
        try:
            resp = await client.post(
                f"{KIBANA_URL}/api/agent_builder/agents",
                headers=headers,
                json=agent_config,
            )
            if resp.status_code in (200, 201):
                log.info("Agent Builder agent '%s' created", AGENT_BUILDER_AGENT_ID)
                _agent_builder_ready = True
            elif "already exists" in resp.text:
                resp = await client.put(
                    f"{KIBANA_URL}/api/agent_builder/agents/{AGENT_BUILDER_AGENT_ID}",
                    headers=headers,
                    json=agent_put_body,
                )
                if resp.status_code in (200, 201):
                    log.info("Agent Builder agent '%s' updated", AGENT_BUILDER_AGENT_ID)
                else:
                    log.info("Agent Builder agent '%s' exists (update skipped)", AGENT_BUILDER_AGENT_ID)
                _agent_builder_ready = True
            else:
                log.warning(
                    "Agent Builder agent setup failed (%d): %s",
                    resp.status_code, resp.text[:200],
                )
        except Exception as e:
            log.warning("Agent Builder agent setup error: %s", e)

    if _agent_builder_ready:
        log.info("Agent Builder integration enabled (Kibana: %s)", KIBANA_URL)
    else:
        log.warning("Agent Builder setup incomplete — falling back to direct ES queries")


async def agent_builder_converse(
    query: str, conversation_id: str | None = None
) -> dict:
    """Send a query to the Agent Builder agent via the converse API.

    Returns the full response including steps (tool calls) and message.
    """
    headers = {
        "Authorization": f"ApiKey {ELASTIC_API_KEY}",
        "Content-Type": "application/json",
        "kbn-xsrf": "true",
    }
    body: dict = {
        "input": query,
        "agent_id": AGENT_BUILDER_AGENT_ID,
    }
    if conversation_id:
        body["conversation_id"] = conversation_id

    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            f"{KIBANA_URL}/api/agent_builder/converse",
            headers=headers,
            json=body,
        )
        resp.raise_for_status()
        return resp.json()


def _extract_image_ids_from_agent_response(response: dict) -> list[int]:
    """Extract image IDs from Agent Builder tool call results.

    The converse API returns steps with nested esql_results:
    steps[].results[] → {type: "esql_results", data: {columns: [...], values: [...]}}
    The 'id' column position is found from columns, then extracted from each row.
    """
    ids = []
    for step in response.get("steps", []):
        if step.get("type") != "tool_call":
            continue
        for result_item in step.get("results", []):
            if result_item.get("type") != "esql_results":
                continue
            data = result_item.get("data", {})
            columns = data.get("columns", [])
            values = data.get("values", [])
            # Find the 'id' column index
            id_col = None
            for i, col in enumerate(columns):
                if col.get("name") == "id":
                    id_col = i
                    break
            if id_col is None:
                continue
            for row in values:
                if id_col < len(row):
                    try:
                        ids.append(int(row[id_col]))
                    except (ValueError, TypeError):
                        pass
    return ids


def _extract_agent_message(response: dict) -> str:
    """Extract the agent's text response from converse API result.

    The response is nested: response["response"] is a string repr of a dict
    containing "message", or sometimes a proper dict.
    """
    raw = response.get("response", "")
    if isinstance(raw, dict):
        return raw.get("message", "")
    if isinstance(raw, str) and raw:
        # Try JSON first
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed.get("message", "")
        except (json.JSONDecodeError, ValueError):
            pass
        # Extract message from Python dict repr: {'message': "..."}
        m = re.search(r"'message':\s*\"(.*)", raw, re.DOTALL)
        if m:
            # Remove trailing "}" and quotes
            msg = m.group(1)
            if msg.endswith('"}'):
                msg = msg[:-2]
            elif msg.endswith("'}"):
                msg = msg[:-2]
            return msg
        return raw
    return ""


# ---------------------------------------------------------------------------
# Voice agent — tool definitions for Gemini Live API
# ---------------------------------------------------------------------------
VOICE_TOOLS = [
    {
        "function_declarations": [
            {
                "name": "search_images",
                "description": (
                    "Search for images by a text description, theme, location, or mood. "
                    "Returns matching images from the photo collection."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "query": {
                            "type": "STRING",
                            "description": "The search query describing what images to find.",
                        }
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "set_layout",
                "description": "Change the 3D visualization layout of photos in the scene.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "layout": {
                            "type": "STRING",
                            "enum": [
                                "sphere", "grid", "helix", "vortex", "filmstrip",
                                "wave", "cascade", "ribbon", "ellipse", "tunnel", "reel",
                            ],
                            "description": "The layout mode to use.",
                        }
                    },
                    "required": ["layout"],
                },
            },
            {
                "name": "play_music",
                "description": "Play background music matching a mood.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "mood": {
                            "type": "STRING",
                            "enum": [
                                "calm", "energetic", "dramatic", "romantic",
                                "nostalgic", "adventurous", "mysterious", "joyful",
                            ],
                            "description": "The mood of music to play.",
                        }
                    },
                    "required": ["mood"],
                },
            },
            {
                "name": "describe_photo",
                "description": "Get a detailed description of a specific photo by its ID.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "image_id": {
                            "type": "INTEGER",
                            "description": "The numeric ID of the image to describe.",
                        }
                    },
                    "required": ["image_id"],
                },
            },
        ]
    }
]

VOICE_SYSTEM_PROMPT = (
    "You are a creative, friendly voice assistant for a 3D photo visualization app "
    "called 'Reminiscence Vault'. You help users explore their photo collection through "
    "voice commands. You can search for images, change layouts, play music, and "
    "describe photos. Keep your spoken responses concise (1-3 sentences) since they "
    "will be read aloud. Be warm, expressive, and engaging."
)


async def execute_voice_tool(
    name: str, args: dict
) -> tuple[dict, dict]:
    """Execute a voice tool call.

    Returns (result_for_gemini, ui_command_for_frontend).
    """
    if name == "search_images":
        query = args.get("query", "")
        try:
            # Try Agent Builder first (ES|QL tools + LLM)
            if _agent_builder_ready:
                try:
                    ab_resp = await agent_builder_converse(query)
                    ids = _extract_image_ids_from_agent_response(ab_resp)
                    message = _extract_agent_message(ab_resp)
                    if ids:
                        result = {"found": len(ids), "agent_response": message}
                        ui_cmd = {"type": "highlight", "imageIds": ids, "query": query}
                        return result, ui_cmd
                except Exception as ab_err:
                    log.warning("Agent Builder voice search failed: %s — falling back", ab_err)

            # Fallback: direct ES hybrid search
            results = await es_search_images(query)
            ids = [r["id"] for r in results]
            descs = [f"Image {r['id']}: {r['description']}" for r in results[:5]]
            result = {
                "found": len(ids),
                "top_matches": "\n".join(descs),
            }
            ui_cmd = {"type": "highlight", "imageIds": ids, "query": query}

            # Check for cataloged matches and fire background on-demand processing
            parsed = await parse_search_query(query)
            if any(parsed.get(f) for f in ("country", "city", "date_from")):
                pending_keys = await find_matching_cataloged(parsed, limit=20)
                if pending_keys:
                    asyncio.create_task(process_on_demand_batch(pending_keys))
                    result["pending_count"] = len(pending_keys)
                    result["note"] = (
                        f"Found {len(ids)} photos ready. "
                        f"{len(pending_keys)} more from your archives are loading now."
                    )
        except Exception as e:
            log.error("search_images tool failed: %s", e)
            result = {"error": str(e)}
            ui_cmd = {"type": "error", "message": str(e)}
        return result, ui_cmd

    elif name == "set_layout":
        layout = args.get("layout", "sphere")
        return {"status": f"Layout changed to {layout}"}, {
            "type": "layout",
            "layout": layout,
        }

    elif name == "play_music":
        mood = args.get("mood", "calm")
        return {"status": f"Playing {mood} music"}, {
            "type": "music",
            "mood": mood,
        }

    elif name == "describe_photo":
        image_id = args.get("image_id", 0)
        doc = await es_get_image_by_id(image_id)
        if doc:
            return {"description": doc.get("description", "")}, {
                "type": "focus",
                "imageId": image_id,
            }
        return {"error": f"Image {image_id} not found"}, {
            "type": "error",
            "message": f"Image {image_id} not found",
        }

    return {"error": f"Unknown tool: {name}"}, {}


# ---------------------------------------------------------------------------
# FastAPI lifespan
# ---------------------------------------------------------------------------
_s3_client = None


def _get_s3_client():
    global _s3_client
    if _s3_client is None and AWS_ACCESS_KEY_ID:
        _s3_client = boto3.client(
            "s3",
            region_name=AWS_REGION,
            aws_access_key_id=AWS_ACCESS_KEY_ID,
            aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        )
    return _s3_client


@asynccontextmanager
async def lifespan(app: FastAPI):
    global es, gemini_client
    es = _build_es_client()
    gemini_client = _build_gemini_client()

    # Verify ES connectivity
    try:
        count = await es_count()
        log.info("Connected to Elasticsearch. Index '%s' has %d images.", ES_INDEX, count)
    except Exception as e:
        log.error("Elasticsearch connection failed: %s", e)
        log.error("Make sure ELASTIC_URL and ELASTIC_API_KEY are set in .env")

    # Set up Elastic Agent Builder (non-blocking — app works without it)
    await setup_agent_builder()

    yield

    if es:
        await es.close()


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(title="Reminiscence Vault Backend", version="0.2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class SearchRequest(BaseModel):
    query: str
    limit: int = 50


class AgentSearchRequest(BaseModel):
    query: str
    conversation_id: str | None = None


class OnDemandRequest(BaseModel):
    source_keys: list[str]
    max_count: int = 20


class TTSRequest(BaseModel):
    text: str


# ---------------------------------------------------------------------------
# REST endpoints
# ---------------------------------------------------------------------------
@app.get("/")
async def root():
    try:
        count = await es_count()
    except Exception:
        count = 0
    return {
        "status": "ok",
        "backend": "elasticsearch + gemini",
        "images_loaded": count,
        "agent_builder": _agent_builder_ready,
    }


@app.get("/api/agent-status")
async def agent_status():
    """Check Agent Builder integration status."""
    return {
        "enabled": _agent_builder_ready,
        "agent_id": AGENT_BUILDER_AGENT_ID if _agent_builder_ready else None,
        "kibana_url": KIBANA_URL if _agent_builder_ready else None,
    }


@app.get("/api/image/{image_id}")
async def get_image(image_id: int):
    """Serve image thumbnail bytes from Elasticsearch."""
    b64 = await es_get_thumbnail(image_id)
    if b64 is None:
        raise HTTPException(status_code=404, detail="Image not found")
    raw = base64.b64decode(b64)
    return Response(content=raw, media_type="image/jpeg")


@app.get("/api/image/{image_id}/full")
async def get_image_full(image_id: int):
    """Serve full-resolution image from the source bucket."""
    source_key = await es_get_source_key(image_id)
    if not source_key:
        raise HTTPException(status_code=404, detail="Image not found")
    s3 = _get_s3_client()
    if not s3:
        raise HTTPException(status_code=503, detail="Source bucket not configured")
    try:
        obj = await asyncio.to_thread(
            s3.get_object, Bucket=SOURCE_BUCKET, Key=source_key
        )
        raw = await asyncio.to_thread(obj["Body"].read)
        ext = source_key.rsplit(".", 1)[-1].lower()
        mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}.get(ext, "image/jpeg")
        return Response(content=raw, media_type=mime)
    except Exception as e:
        log.error("Failed to fetch full-res image %s: %s", source_key, e)
        raise HTTPException(status_code=502, detail="Failed to fetch full-resolution image")


@app.get("/api/images")
async def get_images():
    """Return all images with proxy URLs and descriptions."""
    docs = await es_get_all_images()
    return [
        {
            "id": doc["id"],
            "url": f"/api/image/{doc['id']}",
            "fullUrl": f"/api/image/{doc['id']}/full",
            "description": doc.get("description", ""),
            "metadata": doc.get("metadata", {}),
        }
        for doc in docs
    ]


@app.get("/api/images/recent")
async def get_images_recent(limit: int = 1000, offset: int = 0):
    """Return the most recent N fully-processed images sorted by date (paginated).

    Only returns images with status='ready' (excludes cataloged-only images).
    """
    resp = await es.search(
        index=ES_INDEX,
        body={
            "query": {"bool": {"should": [
                {"term": {"status": "ready"}},
                # Backwards compat: include docs without status field (pre-migration)
                {"bool": {"must_not": {"exists": {"field": "status"}}}},
            ], "minimum_should_match": 1}},
            "sort": [{"metadata.date": {"order": "desc", "missing": "_last"}}],
            "size": limit,
            "from": offset,
        },
        source_excludes=["base64_thumb", "image_embedding"],
    )
    hits = resp["hits"]["hits"]
    total = resp["hits"]["total"]["value"]
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "images": [
            {
                "id": h["_source"]["id"],
                "url": f"/api/image/{h['_source']['id']}",
                "fullUrl": f"/api/image/{h['_source']['id']}/full",
                "description": h["_source"].get("description", ""),
                "metadata": h["_source"].get("metadata", {}),
            }
            for h in hits
        ],
    }


@app.post("/api/search")
async def search_images(req: SearchRequest):
    """Semantic + keyword hybrid search powered by Elasticsearch."""
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    # Hybrid search in Elasticsearch (semantic + keyword, no kNN)
    results = await es_search_images(query, k=min(req.limit, 200))

    log.info("Search '%s': %d results", query, len(results))

    # Check for matching cataloged (not yet processed) images
    parsed = await parse_search_query(query)
    pending_keys: list[str] = []
    if any(parsed.get(f) for f in ("country", "city", "date_from")):
        pending_keys = await find_matching_cataloged(parsed, limit=50)
        if pending_keys:
            log.info(
                "Search '%s': found %d pending cataloged images to process",
                query, len(pending_keys),
            )

    # LLM commentary via Gemini Flash
    commentary = f'Found {len(results)} images matching "{query}".'
    if pending_keys:
        commentary += f" {len(pending_keys)} more photos from your archives are being loaded..."
    if results and gemini_client:
        try:
            descriptions_text = "\n".join(
                f"- Image {r['id']}: {r['description']}" for r in results[:5]
            )
            extra_note = ""
            if pending_keys:
                extra_note = f"\n\nNote: {len(pending_keys)} additional older photos are being loaded from archives."
            resp = await gemini_client.aio.models.generate_content(
                model=GEMINI_FLASH_MODEL,
                contents=f'Search query: "{query}"\n\nTop results:\n{descriptions_text}{extra_note}',
                config=types.GenerateContentConfig(
                    system_instruction=(
                        "You are a creative photo curator. The user searched for images "
                        "and these are the top results. Give a brief, engaging 1-2 sentence "
                        "commentary about what was found. Be concise and poetic."
                    ),
                    max_output_tokens=256,
                    temperature=0.7,
                ),
            )
            commentary = resp.text.strip()
            if pending_keys:
                commentary += f" Loading {len(pending_keys)} more from your archives..."
        except Exception as e:
            log.warning("LLM commentary failed: %s", e)

    response = {
        "query": query,
        "imageIds": [r["id"] for r in results],
        "results": [
            {
                **r,
                "url": f"/api/image/{r['id']}",
                "fullUrl": f"/api/image/{r['id']}/full",
            }
            for r in results
        ],
        "commentary": commentary,
    }

    if pending_keys:
        response["pendingKeys"] = pending_keys
        response["pendingCount"] = len(pending_keys)

    return response


@app.post("/api/process-on-demand")
async def process_on_demand(req: OnDemandRequest):
    """Process cataloged images on demand through the AI pipeline.

    Accepts a list of source_keys (from search pendingKeys), processes
    them through classify → embed → describe → mood, and updates ES.
    """
    keys = req.source_keys[: req.max_count]
    if not keys:
        return {"processed": 0, "images": []}

    log.info("On-demand processing requested for %d images", len(keys))
    processed = await process_on_demand_batch(keys)

    return {
        "processed": len(processed),
        "images": [
            {
                "id": img["id"],
                "url": f"/api/image/{img['id']}",
                "fullUrl": f"/api/image/{img['id']}/full",
                "description": img.get("description", ""),
                "metadata": img.get("metadata", {}),
            }
            for img in processed
        ],
    }


@app.post("/api/agent-search")
async def agent_search(req: AgentSearchRequest):
    """Search photos via Elastic Agent Builder (ES|QL tools + LLM agent).

    Falls back to direct ES search if Agent Builder is not available.
    """
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    if not _agent_builder_ready:
        log.info("Agent Builder not ready — falling back to direct search")
        return await search_images(SearchRequest(query=query))

    try:
        response = await agent_builder_converse(query, req.conversation_id)
        image_ids = _extract_image_ids_from_agent_response(response)
        message = _extract_agent_message(response) or f'Found {len(image_ids)} results for "{query}".'
        conversation_id = response.get("conversation_id")

        return {
            "query": query,
            "imageIds": image_ids,
            "commentary": message,
            "conversation_id": conversation_id,
            "agent_builder": True,
        }
    except Exception as e:
        log.warning("Agent Builder converse failed: %s — falling back to direct search", e)
        return await search_images(SearchRequest(query=query))


@app.post("/api/describe/{image_id}")
async def describe_image(image_id: int):
    """Return the description for a specific image."""
    doc = await es_get_image_by_id(image_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Image not found")
    return {"id": image_id, "description": doc.get("description", "")}


@app.post("/api/mood/{image_id}")
async def mood_image(image_id: int):
    """Classify the mood of a specific image using Gemini Flash."""
    doc = await es_get_image_by_id(image_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Image not found")

    b64 = doc.get("base64_thumb")
    if not b64:
        raise HTTPException(status_code=503, detail="Thumbnail not available")

    if not gemini_client:
        raise HTTPException(status_code=503, detail="Gemini not configured")

    try:
        resp = await gemini_client.aio.models.generate_content(
            model=GEMINI_FLASH_MODEL,
            contents=[
                types.Part.from_bytes(
                    data=base64.b64decode(b64), mime_type="image/jpeg"
                ),
                (
                    "Classify the mood of this image as exactly one of these words: "
                    "calm, energetic, dramatic, romantic, nostalgic, adventurous, "
                    "mysterious, joyful. Reply with only the single word."
                ),
            ],
            config=types.GenerateContentConfig(
                max_output_tokens=256,
                temperature=0.2,
            ),
        )
        raw = resp.text.strip().lower()
        valid = {
            "calm", "energetic", "dramatic", "romantic",
            "nostalgic", "adventurous", "mysterious", "joyful",
        }
        mood = raw
        for word in valid:
            if word in raw:
                mood = word
                break
    except Exception as e:
        log.error("Mood classification failed: %s", e)
        raise HTTPException(status_code=502, detail=f"Mood classification failed: {e}")

    return {"id": image_id, "mood": mood}


@app.post("/api/reload")
async def reload_images():
    """Return current image count (images live in ES now)."""
    count = await es_count()
    return {"status": "ok", "images": count}


ATLAS_DIR = os.path.join(os.path.dirname(__file__), "..", "public", "atlas")


@app.get("/api/atlas/{atlas_index}")
async def get_atlas(atlas_index: int):
    """Serve a precomputed texture atlas image."""
    atlas_path = os.path.join(ATLAS_DIR, f"atlas_{atlas_index}.jpg")
    if not os.path.exists(atlas_path):
        raise HTTPException(status_code=404, detail="Atlas not found")
    raw = open(atlas_path, "rb").read()
    return Response(content=raw, media_type="image/jpeg")


VALID_MOODS = {
    "calm", "energetic", "dramatic", "romantic",
    "nostalgic", "adventurous", "mysterious", "joyful",
}
MUSIC_DIR = os.path.join(os.path.dirname(__file__), "..", "public", "music")


@app.get("/api/music/{mood}")
async def get_music(mood: str):
    """Serve pre-generated ElevenLabs mood music MP3."""
    if mood not in VALID_MOODS:
        raise HTTPException(status_code=400, detail=f"Invalid mood: {mood}")
    filepath = os.path.join(MUSIC_DIR, f"{mood}.mp3")
    if not os.path.exists(filepath):
        raise HTTPException(
            status_code=404,
            detail=f"Music for '{mood}' not generated yet. Run: python generate_music.py",
        )
    raw = open(filepath, "rb").read()
    return Response(content=raw, media_type="audio/mpeg")


# ---------------------------------------------------------------------------
# WebSocket — Real-time voice interaction via Gemini Live API
# ---------------------------------------------------------------------------
@app.websocket("/ws/voice")
async def websocket_voice(ws: WebSocket):
    """
    Real-time voice interaction over WebSocket using Gemini Live API.

    The Gemini model handles ASR + LLM reasoning + TTS natively in one
    streaming session. Function calling is used for search, layout, music,
    and photo description — all backed by Elasticsearch.

    Protocol (unchanged from frontend perspective):
    - Client sends binary frames: raw PCM audio (16kHz, 16-bit, mono)
    - Client sends text frame "END" to signal mic release
    - Server replies with:
        - JSON text frames for UI commands: {"type": "highlight"|"layout"|...}
        - JSON text frame for response text: {"type": "response", "text": "..."}
        - Binary frames: TTS audio (WAV)
    """
    await ws.accept()
    log.info("WebSocket voice connection established")

    if not GOOGLE_CREDENTIALS_PATH:
        await ws.send_json({"type": "error", "message": "Google credentials not configured"})
        await ws.close()
        return

    # Use Vertex AI for Live API — same service account as everything else
    live_client = genai.Client(
        vertexai=True,
        project=GCP_PROJECT,
        location=GCP_LOCATION,
    )

    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        tools=VOICE_TOOLS,
        system_instruction=VOICE_SYSTEM_PROMPT,
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name="Kore"
                )
            )
        ),
    )

    try:
        async with live_client.aio.live.connect(
            model=GEMINI_LIVE_MODEL, config=config
        ) as session:
            log.info("Gemini Live session opened (model=%s)", GEMINI_LIVE_MODEL)

            async def forward_gemini_to_client():
                """Background task: receive from Gemini, forward to frontend."""
                audio_buffer = bytearray()
                try:
                    async for msg in session.receive():
                        # --- Tool calls ---
                        if msg.tool_call:
                            for fc in msg.tool_call.function_calls:
                                log.info("Tool call: %s(%s)", fc.name, fc.args)
                                result, ui_cmd = await execute_voice_tool(
                                    fc.name, fc.args or {}
                                )
                                # Send UI command to frontend
                                if ui_cmd:
                                    await ws.send_json(ui_cmd)
                                # Send result back to Gemini
                                await session.send_tool_response(
                                    function_responses=[
                                        types.FunctionResponse(
                                            id=fc.id,
                                            name=fc.name,
                                            response=result,
                                        )
                                    ]
                                )

                        # --- Model content (audio / text) ---
                        if msg.server_content:
                            model_turn = getattr(
                                msg.server_content, "model_turn", None
                            )
                            if model_turn and model_turn.parts:
                                for part in model_turn.parts:
                                    inline = getattr(part, "inline_data", None)
                                    if inline and inline.data:
                                        audio_buffer.extend(inline.data)
                                    text = getattr(part, "text", None)
                                    if text:
                                        await ws.send_json(
                                            {"type": "response", "text": text}
                                        )

                            # When model turn is complete, flush audio
                            turn_complete = getattr(
                                msg.server_content, "turn_complete", False
                            )
                            if turn_complete and audio_buffer:
                                wav = pcm_to_wav(
                                    bytes(audio_buffer), sample_rate=24000
                                )
                                await ws.send_bytes(wav)
                                audio_buffer.clear()

                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    log.error("Gemini receiver error: %s", e)
                    try:
                        await ws.send_json(
                            {"type": "error", "message": f"Voice error: {e}"}
                        )
                    except Exception:
                        pass

            # Start Gemini → client forwarder in background
            recv_task = asyncio.create_task(forward_gemini_to_client())

            try:
                while True:
                    msg = await ws.receive()

                    if msg.get("type") == "websocket.disconnect":
                        break

                    # Binary frame: forward audio to Gemini
                    if "bytes" in msg and msg["bytes"]:
                        await session.send_realtime_input(
                            audio=types.Blob(
                                data=msg["bytes"],
                                mime_type="audio/pcm;rate=16000",
                            )
                        )

                    # Text frame: "END" = mic released (Gemini VAD handles turn detection)
                    elif msg.get("text", "").upper() == "END":
                        # Gemini's automatic VAD detects silence and triggers response.
                        # No explicit action needed; just stop sending audio.
                        pass

            except WebSocketDisconnect:
                log.info("WebSocket voice connection closed")
            except Exception as e:
                log.error("WebSocket error: %s", e, exc_info=True)
            finally:
                recv_task.cancel()
                with suppress(asyncio.CancelledError):
                    await recv_task

    except Exception as e:
        log.error("Failed to open Gemini Live session: %s", e, exc_info=True)
        try:
            await ws.send_json(
                {"type": "error", "message": f"Voice session failed: {e}"}
            )
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    log.info("Starting Reminiscence Vault backend on port %d...", BACKEND_PORT)
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=BACKEND_PORT,
        reload=False,
        log_level=LOG_LEVEL.lower(),
    )
