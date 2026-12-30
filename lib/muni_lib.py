#!/usr/bin/env python3
"""
Shared library for SF Muni Central image processing.

Contains reusable functions for:
- Downloading and validating Muni subway status images
- Detecting status from images using OpenCV-based analysis
- Caching status data locally or in Google Cloud Storage
- Posting status updates to Bluesky
"""

import os
import re
import requests
import json
import tempfile
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urljoin
from pathlib import Path
from PIL import Image

# Load .env file for local development (not on Cloud Run)
if not os.getenv('CLOUD_RUN'):
    try:
        from dotenv import load_dotenv
        _env_path = Path(__file__).resolve().parent.parent / '.env'
        if _env_path.exists():
            load_dotenv(_env_path)
    except ImportError:
        pass  # python-dotenv not installed, skip


# Path resolution - get absolute paths relative to project root
# This works regardless of where the script is run from
LIB_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = LIB_DIR.parent

# Import configuration from centralized config
from lib.config import (
    WEBPAGE_URL,
    WEBPAGE_IMAGE_ID as IMAGE_ID,
    WEBPAGE_WAIT_TIME as WAIT_TIME,
    EXPECTED_WIDTH,
    EXPECTED_HEIGHT,
    IMAGE_URL,
    HTTP_TIMEOUT,
    HTTP_MAX_RETRIES,
    IMAGE_MAX_AGE,
)


def get_cache_path():
    """
    Get cache file path based on environment.

    Returns local path for development, Google Cloud Storage path for production.

    Returns:
        str: Cache file path (local file path or gs:// URL)
    """
    if os.getenv('CLOUD_RUN'):
        # Cloud Run environment - use Cloud Storage
        bucket = os.getenv('GCS_BUCKET', 'munimetro-cache')
        return f'gs://{bucket}/latest_status.json'
    else:
        # Local development - use local file
        return str(PROJECT_ROOT / "artifacts" / "runtime" / "cache" / "latest_status.json")


def read_cache():
    """
    Read cached status from local file or Cloud Storage.

    Uses retry with exponential backoff for GCS operations.

    Returns:
        dict: Cached status data, or None if not found
    """
    cache_path = get_cache_path()

    try:
        if cache_path.startswith('gs://'):
            # Read from Cloud Storage with retry
            from lib.gcs_utils import parse_gcs_path, gcs_download_as_string

            bucket_name, blob_name = parse_gcs_path(cache_path)
            if not blob_name:
                blob_name = 'latest_status.json'

            content = gcs_download_as_string(bucket_name, blob_name)
            if content is None:
                return None

            return json.loads(content)
        else:
            # Read from local file
            if not os.path.exists(cache_path):
                return None

            with open(cache_path, 'r') as f:
                return json.load(f)
    except Exception as e:
        print(f"Error reading cache: {e}")
        return None


def write_cache(data):
    """
    Write status data to local file or Cloud Storage.

    Uses retry with exponential backoff for GCS operations.

    Args:
        data: Dict containing status data to cache

    Returns:
        bool: True if successful, False otherwise
    """
    cache_path = get_cache_path()

    try:
        if cache_path.startswith('gs://'):
            # Write to Cloud Storage with retry
            from lib.gcs_utils import parse_gcs_path, gcs_upload_from_string

            bucket_name, blob_name = parse_gcs_path(cache_path)
            if not blob_name:
                blob_name = 'latest_status.json'

            gcs_upload_from_string(
                bucket_name,
                blob_name,
                json.dumps(data, indent=2),
                content_type='application/json'
            )
            return True
        else:
            # Write to local file atomically via temp file + os.replace()
            cache_dir = os.path.dirname(cache_path)
            os.makedirs(cache_dir, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(dir=cache_dir, prefix='.cache_tmp_', suffix='.json')
            try:
                with os.fdopen(fd, 'w') as f:
                    json.dump(data, f, indent=2)
                os.replace(tmp_path, cache_path)  # atomic on POSIX
            except:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            return True
    except Exception as e:
        print(f"Error writing cache: {e}")
        return False


def write_cached_image(image_path):
    """
    Write the analyzed image to cache (local file or Cloud Storage).

    Uses retry with exponential backoff for GCS operations.

    Args:
        image_path: Path to the local image file

    Returns:
        bool: True if successful, False otherwise
    """
    cache_path = get_cache_path()

    try:
        if cache_path.startswith('gs://'):
            # Write to Cloud Storage with retry
            from lib.gcs_utils import parse_gcs_path, gcs_upload_from_file

            bucket_name, _ = parse_gcs_path(cache_path)

            gcs_upload_from_file(
                bucket_name,
                'latest_image.jpg',
                image_path,
                content_type='image/jpeg'
            )
            return True
        else:
            # Local development - just keep the file where it is
            return True
    except Exception as e:
        print(f"Error writing cached image: {e}")
        return False


def write_cached_badge(status):
    """
    Generate and write a status badge SVG to cache (local file or Cloud Storage).

    Args:
        status: Current status ('green', 'yellow', 'red')

    Returns:
        bool: True if successful, False otherwise
    """
    from lib.badge import generate_badge

    svg_content = generate_badge(status)
    cache_path = get_cache_path()

    try:
        if cache_path.startswith('gs://'):
            from lib.gcs_utils import parse_gcs_path, gcs_upload_from_string

            bucket_name, _ = parse_gcs_path(cache_path)

            gcs_upload_from_string(
                bucket_name,
                'badge.svg',
                svg_content,
                content_type='image/svg+xml'
            )
            return True
        else:
            badge_path = os.path.join(os.path.dirname(cache_path), 'badge.svg')
            os.makedirs(os.path.dirname(badge_path), exist_ok=True)
            with open(badge_path, 'w') as f:
                f.write(svg_content)
            return True
    except Exception as e:
        print(f"Error writing cached badge: {e}")
        return False


def read_cached_badge():
    """
    Read the cached badge SVG from local file or Cloud Storage.

    Returns:
        str: SVG content, or None if not found
    """
    cache_path = get_cache_path()

    try:
        if cache_path.startswith('gs://'):
            from lib.gcs_utils import parse_gcs_path, gcs_download_as_string

            bucket_name, _ = parse_gcs_path(cache_path)
            content = gcs_download_as_string(bucket_name, 'badge.svg')
            if content is not None:
                return content.decode('utf-8') if isinstance(content, bytes) else content
            return None
        else:
            badge_path = os.path.join(os.path.dirname(cache_path), 'badge.svg')
            if os.path.exists(badge_path):
                with open(badge_path, 'r') as f:
                    return f.read()
            return None
    except Exception as e:
        print(f"Error reading cached badge: {e}")
        return None


def read_cached_image():
    """
    Read the cached image from local file or Cloud Storage.

    Uses retry with exponential backoff for GCS operations.

    Returns:
        bytes: Image data, or None if not found
    """
    cache_path = get_cache_path()

    try:
        if cache_path.startswith('gs://'):
            # Read from Cloud Storage with retry
            from lib.gcs_utils import parse_gcs_path, gcs_download_as_bytes

            bucket_name, _ = parse_gcs_path(cache_path)

            return gcs_download_as_bytes(bucket_name, 'latest_image.jpg')
        else:
            # Local development - read from cache directory
            cache_dir = os.path.dirname(cache_path)
            image_path = os.path.join(cache_dir, 'latest_image.jpg')
            if os.path.exists(image_path):
                with open(image_path, 'rb') as f:
                    return f.read()
            return None
    except Exception as e:
        print(f"Error reading cached image: {e}")
        return None


# Status priority for "best of N" calculation
# Higher number = more optimistic status
STATUS_PRIORITY = {'green': 3, 'yellow': 2, 'red': 1}


def calculate_best_status(statuses, window_size=3):
    """
    Calculate the best (most optimistic) status from a list of recent statuses.

    This implements the "best of N" smoothing to filter out brief transient issues.
    The webapp, RSS feed, and Bluesky all use this to ensure consistent status reporting.

    Args:
        statuses: List of status dicts, most recent first. Each must have 'status' key.
        window_size: Number of recent statuses to consider (default 3)

    Returns:
        dict: The status entry with the most optimistic status within the window,
              preferring the most recent if there are ties. Returns None if empty.
    """
    if not statuses:
        return None

    # Only consider the most recent N statuses
    recent = statuses[:window_size]

    # Find the best (most optimistic) status value
    best_value = max(
        [s['status'] for s in recent],
        key=lambda x: STATUS_PRIORITY.get(x, 0)
    )

    # Return the most recent entry with that status
    # This ensures we use the most recent delay info if status is yellow
    for s in recent:
        if s['status'] == best_value:
            return s

    # Fallback (shouldn't happen)
    return recent[0]


# Backward compatibility: import post_to_bluesky from notifiers module
# This allows existing code to continue using: from lib.muni_lib import post_to_bluesky
from lib.notifiers import post_to_bluesky


def get_image_age_seconds(headers):
    """
    Get the age of a downloaded image from its HTTP response headers.

    Age is the server's Date header minus the Last-Modified header, so local
    clock skew does not matter. Falls back to the local clock when the server
    sends no Date header.

    Args:
        headers: Mapping of HTTP response headers

    Returns:
        float or None: Age in seconds, or None if Last-Modified is missing or unparseable
    """
    last_modified_header = headers.get('Last-Modified')
    if not last_modified_header:
        return None
    try:
        last_modified = parsedate_to_datetime(last_modified_header)
    except (TypeError, ValueError):
        return None

    server_now = datetime.now(timezone.utc)
    date_header = headers.get('Date')
    if date_header:
        try:
            server_now = parsedate_to_datetime(date_header)
        except (TypeError, ValueError):
            pass

    return (server_now - last_modified).total_seconds()


def download_image_from_url(image_url, output_folder="muni_snapshots", validate_dimensions=True, max_retries=3):
    """
    Download a single Muni subway status image from one URL, with retry logic and circuit breaker.

    The SF Muni Central page uses JavaScript to update the image every 5 seconds,
    but we can access the actual image URL directly.

    Implements:
    - Circuit breaker pattern to fail fast when service is down
    - Exponential backoff for transient errors (timeouts, connection errors, server errors)
    - Non-retryable errors (4xx, invalid dimensions, stale image) fail immediately

    Args:
        image_url: URL of the status image
        output_folder: Directory to save the image
        validate_dimensions: If True, verify image is 1860x800 and delete if not
        max_retries: Maximum number of retry attempts (default 3)

    Returns:
        dict: {
            'success': bool,
            'filepath': str or None,
            'width': int or None,
            'height': int or None,
            'error': str or None,
            'attempts': int (number of attempts made),
            'retried': bool (whether retries were needed),
            'circuit_open': bool (whether circuit breaker blocked the request)
        }
    """
    import random
    import time
    from lib.circuit_breaker import image_source_breaker, CircuitState

    # Check circuit breaker before attempting download
    if not image_source_breaker.can_execute():
        time_until_retry = image_source_breaker.time_until_retry()
        return {
            'success': False,
            'filepath': None,
            'width': None,
            'height': None,
            'error': f"Circuit breaker open: service temporarily unavailable (retry in {time_until_retry:.0f}s)",
            'attempts': 0,
            'retried': False,
            'circuit_open': True,
        }

    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)

    # Retryable exceptions
    RETRYABLE_EXCEPTIONS = (
        requests.exceptions.Timeout,
        requests.exceptions.ConnectionError,
        requests.exceptions.ChunkedEncodingError,
    )

    last_error = None
    attempts = 0

    for attempt in range(max_retries):
        attempts = attempt + 1
        try:
            # Download with cache-busting parameter (mimics JavaScript behavior)
            params = {'nocache': random.randint(0, 999)}
            response = requests.get(image_url, params=params, timeout=HTTP_TIMEOUT)

            # Check for server errors (5xx) - these are retryable
            if response.status_code >= 500:
                last_error = f"Server error: HTTP {response.status_code}"
                if attempt < max_retries - 1:
                    delay = 2 ** attempt  # 1s, 2s, 4s
                    print(f"  Retry {attempt + 1}/{max_retries}: {last_error}, waiting {delay}s...")
                    time.sleep(delay)
                    continue
                else:
                    # Server error after all retries - record failure
                    image_source_breaker.record_failure()
                    return {
                        'success': False,
                        'filepath': None,
                        'width': None,
                        'height': None,
                        'error': last_error,
                        'attempts': attempts,
                        'retried': attempts > 1,
                        'circuit_open': False,
                    }

            # Non-retryable HTTP errors (4xx)
            response.raise_for_status()

            # Reject a stale image: the source is responding but no longer
            # updating, so analyzing it would report an outdated status.
            # Don't count as circuit breaker failure.
            image_age = get_image_age_seconds(response.headers)
            if image_age is not None and image_age > IMAGE_MAX_AGE:
                return {
                    'success': False,
                    'filepath': None,
                    'width': None,
                    'height': None,
                    'error': (f"Stale image: last modified {response.headers.get('Last-Modified')} "
                              f"({image_age:.0f}s old, max {IMAGE_MAX_AGE}s)"),
                    'attempts': attempts,
                    'retried': attempts > 1,
                    'circuit_open': False,
                }

            # Generate filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"muni_snapshot_{timestamp}.jpg"
            filepath = os.path.join(output_folder, filename)

            # Save the image
            with open(filepath, 'wb') as f:
                f.write(response.content)

            # Verify image dimensions if requested
            img = Image.open(filepath)
            width, height = img.size

            if validate_dimensions and (width != EXPECTED_WIDTH or height != EXPECTED_HEIGHT):
                os.remove(filepath)
                # Invalid dimensions - service is responding, just with bad data
                # Don't count as circuit breaker failure
                return {
                    'success': False,
                    'filepath': None,
                    'width': width,
                    'height': height,
                    'error': f"Invalid dimensions: {width}x{height}, expected {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}",
                    'attempts': attempts,
                    'retried': attempts > 1,
                    'circuit_open': False,
                }

            # Success - record with circuit breaker
            image_source_breaker.record_success()
            return {
                'success': True,
                'filepath': filepath,
                'width': width,
                'height': height,
                'error': None,
                'attempts': attempts,
                'retried': attempts > 1,
                'circuit_open': False,
            }

        except RETRYABLE_EXCEPTIONS as e:
            last_error = str(e)
            if attempt < max_retries - 1:
                delay = 2 ** attempt  # 1s, 2s, 4s
                print(f"  Retry {attempt + 1}/{max_retries}: {last_error}, waiting {delay}s...")
                time.sleep(delay)
            continue

        except requests.exceptions.HTTPError as e:
            # Non-retryable HTTP errors (4xx) - service is responding
            # Don't count as circuit breaker failure (it's not a connectivity issue)
            return {
                'success': False,
                'filepath': None,
                'width': None,
                'height': None,
                'error': str(e),
                'attempts': attempts,
                'retried': attempts > 1,
                'circuit_open': False,
            }

        except Exception as e:
            # Other exceptions (file I/O, PIL errors) - not retryable
            # Don't count local errors as circuit breaker failures
            return {
                'success': False,
                'filepath': None,
                'width': None,
                'height': None,
                'error': str(e),
                'attempts': attempts,
                'retried': attempts > 1,
                'circuit_open': False,
            }

    # All retries exhausted due to network errors - record failure
    image_source_breaker.record_failure()
    return {
        'success': False,
        'filepath': None,
        'width': None,
        'height': None,
        'error': f"Failed after {max_retries} attempts: {last_error}",
        'attempts': attempts,
        'retried': True,
        'circuit_open': False,
    }


def detect_muni_status(image_path):
    """
    Detect subway status from an image using OpenCV-based analysis.

    Uses a deterministic computer vision approach that analyzes:
    - Train positions and IDs via OCR
    - Platform hold status (yellow vs blue)
    - Track segment status (red vs cyan)
    - Train bunching/clustering

    Args:
        image_path: Path to the image file

    Returns:
        dict: {
            'status': str ('green', 'yellow', 'red'),
            'status_confidence': float (always 1.0 for deterministic detection),
            'description': str (human-readable status description),
            'probabilities': {
                'green': float,
                'yellow': float,
                'red': float
            },
            'detection': {
                'stations': [...],
                'segments': [...],
                'trains': [...],
                'delays_platforms': [...],
                'delays_segments': [...],
                'delays_bunching': [...]
            }
        }

    Raises:
        ValueError: If image cannot be loaded
    """
    from lib.detection import detect_system_status

    # Run OpenCV-based detection
    result = detect_system_status(image_path)

    # Build backwards-compatible response format
    status = result['system_status']

    return {
        'status': status,
        'status_confidence': result['confidence'],
        'description': result['description'],
        'probabilities': {
            'green': 1.0 if status == 'green' else 0.0,
            'yellow': 1.0 if status == 'yellow' else 0.0,
            'red': 1.0 if status == 'red' else 0.0,
        },
        'detection': {
            'system_status': result['system_status'],
            'stations': result['stations'],
            'segments': result['segments'],
            'trains': result['trains'],
            'delays_platforms': result['delays_platforms'],
            'delays_segments': result['delays_segments'],
            'delays_bunching': result['delays_bunching'],
            'delay_summaries': result.get('delay_summaries', []),
            'image_dimensions': result['image_dimensions'],
        }
    }


# Absolute URL of the status image, as it appears in the source webpage's viewer script
IMAGE_URL_PATTERN = re.compile(r'https?://[^\'"\s]+/Mimic1_\w+\.jpg')
SCRIPT_SRC_PATTERN = re.compile(r'<script[^>]+src=["\']([^"\']+)["\']', re.IGNORECASE)


def discover_image_url():
    """
    Find the image URL that the source webpage currently loads.

    The webpage sets its image from a JavaScript file, so this fetches the page,
    then each script it references, and returns the first image URL found.

    Returns:
        str or None: Image URL without query string, or None if not found
    """
    try:
        page_response = requests.get(WEBPAGE_URL, timeout=HTTP_TIMEOUT)
        page_response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print(f"  Could not fetch source webpage {WEBPAGE_URL}: {e}")
        return None

    documents = [page_response.text]
    for script_src in SCRIPT_SRC_PATTERN.findall(page_response.text):
        script_url = urljoin(WEBPAGE_URL, script_src)
        try:
            script_response = requests.get(script_url, timeout=HTTP_TIMEOUT)
            script_response.raise_for_status()
        except requests.exceptions.RequestException as e:
            print(f"  Could not fetch script {script_url}: {e}")
            continue
        documents.append(script_response.text)

    for document in documents:
        match = IMAGE_URL_PATTERN.search(document)
        if match:
            return match.group(0)
    return None


def download_muni_image(output_folder="muni_snapshots", validate_dimensions=True, max_retries=3):
    """
    Download the current Muni subway status image.

    Tries IMAGE_URL first. If that fails for any reason other than an open
    circuit breaker (including a stale image), looks up the image URL the
    source webpage currently uses and, if it differs, downloads from there.

    Args:
        output_folder: Directory to save the image
        validate_dimensions: If True, verify image is 1860x800 and delete if not
        max_retries: Maximum number of retry attempts per URL (default 3)

    Returns:
        dict: Same as download_image_from_url(), plus
            'image_url': str (the URL the result came from)
    """
    result = download_image_from_url(IMAGE_URL, output_folder, validate_dimensions, max_retries)
    result['image_url'] = IMAGE_URL
    if result['success'] or result['circuit_open']:
        return result

    print(f"Download from IMAGE_URL failed: {result['error']}")
    print("Looking up current image URL from source webpage...")
    discovered_url = discover_image_url()
    if discovered_url is None:
        print("  No image URL found on source webpage")
        return result
    if discovered_url == IMAGE_URL:
        print("  Source webpage uses the same URL as IMAGE_URL")
        return result

    print(f"  Source webpage uses {discovered_url}")
    discovered_result = download_image_from_url(discovered_url, output_folder, validate_dimensions, max_retries)
    discovered_result['image_url'] = discovered_url
    if discovered_result['success']:
        print(f"WARNING: IMAGE_URL in lib/config.py is outdated. "
              f"Downloaded from {discovered_url} instead; update IMAGE_URL to match.")
    return discovered_result
