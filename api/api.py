#!/usr/bin/env python3
"""
Muni Status API - Web service for checking SF Muni subway status.

Endpoints:
    GET /status - Return current status (from cache or live detection)
    GET /feed.xml - RSS feed of status updates
    GET /health - Health check

Usage:
    gunicorn api:app --bind 0.0.0.0:8000
"""

import falcon
import hashlib
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from whitenoise import WhiteNoise

# Configure logging for GCP Cloud Logging
# In Cloud Run, logs to stdout/stderr are automatically captured
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s: %(message)s'
)

# Path resolution - get absolute paths relative to project root
API_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = API_DIR.parent

# Add parent directory to path for lib imports
sys.path.insert(0, str(PROJECT_ROOT))
from lib.muni_lib import download_muni_image, detect_muni_status, read_cache, read_cached_image, read_cached_badge
from lib.config import (
    CACHE_MAX_AGE,
    STALENESS_FRESH,
    STALENESS_AGING,
    STALENESS_STALE,
    STALENESS_EXPIRED,
    STATUS_UNCHANGED_MAX_AGE,
)

# Configuration
SNAPSHOT_DIR = str(PROJECT_ROOT / "artifacts" / "runtime" / "downloads")
ENABLE_FALLBACK = os.getenv('ENABLE_FALLBACK', 'true').lower() == 'true'


def _get_staleness_level(seconds):
    """
    Determine staleness level based on age in seconds.

    Returns:
        tuple: (level, message) where level is one of:
            'fresh' - Data is current (< STALENESS_FRESH)
            'aging' - Data is getting old (< STALENESS_AGING)
            'stale' - Data is stale (< STALENESS_STALE)
            'expired' - Data is too old to trust (>= STALENESS_STALE)
    """
    if seconds < STALENESS_FRESH:
        return ('fresh', None)
    elif seconds < STALENESS_AGING:
        minutes = int(seconds / 60)
        return ('aging', f'Status data is {minutes} minutes old')
    elif seconds < STALENESS_STALE:
        minutes = int(seconds / 60)
        return ('stale', f'Status may be outdated ({minutes} min since last update)')
    else:
        minutes = int(seconds / 60)
        return ('expired', f'Status data is outdated ({minutes} min since last update). The source may be unavailable.')

print("Muni Status API starting...")
if ENABLE_FALLBACK:
    print("Fallback mode enabled - will perform live detection if cache is stale")
else:
    print("Fallback mode disabled - API will only serve cached results")
    print("Set ENABLE_FALLBACK=true to enable live detection fallback")


def _build_cached_response(cache_data, source_unavailable=False, download_error=None):
    """
    Build a response from cached data.

    Args:
        cache_data: The cache data dict
        source_unavailable: If True, indicates the image source is unavailable
        download_error: Error message from failed download attempt

    Returns:
        dict: Response data ready to be sent as JSON
    """
    # Check cache age based on last_successful_check (preferred) or cached_at
    last_success = cache_data.get('last_successful_check', cache_data.get('cached_at'))
    last_success_dt = datetime.fromisoformat(last_success)
    data_age = (datetime.now() - last_success_dt).total_seconds()

    # Also get cached_at for cache staleness check
    cached_at = datetime.fromisoformat(cache_data['cached_at'])
    cache_age = (datetime.now() - cached_at).total_seconds()

    # Determine staleness level
    staleness_level, staleness_message = _get_staleness_level(data_age)

    # Get reported status (hysteresis-smoothed) with fallback chain
    best = cache_data.get('reported_status') or cache_data.get('best_status', cache_data.get('statuses', [{}])[0])

    # Build response with best status
    response_data = {
        'status': best['status'],
        'description': best['description'],
        'confidence': round(best['confidence'], 4),
        'probabilities': {
            'green': round(best['probabilities']['green'], 4),
            'yellow': round(best['probabilities']['yellow'], 4),
            'red': round(best['probabilities']['red'], 4)
        },
        'image_path': best.get('image_path'),
        'image_dimensions': best.get('image_dimensions'),
        'timestamp': best['timestamp'],
        'cached': True,
        'cache_age': round(cache_age, 1),
        # Staleness info for frontend
        'data_age': round(data_age, 1),
        'staleness': staleness_level,
        'staleness_message': staleness_message
    }

    # Add source unavailable flag for graceful degradation
    if source_unavailable:
        response_data['source_unavailable'] = True
        if download_error:
            response_data['source_error'] = download_error

    # Add failure tracking info if present
    consecutive_failures = cache_data.get('consecutive_failures', 0)
    if consecutive_failures > 0:
        response_data['consecutive_failures'] = consecutive_failures
        last_error = cache_data.get('last_error')
        if last_error:
            response_data['last_error'] = last_error

    # Add detection details if available
    if 'detection' in best:
        response_data['detection'] = best['detection']

    # Add status history info if available
    if 'statuses' in cache_data and len(cache_data['statuses']) > 1:
        response_data['status_history'] = [
            {
                'status': s['status'],
                'timestamp': s['timestamp']
            } for s in cache_data['statuses']
        ]
        response_data['is_best_of_two'] = True

    return response_data


class StatusResource:
    """API endpoint for checking current Muni status."""

    def on_get(self, req, resp):
        """
        Handle GET request to /status

        Returns JSON with:
        - status: green/yellow/red
        - description: status description
        - confidence: detection confidence (1.0 for deterministic detection)
        - probabilities: breakdown by status
        - timestamp: when check was performed
        - image_path: path to downloaded image
        - cached: whether result came from cache
        - cache_age: age of cache in seconds (if cached)
        - detection: detailed detection data (trains, delays, etc.)

        Graceful degradation: If the image source is unavailable but we have
        cached data, returns the stale cached data with source_unavailable=true
        instead of returning an error.
        """
        timestamp = datetime.now().isoformat()

        # Try to read from cache first
        cache_data = read_cache()

        if cache_data:
            try:
                cached_at = datetime.fromisoformat(cache_data['cached_at'])
                cache_age = (datetime.now() - cached_at).total_seconds()

                # Use cache if it's fresh enough (based on cached_at for fallback decision)
                if cache_age < CACHE_MAX_AGE:
                    resp.status = falcon.HTTP_200
                    resp.media = _build_cached_response(cache_data)
                    return
            except (KeyError, ValueError) as e:
                # Cache is corrupted, fall through to download + detect
                logging.warning(f"Cache read failed: {e}")
                cache_data = None  # Mark as unusable for graceful degradation

        # Cache miss or stale - check if fallback is enabled
        if not ENABLE_FALLBACK:
            # Serve the cached data with its staleness level so the frontend
            # can decide how to present it
            if cache_data:
                resp.status = falcon.HTTP_200
                resp.media = _build_cached_response(cache_data)
                return

            resp.status = falcon.HTTP_503
            resp.media = {
                'error': 'Cache unavailable and fallback mode disabled',
                'details': 'Set ENABLE_FALLBACK=true to enable live detection',
                'timestamp': timestamp
            }
            return

        # Fallback mode: download and detect
        download_result = download_muni_image(
            output_folder=SNAPSHOT_DIR,
            validate_dimensions=True
        )

        if not download_result['success']:
            error_msg = download_result.get('error', 'Unknown error')

            # Graceful degradation: if we have stale cached data, return it
            # instead of an error
            if cache_data:
                logging.error(
                    f"Image source unavailable: {error_msg}. "
                    f"Returning stale cached data (graceful degradation)."
                )
                resp.status = falcon.HTTP_200
                resp.media = _build_cached_response(
                    cache_data,
                    source_unavailable=True,
                    download_error=error_msg
                )
                return

            # No cached data available - must return error
            logging.error(f"Image source unavailable and no cached data: {error_msg}")
            resp.status = falcon.HTTP_503
            resp.media = {
                'error': 'Service temporarily unavailable',
                'details': f'Image source unavailable: {error_msg}',
                'timestamp': timestamp
            }
            return

        # Detect status using OpenCV
        try:
            detection = detect_muni_status(download_result['filepath'])
        except Exception as e:
            error_msg = str(e)

            # Graceful degradation: if we have stale cached data, return it
            if cache_data:
                logging.error(
                    f"Detection failed: {error_msg}. "
                    f"Returning stale cached data (graceful degradation)."
                )
                resp.status = falcon.HTTP_200
                resp.media = _build_cached_response(
                    cache_data,
                    source_unavailable=True,
                    download_error=f"Detection failed: {error_msg}"
                )
                return

            # No cached data available - must return error
            logging.error(f"Detection failed and no cached data: {error_msg}")
            resp.status = falcon.HTTP_503
            resp.media = {
                'error': 'Service temporarily unavailable',
                'details': f'Detection failed: {error_msg}',
                'image_path': download_result['filepath'],
                'timestamp': timestamp
            }
            return

        # Return successful response
        resp.status = falcon.HTTP_200
        resp.media = {
            'status': detection['status'],
            'description': detection['description'],
            'confidence': round(detection['status_confidence'], 4),
            'probabilities': {
                'green': round(detection['probabilities']['green'], 4),
                'yellow': round(detection['probabilities']['yellow'], 4),
                'red': round(detection['probabilities']['red'], 4)
            },
            'image_path': download_result['filepath'],
            'image_dimensions': {
                'width': download_result['width'],
                'height': download_result['height']
            },
            'timestamp': timestamp,
            'cached': False,
            'detection': detection.get('detection', {})
        }


class HealthResource:
    """Health check endpoint with component status."""

    def on_get(self, req, resp):
        """
        Handle GET request to /health

        Returns component-level health status:
        - cache: Status cache freshness
        - status_activity: Whether the reported status has changed recently
        - analytics: Analytics database status
        - overall: Aggregated health (healthy/degraded/unhealthy)
        """
        components = {}
        overall_status = 'healthy'

        # Check status cache
        try:
            cache_data = read_cache()
            if cache_data:
                cached_at = datetime.fromisoformat(cache_data.get('cached_at', ''))
                cache_age = (datetime.now() - cached_at).total_seconds()
                is_stale = cache_age > CACHE_MAX_AGE

                reported = cache_data.get('reported_status') or cache_data.get('best_status', {})
                components['cache'] = {
                    'status': 'degraded' if is_stale else 'healthy',
                    'cache_age_seconds': round(cache_age, 1),
                    'is_stale': is_stale,
                    'last_status': reported.get('status')
                }
                if is_stale:
                    overall_status = 'degraded'

                status_since = cache_data.get('reported_status_since')
                if status_since:
                    unchanged_seconds = (datetime.now() - datetime.fromisoformat(status_since)).total_seconds()
                    is_unchanged_too_long = unchanged_seconds > STATUS_UNCHANGED_MAX_AGE
                    components['status_activity'] = {
                        'status': 'degraded' if is_unchanged_too_long else 'healthy',
                        'status_unchanged_seconds': round(unchanged_seconds, 1),
                        'max_unchanged_seconds': STATUS_UNCHANGED_MAX_AGE,
                    }
                    if is_unchanged_too_long:
                        overall_status = 'degraded'
            else:
                components['cache'] = {
                    'status': 'unhealthy',
                    'error': 'No cache data available'
                }
                overall_status = 'degraded'
        except Exception as e:
            components['cache'] = {
                'status': 'unhealthy',
                'error': str(e)
            }
            overall_status = 'degraded'

        # Check analytics database
        try:
            from lib.analytics import get_db_connection, init_db
            init_db()  # Ensure tables exist
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute('SELECT COUNT(*) as count FROM status_checks')
            count = cursor.fetchone()['count']
            conn.close()

            components['analytics'] = {
                'status': 'healthy',
                'total_checks': count
            }
        except Exception as e:
            components['analytics'] = {
                'status': 'degraded',
                'error': str(e)
            }
            # Analytics failure doesn't affect overall health critically

        resp.status = falcon.HTTP_200
        resp.media = {
            'status': overall_status,
            'service': 'muni-status-api',
            'timestamp': datetime.now().isoformat(),
            'components': components
        }


class LatestImageResource:
    """Serve the latest downloaded status image."""

    def on_get(self, req, resp):
        """Handle GET request to /latest-image"""
        image_path = None

        # Try to get image path from cache (works for local development)
        cache_data = read_cache()
        if cache_data:
            # Prefer reported_status image to stay in sync with /status train positions
            reported = cache_data.get('reported_status') or cache_data.get('best_status')
            if reported and 'image_path' in reported:
                image_path = reported['image_path']
            else:
                statuses = cache_data.get('statuses', [])
                if statuses and 'image_path' in statuses[0]:
                    image_path = statuses[0]['image_path']

        # Check if cached path exists locally
        if image_path and os.path.exists(image_path):
            with open(image_path, 'rb') as f:
                resp.data = f.read()
            resp.status = falcon.HTTP_200
            resp.content_type = 'image/jpeg'
            resp.set_header('Cache-Control', 'public, max-age=30')
            return

        # Fallback: find most recent image in downloads directory (local dev)
        downloads_dir = Path(SNAPSHOT_DIR)
        if downloads_dir.exists():
            images = sorted(downloads_dir.glob('muni_snapshot_*.jpg'), reverse=True)
            if images:
                with open(images[0], 'rb') as f:
                    resp.data = f.read()
                resp.status = falcon.HTTP_200
                resp.content_type = 'image/jpeg'
                resp.set_header('Cache-Control', 'public, max-age=30')
                return

        # Cloud Run: read cached image from GCS
        # (The checker job uploads analyzed images to GCS)
        cached_image = read_cached_image()
        if cached_image:
            resp.data = cached_image
            resp.status = falcon.HTTP_200
            resp.content_type = 'image/jpeg'
            resp.set_header('Cache-Control', 'public, max-age=30')
            return

        resp.status = falcon.HTTP_404
        resp.media = {'error': 'No image available'}


class RSSFeedResource:
    """Serve the RSS feed of status updates."""

    def on_get(self, req, resp):
        """Handle GET request to /feed.xml"""
        from lib.notifiers import read_rss_feed, generate_empty_feed

        feed_content = read_rss_feed()

        if feed_content:
            resp.status = falcon.HTTP_200
            resp.content_type = 'application/rss+xml; charset=utf-8'
            resp.text = feed_content
        else:
            # Return empty feed if no history yet
            resp.status = falcon.HTTP_200
            resp.content_type = 'application/rss+xml; charset=utf-8'
            resp.text = generate_empty_feed()

        # Cache for 1 minute - feeds update when status changes
        resp.set_header('Cache-Control', 'public, max-age=60')


class AnalyticsResource:
    """API endpoint for delay analytics data."""

    def on_get(self, req, resp):
        """
        Handle GET request to /analytics

        Query parameters:
            days: Number of days to analyze (default 7)

        Returns JSON with:
            - period_days: number of days analyzed
            - frequency: delay frequency stats
            - by_station: delays grouped by station
            - by_time: delays by hour and day of week
            - generated_at: timestamp
            - from_cache: whether result came from cache
        """
        from lib.analytics import get_analytics_report

        # Parse days parameter (default 7, max 365)
        try:
            days = int(req.get_param('days') or 7)
            days = min(max(days, 1), 365)
        except (ValueError, TypeError):
            days = 7

        resp.status = falcon.HTTP_200
        resp.media = get_analytics_report(days)

        # Cache for 30 minutes (matches internal report cache)
        resp.set_header('Cache-Control', 'public, max-age=1800')


class BadgeResource:
    """Serve a pre-generated SVG status badge for embedding on external sites."""

    def on_get(self, req, resp):
        """Handle GET request to /badge.svg"""
        # Serve pre-generated badge from cache (written by checker job)
        badge_svg = read_cached_badge()

        if not badge_svg:
            # Fallback: generate on the fly from current status
            from lib.badge import generate_badge

            status = None
            cache_data = read_cache()
            if cache_data:
                reported = cache_data.get('reported_status') or cache_data.get('best_status')
                if reported:
                    status = reported.get('status')
            badge_svg = generate_badge(status)

        resp.status = falcon.HTTP_200
        resp.content_type = 'image/svg+xml; charset=utf-8'
        resp.text = badge_svg
        # Cache for 1 minute — badge is updated by checker job every 3 min
        resp.set_header('Cache-Control', 'public, max-age=60')


class StaticResource:
    """Serve the frontend HTML files with proper caching."""
    def __init__(self, filename, content_type):
        self.filename = filename
        self.content_type = content_type

    def on_get(self, req, resp):
        """Handle GET request with cache headers"""
        index_path = str(API_DIR / 'html' / self.filename)
        try:
            with open(index_path, 'rb') as f:
                content = f.read()

            resp.status = falcon.HTTP_200
            resp.content_type = self.content_type
            resp.text = content

            # Add cache headers for HTML files (shorter cache than static assets)
            # Cache for 5 minutes, but allow revalidation
            resp.set_header('Cache-Control', 'public, max-age=300, must-revalidate')

            # Add ETag based on file content for efficient revalidation
            etag = hashlib.md5(content).hexdigest()
            resp.set_header('ETag', f'"{etag}"')

        except FileNotFoundError:
            resp.status = falcon.HTTP_404
            resp.text = '<h1>Not found</h1><p>Something\'s missing</p>'


class TextResource(StaticResource):
    def __init__(self, filename):
        super().__init__(filename, 'text/html; charset=utf-8')


class IconResource(StaticResource):
    def __init__(self, filename):
        super().__init__(filename, 'image/x-icon')


class XMLResource(StaticResource):
    def __init__(self, filename):
        super().__init__(filename, 'application/xml; charset=utf-8')


class TextPlainResource(StaticResource):
    def __init__(self, filename):
        super().__init__(filename, 'text/plain; charset=utf-8')


# Create Falcon app
falcon_app = falcon.App()

# Add routes
falcon_app.add_route('/', TextResource('index.html'))
falcon_app.add_route('/dashboard', TextResource('dashboard.html'))
falcon_app.add_route('/about', TextResource('about.html'))
falcon_app.add_route('/favicon.ico', IconResource('static/favicon.ico'))
falcon_app.add_route('/sitemap.xml', XMLResource('sitemap.xml'))
falcon_app.add_route('/robots.txt', TextPlainResource('robots.txt'))
falcon_app.add_route('/status', StatusResource())
falcon_app.add_route('/health', HealthResource())
falcon_app.add_route('/latest-image', LatestImageResource())
falcon_app.add_route('/feed.xml', RSSFeedResource())
falcon_app.add_route('/analytics-data', AnalyticsResource())
falcon_app.add_route('/badge.svg', BadgeResource())
falcon_app.add_route('/analytics', TextResource('analytics.html'))

# Wrap with WhiteNoise for efficient static file serving with compression and caching
# WhiteNoise automatically compresses files (gzip/brotli) and adds proper headers
app = WhiteNoise(
    falcon_app,
    root=str(API_DIR / 'html' / 'static'),
    prefix='/static/',
    # Cache static files aggressively (1 year)
    max_age=31536000,  # 1 year in seconds
    # Add immutable directive for better caching
    immutable_file_test=lambda path, url: True  # All static files are immutable
)
