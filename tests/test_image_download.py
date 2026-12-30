"""
Tests for image download freshness validation and image URL discovery.

The source image URL can keep serving an old snapshot, or stop resolving,
after the live image moves elsewhere. These tests verify that stale images are
rejected based on their Last-Modified header, and that the current image URL
is looked up from the source webpage when the configured one fails.
"""

from unittest.mock import patch
from urllib.parse import urljoin

import requests

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from lib.circuit_breaker import image_source_breaker
from lib.config import IMAGE_MAX_AGE, IMAGE_URL, WEBPAGE_URL
from lib.muni_lib import (
    discover_image_url,
    download_image_from_url,
    download_muni_image,
    get_image_age_seconds,
)


SERVER_DATE = 'Tue, 29 Dec 2026 18:30:00 GMT'


class TestGetImageAgeSeconds:

    def test_age_is_date_minus_last_modified(self):
        headers = {'Date': SERVER_DATE, 'Last-Modified': 'Tue, 29 Dec 2026 18:29:55 GMT'}
        assert get_image_age_seconds(headers) == 5

    def test_multi_day_old_image(self):
        headers = {'Date': SERVER_DATE, 'Last-Modified': 'Fri, 25 Dec 2026 16:22:36 GMT'}
        assert get_image_age_seconds(headers) > 4 * 24 * 3600

    def test_missing_last_modified_returns_none(self):
        assert get_image_age_seconds({'Date': SERVER_DATE}) is None

    def test_unparseable_last_modified_returns_none(self):
        headers = {'Date': SERVER_DATE, 'Last-Modified': 'not a date'}
        assert get_image_age_seconds(headers) is None

    def test_missing_date_uses_local_clock(self):
        headers = {'Last-Modified': 'Thu, 01 Jan 2026 00:00:00 GMT'}
        assert get_image_age_seconds(headers) > 0


def make_response(headers):
    return type('Response', (), {
        'status_code': 200,
        'content': b'\xff\xd8\xff\xe0' + b'\x00' * 100,
        'headers': headers,
        'raise_for_status': lambda self: None,
    })()


def download_with_headers(headers, output_folder):
    image_source_breaker.reset()
    with patch('lib.muni_lib.requests.get', return_value=make_response(headers)):
        with patch('lib.muni_lib.Image.open') as mock_image:
            mock_image.return_value.size = (1860, 800)
            result = download_image_from_url(IMAGE_URL, output_folder=str(output_folder))
    return result


class TestDownloadRejectsStaleImage:

    def teardown_method(self):
        image_source_breaker.reset()

    def test_stale_image_is_rejected(self, tmp_path):
        headers = {'Date': SERVER_DATE, 'Last-Modified': 'Fri, 25 Dec 2026 16:22:36 GMT'}
        result = download_with_headers(headers, tmp_path)

        assert result['success'] is False
        assert 'Stale image' in result['error']
        assert result['attempts'] == 1
        assert list(tmp_path.iterdir()) == []

    def test_stale_image_does_not_trip_circuit_breaker(self, tmp_path):
        headers = {'Date': SERVER_DATE, 'Last-Modified': 'Fri, 25 Dec 2026 16:22:36 GMT'}
        download_with_headers(headers, tmp_path)

        assert image_source_breaker.failure_count == 0

    def test_fresh_image_is_accepted(self, tmp_path):
        headers = {'Date': SERVER_DATE, 'Last-Modified': 'Tue, 29 Dec 2026 18:29:55 GMT'}
        result = download_with_headers(headers, tmp_path)

        assert result['success'] is True

    def test_image_at_max_age_is_accepted(self, tmp_path):
        headers = {'Date': 'Tue, 29 Dec 2026 18:35:00 GMT', 'Last-Modified': 'Tue, 29 Dec 2026 18:30:00 GMT'}
        assert get_image_age_seconds(headers) == IMAGE_MAX_AGE
        result = download_with_headers(headers, tmp_path)

        assert result['success'] is True

    def test_image_without_last_modified_is_accepted(self, tmp_path):
        result = download_with_headers({'Date': SERVER_DATE}, tmp_path)

        assert result['success'] is True


VIEWER_PAGE_HTML = """<html><head>
<script src="SMCViewer.js"></script>
</head><body><img id="snapshotImage" src='abcdefg.jpg'></body></html>"""

VIEWER_SCRIPT_JS = (
    "function _0x1685(){var _0x11f443=['snapshotImage','onload',"
    "'https://example.blob.core.windows.net/blob-sfmunicentral/Mimic1_A7SE582P.jpg?nocache=',"
    "'height'];return _0x11f443;}"
)

DISCOVERED_URL = 'https://example.blob.core.windows.net/blob-sfmunicentral/Mimic1_A7SE582P.jpg'


def make_text_response(text, status_code=200):
    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}")
    return type('Response', (), {
        'status_code': status_code,
        'text': text,
        'raise_for_status': raise_for_status,
    })()


def fake_get_for_pages(pages):
    """Build a requests.get replacement that serves `pages` (url -> response)."""
    def fake_get(url, **kwargs):
        if url not in pages:
            raise requests.exceptions.ConnectionError(f"Unexpected URL {url}")
        return pages[url]
    return fake_get


class TestDiscoverImageUrl:

    def test_finds_url_in_viewer_script(self):
        pages = {
            WEBPAGE_URL: make_text_response(VIEWER_PAGE_HTML),
            urljoin(WEBPAGE_URL, 'SMCViewer.js'): make_text_response(VIEWER_SCRIPT_JS),
        }
        with patch('lib.muni_lib.requests.get', side_effect=fake_get_for_pages(pages)):
            assert discover_image_url() == DISCOVERED_URL

    def test_ignores_relative_placeholder_image(self):
        pages = {
            WEBPAGE_URL: make_text_response(VIEWER_PAGE_HTML),
            urljoin(WEBPAGE_URL, 'SMCViewer.js'): make_text_response('var nothingHere = 1;'),
        }
        with patch('lib.muni_lib.requests.get', side_effect=fake_get_for_pages(pages)):
            assert discover_image_url() is None

    def test_unreachable_webpage_returns_none(self):
        with patch('lib.muni_lib.requests.get', side_effect=fake_get_for_pages({})):
            assert discover_image_url() is None

    def test_unreachable_script_returns_none(self):
        pages = {
            WEBPAGE_URL: make_text_response(VIEWER_PAGE_HTML),
            urljoin(WEBPAGE_URL, 'SMCViewer.js'): make_text_response('', status_code=404),
        }
        with patch('lib.muni_lib.requests.get', side_effect=fake_get_for_pages(pages)):
            assert discover_image_url() is None


def download_result(success, error=None, circuit_open=False):
    return {
        'success': success,
        'filepath': '/tmp/test.jpg' if success else None,
        'width': 1860 if success else None,
        'height': 800 if success else None,
        'error': error,
        'attempts': 1,
        'retried': False,
        'circuit_open': circuit_open,
    }


class TestDownloadMuniImageDiscovery:

    def test_configured_url_success_skips_discovery(self):
        with patch('lib.muni_lib.download_image_from_url', return_value=download_result(True)) as mock_download, \
             patch('lib.muni_lib.discover_image_url') as mock_discover:
            result = download_muni_image()

        assert result['success'] is True
        assert result['image_url'] == IMAGE_URL
        assert mock_download.call_count == 1
        mock_discover.assert_not_called()

    def test_failure_falls_back_to_discovered_url(self, capsys):
        def fake_download(image_url, *args, **kwargs):
            if image_url == IMAGE_URL:
                return download_result(False, error='Stale image: ...')
            return download_result(True)

        with patch('lib.muni_lib.download_image_from_url', side_effect=fake_download), \
             patch('lib.muni_lib.discover_image_url', return_value=DISCOVERED_URL):
            result = download_muni_image()

        assert result['success'] is True
        assert result['image_url'] == DISCOVERED_URL
        assert 'WARNING: IMAGE_URL in lib/config.py is outdated' in capsys.readouterr().out

    def test_discovered_url_failure_is_returned(self):
        def fake_download(image_url, *args, **kwargs):
            return download_result(False, error=f'failed {image_url}')

        with patch('lib.muni_lib.download_image_from_url', side_effect=fake_download), \
             patch('lib.muni_lib.discover_image_url', return_value=DISCOVERED_URL):
            result = download_muni_image()

        assert result['success'] is False
        assert result['error'] == f'failed {DISCOVERED_URL}'

    def test_same_url_on_webpage_returns_original_failure(self):
        with patch('lib.muni_lib.download_image_from_url', return_value=download_result(False, error='boom')) as mock_download, \
             patch('lib.muni_lib.discover_image_url', return_value=IMAGE_URL):
            result = download_muni_image()

        assert result['success'] is False
        assert result['error'] == 'boom'
        assert mock_download.call_count == 1

    def test_nothing_discovered_returns_original_failure(self):
        with patch('lib.muni_lib.download_image_from_url', return_value=download_result(False, error='boom')), \
             patch('lib.muni_lib.discover_image_url', return_value=None):
            result = download_muni_image()

        assert result['success'] is False
        assert result['error'] == 'boom'

    def test_open_circuit_skips_discovery(self):
        open_circuit = download_result(False, error='Circuit breaker open', circuit_open=True)
        with patch('lib.muni_lib.download_image_from_url', return_value=open_circuit), \
             patch('lib.muni_lib.discover_image_url') as mock_discover:
            result = download_muni_image()

        assert result['circuit_open'] is True
        mock_discover.assert_not_called()
