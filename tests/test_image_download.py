"""
Tests for image download freshness validation.

The source image URL can keep serving an old snapshot after the live image
moves elsewhere. These tests verify that stale images are rejected based on
their Last-Modified header.
"""

from unittest.mock import patch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from lib.circuit_breaker import image_source_breaker
from lib.config import IMAGE_MAX_AGE
from lib.muni_lib import download_muni_image, get_image_age_seconds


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
            result = download_muni_image(output_folder=str(output_folder))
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
