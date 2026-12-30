"""
Tests for check_status interval handling.

Tests interval detection, environment-specific behavior, and configuration.
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestIntervalConfiguration:
    """Tests for interval configuration values."""

    def test_config_intervals_match_expected_values(self):
        """Test that config intervals match expected production values."""
        from lib.config import DEFAULT_CHECK_INTERVAL, CLOUD_CHECK_INTERVAL

        # Local development: 30 seconds
        assert DEFAULT_CHECK_INTERVAL == 30

        # Cloud Run: 600 seconds (10 minutes, matches Cloud Scheduler)
        assert CLOUD_CHECK_INTERVAL == 600

    def test_cloud_interval_is_longer_than_default(self):
        """Test that Cloud Run interval is longer than local interval."""
        from lib.config import DEFAULT_CHECK_INTERVAL, CLOUD_CHECK_INTERVAL

        assert CLOUD_CHECK_INTERVAL > DEFAULT_CHECK_INTERVAL

    def test_cloud_interval_matches_scheduler(self):
        """Test that Cloud Run interval matches the 10-minute Cloud Scheduler."""
        from lib.config import CLOUD_CHECK_INTERVAL

        # Cloud Scheduler runs every 10 minutes = 600 seconds
        assert CLOUD_CHECK_INTERVAL == 600


class TestGetCheckIntervalLogic:
    """Tests for interval detection logic (without full module import)."""

    def test_local_environment_detection(self):
        """Test that local environment is detected correctly."""
        # Simulate the logic from _get_check_interval()
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop('CLOUD_RUN', None)
            is_cloud_run = os.getenv('CLOUD_RUN') is not None

        assert is_cloud_run is False

    def test_cloud_run_environment_detection(self):
        """Test that Cloud Run environment is detected correctly."""
        with patch.dict(os.environ, {'CLOUD_RUN': 'true'}):
            is_cloud_run = os.getenv('CLOUD_RUN') is not None

        assert is_cloud_run is True

    def test_cloud_run_any_value_is_detected(self):
        """Test that any CLOUD_RUN value triggers cloud detection."""
        for value in ['true', 'TRUE', '1', 'yes', 'anything']:
            with patch.dict(os.environ, {'CLOUD_RUN': value}):
                is_cloud_run = os.getenv('CLOUD_RUN') is not None
            assert is_cloud_run is True, f"Failed for CLOUD_RUN={value}"

    def test_interval_selection_logic(self):
        """Test the interval selection logic matches expected behavior."""
        from lib.config import DEFAULT_CHECK_INTERVAL, CLOUD_CHECK_INTERVAL

        # Simulate _get_check_interval() logic
        def get_interval_for_env(cloud_run_value):
            with patch.dict(os.environ, {'CLOUD_RUN': cloud_run_value} if cloud_run_value else {}, clear=True):
                if cloud_run_value is None:
                    os.environ.pop('CLOUD_RUN', None)
                if os.getenv('CLOUD_RUN'):
                    return CLOUD_CHECK_INTERVAL
                return DEFAULT_CHECK_INTERVAL

        # Local environment
        assert get_interval_for_env(None) == 30

        # Cloud Run environment
        assert get_interval_for_env('true') == 600


class TestAnalyticsIntervalIntegration:
    """Tests verifying analytics correctly uses interval values."""

    def test_log_status_check_accepts_interval(self):
        """Test that log_status_check accepts interval_seconds parameter."""
        from lib import analytics
        import inspect

        sig = inspect.signature(analytics.log_status_check)
        params = sig.parameters

        assert 'interval_seconds' in params
        # Should default to None
        assert params['interval_seconds'].default is None

    def test_log_status_check_stores_custom_interval(self, tmp_path):
        """Test that custom interval is stored in database."""
        from lib import analytics
        import sqlite3
        from datetime import datetime

        db_path = tmp_path / "test_analytics.db"

        with patch.object(analytics, 'LOCAL_DB_PATH', db_path):
            with patch.object(analytics, '_is_cloud_run', return_value=False):
                with patch.object(analytics, 'backup_db_to_gcs', return_value=False):
                    analytics.init_db()

                    # Log with Cloud Run interval
                    check_id = analytics.log_status_check(
                        status='green',
                        best_status='green',
                        detection_data={
                            'trains': [],
                            'delays_platforms': [],
                            'delays_segments': [],
                            'delays_bunching': []
                        },
                        timestamp=datetime.now().isoformat(),
                        interval_seconds=180  # Cloud Run interval
                    )

        # Verify in database
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute('SELECT interval_seconds FROM status_checks WHERE id = ?', (check_id,))
        row = cursor.fetchone()
        conn.close()

        assert row['interval_seconds'] == 180

    def test_frequency_calculation_respects_interval(self, tmp_path):
        """Test that delay frequency uses actual intervals, not counts."""
        from lib import analytics
        from datetime import datetime, timedelta

        db_path = tmp_path / "test_analytics.db"

        with patch.object(analytics, 'LOCAL_DB_PATH', db_path):
            with patch.object(analytics, '_is_cloud_run', return_value=False):
                with patch.object(analytics, 'backup_db_to_gcs', return_value=False):
                    analytics.init_db()

                    base_time = datetime.now() - timedelta(hours=1)

                    # 1 check at 30 seconds
                    analytics.log_status_check(
                        status='green',
                        best_status='green',
                        detection_data={'trains': [], 'delays_platforms': [], 'delays_segments': [], 'delays_bunching': []},
                        timestamp=base_time.isoformat(),
                        interval_seconds=30
                    )

                    # 1 check at 180 seconds
                    analytics.log_status_check(
                        status='green',
                        best_status='green',
                        detection_data={'trains': [], 'delays_platforms': [], 'delays_segments': [], 'delays_bunching': []},
                        timestamp=(base_time + timedelta(minutes=5)).isoformat(),
                        interval_seconds=180
                    )

                    result = analytics.get_delay_frequency(days=1)

        # get_delay_frequency uses actual timestamp gaps, not stored interval_seconds:
        # cutoff (1 day ago) -> first record (1h ago), capped at 15 min
        # first record -> second record, 5 min apart (not capped)
        # second record -> now, ~55 min, capped at 15 min
        # Total: 15 + 5 + 15 = 35 minutes
        assert result['total_minutes'] == 35.0


class TestNotificationIdempotency:
    """Tests that unconfigured notification channels don't block last_notified_status.

    Regression test for a bug where adding webhooks to the dispatcher caused
    every check to re-trigger notifications. The webhook channel returned
    success=False with "Not configured" when WEBHOOK_URLS was unset, which
    prevented last_notified_status from being saved. On subsequent runs, the
    checker saw last_notified_status != current_reported and entered the
    "recovering missed notification" path, spamming all channels every 3 minutes.
    """

    def _make_status(self, status, timestamp='2026-03-01T12:00:00'):
        """Helper to build a status dict."""
        return {
            'status': status,
            'description': f'{status} description',
            'confidence': 0.99,
            'probabilities': {'green': 0.99, 'yellow': 0.005, 'red': 0.005},
            'detection': {'trains': [{'id': 'TT', 'x': 500}], 'delays_platforms': [],
                          'delays_segments': [], 'delays_bunching': [], 'delay_summaries': []},
            'image_path': '/tmp/test.jpg',
            'image_dimensions': {'width': 1860, 'height': 800},
            'timestamp': timestamp,
        }

    def _run_check_status(self, cache_before, notify_results, detection_status='red'):
        """Run check_status with mocked dependencies and return the final cache.

        Sets up a scenario where the reported status is already `detection_status`
        (hysteresis has already transitioned), and the new detection also returns
        `detection_status`, so the notification path can be exercised via the
        "recovering missed notification" logic.
        """
        from api import check_status as cs_module

        saved_caches = []

        def fake_write_cache(data):
            saved_caches.append(data.copy())
            return True

        download_result = {
            'success': True,
            'filepath': '/tmp/test.jpg',
            'width': 1860,
            'height': 800,
        }
        detection_result = {
            'status': detection_status,
            'description': 'Not operating',
            'status_confidence': 0.99,
            'probabilities': {'green': 0.005, 'yellow': 0.005, 'red': 0.99},
            'detection': {'trains': [], 'delays_platforms': [],
                          'delays_segments': [], 'delays_bunching': [], 'delay_summaries': []},
        }

        with patch.object(cs_module, 'download_muni_image', return_value=download_result), \
             patch.object(cs_module, 'detect_muni_status', return_value=detection_result), \
             patch.object(cs_module, 'read_cache', return_value=cache_before), \
             patch.object(cs_module, 'write_cache', side_effect=fake_write_cache), \
             patch.object(cs_module, 'write_cached_image', return_value=True), \
             patch.object(cs_module, 'write_cached_badge', return_value=True), \
             patch.object(cs_module, 'notify_status_change', return_value=notify_results), \
             patch.object(cs_module, 'log_status_check', return_value=1), \
             patch('lib.analytics.check_database_health', return_value={'exists': True, 'has_data': True, 'check_count': 1}), \
             patch.object(cs_module, 'archive_image', return_value=False), \
             patch.object(cs_module, 'should_archive_baseline', return_value=False):
            cs_module.check_status(should_write_cache=True)

        return saved_caches

    def _make_cache_with_missed_notification(self):
        """Build a cache simulating a missed notification.

        The reported status has already transitioned to red (via hysteresis),
        but last_notified_status is still 'green' because the previous
        notification run failed to save it. This triggers the "recovering
        missed notification" path on the next check.
        """
        red_status = self._make_status('red', '2026-03-01T12:06:00')
        return {
            # 3 consecutive red statuses — hysteresis has already transitioned
            'statuses': [
                self._make_status('red', '2026-03-01T12:06:00'),
                self._make_status('red', '2026-03-01T12:03:00'),
                self._make_status('red', '2026-03-01T12:00:00'),
            ],
            'reported_status': red_status,
            'best_status': red_status,
            'pending_status': None,
            'pending_streak': 0,
            'cached_at': '2026-03-01T12:06:00',
            'last_successful_check': '2026-03-01T12:06:00',
            'consecutive_failures': 0,
            'last_error': None,
            # KEY: last_notified_status is still 'green' — the notification was missed
            'last_notified_status': 'green',
        }

    def test_unconfigured_channel_does_not_block_last_notified(self):
        """Unconfigured channels should NOT prevent last_notified_status from being saved.

        This is the core regression test. When a channel returns success=False
        with "Not configured", it should be treated as a no-op, not a failure.
        If last_notified_status is not saved, every subsequent check will
        re-trigger notifications via the "recovering missed notification" path.
        """
        cache_before = self._make_cache_with_missed_notification()

        # Dispatcher returns: RSS succeeded, others "Not configured"
        notify_results = {
            'rss': {'success': True, 'skipped': False},
            'bluesky': {'success': False, 'skipped': True, 'error': 'Not configured: BLUESKY_HANDLE'},
            'mastodon': {'success': False, 'skipped': True, 'error': 'Not configured: MASTODON_ACCESS_TOKEN'},
            'webhooks': {'success': False, 'skipped': True, 'error': 'Not configured: no WEBHOOK_URLS'},
        }

        saved_caches = self._run_check_status(cache_before, notify_results)

        # The final cache write should have last_notified_status updated for successful channels
        # Bug behavior: last_notified_status stays 'green' because all_succeeded=False
        final_cache = saved_caches[-1]
        assert isinstance(final_cache['last_notified_status'], dict), \
            "last_notified_status should be a per-channel dict"
        assert final_cache['last_notified_status']['rss'] == 'red', \
            "RSS succeeded, so its entry should be updated to 'red'"

    def test_real_failure_blocks_last_notified(self):
        """A genuine notification failure SHOULD prevent last_notified_status update.

        This ensures we didn't over-correct — if a configured channel actually
        fails (network error, auth error, etc.), we should NOT update
        last_notified_status so recovery is attempted on the next run.
        """
        cache_before = self._make_cache_with_missed_notification()

        # Dispatcher returns: RSS succeeded, but Bluesky had a real failure
        notify_results = {
            'rss': {'success': True, 'skipped': False},
            'bluesky': {'success': False, 'skipped': False, 'error': 'HTTP 500: Internal Server Error'},
            'webhooks': {'success': False, 'skipped': True, 'error': 'Not configured: no WEBHOOK_URLS'},
        }

        saved_caches = self._run_check_status(cache_before, notify_results)

        # Bluesky failed, so its entry should NOT be updated; RSS succeeded
        final_cache = saved_caches[-1]
        notified = final_cache['last_notified_status']
        assert isinstance(notified, dict)
        assert notified.get('bluesky') != 'red', \
            "Bluesky failed, so its entry should NOT be updated to 'red'"
        assert notified['rss'] == 'red', \
            "RSS succeeded, so its entry should be updated to 'red'"


class TestNotificationMultiRun:
    """Multi-run integration tests that simulate consecutive check_status cycles.

    These tests catch notification accumulation bugs by feeding the output cache
    from run N as input to run N+1, verifying that notifications don't repeat.
    """

    def _make_status(self, status, timestamp='2026-03-01T12:00:00'):
        """Helper to build a status dict."""
        return {
            'status': status,
            'description': f'{status} description',
            'confidence': 0.99,
            'probabilities': {'green': 0.99, 'yellow': 0.005, 'red': 0.005},
            'detection': {'trains': [{'id': 'TT', 'x': 500}], 'delays_platforms': [],
                          'delays_segments': [], 'delays_bunching': [], 'delay_summaries': []},
            'image_path': '/tmp/test.jpg',
            'image_dimensions': {'width': 1860, 'height': 800},
            'timestamp': timestamp,
        }

    def _run_check_status(self, cache_before, notify_results, detection_status='red'):
        """Run check_status and return (saved_caches, notify_was_called).

        Returns a tuple of the list of saved cache dicts and whether
        notify_status_change was actually invoked during this run.
        """
        from api import check_status as cs_module

        saved_caches = []
        notify_called = False
        original_notify_results = notify_results

        def fake_write_cache(data):
            saved_caches.append(data.copy())
            return True

        def fake_notify(**kwargs):
            nonlocal notify_called
            notify_called = True
            return original_notify_results

        download_result = {
            'success': True,
            'filepath': '/tmp/test.jpg',
            'width': 1860,
            'height': 800,
        }
        detection_result = {
            'status': detection_status,
            'description': f'{detection_status} description',
            'status_confidence': 0.99,
            'probabilities': {'green': 0.005, 'yellow': 0.005, 'red': 0.99},
            'detection': {'trains': [], 'delays_platforms': [],
                          'delays_segments': [], 'delays_bunching': [], 'delay_summaries': []},
        }

        with patch.object(cs_module, 'download_muni_image', return_value=download_result), \
             patch.object(cs_module, 'detect_muni_status', return_value=detection_result), \
             patch.object(cs_module, 'read_cache', return_value=cache_before), \
             patch.object(cs_module, 'write_cache', side_effect=fake_write_cache), \
             patch.object(cs_module, 'write_cached_image', return_value=True), \
             patch.object(cs_module, 'write_cached_badge', return_value=True), \
             patch.object(cs_module, 'notify_status_change', side_effect=fake_notify), \
             patch.object(cs_module, 'log_status_check', return_value=1), \
             patch('lib.analytics.check_database_health', return_value={'exists': True, 'has_data': True, 'check_count': 1}), \
             patch.object(cs_module, 'archive_image', return_value=False), \
             patch.object(cs_module, 'should_archive_baseline', return_value=False):
            cs_module.check_status(should_write_cache=True)

        return saved_caches, notify_called

    def test_notification_fires_once_not_every_cycle(self):
        """Notifications must fire on the first run and NOT repeat on subsequent runs.

        Simulates the exact accumulation pattern from the real incident:
        - Run 1: missed notification recovery fires (green -> red)
        - Run 2: same status, fed with run 1's output — should NOT fire
        - Run 3: same status, fed with run 2's output — should NOT fire
        """
        notify_results = {
            'rss': {'success': True, 'skipped': False},
            'bluesky': {'success': False, 'skipped': True, 'error': 'Not configured'},
            'mastodon': {'success': False, 'skipped': True, 'error': 'Not configured'},
            'webhooks': {'success': False, 'skipped': True, 'error': 'Not configured'},
        }

        # Run 1: last_notified_status='green', reported='red' → should fire
        red_status = self._make_status('red', '2026-03-01T12:06:00')
        cache_run1_input = {
            'statuses': [
                self._make_status('red', '2026-03-01T12:06:00'),
                self._make_status('red', '2026-03-01T12:03:00'),
                self._make_status('red', '2026-03-01T12:00:00'),
            ],
            'reported_status': red_status,
            'best_status': red_status,
            'pending_status': None,
            'pending_streak': 0,
            'cached_at': '2026-03-01T12:06:00',
            'last_successful_check': '2026-03-01T12:06:00',
            'consecutive_failures': 0,
            'last_error': None,
            'last_notified_status': 'green',  # missed notification
        }

        saved_run1, notify_called_run1 = self._run_check_status(
            cache_run1_input, notify_results
        )
        assert notify_called_run1, "Run 1 should fire notification (recovering missed)"
        final_run1 = saved_run1[-1]
        notified = final_run1['last_notified_status']
        assert isinstance(notified, dict), "last_notified_status should be a per-channel dict"
        assert notified['rss'] == 'red', \
            "Run 1 should update rss entry to 'red'"

        # Run 2: feed run 1's output — last_notified_status='red', reported='red' → no fire
        saved_run2, notify_called_run2 = self._run_check_status(
            final_run1, notify_results
        )
        assert not notify_called_run2, \
            "Run 2 should NOT fire notification (status unchanged)"

        # Run 3: feed run 2's output — still stable → no fire
        final_run2 = saved_run2[-1]
        saved_run3, notify_called_run3 = self._run_check_status(
            final_run2, notify_results
        )
        assert not notify_called_run3, \
            "Run 3 should NOT fire notification (status still unchanged)"

    def test_new_transition_after_stable_period_fires_notification(self):
        """A real status transition after a stable period should fire a notification.

        - Run 1: Stable red, last_notified_status='red' → no notification
        - Run 2: Transition to green → notification fires
        """
        notify_results = {
            'rss': {'success': True, 'skipped': False},
            'bluesky': {'success': False, 'skipped': True, 'error': 'Not configured'},
            'mastodon': {'success': False, 'skipped': True, 'error': 'Not configured'},
            'webhooks': {'success': False, 'skipped': True, 'error': 'Not configured'},
        }

        # Run 1: Stable red, already notified
        red_status = self._make_status('red', '2026-03-01T12:06:00')
        cache_run1_input = {
            'statuses': [
                self._make_status('red', '2026-03-01T12:06:00'),
                self._make_status('red', '2026-03-01T12:03:00'),
                self._make_status('red', '2026-03-01T12:00:00'),
            ],
            'reported_status': red_status,
            'best_status': red_status,
            'pending_status': None,
            'pending_streak': 0,
            'cached_at': '2026-03-01T12:06:00',
            'last_successful_check': '2026-03-01T12:06:00',
            'consecutive_failures': 0,
            'last_error': None,
            'last_notified_status': 'red',  # already notified
        }

        saved_run1, notify_called_run1 = self._run_check_status(
            cache_run1_input, notify_results
        )
        assert not notify_called_run1, \
            "Run 1 should NOT fire notification (stable red, already notified)"

        # Run 2: Now detecting green — transition fires notification
        # We need the hysteresis to see a change. Since we have 3 reds in history
        # and now detect green, the hysteresis pending_streak needs to accumulate.
        # For a direct transition test, we set up a cache where reported is already
        # transitioning (pending_streak has reached threshold).
        final_run1 = saved_run1[-1]
        # Override to simulate hysteresis having completed the transition
        green_status = self._make_status('green', '2026-03-01T12:18:00')
        final_run1['statuses'] = [
            self._make_status('green', '2026-03-01T12:18:00'),
            self._make_status('green', '2026-03-01T12:15:00'),
            self._make_status('green', '2026-03-01T12:12:00'),
        ]
        final_run1['reported_status'] = red_status  # still reported red before this run
        final_run1['pending_status'] = 'green'
        final_run1['pending_streak'] = 2  # hysteresis threshold about to flip

        saved_run2, notify_called_run2 = self._run_check_status(
            final_run1, notify_results, detection_status='green'
        )
        assert notify_called_run2, \
            "Run 2 should fire notification (transition red -> green)"
        final_run2 = saved_run2[-1]
        notified = final_run2['last_notified_status']
        assert isinstance(notified, dict), "last_notified_status should be a per-channel dict"
        assert notified['rss'] == 'green', \
            "Run 2 should update rss entry to 'green'"


class TestAtomicCacheWrites:
    """Tests for atomic local cache writes via temp file + os.replace()."""

    def test_normal_write_produces_valid_json(self, tmp_path):
        """Write + read roundtrip produces valid JSON."""
        from lib.muni_lib import write_cache, read_cache

        cache_path = str(tmp_path / "cache" / "latest_status.json")
        data = {'status': 'green', 'cached_at': '2026-03-01T12:00:00'}

        with patch('lib.muni_lib.get_cache_path', return_value=cache_path):
            assert write_cache(data) is True
            result = read_cache()

        assert result == data

    def test_no_temp_file_left_after_success(self, tmp_path):
        """After a successful write, only the target file should remain."""
        from lib.muni_lib import write_cache

        cache_dir = tmp_path / "cache"
        cache_path = str(cache_dir / "latest_status.json")
        data = {'status': 'green'}

        with patch('lib.muni_lib.get_cache_path', return_value=cache_path):
            write_cache(data)

        files = list(cache_dir.iterdir())
        assert len(files) == 1
        assert files[0].name == "latest_status.json"

    def test_failed_write_preserves_original(self, tmp_path):
        """If json.dump raises mid-write, the original file should be intact."""
        from lib.muni_lib import write_cache, read_cache

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        cache_path = str(cache_dir / "latest_status.json")

        # Write initial data
        original_data = {'status': 'green', 'version': 1}
        with open(cache_path, 'w') as f:
            json.dump(original_data, f)

        # Attempt a write that fails mid-way
        bad_data = {'status': 'red', 'version': 2}
        with patch('lib.muni_lib.get_cache_path', return_value=cache_path), \
             patch('json.dump', side_effect=IOError("disk full")):
            result = write_cache(bad_data)

        assert result is False  # write_cache catches and returns False

        # Original file should be intact
        with open(cache_path, 'r') as f:
            preserved = json.load(f)
        assert preserved == original_data

    def test_temp_file_cleaned_up_on_failure(self, tmp_path):
        """No .cache_tmp_* files should remain after a failed write."""
        from lib.muni_lib import write_cache

        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        cache_path = str(cache_dir / "latest_status.json")

        with patch('lib.muni_lib.get_cache_path', return_value=cache_path), \
             patch('json.dump', side_effect=IOError("disk full")):
            write_cache({'status': 'red'})

        tmp_files = [f for f in cache_dir.iterdir() if f.name.startswith('.cache_tmp_')]
        assert tmp_files == [], f"Temp files left behind: {tmp_files}"

    def test_gcs_path_unchanged(self):
        """GCS writes should still go through gcs_upload_from_string directly."""
        from lib.muni_lib import write_cache

        with patch('lib.muni_lib.get_cache_path', return_value='gs://bucket/latest_status.json'), \
             patch('lib.gcs_utils.parse_gcs_path', return_value=('bucket', 'latest_status.json')), \
             patch('lib.gcs_utils.gcs_upload_from_string') as mock_upload:
            result = write_cache({'status': 'green'})

        assert result is True
        mock_upload.assert_called_once()


class TestImageDetectionSync:
    """Tests that cached image and detection data always stay in sync.

    Regression test for a bug where hysteresis held back the status string but
    the cached image was always updated to the latest download. This caused the
    dashboard to overlay old detection labels (train positions, station indicators)
    onto a newer image, making labels appear offset.

    The fix ensures reported_status.detection and reported_status.image_path are
    always updated to match the latest image, even when hysteresis holds back the
    status change.
    """

    def _make_status(self, status, timestamp='2026-03-01T12:00:00',
                     image_path='/tmp/test.jpg', trains=None):
        """Helper to build a status dict with configurable image_path and trains."""
        return {
            'status': status,
            'description': f'{status} description',
            'confidence': 0.99,
            'probabilities': {'green': 0.99, 'yellow': 0.005, 'red': 0.005},
            'detection': {
                'trains': trains or [{'id': 'TT', 'x': 500}],
                'delays_platforms': [],
                'delays_segments': [],
                'delays_bunching': [],
                'delay_summaries': [],
            },
            'image_path': image_path,
            'image_dimensions': {'width': 1860, 'height': 800},
            'timestamp': timestamp,
        }

    def _run_check_status(self, cache_before, detection_status='green',
                          download_filepath='/tmp/new_image.jpg',
                          detection_trains=None):
        """Run check_status and return (saved_caches, write_cached_image_calls)."""
        from api import check_status as cs_module

        saved_caches = []
        image_calls = []

        def fake_write_cache(data):
            # Deep copy to capture the exact state at write time
            saved_caches.append(json.loads(json.dumps(data)))
            return True

        def fake_write_cached_image(path):
            image_calls.append(path)
            return True

        download_result = {
            'success': True,
            'filepath': download_filepath,
            'width': 1860,
            'height': 800,
        }
        detection_result = {
            'status': detection_status,
            'description': f'{detection_status} description',
            'status_confidence': 0.99,
            'probabilities': {'green': 0.005, 'yellow': 0.005, 'red': 0.99},
            'detection': {
                'trains': detection_trains or [{'id': 'NW', 'x': 700}],
                'delays_platforms': [],
                'delays_segments': [],
                'delays_bunching': [],
                'delay_summaries': [],
            },
        }

        with patch.object(cs_module, 'download_muni_image', return_value=download_result), \
             patch.object(cs_module, 'detect_muni_status', return_value=detection_result), \
             patch.object(cs_module, 'read_cache', return_value=cache_before), \
             patch.object(cs_module, 'write_cache', side_effect=fake_write_cache), \
             patch.object(cs_module, 'write_cached_image', side_effect=fake_write_cached_image), \
             patch.object(cs_module, 'write_cached_badge', return_value=True), \
             patch.object(cs_module, 'notify_status_change', return_value={}), \
             patch.object(cs_module, 'log_status_check', return_value=1), \
             patch('lib.analytics.check_database_health', return_value={'exists': True, 'has_data': True, 'check_count': 1}), \
             patch.object(cs_module, 'archive_image', return_value=False), \
             patch.object(cs_module, 'should_archive_baseline', return_value=False):
            cs_module.check_status(should_write_cache=True)

        return saved_caches, image_calls

    def test_hysteresis_hold_syncs_detection_with_latest_image(self):
        """When hysteresis holds back a status change, detection data must
        still be updated to match the latest image.

        Scenario: reported=green, new detection=yellow, hysteresis holds green.
        The cached reported_status should keep status='green' but have the
        latest detection data (train positions from the new image).
        """
        old_trains = [{'id': 'TT', 'x': 500}]
        new_trains = [{'id': 'NW', 'x': 700}, {'id': 'TT', 'x': 520}]

        green_status = self._make_status(
            'green', '2026-03-01T12:00:00',
            image_path='/tmp/old_image.jpg', trains=old_trains,
        )
        cache = {
            'statuses': [
                self._make_status('green', '2026-03-01T12:00:00',
                                  image_path='/tmp/old_image.jpg', trains=old_trains),
            ],
            'reported_status': green_status,
            'best_status': green_status,
            'pending_status': None,
            'pending_streak': 0,
            'cached_at': '2026-03-01T12:00:00',
            'last_successful_check': '2026-03-01T12:00:00',
            'consecutive_failures': 0,
            'last_error': None,
            'last_notified_status': None,
        }

        saved, image_calls = self._run_check_status(
            cache,
            detection_status='yellow',
            download_filepath='/tmp/new_image.jpg',
            detection_trains=new_trains,
        )

        final = saved[-1]
        reported = final['reported_status']

        # Hysteresis should hold the status at green
        assert reported['status'] == 'green', \
            "Hysteresis should hold reported status at green"

        # But detection data must match the new image
        assert reported['image_path'] == '/tmp/new_image.jpg', \
            "reported_status.image_path must match the latest cached image"
        assert reported['detection']['trains'] == new_trains, \
            "reported_status.detection must have the latest train positions"

    def test_stable_status_uses_latest_detection(self):
        """When status hasn't changed, reported_status should use latest
        detection data (the common path via best_status)."""
        old_trains = [{'id': 'TT', 'x': 500}]
        new_trains = [{'id': 'TT', 'x': 510}]

        green_status = self._make_status(
            'green', '2026-03-01T12:00:00',
            image_path='/tmp/old_image.jpg', trains=old_trains,
        )
        cache = {
            'statuses': [
                self._make_status('green', '2026-03-01T12:00:00',
                                  image_path='/tmp/old_image.jpg', trains=old_trains),
                self._make_status('green', '2026-03-01T11:57:00',
                                  image_path='/tmp/older_image.jpg', trains=old_trains),
            ],
            'reported_status': green_status,
            'best_status': green_status,
            'pending_status': None,
            'pending_streak': 0,
            'cached_at': '2026-03-01T12:00:00',
            'last_successful_check': '2026-03-01T12:00:00',
            'consecutive_failures': 0,
            'last_error': None,
            'last_notified_status': None,
        }

        saved, image_calls = self._run_check_status(
            cache,
            detection_status='green',
            download_filepath='/tmp/new_image.jpg',
            detection_trains=new_trains,
        )

        final = saved[-1]
        reported = final['reported_status']

        assert reported['status'] == 'green'
        assert reported['image_path'] == '/tmp/new_image.jpg', \
            "Stable status should use latest image"
        assert reported['detection']['trains'] == new_trains, \
            "Stable status should use latest detection data"

    def test_image_and_reported_detection_stay_paired_across_runs(self):
        """Multi-run test: detection data in reported_status must always
        match the cached image, even across consecutive hysteresis holds.

        Run 1: green → yellow detected, hysteresis holds green
        Run 2: another yellow detected, hysteresis still holds green
        Each run must sync detection data with the latest image.
        """
        # Initial state: stable green
        green_status = self._make_status(
            'green', '2026-03-01T12:00:00',
            image_path='/tmp/image_0.jpg',
            trains=[{'id': 'TT', 'x': 500}],
        )
        cache = {
            'statuses': [
                green_status,
                self._make_status('green', '2026-03-01T11:57:00',
                                  image_path='/tmp/image_prev.jpg'),
            ],
            'reported_status': green_status,
            'best_status': green_status,
            'pending_status': None,
            'pending_streak': 0,
            'cached_at': '2026-03-01T12:00:00',
            'last_successful_check': '2026-03-01T12:00:00',
            'consecutive_failures': 0,
            'last_error': None,
            'last_notified_status': None,
        }

        # Run 1: detect yellow, hysteresis holds green
        run1_trains = [{'id': 'NW', 'x': 700}]
        saved_run1, _ = self._run_check_status(
            cache,
            detection_status='yellow',
            download_filepath='/tmp/image_1.jpg',
            detection_trains=run1_trains,
        )
        final_run1 = saved_run1[-1]
        reported_run1 = final_run1['reported_status']

        assert reported_run1['status'] == 'green', "Run 1: hysteresis holds green"
        assert reported_run1['image_path'] == '/tmp/image_1.jpg', \
            "Run 1: detection must match latest image"
        assert reported_run1['detection']['trains'] == run1_trains

        # Run 2: detect yellow again, hysteresis may still hold
        run2_trains = [{'id': 'NW', 'x': 720}]
        saved_run2, _ = self._run_check_status(
            final_run1,
            detection_status='yellow',
            download_filepath='/tmp/image_2.jpg',
            detection_trains=run2_trains,
        )
        final_run2 = saved_run2[-1]
        reported_run2 = final_run2['reported_status']

        # Detection data must match image_2, not image_1 or image_0
        assert reported_run2['image_path'] == '/tmp/image_2.jpg', \
            "Run 2: detection must match latest image, not stale"
        assert reported_run2['detection']['trains'] == run2_trains, \
            "Run 2: train positions must be from the latest detection"

    def test_cached_image_path_matches_reported_detection(self):
        """The image uploaded via write_cached_image must be the same one
        whose detection data is in reported_status."""
        old_trains = [{'id': 'TT', 'x': 500}]
        new_trains = [{'id': 'NW', 'x': 700}]

        green_status = self._make_status(
            'green', '2026-03-01T12:00:00',
            image_path='/tmp/old_image.jpg', trains=old_trains,
        )
        cache = {
            'statuses': [green_status],
            'reported_status': green_status,
            'best_status': green_status,
            'pending_status': None,
            'pending_streak': 0,
            'cached_at': '2026-03-01T12:00:00',
            'last_successful_check': '2026-03-01T12:00:00',
            'consecutive_failures': 0,
            'last_error': None,
            'last_notified_status': None,
        }

        saved, image_calls = self._run_check_status(
            cache,
            detection_status='yellow',
            download_filepath='/tmp/new_image.jpg',
            detection_trains=new_trains,
        )

        final = saved[-1]
        reported = final['reported_status']

        # The image that was cached must match what reported_status references
        assert len(image_calls) == 1
        assert image_calls[0] == reported['image_path'], \
            f"Cached image ({image_calls[0]}) must match " \
            f"reported_status.image_path ({reported['image_path']})"


class TestPerChannelTracking:
    """Tests for per-channel notification tracking in check_status."""

    def _make_status(self, status, timestamp='2026-03-01T12:00:00'):
        return {
            'status': status,
            'description': f'{status} description',
            'confidence': 0.99,
            'probabilities': {'green': 0.99, 'yellow': 0.005, 'red': 0.005},
            'detection': {'trains': [{'id': 'TT', 'x': 500}], 'delays_platforms': [],
                          'delays_segments': [], 'delays_bunching': [], 'delay_summaries': []},
            'image_path': '/tmp/test.jpg',
            'image_dimensions': {'width': 1860, 'height': 800},
            'timestamp': timestamp,
        }

    def _run_check_status(self, cache_before, notify_side_effect, detection_status='red'):
        """Run check_status and return (saved_caches, notify_calls).

        notify_side_effect is a callable that receives kwargs and returns results.
        notify_calls accumulates the kwargs from each invocation.
        """
        from api import check_status as cs_module

        saved_caches = []
        notify_calls = []

        def fake_write_cache(data):
            saved_caches.append(data.copy())
            return True

        def fake_notify(**kwargs):
            notify_calls.append(kwargs)
            return notify_side_effect(kwargs)

        download_result = {
            'success': True,
            'filepath': '/tmp/test.jpg',
            'width': 1860,
            'height': 800,
        }
        detection_result = {
            'status': detection_status,
            'description': f'{detection_status} description',
            'status_confidence': 0.99,
            'probabilities': {'green': 0.005, 'yellow': 0.005, 'red': 0.99},
            'detection': {'trains': [], 'delays_platforms': [],
                          'delays_segments': [], 'delays_bunching': [], 'delay_summaries': []},
        }

        with patch.object(cs_module, 'download_muni_image', return_value=download_result), \
             patch.object(cs_module, 'detect_muni_status', return_value=detection_result), \
             patch.object(cs_module, 'read_cache', return_value=cache_before), \
             patch.object(cs_module, 'write_cache', side_effect=fake_write_cache), \
             patch.object(cs_module, 'write_cached_image', return_value=True), \
             patch.object(cs_module, 'write_cached_badge', return_value=True), \
             patch.object(cs_module, 'notify_status_change', side_effect=fake_notify), \
             patch.object(cs_module, 'log_status_check', return_value=1), \
             patch('lib.analytics.check_database_health', return_value={'exists': True, 'has_data': True, 'check_count': 1}), \
             patch.object(cs_module, 'archive_image', return_value=False), \
             patch.object(cs_module, 'should_archive_baseline', return_value=False):
            cs_module.check_status(should_write_cache=True)

        return saved_caches, notify_calls

    def _make_cache(self, reported='red', last_notified=None):
        """Build a cache with hysteresis already transitioned to `reported`."""
        status = self._make_status(reported, '2026-03-01T12:06:00')
        return {
            'statuses': [
                self._make_status(reported, '2026-03-01T12:06:00'),
                self._make_status(reported, '2026-03-01T12:03:00'),
                self._make_status(reported, '2026-03-01T12:00:00'),
            ],
            'reported_status': status,
            'best_status': status,
            'pending_status': None,
            'pending_streak': 0,
            'cached_at': '2026-03-01T12:06:00',
            'last_successful_check': '2026-03-01T12:06:00',
            'consecutive_failures': 0,
            'last_error': None,
            'last_notified_status': last_notified,
        }

    def test_all_channels_succeed_all_updated(self):
        """When all channels succeed, all dict entries should be set to current status."""
        cache = self._make_cache(reported='red', last_notified={'rss': 'green', 'bluesky': 'green', 'mastodon': 'green', 'webhooks': 'green'})

        def fake_notify(kwargs):
            return {
                'rss': {'success': True, 'skipped': False},
                'bluesky': {'success': True, 'skipped': False},
                'mastodon': {'success': True, 'skipped': False},
                'webhooks': {'success': True, 'skipped': False},
            }

        saved, calls = self._run_check_status(cache, fake_notify)
        notified = saved[-1]['last_notified_status']
        assert notified == {'rss': 'red', 'bluesky': 'red', 'mastodon': 'red', 'webhooks': 'red'}

    def test_one_channel_fails_others_updated(self):
        """Failed channel stays at old value, others updated."""
        cache = self._make_cache(reported='red', last_notified={'rss': 'green', 'bluesky': 'green', 'mastodon': 'green', 'webhooks': 'green'})

        def fake_notify(kwargs):
            return {
                'rss': {'success': True, 'skipped': False},
                'bluesky': {'success': False, 'skipped': False, 'error': 'HTTP 500'},
                'mastodon': {'success': True, 'skipped': False},
                'webhooks': {'success': True, 'skipped': False},
            }

        saved, calls = self._run_check_status(cache, fake_notify)
        notified = saved[-1]['last_notified_status']
        assert notified['rss'] == 'red'
        assert notified['mastodon'] == 'red'
        assert notified['webhooks'] == 'red'
        assert notified['bluesky'] == 'green', "Failed channel should keep old value"

    def test_failed_channel_retries_next_cycle(self):
        """Run 1: mastodon fails; Run 2: only mastodon dispatched, succeeds."""
        # Run 1: mastodon fails
        cache = self._make_cache(reported='red', last_notified={'rss': 'green', 'bluesky': 'green', 'mastodon': 'green', 'webhooks': 'green'})

        def fake_notify_run1(kwargs):
            return {
                'rss': {'success': True, 'skipped': False},
                'bluesky': {'success': True, 'skipped': False},
                'mastodon': {'success': False, 'skipped': False, 'error': 'Timeout'},
                'webhooks': {'success': True, 'skipped': False},
            }

        saved_run1, calls_run1 = self._run_check_status(cache, fake_notify_run1)
        final_run1 = saved_run1[-1]
        assert final_run1['last_notified_status']['mastodon'] == 'green'  # still old

        # Run 2: only mastodon should be dispatched
        def fake_notify_run2(kwargs):
            # Should only be called with channels={'mastodon'}
            return {
                'mastodon': {'success': True, 'skipped': False},
            }

        saved_run2, calls_run2 = self._run_check_status(final_run1, fake_notify_run2)
        assert len(calls_run2) == 1, "Run 2 should fire notification for stale channels"
        assert calls_run2[0]['channels'] is not None, "Should pass specific channels, not None"
        assert 'mastodon' in calls_run2[0]['channels']
        assert saved_run2[-1]['last_notified_status']['mastodon'] == 'red'

    def test_backward_compat_string_migrated_to_dict(self):
        """Old string format should be migrated to per-channel dict."""
        cache = self._make_cache(reported='red', last_notified='green')  # string format

        def fake_notify(kwargs):
            return {
                'rss': {'success': True, 'skipped': False},
                'bluesky': {'success': True, 'skipped': False},
                'mastodon': {'success': True, 'skipped': False},
                'webhooks': {'success': True, 'skipped': False},
            }

        saved, calls = self._run_check_status(cache, fake_notify)
        notified = saved[-1]['last_notified_status']
        assert isinstance(notified, dict), "String should be migrated to dict"
        assert all(v == 'red' for v in notified.values()), "All channels should be updated"

    def test_skipped_channels_not_tracked(self):
        """Skipped channels don't get entries added to the dict."""
        # rss is tracked but stale → recovery fires → skipped channels in results should not be added
        cache = self._make_cache(reported='red', last_notified={'rss': 'green'})

        def fake_notify(kwargs):
            return {
                'rss': {'success': True, 'skipped': False},
                'bluesky': {'success': False, 'skipped': True, 'error': 'Not configured'},
                'mastodon': {'success': False, 'skipped': True, 'error': 'Not configured'},
                'webhooks': {'success': False, 'skipped': True, 'error': 'Not configured'},
            }

        saved, calls = self._run_check_status(cache, fake_notify)
        notified = saved[-1]['last_notified_status']
        assert 'rss' in notified
        assert notified['rss'] == 'red'
        assert 'bluesky' not in notified, "Skipped channels should not get entries"

    def test_multi_run_stable_no_notify(self):
        """When all channels match current status, no dispatch should occur."""
        cache = self._make_cache(
            reported='red',
            last_notified={'rss': 'red', 'bluesky': 'red', 'mastodon': 'red', 'webhooks': 'red'}
        )

        def fake_notify(kwargs):
            raise AssertionError("Should not be called when all channels are up to date")

        saved, calls = self._run_check_status(cache, fake_notify)
        assert len(calls) == 0, "No notification should fire when all channels match"

    def test_new_transition_dispatches_all_channels(self):
        """A hysteresis transition should pass channels=None (dispatch to all)."""
        # Set up: reported is red, but hysteresis is about to flip to green
        red_status = self._make_status('red', '2026-03-01T12:06:00')
        cache = {
            'statuses': [
                self._make_status('green', '2026-03-01T12:18:00'),
                self._make_status('green', '2026-03-01T12:15:00'),
                self._make_status('green', '2026-03-01T12:12:00'),
            ],
            'reported_status': red_status,
            'best_status': red_status,
            'pending_status': 'green',
            'pending_streak': 2,
            'cached_at': '2026-03-01T12:18:00',
            'last_successful_check': '2026-03-01T12:18:00',
            'consecutive_failures': 0,
            'last_error': None,
            'last_notified_status': {'rss': 'red', 'bluesky': 'red', 'mastodon': 'red', 'webhooks': 'red'},
        }

        def fake_notify(kwargs):
            return {
                'rss': {'success': True, 'skipped': False},
                'bluesky': {'success': True, 'skipped': False},
                'mastodon': {'success': True, 'skipped': False},
                'webhooks': {'success': True, 'skipped': False},
            }

        saved, calls = self._run_check_status(cache, fake_notify, detection_status='green')
        assert len(calls) == 1
        assert calls[0]['channels'] is None, \
            "Hysteresis transition should pass channels=None to dispatch to all"


class TestStatusActivityTracking:
    """Tests for reported_status_since, which records when the reported status last changed."""

    def _make_status(self, status, timestamp):
        return {
            'status': status,
            'description': f'{status} description',
            'confidence': 0.99,
            'probabilities': {'green': 0.005, 'yellow': 0.005, 'red': 0.99},
            'detection': {'trains': [], 'delays_platforms': [],
                          'delays_segments': [], 'delays_bunching': [], 'delay_summaries': []},
            'image_path': '/tmp/old.jpg',
            'image_dimensions': {'width': 1860, 'height': 800},
            'timestamp': timestamp,
        }

    def _make_stable_red_cache(self, reported_status_since=None):
        red_status = self._make_status('red', '2026-03-01T12:00:00')
        cache = {
            'statuses': [red_status, red_status, red_status],
            'reported_status': red_status,
            'best_status': red_status,
            'pending_status': None,
            'pending_streak': 0,
            'cached_at': '2026-03-01T12:00:00',
            'last_notified_status': {'rss': 'red'},
        }
        if reported_status_since is not None:
            cache['reported_status_since'] = reported_status_since
        return cache

    def _run_check_status(self, cache_before, status_changed=None):
        """Run check_status on a red detection and return the last saved cache.

        status_changed: if not None, force the hysteresis result's status_changed flag.
        """
        from api import check_status as cs_module
        from lib.detection import apply_status_hysteresis

        saved_caches = []

        def fake_write_cache(data):
            saved_caches.append(data.copy())
            return True

        def hysteresis(**kwargs):
            result = apply_status_hysteresis(**kwargs)
            if status_changed is not None:
                result['status_changed'] = status_changed
            return result

        download_result = {'success': True, 'filepath': '/tmp/test.jpg', 'width': 1860, 'height': 800}
        detection_result = {
            'status': 'red',
            'description': 'red description',
            'status_confidence': 0.99,
            'probabilities': {'green': 0.005, 'yellow': 0.005, 'red': 0.99},
            'detection': {'trains': [], 'delays_platforms': [],
                          'delays_segments': [], 'delays_bunching': [], 'delay_summaries': []},
        }
        notify_results = {'rss': {'success': True, 'skipped': False}}

        with patch.object(cs_module, 'download_muni_image', return_value=download_result), \
             patch.object(cs_module, 'detect_muni_status', return_value=detection_result), \
             patch.object(cs_module, 'apply_status_hysteresis', side_effect=hysteresis), \
             patch.object(cs_module, 'read_cache', return_value=cache_before), \
             patch.object(cs_module, 'write_cache', side_effect=fake_write_cache), \
             patch.object(cs_module, 'write_cached_image', return_value=True), \
             patch.object(cs_module, 'write_cached_badge', return_value=True), \
             patch.object(cs_module, 'notify_status_change', return_value=notify_results), \
             patch.object(cs_module, 'log_status_check', return_value=1), \
             patch('lib.analytics.check_database_health', return_value={'exists': True, 'has_data': True, 'check_count': 1}), \
             patch.object(cs_module, 'archive_image', return_value=False), \
             patch.object(cs_module, 'should_archive_baseline', return_value=False):
            cs_module.check_status(should_write_cache=True)

        return saved_caches[-1]

    def _seconds_ago(self, iso_timestamp):
        from datetime import datetime
        return (datetime.now() - datetime.fromisoformat(iso_timestamp)).total_seconds()

    def test_missing_field_is_initialized_to_now(self):
        cache_after = self._run_check_status(self._make_stable_red_cache())

        assert self._seconds_ago(cache_after['reported_status_since']) < 60

    def test_unchanged_status_keeps_previous_time(self):
        since = '2026-03-01T01:00:00'
        cache_after = self._run_check_status(self._make_stable_red_cache(since))

        assert cache_after['reported_status_since'] == since

    def test_status_change_resets_time(self):
        cache_after = self._run_check_status(
            self._make_stable_red_cache('2026-03-01T01:00:00'), status_changed=True)

        assert self._seconds_ago(cache_after['reported_status_since']) < 60

    def test_warning_logged_when_unchanged_too_long(self, capsys):
        from datetime import datetime, timedelta
        from lib.config import STATUS_UNCHANGED_MAX_AGE
        since = (datetime.now() - timedelta(seconds=STATUS_UNCHANGED_MAX_AGE + 60)).isoformat()

        self._run_check_status(self._make_stable_red_cache(since))

        assert 'WARNING: Reported status has been red' in capsys.readouterr().out

    def test_no_warning_after_recent_change(self, capsys):
        from datetime import datetime, timedelta
        since = (datetime.now() - timedelta(hours=2)).isoformat()

        self._run_check_status(self._make_stable_red_cache(since))

        assert 'WARNING: Reported status' not in capsys.readouterr().out
