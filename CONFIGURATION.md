# Configuration Reference

This document records the actual configuration values used for this deployment.

## Google Cloud Platform

### Project Configuration
- **Project ID**: `munimetro`
- **Project Number**: `438243686292`
- **Region**: `us-west1` (Oregon - closest to San Francisco)
- **Billing Account**: Configured

### Google Cloud Storage

#### Cache Bucket (Production)
- **Bucket Name**: `munimetro-cache`
- **Region**: `us-west1`
- **Storage Class**: Standard
- **Purpose**: API response cache for Cloud Run deployment
- **Access**: Private (service account only)
- **Versioning**: Enabled (for analytics.db recovery)
- **Lifecycle Policy**:
  - `latest_image.jpg`, `latest_status.json`: Keep only current version
  - `analytics/*`: Keep 10 most recent versions

#### Image Archive Bucket
- **Bucket Name**: `munimetro-image-archive`
- **Region**: `us-west1`
- **Storage Class**: Standard
- **Purpose**: Archived snapshot images for debugging and auditing
- **Access**: Private (service account only)
- **Lifecycle Policy**: 30-day auto-delete
- **Path Structure**: `YYYY/MM/DD/muni_snapshot_YYYYMMDD_HHMMSS_<reason>.jpg`
- **Archive Reasons**:
  - `transition` — reported status changed (after hysteresis)
  - `override` — hysteresis overrode raw detection status
  - `baseline` — periodic green-status snapshot (once per hour)
- **Environment Variable**: `GCS_ARCHIVE_BUCKET` (checker job only)

##### Downloading Archived Images

When investigating false positives, missed detections, or other detection issues,
use `scripts/download-archive-images.py` to pull archived snapshots locally:

```bash
# Download today's archived images
python scripts/download-archive-images.py

# Download images from a specific date
python scripts/download-archive-images.py --date 2026-02-21

# Download a date range
python scripts/download-archive-images.py --from 2026-02-01 --to 2026-02-07

# Only status transitions (most useful for investigating false positives)
python scripts/download-archive-images.py --date 2026-02-21 --reason transition

# Only hysteresis overrides (raw detection disagreed with reported status)
python scripts/download-archive-images.py --date 2026-02-21 --reason override

# List what's available without downloading
python scripts/download-archive-images.py --date 2026-02-21 --list

# Download to a custom directory
python scripts/download-archive-images.py --date 2026-02-21 --output-dir ./investigation
```

Images download to `artifacts/runtime/archive/` by default. Each filename encodes
the timestamp and reason, e.g. `muni_snapshot_20260221_083000_transition.jpg`.

##### Reviewing Archived Images

For a quicker workflow, `scripts/review-archive.py` downloads images, runs
detection on each, and opens a visual HTML report in your browser:

```bash
# Review today's archives
python scripts/review-archive.py

# Review a specific date
python scripts/review-archive.py --date 2026-02-21

# Review only transitions for a date range
python scripts/review-archive.py --from 2026-02-01 --to 2026-02-07 --reason transition

# Re-run detection on already-downloaded images (no GCS fetch)
python scripts/review-archive.py --skip-download

# Generate the report without opening it
python scripts/review-archive.py --date 2026-02-21 --no-open
```

The report is a self-contained HTML file at `artifacts/runtime/archive_review.html`.
Each image is shown alongside its detected status, train count, and delay details.
Click any image to expand it to full width.

For single-image investigation, you can also download and analyze manually:

```bash
python scripts/download-archive-images.py --date 2026-02-21 --reason transition
python lib/detection.py artifacts/runtime/archive/muni_snapshot_20260221_083000_transition.jpg
```

**Requirements**: Requires `gcloud auth login` with access to the archive bucket.

#### Reference Data and Models Bucket
- **Bucket Name**: `munimetro-annex`
- **Region**: `us-west1`
- **Storage Class**: Standard
- **Purpose**: Reference data and model storage (synced via GCS rsync scripts)
- **Size**: ~1.1GB
- **Access**: Private (collaborators with GCS access)

### Cloud Run Services

#### API Service
- **Service Name**: `munimetro-api`
- **Type**: Cloud Run Service (long-running HTTP server)
- **Region**: `us-west1`
- **URL**: `https://munimetro-api-438243686292.us-west1.run.app`
- **Custom Domain**: `https://munimet.ro`
- **Memory**: 512Mi
- **CPU**: 1
- **Concurrency**: 80
- **Min Instances**: 0
- **Max Instances**: 10
- **Access**: Public (unauthenticated)
- **Port**: 8000

#### Checker Job
- **Job Name**: `munimetro-checker`
- **Type**: Cloud Run Job (batch execution)
- **Region**: `us-west1`
- **Memory**: 512Mi
- **CPU**: 1
- **Task Timeout**: 300s
- **Max Retries**: 3
- **Access**: Restricted (Cloud Scheduler only)

### Cloud Scheduler

- **Job Name**: `munimetro-status-check`
- **Location**: `us-west1`
- **Schedule**: `*/10 * * * *` (every 10 minutes)
- **Target**: `munimetro-checker` Cloud Run Job
- **Authentication**: OAuth (service account)
- **Retry Policy**: 3 attempts, exponential backoff (5s-3600s)

The API's cache staleness thresholds in `lib/config.py` are derived from
`CLOUD_CHECK_INTERVAL`, which must match this schedule:

| Constant | Value | Meaning |
|---|---|---|
| `CLOUD_CHECK_INTERVAL` | 600s | Seconds between scheduled checks |
| `CHECKER_RUN_ALLOWANCE` | 300s | Headroom for one checker execution to finish |
| `CACHE_MAX_AGE` / `STALENESS_FRESH` | 900s | Older than this means a scheduled check was missed; `/health` reports `degraded` |
| `STALENESS_AGING` | 1500s | Frontend shows "Status data is N minutes old" between `FRESH` and this |
| `STALENESS_STALE` / `STALENESS_EXPIRED` | 3600s | Beyond this the frontend shows the error state |

### Service Account

- **Name**: `munimetro-api`
- **Email**: `munimetro-api@munimetro.iam.gserviceaccount.com`
- **Roles**:
  - Storage Object Admin on `gs://munimetro-cache`
  - Cloud Run Invoker on `munimetro-checker` job
  - Secret Manager Secret Accessor (for social media credentials)

### Secret Manager

Credentials for social media notifications are stored in Secret Manager:

| Secret | Description |
|--------|-------------|
| `BLUESKY_HANDLE` | Bluesky account handle (e.g., `munimetro.bsky.social`) |
| `BLUESKY_APP_PASSWORD` | Bluesky app password |
| `MASTODON_INSTANCE` | Mastodon instance URL (e.g., `https://mastodon.social`) |
| `MASTODON_ACCESS_TOKEN` | Mastodon access token |

## Social Media Accounts

- **Bluesky**: [@munimetro.bsky.social](https://bsky.app/profile/munimetro.bsky.social)
- **Mastodon**: [@MuniMetro@mastodon.social](https://mastodon.social/@MuniMetro)
- **RSS Feed**: `https://munimet.ro/rss.xml`

Status updates are posted automatically when the system status changes.

## GCS Sync Configuration

### Sync Scripts

Reference data is synced with Google Cloud Storage using `gsutil rsync`:

- **Bucket**: `gs://munimetro-annex`
- **Scripts**:
  - `scripts/sync-reference-data.sh` / `scripts/sync-reference-data.ps1` - Sync training data (~270MB)
  - `scripts/sync-artifacts.sh` / `scripts/sync-artifacts.ps1` - Sync all artifacts (~270MB)
- **Authentication**: Google Cloud SDK (`gcloud auth login`)
- **Protocol**: HTTPS via gsutil

### Repository

- **GitHub URL**: `https://github.com/MrEricSir/munimet.ro.git`
- **SSH URL**: `git@github.com:MrEricSir/munimet.ro.git`
- **Branch**: `main`

## Domain Configuration

- **Primary Domain**: `munimet.ro`
- **DNS Provider**: (Configure via domain registrar)
- **SSL/TLS**: Managed by Google Cloud Load Balancer
- **HTTP→HTTPS**: Automatic redirect

## Local Development

### Ports

- **API Server**: 8000
- **Cache Writer**: Background process (no port)

### Directories

- **Runtime Cache**: `artifacts/runtime/cache/`
- **Downloads**: `artifacts/runtime/downloads/`
- **Logs**: `artifacts/runtime/*.log`

### Virtual Environment

- **All components**: `.venv/`

## File Locations

### Reference Data (GCS synced)

- **Images Directory**: `artifacts/reference_data/images/`
- **Count**: 2,666 labeled images
- **Size**: ~270MB
- **Labels File**: `artifacts/reference_data/labels.json` (570KB)
- **Sync**: Use `scripts/sync-reference-data.sh download` to download from GCS

## Environment Variables

### Cloud Run (Production)

```bash
CLOUD_RUN=true
GCS_BUCKET=munimetro-cache
GCS_ARCHIVE_BUCKET=munimetro-image-archive  # Checker job only
ENABLE_FALLBACK=false  # Don't download+predict on API, read cache only
PORT=8000
```

### Local Development

```bash
# No environment variables needed for default configuration
# Optional overrides:
# CLOUD_RUN=false (default)
# ENABLE_FALLBACK=true (default)
```

## Cost Estimates

### Current Monthly Costs

Measured from production logs (2026-11): checker executions average ~63s
wall-clock each (~45s of OCR-based detection, ~18s of container cold-start
overhead, since each Cloud Run Job execution starts a fresh container). Duration
scales with how many trains are visible in the snapshot. At the current
`*/10 * * * *` schedule (4,320 executions/month):

- **Cloud Run Service (API)**: ~$0 (within free tier at current traffic)
- **Cloud Run Jobs (Checker)**: ~$6.90 (4,320 executions/month @ ~63s each)
- **Cloud Run Jobs (Reports)**: ~$0.65 (1,440 executions/month @ ~18s each)
- **Cloud Storage (Cache + Archive)**: ~$0.04 (~1.4GB, 30-day lifecycle)
- **Cloud Storage (Reference Data)**: ~$0 (1.1GB, within 5GB free tier)
- **Cloud Scheduler**: $0.20 (2 jobs)
- **Cloud Monitoring**: $0 (within free tier limits)
- **Total**: ~$7.80/month

Before the 2026-11 schedule change (checker ran every 3 minutes, 14,400
executions/month), this totaled roughly **$23-24/month**, almost entirely from
the checker job -- the original ~10s-per-execution assumption this estimate used
to be based on was off by ~6x versus measured reality.

### Scaling Projections

At 100K API requests/day:
- **Cloud Run Service**: ~$2-3/month
- **Other services**: Unchanged
- **Total**: ~$2-3/month

## Image Source

- **URL**: `https://sasfmunicentral.blob.core.windows.net/blob-sfmunicentral/Mimic1_A7SE582P.jpg` (the location `SMCViewer.js` on the source webpage loads from)
- **Update Frequency**: Real-time (SFMTA internal status board)
- **Dimensions**: 1860 × 800 pixels
- **Format**: JPEG
- **Size**: ~200KB per image
- **Freshness check**: `IMAGE_MAX_AGE` (300s) in `lib/config.py`. A download whose
  `Last-Modified` header is older than this (relative to the server's `Date` header)
  fails as `Stale image`, like any other download failure. This catches a source URL
  that keeps serving a frozen snapshot after the live image moves elsewhere; once the
  cache ages past `CACHE_MAX_AGE`, `/health` reports `degraded`.
- **Automatic URL discovery**: when a download from `IMAGE_URL` fails for any reason
  (including a stale image), `download_muni_image()` fetches `WEBPAGE_URL` and the
  scripts it loads (currently `SMCViewer.js`), finds the absolute `Mimic1_*.jpg` URL in
  them, and downloads from that instead. The checker then logs
  `WARNING: IMAGE_URL in lib/config.py is outdated`; update `IMAGE_URL` to the URL it
  names, since discovery adds extra requests to every check until then.
- **Status activity check**: `STATUS_UNCHANGED_MAX_AGE` (36 hours) in `lib/config.py`.
  The checker records when the reported status last changed (`reported_status_since`
  in the cache). If it stays unchanged longer than this, the checker logs a warning
  and the `status_activity` component of `/health` reports `degraded`. This catches bad
  input data that still downloads and analyzes successfully.

## Detection Configuration

The system uses OpenCV-based computer vision for deterministic status detection.

### Detection Logic

**Location**: `lib/detection.py`

The system status is determined by:

1. **Red (Not Operating)**:
   - Fewer than 2 trains with valid route suffixes detected
   - Indicates overnight/maintenance mode

2. **Yellow (Delays)**:
   - 2+ platforms in hold mode (yellow color), OR
   - Any track sections disabled (red color), OR
   - Train bunching detected (4+ trains clustered together)

3. **Green (Normal)**:
   - 2+ trains with valid routes operating
   - No significant delays detected

### Detection Parameters

**HSV Color Ranges** (`lib/station_detector.py`):
- Platform blue (normal): H=95-115, S=100-255, V=100-255
- Platform yellow (hold): H=20-35, S=150-255, V=150-255
- Track cyan (normal): H=80-100, S=100-255, V=100-255
- Track red (disabled): H=0-10 or 170-180, S=100-255, V=100-255

**Train Bunching** (`lib/detection.py`):
- Threshold: 4+ trains in cluster
- Cluster distance: 70 pixels
- Excluded stations: CT, EM (turnaround points)

### Testing Detection

```bash
# Run detection on a single image
python lib/detection.py tests/images/muni_snapshot_20251207_092107.jpg

# Run all detection tests
pytest tests/test_system_status.py -v

# Interactive detection viewer
python scripts/detection_viewer.py
```

## Notes

- All timestamps use UTC
- Cloud Run uses Pacific time for scheduler display
- Reference data and models synced with GCS using `gsutil rsync`
- Docker images are multi-stage builds (smaller production images)
