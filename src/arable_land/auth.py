"""Earth Engine and Cloud Storage access with one service-account key (used by path, never copied)."""
from __future__ import annotations

import functools
import logging

from .config import require, resolve_path

log = logging.getLogger(__name__)
SCOPES = ("https://www.googleapis.com/auth/earthengine", "https://www.googleapis.com/auth/cloud-platform")


@functools.lru_cache(maxsize=4)
def _credentials(key_path: str):
    from google.oauth2 import service_account

    return service_account.Credentials.from_service_account_file(key_path).with_scopes(list(SCOPES))


def credentials(cfg: dict):
    """Service-account credentials from ``auth.key_file``."""
    return _credentials(str(resolve_path(cfg, require(cfg, "auth", "key_file"))))


def init_ee(cfg: dict, high_volume: bool) -> None:
    """Initialise Earth Engine. ``high_volume`` = the endpoint for many parallel computePixels / getInfo calls.

    The HTTP connection pool is enlarged to ``auth.http_pool_size`` so parallel requests do not queue
    for a connection (the default pool keeps 10).
    """
    import ee
    import requests.adapters

    kwargs = {"credentials": credentials(cfg), "project": require(cfg, "auth", "project")}
    if high_volume:
        kwargs["opt_url"] = require(cfg, "auth", "high_volume_url")
    ee.Initialize(**kwargs)
    pool = int(cfg["auth"]["http_pool_size"])
    ee.data._requests_session.mount(           # noqa: SLF001 - the session Earth Engine sends every request with
        "https://", requests.adapters.HTTPAdapter(pool_connections=pool, pool_maxsize=pool))
    if cfg["auth"].get("workload_tag"):
        ee.data.setDefaultWorkloadTag(cfg["auth"]["workload_tag"])
    log.info("Earth Engine ready (high volume endpoint: %s)", high_volume)


def gcs_bucket(cfg: dict):
    """The configured Cloud Storage bucket (``acquisition.gcs.bucket``)."""
    from google.cloud import storage

    client = storage.Client(credentials=credentials(cfg), project=require(cfg, "auth", "project"))
    return client.bucket(require(cfg, "acquisition", "gcs", "bucket"))
