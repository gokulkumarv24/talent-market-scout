"""Adzuna jobs API client.

Robustness:
* retries 429 / 5xx / timeouts / connection errors with exponential backoff
  (honours `Retry-After`), then raises a typed `JobsAPIError`, never a raw stack trace;
* 4xx auth/validation errors are not retried (they will not fix themselves);
* malformed records are skipped rather than failing the whole page.
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Literal, Optional, Protocol

import httpx

from .config import Settings
from .normalize import clean_url
from .schemas import Posting

log = logging.getLogger(__name__)

ErrorKind = Literal["rate_limit", "timeout", "auth", "bad_request", "server", "network", "config"]


class JobsAPIError(Exception):
    def __init__(self, kind: ErrorKind, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.kind}: {self.message}"


@dataclass
class SearchResult:
    total_available: int
    postings: list[Posting] = field(default_factory=list)
    skipped_malformed: int = 0


class JobsClient(Protocol):
    def search(
        self,
        *,
        what: str,
        where: str,
        country: str,
        page: int = 1,
        max_days_old: int = 30,
        title_only: bool = True,
        distance_km: Optional[int] = None,
    ) -> SearchResult: ...


def _to_float(value) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        f = float(value)
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def parse_adzuna_result(raw: dict, *, country: str, query: str) -> Posting:
    """Map one Adzuna result to a `Posting`. Raises on records without id/title."""
    if not raw.get("id") or not raw.get("title"):
        raise ValueError("record without id or title")
    company = (raw.get("company") or {}).get("display_name") or "Unknown"
    location = raw.get("location") or {}
    predicted = str(raw.get("salary_is_predicted", "0")).strip() in {"1", "true", "True"}
    return Posting(
        id=str(raw["id"]),
        title=str(raw["title"]).strip(),
        company=str(company).strip(),
        location=str(location.get("display_name") or ""),
        area=[str(a) for a in (location.get("area") or [])],
        description=str(raw.get("description") or "")[:2000],
        created=raw.get("created"),
        salary_min=_to_float(raw.get("salary_min")),
        salary_max=_to_float(raw.get("salary_max")),
        salary_is_predicted=predicted,
        contract_time=raw.get("contract_time"),
        contract_type=raw.get("contract_type"),
        category=(raw.get("category") or {}).get("label"),
        url=clean_url(raw.get("redirect_url")),
        country=country,
        query=query,
    )


class AdzunaClient:
    def __init__(
        self,
        settings: Settings,
        *,
        http: Optional[httpx.Client] = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.settings = settings
        self._http = http or httpx.Client(timeout=settings.api_timeout_s)
        self._sleep = sleep

    def search(
        self,
        *,
        what: str,
        where: str,
        country: str,
        page: int = 1,
        max_days_old: int = 30,
        title_only: bool = True,
        distance_km: Optional[int] = None,
    ) -> SearchResult:
        if not self.settings.has_jobs_key:
            raise JobsAPIError("config", "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set")
        params: dict = {
            "app_id": self.settings.adzuna_app_id,
            "app_key": self.settings.adzuna_app_key,
            "results_per_page": self.settings.results_per_page,
            "max_days_old": max(1, min(int(max_days_old), 365)),
            "sort_by": "date",
        }
        # title_only restricts keyword matching to the job title, which removes
        # most noise (e.g. "engineer" mentioned in a sales ad's description).
        params["title_only" if title_only else "what"] = what
        if where:
            params["where"] = where
            if distance_km:
                params["distance"] = int(distance_km)
        url = f"{self.settings.adzuna_base_url}/{country.lower()}/search/{max(1, int(page))}"
        data = self._get_with_retries(url, params)

        postings: list[Posting] = []
        skipped = 0
        for raw in data.get("results") or []:
            try:
                postings.append(parse_adzuna_result(raw, country=country, query=f"{what} @ {where or country}"))
            except Exception:  # malformed record: skip, count it
                skipped += 1
        total = data.get("count")
        return SearchResult(
            total_available=int(total) if isinstance(total, (int, float)) else len(postings),
            postings=postings,
            skipped_malformed=skipped,
        )

    def _get_with_retries(self, url: str, params: dict) -> dict:
        attempts = max(1, self.settings.api_max_attempts)
        last_error: JobsAPIError | None = None
        for attempt in range(1, attempts + 1):
            retry_after: Optional[float] = None
            try:
                resp = self._http.get(url, params=params, headers={"Accept": "application/json"})
            except httpx.TimeoutException as exc:
                last_error = JobsAPIError("timeout", f"request timed out ({exc.__class__.__name__})")
            except httpx.HTTPError as exc:
                last_error = JobsAPIError("network", f"network error ({exc.__class__.__name__})")
            else:
                if resp.status_code == 200:
                    try:
                        return resp.json()
                    except ValueError:
                        last_error = JobsAPIError("server", "response was not valid JSON")
                elif resp.status_code == 429:
                    last_error = JobsAPIError("rate_limit", "rate limit hit (HTTP 429)")
                    retry_after = _retry_after_seconds(resp)
                elif resp.status_code in (401, 403):
                    raise JobsAPIError("auth", f"credentials rejected (HTTP {resp.status_code})")
                elif 400 <= resp.status_code < 500:
                    raise JobsAPIError("bad_request", f"HTTP {resp.status_code}: {resp.text[:200]}")
                else:
                    last_error = JobsAPIError("server", f"HTTP {resp.status_code}")
            if attempt < attempts:
                delay = retry_after or min(30.0, (2 ** (attempt - 1)) + random.uniform(0, 0.5))
                log.warning("Adzuna %s, retrying in %.1fs (attempt %d/%d)", last_error, delay, attempt, attempts)
                self._sleep(delay)
        assert last_error is not None
        raise last_error


def _retry_after_seconds(resp: httpx.Response) -> Optional[float]:
    value = resp.headers.get("Retry-After")
    try:
        return min(60.0, float(value)) if value else None
    except ValueError:
        return None
