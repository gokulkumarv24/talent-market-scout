"""The jobs API exposed as a LangChain tool.

`response_format="content_and_artifact"` splits what the model sees from what
the graph keeps:
* content (to the model): a compact JSON summary (counts, sample titles, errors),
  enough to decide the next call (another page, another title variant, stop);
* artifact (to the graph): the full parsed `Posting` objects, merged into state.

This keeps hundreds of postings out of the tool-calling conversation.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from .jobs_api import JobsAPIError, JobsClient
from .schemas import ADZUNA_COUNTRIES

MAX_PAGE = 8


class SearchJobsInput(BaseModel):
    what: str = Field(description="Job title keywords, e.g. 'data analyst'. One title variant per call.")
    where: str = Field("", description="City or region, e.g. 'Bangalore'. Empty string searches the whole country.")
    country: str = Field(description="Adzuna country code, e.g. 'in', 'us', 'gb'.")
    page: int = Field(1, description="Results page (50 postings per page), 1 to 8.")
    max_days_old: int = Field(30, description="Only postings created in the last N days.")
    search_in: Literal["title", "anywhere"] = Field(
        "title", description="'title' matches keywords in the job title only (precise); 'anywhere' also matches descriptions."
    )


def make_search_jobs_tool(client: JobsClient) -> BaseTool:
    """Build the `search_jobs` tool around a concrete jobs client (real or fake)."""

    @tool("search_jobs", args_schema=SearchJobsInput, response_format="content_and_artifact")
    def search_jobs(
        what: str,
        country: str,
        where: str = "",
        page: int = 1,
        max_days_old: int = 30,
        search_in: str = "title",
    ):
        """Search live job postings on the Adzuna jobs API.

        Returns a summary: total postings available for the query, how many came back
        on this page, and the most common titles. Call it once per title variant; request
        page 2+ only when the total shows more relevant postings are available.
        """
        country = (country or "").lower().strip()
        if country not in ADZUNA_COUNTRIES:
            msg = {"error": "unsupported_country", "message": f"'{country}' is not covered by Adzuna",
                   "supported": sorted(ADZUNA_COUNTRIES)}
            return json.dumps(msg), {"postings": [], "total": None, "error": msg["message"]}
        page = max(1, min(int(page), MAX_PAGE))
        try:
            result = client.search(
                what=what.strip(),
                where=where.strip(),
                country=country,
                page=page,
                max_days_old=max_days_old,
                title_only=(search_in != "anywhere"),
            )
        except JobsAPIError as exc:
            hint = {
                "rate_limit": "The API is rate limiting; make fewer calls.",
                "timeout": "The API timed out; try once more or continue with what you have.",
                "auth": "Credentials rejected; further calls will fail.",
                "config": "Jobs API not configured; further calls will fail.",
            }.get(exc.kind, "Try a different query or continue with what you have.")
            msg = {"error": exc.kind, "message": exc.message, "hint": hint}
            return json.dumps(msg), {"postings": [], "total": None, "error": str(exc)}

        titles = Counter(p.title for p in result.postings).most_common(8)
        summary = {
            "query": {"what": what, "where": where or f"all of {country.upper()}", "page": page,
                      "max_days_old": max_days_old},
            "total_available": result.total_available,
            "returned": len(result.postings),
            "more_pages_available": result.total_available > page * 50,
            "top_titles": [f"{t} (x{n})" for t, n in titles],
            "skipped_malformed": result.skipped_malformed,
        }
        return json.dumps(summary), {"postings": result.postings, "total": result.total_available, "error": None}

    return search_jobs
