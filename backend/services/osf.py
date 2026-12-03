"""Fetch a preregistration from an OSF (Open Science Framework) link.

A pasted OSF URL can point to either:
  * a **registration** ("template") — we read its form responses via the OSF API
    and flatten them into readable text; or
  * a **file** hosted on OSF storage — we download it and process it like any
    upload (PDF/DOCX/TXT/HTML).

A registration's form is not always where its content is. An "Open-Ended
Registration" (and many older ones) has a single summary answer, with the actual
plan written on the registration's wiki or in a file frozen with it. When the
form answers are short, the wiki pages and then the attached documents are read
as well, each under a heading that names where it came from.

OSF web pages are JS single-page apps, so registration content must come from the
API (https://api.osf.io/v2), not the page HTML. Only the public API is used by
default; set OSF_TOKEN for private content. Mirrors the sync `requests` pattern in
trials.py; the worker calls this via asyncio.to_thread.
"""

from __future__ import annotations

import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import requests

logger = logging.getLogger(__name__)

__all__ = ["extract_osf_guid", "fetch_osf_preregistration"]

def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int((os.environ.get(name) or "").strip()))
    except (TypeError, ValueError):
        return default


# OSF — especially the WaterButler file-download path — is occasionally slow to
# respond. Use a short connect timeout but a generous read timeout, and retry
# transient failures so a momentary OSF hiccup doesn't fail the whole job.
_CONNECT_TIMEOUT = 10
_API_READ_TIMEOUT = _int_env("OSF_API_TIMEOUT", 30)
_DOWNLOAD_READ_TIMEOUT = _int_env("OSF_DOWNLOAD_TIMEOUT", 60)
_MAX_ATTEMPTS = _int_env("OSF_MAX_ATTEMPTS", 3)
_RETRY_STATUS = {502, 503, 504}
# Cap the fetched file like direct uploads (MAX_UPLOAD_BYTES in the upload route)
# so a huge OSF file can't fill the dyno's disk/memory.
_MAX_DOWNLOAD_BYTES = _int_env("OSF_MAX_DOWNLOAD_BYTES", 20 * 1024 * 1024)
_SUPPORTED_EXTS = {".pdf", ".docx", ".txt", ".html", ".htm", ".xml"}
# Form answers shorter than this are treated as a pointer to content held
# elsewhere in the registration (its wiki, then its attached documents).
_THIN_RESPONSE_CHARS = _int_env("OSF_THIN_RESPONSE_CHARS", 1500)
_MAX_WIKI_PAGES = _int_env("OSF_MAX_WIKI_PAGES", 20)
_MAX_ATTACHED_FILES = _int_env("OSF_MAX_ATTACHED_FILES", 5)
_MAX_FOLDER_DEPTH = 3
_MAX_LISTING_PAGES = 5
_BARE_GUID_RE = re.compile(r"^[a-z0-9]{5,}$", re.IGNORECASE)
_PATH_AFTER_HOST_RE = re.compile(r"osf\.io/(.+)", re.IGNORECASE)
_GUID_SEGMENT_RE = re.compile(r"^[a-z0-9]{5,}$", re.IGNORECASE)
# Path words that look GUID-like but are OSF routes/storage providers, not GUIDs.
_RESERVED_SEGMENTS = {
    "download", "files", "osfstorage", "github", "dropbox", "googledrive",
    "figshare", "owncloud", "onedrive", "bitbucket", "gitlab", "dataverse",
    "render", "settings", "registrations", "forks", "metadata", "resources",
    "components", "analytics", "addons", "project", "quickfiles", "preprints",
    "preprint", "wiki",
}


def _is_guid_segment(segment: str) -> bool:
    return bool(_GUID_SEGMENT_RE.match(segment)) and segment.lower() not in _RESERVED_SEGMENTS


def _api_base() -> str:
    return (os.environ.get("OSF_API_BASE") or "https://api.osf.io/v2").rstrip("/")


def _headers() -> dict[str, str]:
    headers = {"Accept": "application/vnd.api+json"}
    token = (os.environ.get("OSF_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _download_headers() -> dict[str, str]:
    """Headers for binary file downloads. This must NOT request JSON — OSF's file
    server (WaterButler) content-negotiates, so an `Accept: application/vnd.api+json`
    can make it return JSON *metadata* instead of the file bytes (which then isn't a
    valid PDF/DOCX and breaks parsing). Only auth is forwarded."""
    token = (os.environ.get("OSF_TOKEN") or "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def extract_osf_guid(url_or_id: str) -> str | None:
    """Pull the OSF GUID from a URL or accept a bare GUID. Returns None if absent.

    Handles the common shapes: ``osf.io/<guid>``, ``osf.io/<guid>/download``,
    ``osf.io/download/<guid>``, and file-browser URLs like
    ``osf.io/<node-or-registration>/files/[<provider>/]<file-guid>``. For the
    last, the *file* GUID (the entity the user pointed at) is returned rather
    than the containing node/registration — otherwise a link to a specific file
    would resolve to its parent project and never fetch the file.
    """
    text = (url_or_id or "").strip()
    if not text:
        return None
    if _BARE_GUID_RE.match(text):
        return text.lower()

    match = _PATH_AFTER_HOST_RE.search(text)
    if not match:
        return None
    path = match.group(1).split("?", 1)[0].split("#", 1)[0]
    segments = [s for s in path.split("/") if s]
    if not segments:
        return None
    lowered = [s.lower() for s in segments]

    # File-browser URL: the file GUID is the last guid-like segment after /files/.
    if "files" in lowered:
        after = [s for s in segments[lowered.index("files") + 1 :] if _is_guid_segment(s)]
        if after:
            return after[-1].lower()

    # Explicit download URLs: the GUID sits adjacent to the 'download' segment.
    if "download" in lowered:
        di = lowered.index("download")
        if di + 1 < len(segments) and _is_guid_segment(segments[di + 1]):
            return segments[di + 1].lower()
        if di - 1 >= 0 and _is_guid_segment(segments[di - 1]):
            return segments[di - 1].lower()

    # Otherwise the first guid-like segment (e.g. osf.io/<guid>).
    for segment in segments:
        if _is_guid_segment(segment):
            return segment.lower()
    return None


def _get_with_retry(url: str, *, headers: dict[str, str], read_timeout: int, stream: bool = False):
    """GET with a short connect + generous read timeout, retrying transient
    network errors and 5xx responses so OSF's occasional slowness doesn't fail
    the job. Raises a friendly ValueError if OSF stays unreachable."""
    last_exc: Exception | None = None
    for attempt in range(_MAX_ATTEMPTS):
        try:
            resp = requests.get(
                url,
                headers=headers,
                timeout=(_CONNECT_TIMEOUT, read_timeout),
                allow_redirects=True,
                stream=stream,
            )
            if resp.status_code in _RETRY_STATUS and attempt < _MAX_ATTEMPTS - 1:
                last_exc = requests.HTTPError(f"OSF returned {resp.status_code}")
                logger.warning(
                    "OSF %s on attempt %d/%d for %s; retrying",
                    resp.status_code, attempt + 1, _MAX_ATTEMPTS, url,
                )
                time.sleep(1.5 * (attempt + 1))
                continue
            return resp
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_exc = exc
            logger.warning(
                "OSF request failed on attempt %d/%d for %s: %s",
                attempt + 1, _MAX_ATTEMPTS, url, exc,
            )
            if attempt < _MAX_ATTEMPTS - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
    raise ValueError(
        "Couldn't reach OSF to fetch the preregistration — it timed out or was "
        "unavailable after several attempts. OSF may be slow right now; try again "
        "in a moment, or download the file and upload it directly."
    ) from last_exc


def _resolve_guid(guid: str) -> dict[str, Any]:
    """Resolve a GUID to its typed object. /v2/guids/{guid}/ redirects to the
    typed endpoint, so the returned `data` carries the full attributes."""
    resp = _get_with_retry(f"{_api_base()}/guids/{guid}/", headers=_headers(), read_timeout=_API_READ_TIMEOUT)
    resp.raise_for_status()
    return resp.json().get("data", {}) or {}


def _flatten_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(_flatten_value(item) for item in value if item not in (None, ""))
    if isinstance(value, dict):
        if "value" in value:
            return _flatten_value(value.get("value"))
        return "; ".join(f"{k}: {_flatten_value(v)}" for k, v in value.items())
    return "" if value is None else str(value)


def _registration_responses(data: dict[str, Any]) -> list[str]:
    """The registration's form answers as ``key: answer`` lines, in question order."""
    attrs = data.get("attributes", {}) or {}
    responses = attrs.get("registration_responses") or {}
    if not responses:
        # Older registrations expose answers under registered_meta[key]["value"].
        meta = attrs.get("registered_meta") or {}
        responses = {key: val.get("value") if isinstance(val, dict) else val for key, val in meta.items()}
    lines: list[str] = []
    for key in sorted(responses, key=_response_sort_key):
        flat = _flatten_value(responses[key]).strip()
        if flat:
            lines.append(f"{key}: {flat}")
    return lines


def _registration_to_text(data: dict[str, Any]) -> str:
    """Flatten an OSF registration's form responses into readable text. The
    answers are the content; the qN keys are opaque labels but kept for context."""
    attrs = data.get("attributes", {}) or {}
    lines: list[str] = []
    if attrs.get("title"):
        lines.append(f"Title: {attrs['title']}")
    if attrs.get("description"):
        lines.append(f"Description: {attrs['description']}")
    responses = _registration_responses(data)
    if responses:
        lines.append("")
        lines.extend(responses)
    return "\n\n".join(line for line in lines if line is not None).strip()


def _related_href(data: dict[str, Any], name: str) -> str | None:
    link = (((data.get("relationships") or {}).get(name) or {}).get("links") or {}).get("related")
    if isinstance(link, dict):
        link = link.get("href")
    return link or None


def _list_api(url: str) -> list[dict[str, Any]]:
    """All items of a paginated OSF API listing (bounded)."""
    items: list[dict[str, Any]] = []
    next_url: str | None = url
    for _ in range(_MAX_LISTING_PAGES):
        if not next_url:
            break
        resp = _get_with_retry(next_url, headers=_headers(), read_timeout=_API_READ_TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
        items.extend(payload.get("data") or [])
        next_url = (payload.get("links") or {}).get("next")
    return items


def _registration_wiki_pages(data: dict[str, Any]) -> list[tuple[str, str]]:
    """``[(page name, markdown)]`` for the wiki frozen with a registration."""
    href = _related_href(data, "wikis")
    if not href:
        return []
    pages: list[tuple[str, str]] = []
    for wiki in _list_api(href)[:_MAX_WIKI_PAGES]:
        download = (wiki.get("links") or {}).get("download")
        if not download:
            continue
        resp = _get_with_retry(download, headers=_download_headers(), read_timeout=_API_READ_TIMEOUT)
        resp.raise_for_status()
        resp.encoding = resp.encoding or "utf-8"
        content = (resp.text or "").strip()
        if content:
            pages.append(((wiki.get("attributes") or {}).get("name") or "page", content))
    return pages


def _registration_documents(data: dict[str, Any]) -> list[dict[str, Any]]:
    """The readable documents (PDF, DOCX, ...) in a registration's own OSF
    storage, folders included. Data files, images and the like are left out."""
    href = _related_href(data, "files")
    if not href:
        return []
    documents: list[dict[str, Any]] = []

    def walk(listing_url: str, depth: int) -> None:
        for entry in _list_api(listing_url):
            if len(documents) >= _MAX_ATTACHED_FILES:
                return
            attrs = entry.get("attributes") or {}
            if attrs.get("kind") == "folder":
                inner = _related_href(entry, "files")
                if inner and depth < _MAX_FOLDER_DEPTH:
                    walk(inner, depth + 1)
            elif Path(attrs.get("name") or "").suffix.lower() in _SUPPORTED_EXTS:
                documents.append(entry)

    for provider in _list_api(href):
        if ((provider.get("attributes") or {}).get("provider") or "osfstorage") != "osfstorage":
            continue  # only what was frozen into the registration itself
        inner = _related_href(provider, "files")
        if inner:
            walk(inner, 0)
    return documents


def _document_text(file_data: dict[str, Any], dest_dir: str | Path, guid: str) -> str:
    from .documents import read_file  # local: keeps this module importable on its own

    path, ext = _download_file(file_data, dest_dir, guid)
    try:
        return (read_file(path, ext) or "").strip()
    finally:
        Path(path).unlink(missing_ok=True)


def _registration_supplementary_text(
    data: dict[str, Any],
    dest_dir: str | Path,
    guid: str,
    *,
    wiki_fetcher: Callable[[dict[str, Any]], list[tuple[str, str]]] | None = None,
    document_lister: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
    document_reader: Callable[[dict[str, Any], str | Path, str], str] | None = None,
) -> list[str]:
    """Content of a registration that sits outside its form: wiki pages first,
    then (if there is still little text) attached documents. Each block is
    headed with where it came from. Best-effort: an OSF failure here is logged
    and the registration is compared on what was read."""
    blocks: list[str] = []
    found = 0
    try:
        for name, content in (wiki_fetcher or _registration_wiki_pages)(data):
            blocks.append(f"OSF registration wiki page: {name}\n\n{content}")
            found += len(content)
    except Exception as exc:
        logger.warning("Couldn't read the OSF registration's wiki for %s: %s", guid, exc)
    if found >= _THIN_RESPONSE_CHARS:
        return blocks
    try:
        for file_data in (document_lister or _registration_documents)(data):
            name = (file_data.get("attributes") or {}).get("name") or "file"
            try:
                content = (document_reader or _document_text)(file_data, dest_dir, guid)
            except Exception as exc:
                logger.warning("Couldn't read OSF registration file %s for %s: %s", name, guid, exc)
                continue
            if content:
                blocks.append(f"OSF registration attached file: {name}\n\n{content}")
    except Exception as exc:
        logger.warning("Couldn't list the OSF registration's files for %s: %s", guid, exc)
    return blocks


def _response_sort_key(key: str) -> tuple:
    """Order registration responses by their question NUMBER, not lexicographically
    — plain `sorted` puts "q10" before "q2", scrambling the prereg so sections read
    out of order (and content looks missing). e.g. "q17.question" → (17, "question")."""
    m = re.match(r"[A-Za-z]*(\d+)(?:\.(.*))?$", str(key))
    if m:
        return (0, int(m.group(1)), m.group(2) or "")
    return (1, 0, str(key))


def _download_file(data: dict[str, Any], dest_dir: str | Path, guid: str) -> tuple[str, str]:
    attrs = data.get("attributes", {}) or {}
    links = data.get("links", {}) or {}
    name = attrs.get("name") or ""
    download_url = links.get("download") or f"https://osf.io/{guid}/download"
    resp = _get_with_retry(
        download_url,
        headers=_download_headers(),
        read_timeout=_DOWNLOAD_READ_TIMEOUT,
        stream=True,
    )
    resp.raise_for_status()

    # Guard against content negotiation returning JSON metadata instead of the file.
    resp_type = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
    if resp_type in ("application/json", "application/vnd.api+json"):
        resp.close()
        raise ValueError(
            "OSF returned file metadata instead of the file itself. Use the file's "
            "direct link (or its download URL) and ensure the file is public."
        )

    # Fail fast when OSF declares a size beyond the cap (streaming still enforces
    # the cap when Content-Length is absent or wrong).
    declared = (resp.headers.get("content-length") or "").strip()
    if declared.isdigit() and int(declared) > _MAX_DOWNLOAD_BYTES:
        resp.close()
        raise ValueError(
            f"That OSF file is larger than the {_MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB "
            "limit. Upload a smaller version of the document directly."
        )

    ext = Path(name).suffix.lower()
    if not ext:
        content_type = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
        ext = {
            "application/pdf": ".pdf",
            "text/html": ".html",
            "text/xml": ".xml",
            "application/xml": ".xml",
            "text/plain": ".txt",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
        }.get(content_type, "")
    if ext not in _SUPPORTED_EXTS:
        resp.close()
        raise ValueError(
            f"That OSF file type ('{ext or 'unknown'}') isn't supported. "
            "Link to a PDF, DOCX, TXT, HTML, or XML file."
        )

    dest = Path(dest_dir) / f"osf_{guid}_{uuid.uuid4().hex}{ext}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    try:
        with dest.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                written += len(chunk)
                if written > _MAX_DOWNLOAD_BYTES:
                    raise ValueError(
                        f"That OSF file is larger than the {_MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB "
                        "limit. Upload a smaller version of the document directly."
                    )
                fh.write(chunk)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    finally:
        resp.close()
    return str(dest), ext


def fetch_osf_preregistration(
    url: str,
    *,
    dest_dir: str | Path = "uploads",
    resolver: Callable[[str], dict[str, Any]] | None = None,
    file_downloader: Callable[[dict[str, Any], str | Path, str], tuple[str, str]] | None = None,
    wiki_fetcher: Callable[[dict[str, Any]], list[tuple[str, str]]] | None = None,
    document_lister: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
    document_reader: Callable[[dict[str, Any], str | Path, str], str] | None = None,
) -> tuple[str, str]:
    """Resolve an OSF link to a local (path, extension) for the comparison pipeline.

    Registration → flattened form text written to a .txt; when the form answers
    are short, the registration's wiki pages and attached documents are appended.
    File → downloaded with its real extension. Project/unknown → ValueError with
    guidance. The callables are injectable for testing.
    """
    guid = extract_osf_guid(url)
    if not guid:
        raise ValueError(
            "Couldn't find an OSF identifier in that link. Paste an OSF registration "
            "or file URL, e.g. https://osf.io/abc12/."
        )

    data = (resolver or _resolve_guid)(guid)
    osf_type = (data.get("type") or "").lower()

    if osf_type == "registrations":
        text = _registration_to_text(data)
        if sum(len(line) for line in _registration_responses(data)) < _THIN_RESPONSE_CHARS:
            # The form says little: the plan is probably on the wiki or in a file.
            extra = _registration_supplementary_text(
                data, dest_dir, guid,
                wiki_fetcher=wiki_fetcher, document_lister=document_lister, document_reader=document_reader,
            )
            if extra:
                logger.info("OSF registration %s: form answers were short; added %d wiki/file block(s)", guid, len(extra))
                text = "\n\n".join([text, *extra]).strip()
        if not text.strip():
            raise ValueError("That OSF registration has no readable form responses to compare.")
        dest = Path(dest_dir) / f"osf_{guid}_{uuid.uuid4().hex}.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        return str(dest), ".txt"

    if osf_type == "files":
        return (file_downloader or _download_file)(data, dest_dir, guid)

    if osf_type == "nodes":
        raise ValueError(
            "That link points to an OSF project, not a registration or file. "
            "Link to a specific registration, or to a file (its page or download URL)."
        )

    raise ValueError(
        f"Unsupported OSF item type ('{osf_type or 'unknown'}'). "
        "Link to an OSF registration or a hosted file."
    )
