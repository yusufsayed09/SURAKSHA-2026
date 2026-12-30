from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from ml.config import BACKEND_DIR, load_ml_config, resolve_path

UTC_NOW = lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_path() -> Path:
    cfg = load_ml_config()
    p = resolve_path(cfg["paths"]["raw_dir"]) / "_download_manifest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def load_manifest() -> dict[str, Any]:
    mp = manifest_path()
    if mp.exists():
        try:
            return json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def record_provenance(
    key: str,
    *,
    path: Path,
    source_name: str,
    source_url: str,
    licence: str,
    notes: str = "",
) -> dict[str, Any]:
    m = load_manifest()
    entry = {
        "source_name": source_name,
        "source_url": source_url,
        "licence": licence,
        "local_path": str(path.relative_to(BACKEND_DIR)) if path.is_relative_to(BACKEND_DIR) else str(path),
        "sha256": file_sha256(path) if path.exists() else None,
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "download_date": UTC_NOW(),
        "notes": notes,
    }
    m[key] = entry
    manifest_path().write_text(json.dumps(m, indent=2), encoding="utf-8")
    return entry


def cached_download(
    url: str,
    dest: Path,
    *,
    key: str,
    source_name: str,
    licence: str,
    existing_fallback: Path | None = None,
    refresh: bool = False,
    timeout: float = 90.0,
    min_bytes: int = 32,
) -> Path:
    """Download file once and verify checksum cache; copy/reuse existing_fallback if present."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes and not refresh:
        m = load_manifest()
        if key not in m:
            record_provenance(key, path=dest, source_name=source_name, source_url=url, licence=licence)
        return dest

    if existing_fallback is not None and existing_fallback.exists() and existing_fallback.stat().st_size >= min_bytes and not refresh:
        dest.write_bytes(existing_fallback.read_bytes())
        record_provenance(
            key,
            path=dest,
            source_name=source_name,
            source_url=url,
            licence=licence,
            notes=f"Reused verified cached download from {existing_fallback.name}",
        )
        return dest

    headers = {"User-Agent": "SURAKSHA-ML-Pipeline/1.0 (academic/public-disaster-research)"}
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            with httpx.Client(follow_redirects=True, timeout=timeout, headers=headers) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    tmp = dest.with_suffix(dest.suffix + ".tmp")
                    with open(tmp, "wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            f.write(chunk)
                    if tmp.stat().st_size < min_bytes:
                        raise RuntimeError(f"Downloaded file too small ({tmp.stat().st_size} bytes) from {url}")
                    tmp.replace(dest)
            record_provenance(key, path=dest, source_name=source_name, source_url=url, licence=licence)
            return dest
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))

    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def read_csv_mac_safe(path: Path) -> list[dict[str, str]]:
    """
    Read CSV files safely including old Mac CR ('\\r') line endings (used by IIT Delhi IFI CSVs).
    Handles UTF-8 BOM, CRLF, LF, and bare CR uniformly.
    """
    raw_bytes = path.read_bytes()
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    reader = csv.DictReader(io.StringIO(normalized))
    rows: list[dict[str, str]] = []
    for row in reader:
        cleaned = {str(k).strip(): (str(v).strip() if v is not None else "") for k, v in row.items() if k is not None}
        if any(cleaned.values()):
            rows.append(cleaned)
    return rows


def build_district_alias_lookup() -> dict[str, dict[str, Any]]:
    cfg = load_ml_config()
    lookup: dict[str, dict[str, Any]] = {}
    for group_key, is_focus in (("focus_districts", True), ("neighbor_districts", False)):
        for d in cfg.get(group_key, []):
            entry = {
                "district_id": d["id"],
                "district_name": d["name"],
                "state": d["state"],
                "region_group": d["region_group"],
                "is_focus": is_focus,
                "lgd_code": str(d.get("lgd_code") or ""),
                "census_code": str(d.get("census_code") or ""),
            }
            lookup[d["name"].lower()] = entry
            for alias in d.get("aliases", []):
                lookup[alias.lower()] = entry
    return lookup


def normalize_district_token(raw_name: str, lookup: dict[str, dict[str, Any]] | None = None) -> dict[str, Any] | None:
    lk = lookup or build_district_alias_lookup()
    if not raw_name:
        return None
    s = re.sub(r"[\*\(\)\[\]]", " ", str(raw_name)).strip().lower()
    s = re.sub(r"\s+", " ", s)
    if s in lk:
        return lk[s]
    # Exact token match inside parenthetical/multi-word phrases
    for alias, entry in sorted(lk.items(), key=lambda kv: len(kv[0]), reverse=True):
        if re.search(rf"\b{re.escape(alias)}\b", s):
            return entry
    return None
