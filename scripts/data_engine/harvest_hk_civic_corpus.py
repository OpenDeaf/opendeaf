#!/usr/bin/env python3
"""Live HKSAR Civic Open-Data Harvester (Strict Tier-A Clean-Room Pipeline).

Harvests:
  1. Paired live HKSAR `info.gov.hk` bilingual press releases (full EN + ZH article bodies
     fetched politely via RateLimitedFetcher with SHA-256 SourceAttribution and extracted via
     `extract_info_gov_press_release_body`).
  2. DATA.GOV.HK CKAN Open Data civic catalog (health / elderly / welfare / hospital).
  3. LegCo Open Data HansardDB OData API (Hansard & Questions via verified TLS; also probes
     legacy `vrdb/odata/vHansard` and records status honestly without ever disabling TLS).

Every harvested record is audited through:
  - `LicenseFirewall` in `BuildMode.OPEN_WEIGHTS_COMMERCIAL` (strict Tier-A only)
  - `CantoneseRescueReLID` (Stage 1 lexical HK Cantonese Re-LID audit)
  - `CJKMinHashDeduplicator` (Stage 2 character 5-gram MinHash LSH deduplication)

Outputs (default: `./artifacts/civic-corpus-v1/` or `OPENDEAF_CIVIC_CORPUS_DIR`):
  - `hksar_bilingual_press_full.jsonl`
  - `hksar_data_gov_civic_catalog.json`
  - `tier_a_cleanroom_manifest.json`
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

# Ensure repo root is on sys.path when invoked directly as a script.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.data_engine.hk_civic_ingest import (
    CJKMinHashDeduplicator,
    CantoneseRescueReLID,
    FetchError,
    FetchPolicy,
    RateLimitedFetcher,
    extract_info_gov_press_release_body,
    pair_bilingual_press_releases,
    parse_info_gov_rss,
)
from scripts.data_engine.license_guard import (
    BuildMode,
    DatasetRecord,
    LicenseFirewall,
)

DEFAULT_OUTPUT_DIR = Path(os.environ.get("OPENDEAF_CIVIC_CORPUS_DIR", "./artifacts/civic-corpus-v1"))
HK_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "hk_hksl.yaml"

INFO_GOV_EN_RSS = "https://www.info.gov.hk/gia/rss/general_en.xml"
INFO_GOV_ZH_RSS = "https://www.info.gov.hk/gia/rss/general_zh.xml"

DATA_GOV_CKAN_QUERIES: tuple[tuple[str, str], ...] = (
    (
        "combined_civic",
        "https://data.gov.hk/en-data/api/3/action/package_search?q=health+OR+elderly+OR+welfare+OR+hospital&rows=20",
    ),
    (
        "health",
        "https://data.gov.hk/en-data/api/3/action/package_search?q=health&rows=20",
    ),
    (
        "elderly",
        "https://data.gov.hk/en-data/api/3/action/package_search?q=elderly&rows=20",
    ),
    (
        "welfare",
        "https://data.gov.hk/en-data/api/3/action/package_search?q=welfare&rows=20",
    ),
    (
        "hospital",
        "https://data.gov.hk/en-data/api/3/action/package_search?q=hospital&rows=20",
    ),
)

LEGCO_ENDPOINTS: tuple[tuple[str, str], ...] = (
    (
        "hansard_db_hansard",
        "https://app.legco.gov.hk/OpenData/HansardDB/Hansard?$top=20&$format=json",
    ),
    (
        "hansard_db_questions",
        "https://app.legco.gov.hk/OpenData/HansardDB/Questions?$top=20&$orderby=MeetingDate%20desc&$format=json",
    ),
    (
        "vrdb_odata_vhansard",
        "https://app.legco.gov.hk/vrdb/odata/vHansard?$top=20&$format=json",
    ),
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _infer_ckan_license_spdx(pkg: dict[str, Any]) -> str:
    """Resolve CKAN package license; DATA.GOV.HK omits per-package license_id under portal Terms."""
    raw = str(pkg.get("license_id") or pkg.get("license_title") or "").strip()
    if not raw:
        return "HKSAR-OPEN-DATA-TERMS"
    return raw


def harvest_civic_corpus(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    min_interval_sec: float = 0.25,
    timeout_sec: float = 20.0,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    firewall = LicenseFirewall.from_yaml(HK_CONFIG_PATH)
    relid = CantoneseRescueReLID()
    dedup = CJKMinHashDeduplicator(
        ngram_size=5, num_perm=128, bands=16, jaccard_threshold=0.75, seed=20261218
    )
    fetcher = RateLimitedFetcher(
        FetchPolicy(
            min_interval_sec=min_interval_sec,
            max_retries=3,
            backoff_base_sec=0.5,
            timeout_sec=timeout_sec,
        )
    )

    all_firewall_records: list[DatasetRecord] = []
    firewall_blocked_records: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. HKSAR info.gov.hk Bilingual Press Releases (RSS + Full Bodies)
    # ------------------------------------------------------------------
    print(f"[1/3] Fetching live HKSAR info.gov.hk EN & ZH RSS feeds...", flush=True)
    en_rss_payload = fetcher.fetch_sync(
        INFO_GOV_EN_RSS,
        source_id="hk_info_gov_rss_en",
        license_spdx="HKSAR-OPEN-DATA-TERMS",
        tier="A",
        attribution_text="Information Services Department, HKSAR Government",
    )
    zh_rss_payload = fetcher.fetch_sync(
        INFO_GOV_ZH_RSS,
        source_id="hk_info_gov_rss_zh",
        license_spdx="HKSAR-OPEN-DATA-TERMS",
        tier="A",
        attribution_text="Information Services Department, HKSAR Government",
    )
    en_items = parse_info_gov_rss(
        en_rss_payload.body, lang="en-HK", attribution=en_rss_payload.attribution
    )
    zh_items = parse_info_gov_rss(
        zh_rss_payload.body, lang="zh-Hant-HK", attribution=zh_rss_payload.attribution
    )
    pairs = pair_bilingual_press_releases(en_items, zh_items)
    print(
        f"      Parsed RSS: en={len(en_items)}, zh={len(zh_items)}, paired={len(pairs)}",
        flush=True,
    )

    press_kept_rows: list[dict[str, Any]] = []
    press_dropped_dups: list[dict[str, Any]] = []
    press_full_body_ok = 0
    press_full_body_fallback = 0
    press_relid_cantonese_hits = 0

    for idx, pair in enumerate(pairs, start=1):
        rec_id = f"hksar_press_{pair.release_id.replace('/', '_')}"
        ds_rec = DatasetRecord(
            dataset_id=rec_id,
            name=pair.en.title or pair.release_id,
            license_spdx="HKSAR-OPEN-DATA-TERMS",
            declared_tier="A",
            source_url=pair.en.link,
            attribution="Information Services Department, HKSAR Government",
            kind="gov_press_release_bilingual",
        )
        decision = firewall.check_dataset(
            ds_rec, BuildMode.OPEN_WEIGHTS_COMMERCIAL, raise_on_violation=False
        )
        if not decision.allowed:
            firewall_blocked_records.append(decision.to_dict())
            continue

        # Fetch full EN & ZH HTML article bodies politely
        en_body = pair.en.clean_text
        zh_body = pair.zh.clean_text
        en_attr = pair.en.attribution.to_dict() if pair.en.attribution else None
        zh_attr = pair.zh.attribution.to_dict() if pair.zh.attribution else None
        en_fetched = False
        zh_fetched = False
        fetch_errors: list[str] = []

        if pair.en.link:
            try:
                en_page = fetcher.fetch_sync(
                    pair.en.link,
                    source_id="hk_info_gov_article_en",
                    license_spdx="HKSAR-OPEN-DATA-TERMS",
                    tier="A",
                    attribution_text="Information Services Department, HKSAR Government",
                )
                extracted_en = extract_info_gov_press_release_body(en_page.text, lang="en-HK")
                if extracted_en:
                    en_body = extracted_en
                    en_attr = en_page.attribution.to_dict()
                    en_fetched = True
            except FetchError as exc:
                fetch_errors.append(f"en:{exc}")

        if pair.zh.link:
            try:
                zh_page = fetcher.fetch_sync(
                    pair.zh.link,
                    source_id="hk_info_gov_article_zh",
                    license_spdx="HKSAR-OPEN-DATA-TERMS",
                    tier="A",
                    attribution_text="Information Services Department, HKSAR Government",
                )
                extracted_zh = extract_info_gov_press_release_body(
                    zh_page.text, lang="zh-Hant-HK"
                )
                if extracted_zh:
                    zh_body = extracted_zh
                    zh_attr = zh_page.attribution.to_dict()
                    zh_fetched = True
            except FetchError as exc:
                fetch_errors.append(f"zh:{exc}")

        if en_fetched and zh_fetched:
            press_full_body_ok += 1
        else:
            press_full_body_fallback += 1

        # Stage 1 Re-LID audit on ZH text
        zh_relid = relid.score_text(zh_body, original_lang="zh-Hant-HK")
        if zh_relid.is_cantonese:
            press_relid_cantonese_hits += 1

        # Stage 2 CJK 5-gram MinHash LSH dedup on ZH article body
        dedup_res = dedup.add_and_check(rec_id, f"{pair.zh.title}\n{zh_body}")
        if dedup_res.is_duplicate:
            press_dropped_dups.append(
                {
                    "record_id": rec_id,
                    "release_id": pair.release_id,
                    "duplicate_of": dedup_res.duplicate_of,
                    "exact_jaccard": dedup_res.exact_jaccard,
                    "estimated_jaccard": dedup_res.estimated_jaccard,
                    "zh_title": pair.zh.title,
                }
            )
            continue

        all_firewall_records.append(ds_rec)
        press_kept_rows.append(
            {
                "record_id": rec_id,
                "release_id": pair.release_id,
                "pub_date_iso": pair.en.pub_date_iso or pair.zh.pub_date_iso,
                "pub_date_raw": pair.en.pub_date_raw or pair.zh.pub_date_raw,
                "license_tier": decision.effective_tier.value,
                "license_spdx": decision.license_spdx,
                "full_body_fetched": en_fetched and zh_fetched,
                "fetch_errors": fetch_errors,
                "en": {
                    "release_id": pair.en.release_id,
                    "title": pair.en.title,
                    "link": pair.en.link,
                    "language": pair.en.language,
                    "body": en_body,
                    "char_count": len(en_body),
                    "body_sha256": hashlib.sha256(en_body.encode("utf-8")).hexdigest(),
                    "attribution": en_attr,
                },
                "zh": {
                    "release_id": pair.zh.release_id,
                    "title": pair.zh.title,
                    "link": pair.zh.link,
                    "language": pair.zh.language,
                    "body": zh_body,
                    "char_count": len(zh_body),
                    "body_sha256": hashlib.sha256(zh_body.encode("utf-8")).hexdigest(),
                    "attribution": zh_attr,
                },
                "relid_zh": zh_relid.to_dict(),
                "dedup": {
                    "is_duplicate": dedup_res.is_duplicate,
                    "duplicate_of": dedup_res.duplicate_of,
                    "exact_jaccard": dedup_res.exact_jaccard,
                },
            }
        )
        if idx % 10 == 0 or idx == len(pairs):
            print(
                f"      Fetched press pair {idx}/{len(pairs)} (kept={len(press_kept_rows)}, dups={len(press_dropped_dups)})",
                flush=True,
            )

    press_jsonl_path = output_dir / "hksar_bilingual_press_full.jsonl"
    with press_jsonl_path.open("w", encoding="utf-8") as f_out:
        for row in press_kept_rows:
            f_out.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # 2. DATA.GOV.HK CKAN Civic Catalog (Health / Elderly / Welfare / Hospital)
    # ------------------------------------------------------------------
    print("[2/3] Querying DATA.GOV.HK CKAN API...", flush=True)
    ckan_query_summaries: list[dict[str, Any]] = []
    ckan_packages_by_id: dict[str, dict[str, Any]] = {}
    ckan_dedup = CJKMinHashDeduplicator(
        ngram_size=5, num_perm=128, bands=16, jaccard_threshold=0.85, seed=20261218
    )
    ckan_relid_hits = 0
    ckan_dups_dropped: list[dict[str, Any]] = []

    for q_label, q_url in DATA_GOV_CKAN_QUERIES:
        try:
            payload = fetcher.fetch_sync(
                q_url,
                source_id=f"hk_data_gov_ckan_{q_label}",
                license_spdx="HKSAR-OPEN-DATA-TERMS",
                tier="A",
                attribution_text="HKSAR Government DATA.GOV.HK (Terms and Conditions of Use)",
            )
            parsed = json.loads(payload.text)
            result = parsed.get("result") or {}
            pkgs = result.get("results") or []
            ckan_query_summaries.append(
                {
                    "query_label": q_label,
                    "url": q_url,
                    "success": bool(parsed.get("success", False)),
                    "portal_total_count": int(result.get("count", 0)),
                    "returned_rows": len(pkgs),
                    "attribution": payload.attribution.to_dict(),
                }
            )
            for pkg in pkgs:
                pkg_id = str(pkg.get("id") or pkg.get("name") or "")
                if not pkg_id or pkg_id in ckan_packages_by_id:
                    continue
                org = pkg.get("organization") or {}
                org_title = str(org.get("title") or "HKSAR Government")
                lic_spdx = _infer_ckan_license_spdx(pkg)
                ds_id = f"data_gov_hk_{pkg.get('name') or pkg_id}"
                ds_rec = DatasetRecord(
                    dataset_id=ds_id,
                    name=str(pkg.get("title") or ds_id),
                    license_spdx=lic_spdx,
                    declared_tier="A",
                    source_url=f"https://data.gov.hk/en-data/dataset/{pkg.get('name', pkg_id)}",
                    attribution=f"{org_title} via HKSAR Government DATA.GOV.HK (Terms and Conditions of Use)",
                    kind="civic_catalog_dataset",
                )
                dec = firewall.check_dataset(
                    ds_rec, BuildMode.OPEN_WEIGHTS_COMMERCIAL, raise_on_violation=False
                )
                if not dec.allowed:
                    firewall_blocked_records.append(dec.to_dict())
                    continue

                notes_text = f"{pkg.get('title') or ''}\n{pkg.get('notes') or ''}"
                relid_score = relid.score_text(notes_text, original_lang="en-HK")
                if relid_score.is_cantonese:
                    ckan_relid_hits += 1
                d_res = ckan_dedup.add_and_check(ds_id, notes_text)
                if d_res.is_duplicate:
                    ckan_dups_dropped.append(
                        {
                            "dataset_id": ds_id,
                            "duplicate_of": d_res.duplicate_of,
                            "exact_jaccard": d_res.exact_jaccard,
                        }
                    )
                    continue

                all_firewall_records.append(ds_rec)
                resources = [
                    {
                        "id": r.get("id"),
                        "name": r.get("name"),
                        "format": r.get("format"),
                        "url": r.get("url"),
                        "in_language": r.get("inLanguage"),
                        "last_modified": r.get("last_modified") or r.get("metadata_modified"),
                    }
                    for r in (pkg.get("resources") or [])
                ]
                ckan_packages_by_id[pkg_id] = {
                    "dataset_id": ds_id,
                    "ckan_id": pkg_id,
                    "name": pkg.get("name"),
                    "title": pkg.get("title"),
                    "notes": pkg.get("notes"),
                    "organization": org_title,
                    "update_frequency": pkg.get("update_frequency"),
                    "data_dictionary": pkg.get("data_dictionary"),
                    "matched_query": q_label,
                    "license_spdx": dec.license_spdx,
                    "license_tier": dec.effective_tier.value,
                    "num_resources": len(resources),
                    "resources": resources,
                    "relid": relid_score.to_dict(),
                    "portal_url": ds_rec.source_url,
                }
        except Exception as exc:  # noqa: BLE001
            ckan_query_summaries.append(
                {
                    "query_label": q_label,
                    "url": q_url,
                    "success": False,
                    "error": str(exc),
                }
            )

    print(
        f"      DATA.GOV.HK unique Tier-A datasets: {len(ckan_packages_by_id)} (dups dropped={len(ckan_dups_dropped)})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. LegCo Open Data Hansard API (Verified TLS; no TLS bypass!)
    # ------------------------------------------------------------------
    print("[3/3] Probing LegCo Open Data Hansard API (verified TLS)...", flush=True)
    legco_results: dict[str, Any] = {
        "tls_verification_note": (
            "app.legco.gov.hk sends leaf cert CN=*.legco.gov.hk issued by "
            "'Hongkong Post e-Cert SSL CA 3 - 17' without bundling the intermediate CA cert. "
            "OpenSSL (Python urllib/certifi) fails with 'unable to get local issuer certificate' "
            "due to missing AIA chasing; RateLimitedFetcher falls back to system /usr/bin/curl "
            "(macOS SecureTransport) with full verified TLS and AIA chain resolution (no -k/--insecure)."
        ),
        "endpoints": {},
        "hansard_records": [],
        "question_records": [],
        "relid_cantonese_hits": 0,
        "dedup_dropped": [],
    }
    legco_dedup = CJKMinHashDeduplicator(
        ngram_size=5, num_perm=128, bands=16, jaccard_threshold=0.80, seed=20261218
    )

    for ep_name, ep_url in LEGCO_ENDPOINTS:
        try:
            payload = fetcher.fetch_sync(
                ep_url,
                source_id=f"hk_legco_{ep_name}",
                license_spdx="HKSAR-OPEN-DATA-TERMS",
                tier="A",
                attribution_text="Legislative Council of the Hong Kong Special Administrative Region",
            )
            parsed = json.loads(payload.text)
            rows = parsed.get("value") if isinstance(parsed, dict) else []
            if not isinstance(rows, list):
                rows = []
            legco_results["endpoints"][ep_name] = {
                "url": ep_url,
                "status": "ok",
                "http_status": payload.attribution.status_code,
                "record_count": len(rows),
                "attribution": payload.attribution.to_dict(),
            }

            for row_idx, row in enumerate(rows):
                if not isinstance(row, dict):
                    continue
                row_key = str(
                    row.get("RundownID") or row.get("HansardID") or f"{ep_name}_{row_idx}"
                )
                ds_id = f"legco_{ep_name}_{row_key}"
                title = str(
                    row.get("Subject")
                    or row.get("HansardFileURL")
                    or f"LegCo {ep_name} {row_key}"
                )
                ds_rec = DatasetRecord(
                    dataset_id=ds_id,
                    name=title[:160],
                    license_spdx="HKSAR-OPEN-DATA-TERMS",
                    declared_tier="A",
                    source_url=str(row.get("HansardFileURL") or ep_url),
                    attribution="Legislative Council of the Hong Kong Special Administrative Region",
                    kind="parliament_hansard_record",
                )
                dec = firewall.check_dataset(
                    ds_rec, BuildMode.OPEN_WEIGHTS_COMMERCIAL, raise_on_violation=False
                )
                if not dec.allowed:
                    firewall_blocked_records.append(dec.to_dict())
                    continue

                text_for_nlp = " ".join(
                    str(row.get(k) or "")
                    for k in ("Subject", "Speaker", "QuestionType", "HansardType", "MeetingDate")
                ).strip()
                r_score = relid.score_text(text_for_nlp, original_lang="zh-Hant-HK")
                if r_score.is_cantonese:
                    legco_results["relid_cantonese_hits"] += 1

                d_res = legco_dedup.add_and_check(ds_id, f"{row_key} {text_for_nlp}")
                if d_res.is_duplicate:
                    legco_results["dedup_dropped"].append(
                        {
                            "dataset_id": ds_id,
                            "duplicate_of": d_res.duplicate_of,
                            "exact_jaccard": d_res.exact_jaccard,
                        }
                    )
                    continue

                all_firewall_records.append(ds_rec)
                enriched = {
                    "dataset_id": ds_id,
                    "endpoint": ep_name,
                    "license_tier": dec.effective_tier.value,
                    "license_spdx": dec.license_spdx,
                    "record": row,
                    "relid": r_score.to_dict(),
                }
                if ep_name == "hansard_db_hansard":
                    legco_results["hansard_records"].append(enriched)
                elif ep_name == "hansard_db_questions":
                    legco_results["question_records"].append(enriched)

        except Exception as exc:  # noqa: BLE001
            legco_results["endpoints"][ep_name] = {
                "url": ep_url,
                "status": "error",
                "http_status": getattr(exc, "status_code", None),
                "error": str(exc),
            }

    print(
        f"      LegCo endpoints harvested: hansard={len(legco_results['hansard_records'])}, "
        f"questions={len(legco_results['question_records'])}",
        flush=True,
    )

    # Save civic catalog JSON (DATA.GOV.HK + LegCo)
    catalog_payload = {
        "schema_version": "opendeaf.civic_catalog.v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "build_mode": BuildMode.OPEN_WEIGHTS_COMMERCIAL.value,
        "data_gov_hk": {
            "queries": ckan_query_summaries,
            "unique_dataset_count": len(ckan_packages_by_id),
            "total_resource_count": sum(
                p["num_resources"] for p in ckan_packages_by_id.values()
            ),
            "dedup_dropped_count": len(ckan_dups_dropped),
            "dedup_dropped": ckan_dups_dropped,
            "relid_cantonese_hits": ckan_relid_hits,
            "datasets": list(ckan_packages_by_id.values()),
        },
        "legco_open_data": legco_results,
    }
    catalog_path = output_dir / "hksar_data_gov_civic_catalog.json"
    catalog_path.write_text(
        json.dumps(catalog_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # 4. Strict Clean-Room Tier-A Certificate Manifest
    # ------------------------------------------------------------------
    audit_report = firewall.validate_manifest(
        all_firewall_records,
        BuildMode.OPEN_WEIGHTS_COMMERCIAL,
        raise_on_violation=True,
    )

    manifest_payload = {
        "schema_version": "opendeaf.tier_a_cleanroom_manifest.v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "build_mode": BuildMode.OPEN_WEIGHTS_COMMERCIAL.value,
        "firewall_config": str(HK_CONFIG_PATH),
        "clean_room_certificate": {
            "passed": audit_report.passed,
            "manifest_sha256": audit_report.manifest_sha256,
            "total_certified_records": audit_report.total_datasets,
            "tier_counts": audit_report.tier_counts,
            "blocked_during_ingest_count": len(firewall_blocked_records),
            "blocked_during_ingest": firewall_blocked_records,
        },
        "counts": {
            "info_gov_rss_en_items": len(en_items),
            "info_gov_rss_zh_items": len(zh_items),
            "info_gov_paired_raw": len(pairs),
            "info_gov_full_body_fetched": press_full_body_ok,
            "info_gov_rss_fallback": press_full_body_fallback,
            "info_gov_dedup_kept": len(press_kept_rows),
            "info_gov_dedup_dropped": len(press_dropped_dups),
            "info_gov_relid_cantonese_rescued": press_relid_cantonese_hits,
            "info_gov_total_en_chars": sum(r["en"]["char_count"] for r in press_kept_rows),
            "info_gov_total_zh_chars": sum(r["zh"]["char_count"] for r in press_kept_rows),
            "data_gov_hk_queries_run": len(ckan_query_summaries),
            "data_gov_hk_combined_query_hits": (
                ckan_query_summaries[0].get("returned_rows", 0)
                if ckan_query_summaries
                else 0
            ),
            "data_gov_hk_unique_datasets": len(ckan_packages_by_id),
            "data_gov_hk_total_resources": catalog_payload["data_gov_hk"][
                "total_resource_count"
            ],
            "legco_hansard_records": len(legco_results["hansard_records"]),
            "legco_question_records": len(legco_results["question_records"]),
            "legco_endpoints_status": {
                k: {
                    "status": v.get("status"),
                    "http_status": v.get("http_status"),
                    "record_count": v.get("record_count", 0),
                }
                for k, v in legco_results["endpoints"].items()
            },
        },
        "dedup_audit": {
            "press_releases_dropped": press_dropped_dups,
            "data_gov_hk_dropped": ckan_dups_dropped,
            "legco_dropped": legco_results["dedup_dropped"],
        },
        "relid_audit": {
            "press_releases_zh_scored": len(pairs),
            "press_releases_cantonese_rescued": press_relid_cantonese_hits,
            "note": (
                "Official HKSAR press releases are predominantly Standard Written Chinese (zh-Hant-HK); "
                "CantoneseRescueReLID audits every ZH text and flags any colloquial HK Cantonese quotes."
            ),
            "data_gov_hk_cantonese_hits": ckan_relid_hits,
            "legco_cantonese_hits": legco_results["relid_cantonese_hits"],
        },
        "tls_verification_policy": {
            "tls_verification_always_enforced": True,
            "primary_ca_bundle": "certifi",
            "os_trust_store_fallback": "system /usr/bin/curl (SecureTransport AIA chain resolution, never -k/--insecure)",
            "legco_note": legco_results["tls_verification_note"],
        },
        "artifacts": {
            "hksar_bilingual_press_full.jsonl": {
                "path": str(press_jsonl_path),
                "bytes": press_jsonl_path.stat().st_size,
                "sha256": _file_sha256(press_jsonl_path),
                "line_count": len(press_kept_rows),
            },
            "hksar_data_gov_civic_catalog.json": {
                "path": str(catalog_path),
                "bytes": catalog_path.stat().st_size,
                "sha256": _file_sha256(catalog_path),
            },
        },
        "rss_feed_attributions": {
            "en": en_rss_payload.attribution.to_dict(),
            "zh": zh_rss_payload.attribution.to_dict(),
        },
        "certified_dataset_ids": list(audit_report.allowed_ids),
    }

    manifest_path = output_dir / "tier_a_cleanroom_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[DONE] Saved Tier-A clean-room corpus to {output_dir}", flush=True)
    print(f"       manifest_sha256={audit_report.manifest_sha256}", flush=True)
    return manifest_payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Harvest live Tier-A HKSAR civic open-data corpus."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory on external SSD volume.",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=0.25,
        help="Polite minimum interval between HTTP requests (seconds).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="Per-request HTTP timeout (seconds).",
    )
    args = parser.parse_args()
    harvest_civic_corpus(
        output_dir=args.output_dir,
        min_interval_sec=args.min_interval,
        timeout_sec=args.timeout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
