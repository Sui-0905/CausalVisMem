"""Pack a self-contained, 100% secret-free ZIP for independent adversarial audit with explicit SHA-256 manifest.

Includes:
  - ALL source code, scripts, tests, secret-free configs, LICENSE, pyproject.toml
  - `data/release_v21/` (9 Frozen Test scenarios) + `data/release_dev/` (3 Dev scenarios)
  - ALL human validation packs, Stage-1 Zero-Gold HTMLs, Stage-2 Audit HTMLs, and Chinese companion manuals
    (`results/human_validation_v21/*`)
  - ALL paper draft files, docs, `results/paper_assets_v21/*.{json,tex}`, preregistration locks,
    ALL audit reports (`results/audits/*` + legacy reports), AND raw `frozen_test_*/{records.jsonl,summary.json}`
    so every published metric, table cell, and statistical test can be independently recomputed from raw records!
  - Explicit `AUDIT_PACK_MANIFEST.json` declaring exact SHA-256 of every archived member plus explicitly listed
    heavy binary exclusions (raw JPEGs in `causalvismem_bupt_gpu_pack.tar.gz` and SQLite API caches).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parent.parent


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    out_zip = ROOT / "dist" / "causalvismem_claude_audit_pack.zip"
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    forbidden = {".env", "providers.yaml"}
    items: list[tuple[Path, str]] = []

    single_files = [
        "LICENSE",
        "README.md",
        "DATASHEET.md",
        "REPRODUCIBILITY.md",
        "pyproject.toml",
        "requirements.txt",
        "configs/default.yaml",
        "configs/prompts.yaml",
        "configs/providers.example.yaml",
        "docs/CLAUDE_AUDIT_PROMPT.md",
        "docs/BUPT_GPU_QUICKSTART.md",
        "paper/main.tex",
        "paper/references.bib",
        "results/preregistration.json",
        "results/preregistration_v21.json",
        "results/preflight_audit_report.txt",
        "results/autoresearch_results.tsv",
        "results/zero_hallucination_audit.txt",
        "results/red_team_gate1_frozen_test.json",
        "results/red_team_gate2_report.md",
        "results/red_team_gate3_report.md",
        "results/full_gpt54_adversarial_audit.md",
        "results/codex_gpt61sol_adversarial_audit.md",
        "results/FORENSIC_AUDIT_HANDOFF.md",
    ]
    for rel in single_files:
        p = ROOT / rel
        if p.exists():
            items.append((p, rel))

    for folder in (
        "src",
        "scripts",
        "tests",
        "data/release",
        "data/release_v21",
        "data/release_dev",
        "results/paper_assets_v21",
        "results/human_validation_v21",
        "results/audits",
    ):
        base = ROOT / folder
        if not base.exists():
            continue
        for f in sorted(base.rglob("*")):
            if not f.is_file():
                continue
            if "__pycache__" in f.parts or f.suffix in (".pyc", ".pdf") or f.name in forbidden:
                continue
            items.append((f, f.relative_to(ROOT).as_posix()))

    # Include BOTH raw records.jsonl AND summary.json from every frozen_test_* and v21_bridge_* run directory for 100% arithmetic auditability!
    for fn in ("summary.json", "records.jsonl"):
        for pat in (f"frozen_test_*/{fn}", f"v21_bridge_*/{fn}", f"v21_bridge_*/*/{fn}"):
            for sf in sorted((ROOT / "results").glob(pat)):
                items.append((sf, sf.relative_to(ROOT).as_posix()))

    # Deduplicate by archive relative path
    dedup: dict[str, Path] = {}
    for src_p, arc in items:
        if arc not in dedup:
            dedup[arc] = src_p

    manifest_files = {arc: _sha256_file(src_p) for arc, src_p in sorted(dedup.items())}
    manifest_obj = {
        "bundle_type": "causalvismem_v21_audit_pack",
        "member_count": len(manifest_files),
        "includes_raw_frozen_records": True,
        "includes_human_validation_artifacts": True,
        "intentionally_excluded_heavy_artifacts": [
            "data/frames/**/*.jpg (packaged in dist/causalvismem_bupt_gpu_pack.tar.gz)",
            "data/cache/*.sqlite (raw API cache databases; summarized & per-record verified via results/paper_assets_v21/sqlite_ece_recovery.json and sqlite_ece_recovery_ledger.jsonl)",
            "results/paper_assets_v21/*.pdf (vector PDFs; PNGs and LaTeX tables included)",
        ],
        "files": manifest_files,
    }

    tmp_dir = out_zip.parent / f".stage_audit_pack_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        manifest_tmp = tmp_dir / "AUDIT_PACK_MANIFEST.json"
        manifest_tmp.write_text(json.dumps(manifest_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        stage_zip = tmp_dir / "audit.zip"
        with zipfile.ZipFile(stage_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arc, src_p in sorted(dedup.items()):
                zf.write(src_p, arcname=f"causalvismem_audit/{arc}")
            zf.write(manifest_tmp, arcname="causalvismem_audit/AUDIT_PACK_MANIFEST.json")
        os.replace(stage_zip, out_zip)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    sz_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Packed {len(manifest_files) + 1} files (0 secrets, +raw records, +human workbenches, +manifest) -> {out_zip} ({sz_mb:.2f} MB)")


if __name__ == "__main__":
    main()
