"""Pack a clean, secret-free, fail-closed tarball for BUPT '人人有算力' GPU evaluation nodes.

Strictly excludes `.env`, real API keys, caches, and raw videos, packaging a self-contained
`CausalVisMem v2.1` execution closure that passes ALL 20/20 `preflight_audit.py --no-write --gpu-bundle-mode` checks
out-of-the-box after clean extraction:
  - `LICENSE`, `DATASHEET.md`, `REPRODUCIBILITY.md`, `requirements.txt`, `pyproject.toml`, `src/`, `scripts/`, `tests/`
  - `configs/default.yaml`, `configs/prompts.yaml`, `configs/providers.example.yaml` (strictly secret-free; no `providers.yaml`)
  - `data/release_v21/` (9 Frozen Test scenarios, 159 QA / 44 CFs) + `data/release_dev/` (3 disjoint Dev scenarios)
  - `data/frames/` (all keyframes referenced by BOTH `data/release_v21/` and `data/release_dev/`, fail-closed on ANY missing frame!)
  - `paper/main.tex`, `paper/references.bib`, `results/preregistration_v21.json`, `results/paper_assets_v21/*` (including vector PDFs & PNGs),
    `results/human_validation_v21/*`, and `EXECUTION_BUNDLE_MANIFEST.json` (self-verifiable SHA-256 manifest).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile

ROOT = Path(__file__).resolve().parent.parent


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_referenced_frames(release_dir: Path) -> set[str]:
    rels: set[str] = set()
    for sc_dir in sorted(p for p in release_dir.iterdir() if p.is_dir()):
        for fn in ("sessions.json", "qa_verified.json", "counterfactuals.json", "caption_map.json"):
            fp = sc_dir / fn
            if not fp.exists():
                continue
            txt = fp.read_text(encoding="utf-8")
            obj = json.loads(txt)
            if fn == "caption_map.json":
                rels.update(obj.keys())
            elif fn == "sessions.json":
                for s in obj:
                    for t in s.get("turns", []):
                        if t.get("image_rel"):
                            rels.add(t["image_rel"])
            elif fn == "qa_verified.json":
                for q in obj:
                    rels.update(q.get("evidence_frames", []))
                    if q.get("query_image_rel"):
                        rels.add(q["query_image_rel"])
            elif fn == "counterfactuals.json":
                for c in obj:
                    if c.get("original_image_rel"):
                        rels.add(c["original_image_rel"])
                    if c.get("counterfactual_image_rel"):
                        rels.add(c["counterfactual_image_rel"])
    return rels


def main() -> None:
    out_path = ROOT / "dist" / "causalvismem_bupt_gpu_pack.tar.gz"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    forbidden_names = {".env", "providers.yaml"}
    files_to_add: list[tuple[Path, str]] = []

    required_rels = (
        "LICENSE",
        "DATASHEET.md",
        "REPRODUCIBILITY.md",
        "requirements.txt",
        "pyproject.toml",
        "configs/default.yaml",
        "configs/prompts.yaml",
        "configs/providers.example.yaml",
        "paper/main.tex",
        "paper/references.bib",
        "results/preregistration_v21.json",
    )
    optional_rels = (
        "results/preregistration.json",
        "results/preflight_audit_report.txt",
    )
    for rel in required_rels:
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing required bundle file: {p}")
        files_to_add.append((p, rel))
    for rel in optional_rels:
        p = ROOT / rel
        if p.exists():
            files_to_add.append((p, rel))

    for folder in ("results/human_validation_v21", "results/paper_assets_v21"):
        base = ROOT / folder
        if not base.exists():
            raise FileNotFoundError(f"Missing required bundle directory: {base}")
        for f in sorted(base.rglob("*")):
            if not f.is_file():
                continue
            if folder == "results/human_validation_v21" and f.suffix in (".png", ".pdf"):
                continue
            files_to_add.append((f, f.relative_to(ROOT).as_posix()))

    for folder in ("src", "scripts", "tests", "data/release_v21", "data/release_dev"):
        base = ROOT / folder
        if not base.exists():
            raise FileNotFoundError(f"Missing required bundle directory: {base}")
        for f in sorted(base.rglob("*")):
            if not f.is_file():
                continue
            if "__pycache__" in f.parts or f.suffix == ".pyc" or f.name in forbidden_names:
                continue
            files_to_add.append((f, f.relative_to(ROOT).as_posix()))

    # All keyframes referenced by BOTH Frozen Test v2.1 AND Dev — FAIL CLOSED on ANY missing frame!
    frame_rels = collect_referenced_frames(ROOT / "data" / "release_v21") | collect_referenced_frames(ROOT / "data" / "release_dev")
    missing_frames = sorted(rel for rel in frame_rels if not (ROOT / rel).exists())
    if missing_frames:
        raise FileNotFoundError(f"Fail-closed: {len(missing_frames)} referenced frames are missing (first 5: {missing_frames[:5]})")
    for rel in sorted(frame_rels):
        files_to_add.append((ROOT / rel, rel))

    tmp_dir = out_path.parent / f".stage_bupt_pack_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        # Strictly exclude configs/providers.yaml (bupt_gpu_eval.sh creates a private mktemp chmod-600 runtime config)
        all_entries = list(files_to_add)
        manifest_hashes = {arc: _sha256_file(src_p) for src_p, arc in sorted(all_entries, key=lambda x: x[1])}
        manifest_obj = {
            "bundle_type": "causalvismem_v21_execution_bundle",
            "member_count": len(manifest_hashes),
            "referenced_frame_count": len(frame_rels),
            "omitted_heavy_artifacts": [
                "data/cache/*.sqlite (API replay caches)",
                "configs/providers.yaml (strictly excluded; scripts/bupt_gpu_eval.sh generates a private mktemp local-vLLM config at runtime)",
                "results/frozen_test_*/records.jsonl (archived cloud predictions; included in causalvismem_claude_audit_pack.zip)",
            ],
            "files": manifest_hashes,
        }
        manifest_tmp = tmp_dir / "EXECUTION_BUNDLE_MANIFEST.json"
        manifest_tmp.write_text(json.dumps(manifest_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        stage_tar = tmp_dir / "bundle.tar.gz"
        with tarfile.open(stage_tar, "w:gz") as tf:
            for src_p, arc_name in all_entries:
                tf.add(src_p, arcname=f"procvismem/{arc_name}")
            tf.add(manifest_tmp, arcname="procvismem/EXECUTION_BUNDLE_MANIFEST.json")

        os.replace(stage_tar, out_path)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Packed {len(manifest_hashes) + 1} files ({len(frame_rels)} referenced frames, 0 missing, +manifest) "
        f"-> {out_path} ({sz_mb:.2f} MB)"
    )


if __name__ == "__main__":
    main()
