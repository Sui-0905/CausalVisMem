"""Multi-domain video manifest builder & step-boundary sharp keyframe extractor.

Design improvements over legacy step1_extract_frames.py:
1. Reuses local YouCook2 videos & official step timestamps (`youcookii_annotations_trainval.json`).
2. Selects diverse non-cooking repair/assembly & crafts/daily tasks from `COIN.json` with backup candidate pools
   (resilient to YouTube link rot).
3. Extracts step-boundary sharp keyframes (15% / 50% / 85% of each annotated step segment) so every frame carries
   an objective procedural progress label (`early_incomplete`, `mid_progress`, `target_complete`) and balanced frame count.
4. Stores ONLY POSIX relative paths.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import yaml

from .schemas import DomainType, StepSegment, VideoSource

ROOT = Path(__file__).resolve().parent.parent
LEGACY_DATA = ROOT.parent / "multimodal_memory_eval" / "data"


def load_config(cfg_path: Path = ROOT / "configs" / "default.yaml") -> Dict[str, Any]:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _video_actual_duration(video_path: Path) -> float:
    if not video_path.exists():
        return -1.0
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        return -1.0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    nframes = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    cap.release()
    return (nframes / fps) if fps > 0 else -1.0


def build_youcook2_scenarios(cfg: Dict[str, Any], n_scenarios: int) -> List[Dict[str, Any]]:
    """Build culinary scenarios from duration-verified local YouCook2 triplets (skips mismatched legacy files)."""
    sel_path = LEGACY_DATA / "selected_videos.json"
    ann_path = LEGACY_DATA / "youcookii_annotations_trainval.json"
    if not sel_path.exists() or not ann_path.exists():
        raise FileNotFoundError(f"Expected YouCook2 files in {LEGACY_DATA}")

    sel = json.loads(sel_path.read_text(encoding="utf-8"))["samples"]
    db = json.loads(ann_path.read_text(encoding="utf-8"))["database"]

    # Pick only triplets where all 3 local videos match YouCook2 annotated duration within 5.0 seconds
    verified_keys: List[str] = []
    for legacy_key in sorted(sel.keys()):
        vids = sel[legacy_key][:3]
        if len(vids) < 3:
            continue
        all_match = True
        for slot_i, vmeta in enumerate(vids, 1):
            rel_video = f"../multimodal_memory_eval/data/videos/{legacy_key}/video{slot_i}.mp4"
            actual = _video_actual_duration((ROOT / rel_video).resolve())
            expected = float(db.get(vmeta["video_id"], {}).get("duration", vmeta.get("duration", 0.0)))
            if actual <= 0 or abs(actual - expected) > 5.0:
                all_match = False
                break
        if all_match:
            verified_keys.append(legacy_key)

    if len(verified_keys) < n_scenarios:
        raise RuntimeError(f"Only {len(verified_keys)} duration-verified YouCook2 triplets found, need {n_scenarios}")

    scenarios = []
    for idx, legacy_key in enumerate(verified_keys[:n_scenarios], 1):
        vids = sel[legacy_key]
        sources: List[Dict[str, Any]] = []
        for slot_i, vmeta in enumerate(vids[:3], 1):
            vid = vmeta["video_id"]
            info = db.get(vid, {})
            anns = info.get("annotations", [])
            steps = [
                StepSegment(
                    step_idx=s_i,
                    label=str(a.get("sentence", f"step {s_i}")).strip(),
                    start_sec=float(a["segment"][0]),
                    end_sec=float(a["segment"][1]),
                ).model_dump()
                for s_i, a in enumerate(anns, 1)
                if "segment" in a and len(a["segment"]) == 2
            ]
            rel_video = f"../multimodal_memory_eval/data/videos/{legacy_key}/video{slot_i}.mp4"
            sources.append(
                {
                    "video_slot": f"video{slot_i}",
                    "dataset": "youcook2",
                    "video_id": vid,
                    "domain": "culinary",
                    "task_class": f"recipe_{vmeta.get('recipe_type', 'unknown')}",
                    "duration_sec": float(info.get("duration", vmeta.get("duration", 0.0))),
                    "local_video_rel": rel_video,
                    "local_exists": (ROOT / rel_video).resolve().exists(),
                    "steps": steps,
                    "backup_video_ids": [],
                }
            )
        scenarios.append(
            {
                "scenario_id": f"culinary_{idx:02d}",
                "domain": "culinary",
                "videos": sources,
            }
        )
    return scenarios


def _coin_candidates_by_class(
    coin_db: Dict[str, Any],
    preferred_classes: List[str],
    min_steps: int = 4,
    min_dur: float = 45.0,
    max_dur: float = 420.0,
) -> Dict[str, List[Tuple[str, Dict[str, Any]]]]:
    by_cls: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {c: [] for c in preferred_classes}
    pref_set = set(preferred_classes)
    for vid, info in coin_db.items():
        cls = info.get("class", "")
        if cls not in pref_set:
            continue
        dur = float(info.get("duration", 0.0) or 0.0)
        anns = info.get("annotation", [])
        if min_dur <= dur <= max_dur and len(anns) >= min_steps:
            by_cls[cls].append((vid, info))
    # Sort deterministically by video_id
    for c in by_cls:
        by_cls[c].sort(key=lambda x: x[0])
    return by_cls


def build_coin_scenarios(
    cfg: Dict[str, Any],
    domain: DomainType,
    n_scenarios: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Build non-cooking scenarios from COIN.json with backup video IDs per slot for resilient downloading."""
    coin_path = ROOT / "data" / "raw" / "COIN.json"
    if not coin_path.exists():
        raise FileNotFoundError(f"Missing {coin_path}. Download COIN.json first.")
    coin_db = json.loads(coin_path.read_text(encoding="utf-8"))["database"]
    pref_classes: List[str] = cfg["domains"][domain]["preferred_classes"]
    by_cls = _coin_candidates_by_class(coin_db, pref_classes)
    available_classes = [c for c in pref_classes if len(by_cls[c]) >= 3]
    if len(available_classes) < 3:
        raise RuntimeError(f"Not enough COIN classes for domain {domain}: {available_classes}")

    scenarios = []
    used_vids = set()
    for idx in range(1, n_scenarios + 1):
        # Pick 3 distinct classes per scenario (rotating across available classes)
        chosen_classes = [available_classes[(idx - 1 + j) % len(available_classes)] for j in range(3)]
        sources: List[Dict[str, Any]] = []
        for slot_i, cls in enumerate(chosen_classes, 1):
            pool = [(vid, info) for vid, info in by_cls[cls] if vid not in used_vids]
            rng.shuffle(pool)
            primary_vid, primary_info = pool[0]
            used_vids.add(primary_vid)
            backups = [vid for vid, _ in pool[1:12]]
            steps = [
                StepSegment(
                    step_idx=s_i,
                    label=str(a.get("label", f"step {s_i}")).strip(),
                    start_sec=float(a["segment"][0]),
                    end_sec=float(a["segment"][1]),
                ).model_dump()
                for s_i, a in enumerate(primary_info.get("annotation", []), 1)
                if "segment" in a and len(a["segment"]) == 2
            ]
            rel_video = f"data/videos/{domain}_{idx:02d}/video{slot_i}.mp4"
            sources.append(
                {
                    "video_slot": f"video{slot_i}",
                    "dataset": "coin",
                    "video_id": primary_vid,
                    "domain": domain,
                    "task_class": cls,
                    "duration_sec": float(primary_info.get("duration", 0.0)),
                    "local_video_rel": rel_video,
                    "local_exists": (ROOT / rel_video).exists(),
                    "steps": steps,
                    "backup_video_ids": backups,
                }
            )
        scenarios.append(
            {
                "scenario_id": f"{domain}_{idx:02d}",
                "domain": domain,
                "videos": sources,
            }
        )
    return scenarios


def build_manifest(preset: Optional[str] = None) -> Dict[str, Any]:
    cfg = load_config()
    preset_name = preset or cfg["preset"]
    pcfg = cfg["presets"][preset_name]
    n_per_dom = int(pcfg["scenarios_per_domain"])
    rng = random.Random(int(cfg["project"]["seed"]))

    scenarios = []
    scenarios.extend(build_youcook2_scenarios(cfg, n_per_dom))
    scenarios.extend(build_coin_scenarios(cfg, "repair_assembly", n_per_dom, rng))
    scenarios.extend(build_coin_scenarios(cfg, "crafts_daily", n_per_dom, rng))

    manifest = {
        "preset": preset_name,
        "seed": cfg["project"]["seed"],
        "total_scenarios": len(scenarios),
        "scenarios": scenarios,
    }
    out_path = ROOT / "data" / "manifests" / f"video_manifest_{preset_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def _sharpest_frame_near(
    cap: cv2.VideoCapture,
    target_sec: float,
    fps: float,
    total_frames: int,
    window_sec: float = 1.0,
) -> Optional[Tuple[Any, float]]:
    """Scan +/- window_sec around target_sec (5 probes) and return the sharpest frame."""
    best_frame = None
    best_var = -1.0
    offsets = [-window_sec, -window_sec * 0.5, 0.0, window_sec * 0.5, window_sec]
    for off in offsets:
        t = max(0.0, target_sec + off)
        fidx = min(total_frames - 1, max(0, int(round(t * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if var > best_var:
            best_var = var
            best_frame = frame
    return (best_frame, best_var) if best_frame is not None else None


def extract_step_keyframes(
    video_path: Path,
    steps: List[Dict[str, Any]],
    out_dir: Path,
    rel_positions: List[float] = (0.15, 0.50, 0.85),
    max_edge: int = 768,
    jpeg_quality: int = 85,
) -> List[Dict[str, Any]]:
    """Extract 3 sharp keyframes (early/mid/target) per annotated step segment."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage_names = ["early_incomplete", "mid_progress", "target_complete"]
    extracted: List[Dict[str, Any]] = []

    for step in steps:
        s_idx = int(step["step_idx"])
        start_s = float(step["start_sec"])
        end_s = float(step["end_sec"])
        dur = max(0.5, end_s - start_s)
        step_rels: List[str] = []
        for pos_i, rpos in enumerate(rel_positions):
            target_s = start_s + dur * rpos
            res = _sharpest_frame_near(cap, target_s, fps, total_frames, window_sec=min(1.0, dur * 0.15))
            if res is None:
                continue
            frame, blur_var = res
            h, w = frame.shape[:2]
            if max(h, w) > max_edge:
                scale = max_edge / float(max(h, w))
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            stage = stage_names[min(pos_i, len(stage_names) - 1)]
            fname = f"step{s_idx:02d}_{stage}.jpg"
            fpath = out_dir / fname
            cv2.imwrite(str(fpath), frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            rel = str(fpath.relative_to(ROOT)).replace("\\", "/")
            step_rels.append(rel)
            extracted.append(
                {
                    "frame_rel": rel,
                    "step_idx": s_idx,
                    "step_label": step["label"],
                    "progress_stage": stage,
                    "timestamp_sec": round(target_s, 2),
                    "blur_var": round(blur_var, 1),
                }
            )
        step["keyframe_rels"] = step_rels

    cap.release()
    return extracted


def _is_valid_video(video_path: Path) -> bool:
    if not video_path.exists() or video_path.stat().st_size < 20_000:
        return False
    cap = cv2.VideoCapture(str(video_path))
    ok = cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) > 10
    cap.release()
    return ok


def download_coin_video_with_fallback(
    video_entry: Dict[str, Any],
    coin_db: Dict[str, Any],
    extra_pool: Optional[List[str]] = None,
    claimed_ids: Optional[set] = None,
    claim_lock: Optional[threading.Lock] = None,
) -> Tuple[bool, str]:
    """Download a COIN video via yt-dlp (H.264 MP4 + node JS runtime), with automatic backup fallback."""
    out_path = ROOT / video_entry["local_video_rel"]
    if _is_valid_video(out_path):
        video_entry["local_exists"] = True
        return True, f"cached ({video_entry['video_id']})"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    candidates: List[str] = []
    for vid in [video_entry["video_id"]] + list(video_entry.get("backup_video_ids", [])) + list(extra_pool or []):
        if vid and vid not in seen:
            seen.add(vid)
            candidates.append(vid)

    last_err = "no candidates"
    for vid in candidates:
        if claimed_ids is not None and claim_lock is not None:
            with claim_lock:
                if vid in claimed_ids and vid != video_entry["video_id"]:
                    continue
        url = f"https://www.youtube.com/watch?v={vid}"
        cmd = [
            "yt-dlp",
            "--js-runtimes", "node",
            "--remote-components", "ejs:github",
            "--no-update",
            "-f", "bestvideo[height<=480][vcodec^=avc][ext=mp4]/18/best[height<=480][ext=mp4]/bestvideo[height<=720][vcodec^=avc][ext=mp4]/best[ext=mp4]/best",
            "-o", str(out_path),
            "--no-playlist",
            "--socket-timeout", "20",
            "--retries", "2",
            "--no-warnings",
            url,
        ]
        try:
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)
            if _is_valid_video(out_path):
                if claimed_ids is not None and claim_lock is not None:
                    with claim_lock:
                        claimed_ids.add(vid)
                if vid != video_entry["video_id"]:
                    info = coin_db[vid]
                    video_entry["video_id"] = vid
                    video_entry["duration_sec"] = float(info.get("duration", 0.0))
                    video_entry["steps"] = [
                        StepSegment(
                            step_idx=s_i,
                            label=str(a.get("label", f"step {s_i}")).strip(),
                            start_sec=float(a["segment"][0]),
                            end_sec=float(a["segment"][1]),
                        ).model_dump()
                        for s_i, a in enumerate(info.get("annotation", []), 1)
                        if "segment" in a and len(a["segment"]) == 2
                    ]
                video_entry["local_exists"] = True
                return True, f"downloaded ({vid})"
            last_err = f"invalid mp4 ({vid}): {(proc.stderr or '')[:140]}"
            if out_path.exists():
                out_path.unlink(missing_ok=True)
        except subprocess.CalledProcessError as e:
            err_tail = (e.stderr or e.stdout or str(e)).strip().splitlines()
            last_err = f"{vid}: {err_tail[-1][:140] if err_tail else str(e)[:120]}"
            if out_path.exists():
                out_path.unlink(missing_ok=True)
            continue
        except Exception as e:
            last_err = f"{vid}: {str(e)[:120]}"
            if out_path.exists():
                out_path.unlink(missing_ok=True)
            continue
    return False, last_err


def save_manifest(manifest: Dict[str, Any], preset_name: str) -> Path:
    out_path = ROOT / "data" / "manifests" / f"video_manifest_{preset_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def load_or_build_manifest(preset: Optional[str] = None, rebuild: bool = False) -> Dict[str, Any]:
    cfg = load_config()
    preset_name = preset or cfg["preset"]
    out_path = ROOT / "data" / "manifests" / f"video_manifest_{preset_name}.json"
    if out_path.exists() and not rebuild:
        manifest = json.loads(out_path.read_text(encoding="utf-8"))
        for sc in manifest.get("scenarios", []):
            for v in sc.get("videos", []):
                v["local_exists"] = _is_valid_video((ROOT / v["local_video_rel"]).resolve())
        return manifest
    return build_manifest(preset_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 3-domain video manifest, download COIN videos & extract keyframes.")
    parser.add_argument("--preset", default="causal_dev_test", choices=["pilot", "icme_sprint", "causal_dev_test", "full_sigir"])
    parser.add_argument("--rebuild-manifest", action="store_true", help="Rebuild manifest from scratch")
    parser.add_argument("--download-coin", action="store_true", help="Download missing COIN videos via yt-dlp with fallback")
    parser.add_argument("--workers", type=int, default=4, help="Parallel yt-dlp download workers")
    parser.add_argument("--extract-existing", action="store_true", help="Extract step-boundary keyframes for local videos")
    parser.add_argument("--force-extract", action="store_true", help="Re-extract keyframes even if frames_index.json exists")
    args = parser.parse_args()

    manifest = load_or_build_manifest(args.preset, rebuild=args.rebuild_manifest)
    print(f"Loaded manifest '{args.preset}': {manifest['total_scenarios']} scenarios")

    if args.download_coin:
        coin_path = ROOT / "data" / "raw" / "COIN.json"
        coin_db = json.loads(coin_path.read_text(encoding="utf-8"))["database"]
        # Build extra same-class fallback pools in case all 12 initial IDs are dead
        cls_to_ids: Dict[str, List[str]] = {}
        for vid, info in coin_db.items():
            dur = float(info.get("duration", 0.0) or 0.0)
            anns = info.get("annotation", [])
            if 45.0 <= dur <= 420.0 and len(anns) >= 4:
                cls_to_ids.setdefault(info.get("class", ""), []).append(vid)
        for c in cls_to_ids:
            cls_to_ids[c].sort()

        tasks = []
        for sc in manifest["scenarios"]:
            for v in sc["videos"]:
                if v["dataset"] == "coin":
                    tasks.append((sc["scenario_id"], v))

        print(f"Downloading/verifying {len(tasks)} COIN videos (workers={args.workers})...")
        ok_cnt = 0
        fail_list = []
        claimed_ids: set = set()
        claim_lock = threading.Lock()
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {}
            for sc_id, v in tasks:
                extra = cls_to_ids.get(v["task_class"], [])[:30]
                futs[ex.submit(download_coin_video_with_fallback, v, coin_db, extra, claimed_ids, claim_lock)] = (sc_id, v)
            for fut in as_completed(futs):
                sc_id, v = futs[fut]
                ok, msg = fut.result()
                if ok:
                    ok_cnt += 1
                    print(f"  [OK]   {sc_id}/{v['video_slot']} ({v['task_class']}): {msg}")
                else:
                    fail_list.append((sc_id, v["video_slot"], v["task_class"], msg))
                    print(f"  [FAIL] {sc_id}/{v['video_slot']} ({v['task_class']}): {msg}")
        save_manifest(manifest, args.preset)
        print(f"COIN download summary: {ok_cnt}/{len(tasks)} ready.")
        if fail_list:
            print("Failed slots:", fail_list)

    if args.extract_existing:
        cfg = load_config()
        kcfg = cfg["keyframe_extraction"]
        total_frames = 0
        for sc in manifest["scenarios"]:
            for v in sc["videos"]:
                vpath = (ROOT / v["local_video_rel"]).resolve()
                if not _is_valid_video(vpath):
                    continue
                fdir = ROOT / "data" / "frames" / sc["scenario_id"] / v["video_slot"]
                meta_path = fdir / "frames_index.json"
                if meta_path.exists() and not args.force_extract:
                    frames = json.loads(meta_path.read_text(encoding="utf-8"))
                    # Sync step keyframe_rels back into manifest
                    by_step: Dict[int, List[str]] = {}
                    for fr in frames:
                        by_step.setdefault(int(fr["step_idx"]), []).append(fr["frame_rel"])
                    for st in v["steps"]:
                        st["keyframe_rels"] = by_step.get(int(st["step_idx"]), [])
                    total_frames += len(frames)
                    continue
                frames = extract_step_keyframes(
                    vpath,
                    v["steps"],
                    fdir,
                    rel_positions=kcfg["relative_positions"],
                    max_edge=int(kcfg["max_image_edge"]),
                    jpeg_quality=int(kcfg["jpeg_quality"]),
                )
                total_frames += len(frames)
                meta_path.write_text(json.dumps(frames, indent=2, ensure_ascii=False), encoding="utf-8")
        save_manifest(manifest, args.preset)
        print(f"Total step-boundary keyframes ready across local videos: {total_frames}")

    for sc in manifest["scenarios"]:
        vinfo = ", ".join(
            f"{v['video_slot']}={v['task_class']}({len(v['steps'])} steps, "
            f"{sum(len(s.get('keyframe_rels', [])) for s in v['steps'])} frames, "
            f"local={'Y' if v['local_exists'] else 'N'})"
            for v in sc["videos"]
        )
        print(f"  {sc['scenario_id']:20s}: {vinfo}")


if __name__ == "__main__":
    main()
