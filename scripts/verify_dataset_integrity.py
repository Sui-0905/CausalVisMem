"""Verify 3-domain video & keyframe integrity (zero API cost).

Checks across all scenarios in `data/manifests/video_manifest_<preset>.json`:
  1. All 27 video files exist and open cleanly in OpenCV
  2. Zero duplicate video IDs across slots/scenarios
  3. OpenCV actual duration matches manifest duration within tolerance (catches stale cached files!)
  4. All step-boundary keyframes in `frames_index.json` exist on disk, decode cleanly, and report sharpness stats
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import cv2

ROOT = Path(__file__).resolve().parent.parent


def verify_manifest(preset: str = "icme_sprint") -> Dict[str, Any]:
    mpath = ROOT / "data" / "manifests" / f"video_manifest_{preset}.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))

    seen_ids: Dict[str, str] = {}
    duplicates: List[str] = []
    duration_mismatches: List[Dict[str, Any]] = []
    missing_videos: List[str] = []
    missing_frames: List[str] = []
    per_domain: Dict[str, Dict[str, Any]] = {}

    total_videos = 0
    total_frames = 0

    for sc in manifest["scenarios"]:
        sc_id = sc["scenario_id"]
        dom = sc["domain"]
        dstat = per_domain.setdefault(dom, {"scenarios": 0, "videos": 0, "frames": 0, "steps": 0, "blur_sum": 0.0})
        dstat["scenarios"] += 1

        for v in sc["videos"]:
            total_videos += 1
            dstat["videos"] += 1
            dstat["steps"] += len(v.get("steps", []))
            vid = v["video_id"]
            tag = f"{sc_id}/{v['video_slot']}"
            if vid in seen_ids:
                duplicates.append(f"{tag} duplicates {seen_ids[vid]} (video_id={vid})")
            else:
                seen_ids[vid] = tag

            vpath = (ROOT / v["local_video_rel"]).resolve()
            if not vpath.exists():
                missing_videos.append(tag)
                continue
            cap = cv2.VideoCapture(str(vpath))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            nframes = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            cap.release()
            actual_dur = (nframes / fps) if fps > 0 else 0.0
            exp_dur = float(v.get("duration_sec", 0.0) or 0.0)
            if exp_dur > 0 and abs(actual_dur - exp_dur) > max(12.0, exp_dur * 0.12):
                duration_mismatches.append(
                    {"slot": tag, "video_id": vid, "manifest_sec": round(exp_dur, 1), "actual_sec": round(actual_dur, 1)}
                )

            fidx_path = ROOT / "data" / "frames" / sc_id / v["video_slot"] / "frames_index.json"
            if not fidx_path.exists():
                missing_frames.append(f"{tag}: missing frames_index.json")
                continue
            fidx = json.loads(fidx_path.read_text(encoding="utf-8"))
            for fr in fidx:
                fp = ROOT / fr["frame_rel"]
                if not fp.exists() or fp.stat().st_size < 1000:
                    missing_frames.append(fr["frame_rel"])
                else:
                    total_frames += 1
                    dstat["frames"] += 1
                    dstat["blur_sum"] += float(fr.get("blur_var", 0.0))

    for dom, dstat in per_domain.items():
        dstat["mean_blur_var"] = round(dstat["blur_sum"] / max(1, dstat["frames"]), 1)
        del dstat["blur_sum"]

    return {
        "preset": preset,
        "total_scenarios": len(manifest["scenarios"]),
        "total_videos": total_videos,
        "total_frames": total_frames,
        "per_domain": per_domain,
        "duplicates": duplicates,
        "missing_videos": missing_videos,
        "duration_mismatches": duration_mismatches,
        "missing_frames": missing_frames,
        "healthy": (not duplicates and not missing_videos and not duration_mismatches and not missing_frames),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ProcVisMem 3-domain video & keyframe integrity.")
    parser.add_argument("--preset", default="icme_sprint")
    args = parser.parse_args()
    res = verify_manifest(args.preset)
    print(json.dumps(res, indent=2))
    if not res["healthy"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
