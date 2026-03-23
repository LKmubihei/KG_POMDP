#!/usr/bin/env python3
"""Benchmark Detic vocabulary configs on an AI2-THOR scene.

Tests three configs on the same set of frames collected by walking through
every room in the scene:

  Config A — LVIS 1203 classes,  threshold = 0.15  (current default)
  Config B — Custom scene vocab, threshold = 0.15
  Config C — Custom scene vocab, threshold = 0.10

Ground truth for "what should be visible" = AI2-THOR simulator oracle
(obj['visible'] == True) at each scanned position.

Usage:
    DISPLAY=:0 PYTHONPATH=src:epog-main \\
        .venv/bin/python tools/test_detic_custom_vocab.py \\
        [--task prepare_breakfast] [--scene 4]
"""

from __future__ import annotations

import argparse
import sys
import os
from collections import defaultdict
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np

sys.path.insert(0, "src")
sys.path.insert(0, "epog-main")

# ---------------------------------------------------------------------------
# Structural / non-object categories to skip
# ---------------------------------------------------------------------------
_SKIP_CATS = {"room", "house", "Blocks", "Wall", "Floor", "Ceiling",
               "RoofTop", "Doorway", "window", "Window"}

# Receptacles / furniture that Detic maps poorly — still included in analysis
_STRUCTURAL_RECEPTACLES = {
    "CounterTop", "DiningTable", "SideTable", "Desk", "Sofa", "Chair",
    "Bed", "Bathtub", "Sink", "Toilet", "ShowerCurtain", "Refrigerator",
    "Microwave", "Toaster", "CoffeeMachine", "Drawer", "Cabinet", "Safe",
    "ShelvingUnit", "Dresser", "Mirror", "Painting", "Television",
    "FloorLamp", "DeskLamp", "Fridge", "GarbageCan",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="prepare_breakfast")
    p.add_argument("--scene", type=int, default=4)
    p.add_argument("--n-rotations", type=int, default=4,
                   help="rotation steps per position (evenly spaced 360°)")
    p.add_argument("--n-positions", type=int, default=4,
                   help="number of scan positions per room (sampled on grid)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Scene graph helpers
# ---------------------------------------------------------------------------

def get_scene_categories(state_graph) -> List[str]:
    """Return sorted list of AI2-THOR categories present in the scene graph."""
    cats: Set[str] = set()
    for nid, node in state_graph.node_dict.items():
        try:
            c = node.category
            if c and c not in _SKIP_CATS and not node.is_room():
                cats.add(c)
        except Exception:
            pass
    return sorted(cats)


def get_room_nodes(state_graph) -> list:
    return [n for n in state_graph.node_dict.values()
            if hasattr(n, "is_room") and n.is_room()]


# ---------------------------------------------------------------------------
# Frame collection
# ---------------------------------------------------------------------------

def _nearest_reachable(reachable: list, tx: float, tz: float) -> dict:
    """Return the reachable grid position nearest to (tx, tz)."""
    best = min(reachable, key=lambda p: (p["x"] - tx) ** 2 + (p["z"] - tz) ** 2)
    return best


def collect_frames(
    controller,
    state_graph,
    n_positions: int = 4,
    n_rotations: int = 4,
) -> List[Tuple[np.ndarray, Set[str]]]:
    """Walk through every room; return list of (bgr_frame, oracle_visible_cats)."""
    evt = controller.step("GetReachablePositions")
    reachable = evt.metadata.get("actionReturn", []) or []
    if not reachable:
        print("[WARN] GetReachablePositions returned empty list — using agent start position")

    agent_y = controller.last_event.metadata["agent"]["position"]["y"]
    yaw_step = 360 // n_rotations

    frames_data: List[Tuple[np.ndarray, Set[str]]] = []

    rooms = get_room_nodes(state_graph)
    print(f"\nCollecting frames: {len(rooms)} rooms × {n_positions} positions "
          f"× {n_rotations} rotations = "
          f"{len(rooms) * n_positions * n_rotations} frames")

    for room in rooms:
        try:
            rx, _, rz = room.position  # (x, y, z)
        except Exception:
            continue

        # Sample n_positions nearby grid cells
        dists = sorted(reachable, key=lambda p: (p["x"] - rx) ** 2 + (p["z"] - rz) ** 2)
        scan_pts = dists[:n_positions] if dists else [{"x": rx, "y": agent_y, "z": rz}]

        for pt in scan_pts:
            evt = controller.step(
                "TeleportFull",
                position={"x": pt["x"], "y": agent_y, "z": pt["z"]},
                rotation={"x": 0, "y": 0, "z": 0},
                horizon=0,
                standing=True,
            )
            if not evt.metadata.get("lastActionSuccess", False):
                # Try plain Teleport
                evt = controller.step(
                    "Teleport",
                    position={"x": pt["x"], "y": agent_y, "z": pt["z"]},
                )

            for r in range(n_rotations):
                if r > 0:
                    evt = controller.step("RotateRight", degrees=yaw_step)

                frame_rgb = getattr(evt, "frame", None)
                if frame_rgb is None:
                    continue

                oracle_cats: Set[str] = set()
                for obj in evt.metadata.get("objects", []):
                    if obj.get("visible", False):
                        oracle_cats.add(obj["objectType"])

                bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

                # Also collect a lower-half crop (surface objects are bottom-of-frame)
                h = bgr.shape[0]
                crop_bgr = bgr[h // 2:, :]
                scale = max(1.0, 600.0 / float(min(crop_bgr.shape[:2])))
                nw = int(round(crop_bgr.shape[1] * scale))
                nh = int(round(crop_bgr.shape[0] * scale))
                surface_bgr = cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

                frames_data.append((bgr, oracle_cats))
                frames_data.append((surface_bgr, oracle_cats))  # same oracle, surface crop

    return frames_data


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

def run_config(
    detector,
    frames_data: List[Tuple[np.ndarray, Set[str]]],
    scene_cats: List[str],
    label: str,
) -> dict:
    """Run detector on all frames. Return stats dict."""
    # Aggregate per-category: max detection score across all frames
    max_score: Dict[str, float] = defaultdict(float)
    # oracle: how many frames was the category visible?
    oracle_frames: Dict[str, int] = defaultdict(int)

    total_frames = len(frames_data)
    for i, (bgr, oracle_cats) in enumerate(frames_data):
        if i % 10 == 0:
            print(f"  [{label}] frame {i+1}/{total_frames} ...", end="\r", flush=True)
        detected = detector.detect_all(bgr)
        for cat, score in detected.items():
            if score > max_score[cat]:
                max_score[cat] = score
        for cat in oracle_cats:
            oracle_frames[cat] += 1

    print()  # newline after progress

    # Build report
    all_cats = sorted(set(scene_cats) | set(max_score.keys()))

    tp = fn = fp = 0
    rows = []
    for cat in all_cats:
        in_scene = cat in scene_cats
        n_vis = oracle_frames.get(cat, 0)
        score = max_score.get(cat, 0.0)
        detected = score > 0

        if in_scene and n_vis > 0 and detected:
            tp += 1; status = "TP"
        elif in_scene and n_vis > 0 and not detected:
            fn += 1; status = "FN"
        elif detected and not in_scene:
            fp += 1; status = "FP*"
        else:
            status = "-"

        if status != "-":
            rows.append((cat, in_scene, n_vis, score, status))

    return {
        "label": label,
        "tp": tp, "fn": fn, "fp": fp,
        "rows": rows,
        "total_oracle_visible": tp + fn,
    }


def print_result(r: dict) -> None:
    label = r["label"]
    tp, fn, fp = r["tp"], r["fn"], r["fp"]
    total = r["total_oracle_visible"]
    recall = tp / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

    print(f"\n{'='*65}")
    print(f"  {label}")
    print(f"{'='*65}")
    print(f"  {'Category':<22} {'OracleVis':<11} {'Score':<8} {'Status'}")
    print(f"  {'-'*60}")
    for cat, in_scene, n_vis, score, status in sorted(r["rows"], key=lambda x: x[-1]):
        marker = "" if status == "TP" else ("  ← MISSED" if status == "FN" else "  ← FALSE POS")
        print(f"  {cat:<22} {n_vis:<11} {score:<8.3f} {status}{marker}")
    print(f"\n  TP={tp}  FN={fn}  FP={fp}")
    print(f"  Recall (oracle-visible):    {recall:.1%}  ({tp}/{total})")
    print(f"  Precision (all detections): {precision:.1%}  ({tp}/{tp+fp})")


def print_comparison(results: list) -> None:
    print(f"\n{'='*65}")
    print("  COMPARISON SUMMARY")
    print(f"{'='*65}")
    print(f"  {'Config':<35} {'Recall':>8} {'Precision':>11} {'TP':>5} {'FN':>5} {'FP':>5}")
    print(f"  {'-'*63}")
    for r in results:
        total = r["total_oracle_visible"]
        tp, fn, fp = r["tp"], r["fn"], r["fp"]
        recall = tp / total if total > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        print(f"  {r['label']:<35} {recall:>8.1%} {precision:>11.1%} {tp:>5} {fn:>5} {fp:>5}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    print(f"\n[Detic Custom Vocab Benchmark]")
    print(f"  Task: {args.task}  Scene: {args.scene}")

    # ------------------------------------------------------------------
    # 1. Init AI2-THOR via ProcEnv
    # ------------------------------------------------------------------
    from epog.envs.proc_env import ProcEnv

    file_dir = f"data/task/{args.task}"
    print(f"\nLoading scene {args.scene} from {file_dir} ...")
    proc_env = ProcEnv(file_dir=file_dir, scene_id=args.scene)

    state_graph = proc_env.state_graph
    controller = proc_env.controller

    # ------------------------------------------------------------------
    # 2. Scene categories
    # ------------------------------------------------------------------
    scene_cats = get_scene_categories(state_graph)
    print(f"\nScene categories ({len(scene_cats)}):")
    print("  " + ", ".join(scene_cats))

    from kg_adapt.perception.detic_detector import _AI2THOR_TO_LVIS
    no_lvis = [c for c in scene_cats if not _AI2THOR_TO_LVIS.get(c)]
    if no_lvis:
        print(f"\n[NOTE] Categories with NO LVIS mapping (will never be detected):")
        print(f"  {no_lvis}")

    # ------------------------------------------------------------------
    # 3. Collect frames (oracle mode — same frames for all 3 configs)
    # ------------------------------------------------------------------
    frames_data = collect_frames(
        controller, state_graph,
        n_positions=args.n_positions,
        n_rotations=args.n_rotations,
    )
    print(f"\nCollected {len(frames_data)} frames total (incl. surface crops)")

    # ------------------------------------------------------------------
    # 4. Init Detic (score_thresh doesn't matter at load time since we
    #    override it dynamically; start with 0.15)
    # ------------------------------------------------------------------
    print("\nLoading Detic model ...")
    from kg_adapt.perception.detic_detector import DeticDetector
    detector = DeticDetector(score_thresh=0.15)

    results = []

    # --- Config A: LVIS 1203 @ 0.15 ---
    print("\n[Config A] LVIS 1203 classes, threshold=0.15")
    detector.reset_vocabulary()
    detector.set_score_thresh(0.15)
    rA = run_config(detector, frames_data, scene_cats, "A — LVIS 1203,       thresh=0.15")
    print_result(rA)
    results.append(rA)

    # --- Config B: Custom scene vocab @ 0.15 ---
    print("\n[Config B] Custom scene vocab, threshold=0.15")
    n_scene = detector.set_vocabulary(scene_cats)
    detector.set_score_thresh(0.15)
    rB = run_config(detector, frames_data, scene_cats,
                    f"B — Scene-specific ({n_scene} LVIS), thresh=0.15")
    print_result(rB)
    results.append(rB)

    # --- Config C: Custom scene vocab @ 0.10 ---
    print("\n[Config C] Custom scene vocab, threshold=0.10")
    detector.set_score_thresh(0.10)
    rC = run_config(detector, frames_data, scene_cats,
                    f"C — Scene-specific ({n_scene} LVIS), thresh=0.10")
    print_result(rC)
    results.append(rC)

    # --- Config D: AI2-THOR universal vocab @ 0.15 ---
    print("\n[Config D] Universal AI2-THOR vocab (~all iTHOR categories), threshold=0.15")
    n_ai2thor = detector.set_ai2thor_vocabulary()
    detector.set_score_thresh(0.15)
    rD = run_config(detector, frames_data, scene_cats,
                    f"D — AI2-THOR universal ({n_ai2thor} LVIS), thresh=0.15")
    print_result(rD)
    results.append(rD)

    # ------------------------------------------------------------------
    # 5. Comparison table
    # ------------------------------------------------------------------
    print_comparison(results)

    # Per-category breakdown: which FN in A become TP in B or C?
    fn_A = {cat for cat, _, n_vis, score, status in rA["rows"] if status == "FN"}
    tp_B = {cat for cat, _, n_vis, score, status in rB["rows"] if status == "TP"}
    tp_C = {cat for cat, _, n_vis, score, status in rC["rows"] if status == "TP"}
    tp_D = {cat for cat, _, n_vis, score, status in rD["rows"] if status == "TP"}

    rescued_B = fn_A & tp_B
    rescued_C = fn_A & tp_C
    rescued_D = fn_A & tp_D

    if rescued_B or rescued_C or rescued_D:
        print(f"\n  Objects FN in A (LVIS 1203) rescued by custom/universal vocab:")
        print(f"    B scene-specific thresh=0.15: {sorted(rescued_B) or 'none'}")
        print(f"    C scene-specific thresh=0.10: {sorted(rescued_C) or 'none'}")
        print(f"    D AI2-THOR universal thresh=0.15: {sorted(rescued_D) or 'none'}")
    else:
        print(f"\n  No additional objects rescued by custom/universal vocab.")


if __name__ == "__main__":
    main()
