"""Measure Detic coverage from anchor-local scans only.

This probe answers:
1. If we scan every known anchor locally (inspect/open), how many true objects
   become visible to the current Detic-backed KG pipeline?
2. Among missed objects, how many are ultimately supported by a room floor
   rather than a named anchor?
3. How many floor patches per room would be needed to cover those room-level
   object positions under a simple radius-based clustering heuristic?

Usage:
    DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python \
        experiments/anchor_scan_coverage.py --task prepare_breakfast --scene-id 4
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Tuple


OPENABLE_CATEGORIES = {
    "Refrigerator", "Drawer", "Cabinet", "Microwave", "Safe", "Fridge",
}


def _is_object_node(node: Any, base_ids: set[int]) -> bool:
    return (node.id not in base_ids) and (not node.is_room()) and (not node.is_virtual())


def _root_support_info(sg: Any, node_id: int, base_ids: set[int]) -> Dict[str, Any]:
    """Follow parent edges until the object reaches a base node."""
    current = node_id
    visited: set[int] = set()
    path: List[int] = [node_id]
    while current in sg.edge_dict and current not in visited:
        visited.add(current)
        parent_id = sg.edge_dict[current].parent_id
        path.append(parent_id)
        parent_node = sg.node_dict.get(parent_id)
        if parent_node is None:
            break
        if parent_id in base_ids:
            support_type = "room" if parent_node.is_room() else "anchor"
            room_id = parent_id if parent_node.is_room() else sg.get_parent_room_id(parent_id)
            room_node = sg.node_dict.get(room_id)
            return {
                "support_type": support_type,
                "support_id": parent_id,
                "support_category": parent_node.category,
                "room_id": room_id,
                "room_type": room_node.room_type if room_node is not None and room_node.is_room() else None,
                "path": path,
            }
        current = parent_id
    return {
        "support_type": "unknown",
        "support_id": None,
        "support_category": None,
        "room_id": None,
        "room_type": None,
        "path": path,
    }


def _cluster_points(points: Iterable[Tuple[float, float]], radius: float) -> List[Tuple[float, float]]:
    """Greedy radius clustering used only for floor-patch count estimation."""
    centers: List[Tuple[float, float]] = []
    for x, z in points:
        if not centers:
            centers.append((x, z))
            continue
        if min(math.dist((x, z), center) for center in centers) > radius:
            centers.append((x, z))
    return centers


def _summarise_detection(
    *,
    sg: Any,
    working_kg: Any,
    all_true_objects: List[Any],
    base_ids: set[int],
    mappable_object_ids: set[str],
    floor_patch_radius: float,
) -> Dict[str, Any]:
    detected_object_ids = {
        node.id
        for node in working_kg.get_all_nodes()
        if node.attributes.get("subtype") == "object"
    }

    all_true_object_ids = {str(node.id) for node in all_true_objects}
    detected_all = detected_object_ids & all_true_object_ids
    detected_mappable = detected_object_ids & mappable_object_ids
    missed_mappable = sorted(mappable_object_ids - detected_object_ids, key=int)

    missed_records: List[Dict[str, Any]] = []
    room_level_points: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    support_stats: Dict[str, Dict[str, int]] = {
        "anchor": {"total": 0, "detected": 0},
        "room": {"total": 0, "detected": 0},
        "unknown": {"total": 0, "detected": 0},
    }

    for node in all_true_objects:
        node_id = str(node.id)
        support = _root_support_info(sg, node.id, base_ids)
        support_type = support["support_type"]
        if node_id in mappable_object_ids:
            support_stats[support_type]["total"] += 1
            if node_id in detected_object_ids:
                support_stats[support_type]["detected"] += 1
        if node_id not in missed_mappable:
            continue
        record = {
            "object_id": node_id,
            "category": node.category,
            **support,
        }
        missed_records.append(record)
        if support_type == "room":
            x, _y, z = node.position
            room_level_points[str(support["room_id"])].append((float(x), float(z)))

    floor_patch_suggestion: List[Dict[str, Any]] = []
    for room_id, points in sorted(room_level_points.items(), key=lambda item: int(item[0])):
        centers = _cluster_points(points, radius=floor_patch_radius)
        room_node = sg.node_dict.get(int(room_id))
        floor_patch_suggestion.append({
            "room_id": room_id,
            "room_type": room_node.room_type if room_node is not None and room_node.is_room() else None,
            "room_level_missed_objects": len(points),
            "suggested_floor_patches": len(centers),
            "patch_radius_m": floor_patch_radius,
            "cluster_centers_xz": [[round(x, 2), round(z, 2)] for x, z in centers],
        })

    return {
        "n_true_objects_all": len(all_true_object_ids),
        "n_true_objects_mappable": len(mappable_object_ids),
        "n_detected_all": len(detected_all),
        "n_detected_mappable": len(detected_mappable),
        "coverage_all": round(len(detected_all) / max(1, len(all_true_object_ids)), 3),
        "coverage_mappable": round(len(detected_mappable) / max(1, len(mappable_object_ids)), 3),
        "support_stats": support_stats,
        "floor_patch_suggestion": floor_patch_suggestion,
        "missed_mappable_objects": missed_records,
    }


def run_probe(
    *,
    task_dir: str,
    scene_id: int,
    detic_score_thresh: float,
    floor_patch_radius: float,
) -> Dict[str, Any]:
    from kg_adapt.env.ai2thor_env import AI2THOREnv
    from kg_adapt.perception.detic_detector import _AI2THOR_TO_LVIS

    env = AI2THOREnv(
        file_dir=task_dir,
        scene_id=scene_id,
        use_detic=True,
        detic_score_thresh=detic_score_thresh,
    )
    try:
        env.reset()
        initial_kg = env.get_initial_kg()
        working_kg = env.get_initial_kg()
        sg = env._proc_env.state_graph
        base_ids = set(sg.get_base_nodes_id())

        anchor_nodes = [
            node for node in initial_kg.get_all_nodes()
            if node.attributes.get("subtype") != "room"
        ]
        anchor_nodes.sort(key=lambda node: (node.attributes.get("category", ""), node.id))

        scanned_actions: List[Dict[str, str]] = []
        for node in anchor_nodes:
            category = node.attributes.get("category", "")
            if category in OPENABLE_CATEGORIES:
                action = {"action": "OpenObject", "object": str(node.id)}
            else:
                action = {"action": "InspectObject", "object": str(node.id)}
            obs = env.execute(action)
            working_kg.update(obs)
            scanned_actions.append({
                "anchor_id": str(node.id),
                "anchor_category": category,
                "action": action["action"],
            })

        detected_object_ids = {
            node.id
            for node in working_kg.get_all_nodes()
            if node.attributes.get("subtype") == "object"
        }

        all_true_objects: List[Any] = [
            node for node in sg.node_dict.values()
            if _is_object_node(node, base_ids)
        ]
        all_true_object_ids = {str(node.id) for node in all_true_objects}
        mappable_object_ids = {
            str(node.id)
            for node in all_true_objects
            if node.category in _AI2THOR_TO_LVIS
        }

        summary = _summarise_detection(
            sg=sg,
            working_kg=working_kg,
            all_true_objects=all_true_objects,
            base_ids=base_ids,
            mappable_object_ids=mappable_object_ids,
            floor_patch_radius=floor_patch_radius,
        )

        return {
            "task": os.path.basename(task_dir),
            "scene_id": scene_id,
            "detic_score_thresh": detic_score_thresh,
            "floor_patch_radius_m": floor_patch_radius,
            "n_anchors_scanned": len(anchor_nodes),
            **summary,
            "anchors_scanned": scanned_actions,
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe Detic coverage from anchor-local scans")
    parser.add_argument("--task", default="prepare_breakfast")
    parser.add_argument("--scene-id", type=int, default=4)
    parser.add_argument("--data-dir", default="data/task")
    parser.add_argument("--detic-score-thresh", type=float, default=0.15)
    parser.add_argument("--floor-patch-radius", type=float, default=1.0)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    task_dir = os.path.join(args.data_dir, args.task)
    result = run_probe(
        task_dir=task_dir,
        scene_id=args.scene_id,
        detic_score_thresh=args.detic_score_thresh,
        floor_patch_radius=args.floor_patch_radius,
    )

    print("\nAnchor Scan Coverage Probe")
    print(f"  Task: {result['task']}  Scene: {result['scene_id']}")
    print(f"  Anchors scanned:         {result['n_anchors_scanned']}")
    print(f"  True objects (all):      {result['n_true_objects_all']}")
    print(f"  True objects (mappable): {result['n_true_objects_mappable']}")
    print(f"  Detected (all):          {result['n_detected_all']}  coverage={result['coverage_all']:.3f}")
    print(f"  Detected (mappable):     {result['n_detected_mappable']}  coverage={result['coverage_mappable']:.3f}")
    print("  Support stats:")
    for support_type, support_row in result["support_stats"].items():
        total = support_row["total"]
        detected = support_row["detected"]
        rate = detected / total if total else 0.0
        print(f"    {support_type:<7} total={total:<3} detected={detected:<3} coverage={rate:.3f}")

    if result["floor_patch_suggestion"]:
        print("  Floor patch suggestions (from anchor-only misses):")
        for row in result["floor_patch_suggestion"]:
            print(
                f"    room {row['room_id']} ({row['room_type']}): "
                f"missed_room_level={row['room_level_missed_objects']} "
                f"suggested_patches={row['suggested_floor_patches']} "
                f"centers={row['cluster_centers_xz']}"
            )
    else:
        print("  Floor patch suggestions: none (no missed room-level mappable objects)")

    if result["missed_mappable_objects"]:
        print("  Remaining missed mappable objects:")
        for row in result["missed_mappable_objects"]:
            print(
                f"    {row['object_id']:>3} {row['category']:<18} "
                f"support={row['support_type']:<6} "
                f"support_id={row['support_id']} "
                f"support_cat={row['support_category']}"
            )

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"  JSON saved to {args.json_out}")


if __name__ == "__main__":
    main()
