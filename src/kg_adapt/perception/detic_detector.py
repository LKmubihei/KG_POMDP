"""DeticDetector: open-vocabulary object detection via Detic.

Replaces AI2-THOR oracle obj['visible'] with real visual detection.
Outputs P(object_found | image, category) as a confidence score in [0, 1].

Usage:
    detector = DeticDetector()
    score = detector.detect(rgb_image_np, "Fork")   # float in [0,1]
    scores = detector.detect_all(rgb_image_np)       # {category: score}
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Path setup — Detic must be imported from its own directory
# ---------------------------------------------------------------------------
_DETIC_ROOT = Path(__file__).parents[3] / "Detic"
_CENTERNET_ROOT = _DETIC_ROOT / "third_party" / "CenterNet2"

for _p in [str(_DETIC_ROOT), str(_CENTERNET_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Detic metadata lives relative to _DETIC_ROOT
_ORIG_CWD = os.getcwd()

__all__ = ["DeticDetector"]

# AI2-THOR object categories → LVIS vocabulary mapping.
# Covers all ~82 interactable AI2-THOR iTHOR object types observed across
# our scene data (prepare_breakfast / movie_and_snack_night / working_in_bedroom).
# Entries with [] have no reliable LVIS equivalent — Detic cannot detect them.
_AI2THOR_TO_LVIS: Dict[str, List[str]] = {
    # ---- food & kitchen items ----
    "Apple":          ["apple"],
    "Bread":          ["bread"],
    "Egg":            ["egg"],
    "Lettuce":        ["lettuce"],
    "Potato":         ["potato"],
    "Tomato":         ["tomato"],
    "Fork":           ["fork"],
    "Knife":          ["knife"],
    "ButterKnife":    ["knife"],
    "Spoon":          ["spoon"],
    "Ladle":          ["ladle"],
    "Spatula":        ["spatula"],
    "Plate":          ["plate"],
    "Bowl":           ["bowl"],
    "Cup":            ["cup"],
    "Mug":            ["mug"],
    "Pot":            ["pot"],
    "Pan":            ["frying_pan", "pan"],
    "Kettle":         ["kettle"],
    "Bottle":         ["bottle"],
    "WineBottle":     ["wine_bottle"],
    "SoapBottle":     ["bottle"],
    "SprayBottle":    ["bottle", "aerosol_can"],
    # ---- appliances ----
    "Refrigerator":   ["refrigerator"],
    "Fridge":         ["refrigerator"],          # alias used in some scenes
    "Microwave":      ["microwave_oven", "microwave"],
    "Toaster":        ["toaster"],
    "CoffeeMachine":  ["coffee_maker"],
    # ---- furniture / surfaces ----
    "CounterTop":     ["counter", "countertop"],
    "DiningTable":    ["dining_table", "table"],
    "SideTable":      ["table", "side_table"],
    "Desk":           ["desk"],
    "Dresser":        ["dresser"],
    "Cabinet":        ["cabinet"],
    "Drawer":         ["drawer"],
    "ShelvingUnit":   ["bookcase"],              # closest LVIS match
    "Safe":           ["safe"],
    "Cart":           ["cart", "shopping_cart"],
    "TVStand":        [],                        # no LVIS equivalent
    # ---- seating / sleeping ----
    "Sofa":           ["sofa"],
    "ArmChair":       ["armchair"],
    "Chair":          ["chair"],
    "Stool":          ["stool"],
    "Ottoman":        ["ottoman", "footstool"],
    "Bed":            ["bed"],
    "DogBed":         [],                        # no LVIS equivalent
    "Pillow":         ["pillow"],
    "Blanket":        ["blanket", "quilt"],
    # ---- bathroom ----
    "Bathtub":        ["bathtub"],
    "Sink":           ["sink"],
    "Toilet":         ["toilet"],
    "ShowerCurtain":  ["shower_curtain"],
    "Towel":          ["towel", "bath_towel"],
    "ToiletPaper":    ["toilet_tissue"],
    "SoapBar":        ["soap"],
    "Plunger":        [],                        # no LVIS equivalent
    # ---- electronics ----
    "Television":     ["television_set", "tv"],
    "Laptop":         ["laptop_computer", "laptop"],
    "RemoteControl":  ["remote_control", "remote"],
    "AlarmClock":     ["alarm_clock"],
    "CellPhone":      ["cellular_telephone", "telephone"],
    "FloorLamp":      ["floor_lamp", "lamp"],
    "DeskLamp":       ["desk_lamp", "lamp"],
    # ---- décor / accessories ----
    "Painting":       ["painting"],
    "Mirror":         ["mirror"],
    "Vase":           ["vase"],
    "Statue":         ["statue_(sculpture)", "figurine", "sculpture"],
    "Candle":         ["candle"],
    "HousePlant":     ["flowerpot"],
    "TissueBox":      ["tissue_paper"],
    "Box":            ["box"],
    "Book":           ["book"],
    "Newspaper":      ["newspaper"],
    # ---- small items ----
    "Pen":            ["pen"],
    "Pencil":         ["pencil"],
    "Watch":          ["watch"],
    "KeyChain":       ["keychain", "key"],
    "CreditCard":     ["card", "identity_card", "business_card"],
    "CD":             [],                        # no LVIS equivalent
    "Cloth":          ["dishrag", "dishtowel", "napkin"],
    "DishSponge":     ["sponge", "scrubbing_brush"],
    "PaperTowelRoll": ["paper_towel"],
    "SaltShaker":     ["saltshaker"],
    "PepperShaker":   ["saltshaker"],
    # ---- sports / misc ----
    "BaseballBat":    ["baseball_bat"],
    "BasketBall":     ["basketball", "ball"],
    "Dumbbell":       ["dumbbell"],
    "GarbageBag":     ["plastic_bag"],
    "GarbageCan":     ["trash_can", "barrel"],
    "Faucet":         ["faucet"],
}

# Complete fixed vocabulary of all AI2-THOR iTHOR object categories.
# Using this instead of per-scene filtering gives a universal ~100-class
# vocabulary that works for any AI2-THOR scene without prior scene knowledge.
_ALL_AI2THOR_CATEGORIES: List[str] = sorted(_AI2THOR_TO_LVIS.keys())

class DeticDetector:
    """Wraps Detic for per-category confidence scoring on RGB images.

    Parameters
    ----------
    score_thresh : float
        Minimum detection score to consider a detection valid (default 0.2).
        Lower than typical (0.5) to be more sensitive for POMDP use.
    device : str
        'cuda' or 'cpu'. Auto-detected if not specified.
    """

    def __init__(
        self,
        score_thresh: float = 0.2,
        device: Optional[str] = None,
    ) -> None:
        import torch
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._score_thresh = score_thresh
        self._predictor = None
        self._vocab: List[str] = []
        self._vocab_index: Dict[str, int] = {}
        self._using_custom_vocab: bool = False
        self._custom_ai2thor_cats: List[str] = []  # subset index → AI2-THOR category
        self._load_model()

    def _load_model(self) -> None:
        """Load Detic model and build LVIS vocabulary."""
        os.chdir(str(_DETIC_ROOT))
        try:
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
            from centernet.config import add_centernet_config
            from detic.config import add_detic_config
            from detic.modeling.utils import reset_cls_test
            import torch, json

            cfg = get_cfg()
            add_centernet_config(cfg)
            add_detic_config(cfg)
            cfg.merge_from_file(
                str(_DETIC_ROOT / "configs" /
                    "Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml")
            )
            cfg.MODEL.WEIGHTS = str(_DETIC_ROOT / "models" / "detic_swinb.pth")
            cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = self._score_thresh
            cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = "rand"
            cfg.MODEL.ROI_HEADS.ONE_CLASS_PER_PROPOSAL = True
            cfg.MODEL.DEVICE = self._device

            self._predictor = DefaultPredictor(cfg)

            # Build LVIS vocabulary (1203 categories)
            with open(str(_DETIC_ROOT / "datasets/metadata/lvis_v1_train_cat_info.json")) as f:
                lvis_cats = json.load(f)
            self._vocab = [c["name"] for c in lvis_cats]
            self._vocab_index = {name: i for i, name in enumerate(self._vocab)}

            # Set classifier to LVIS — pass file path, reset_cls_test loads internally
            reset_cls_test(
                self._predictor.model,
                str(_DETIC_ROOT / "datasets/metadata/lvis_v1_clip_a+cname.npy"),
                len(self._vocab),
            )

        finally:
            os.chdir(_ORIG_CWD)

    def detect(self, image: np.ndarray, category: str) -> float:
        """Return max detection confidence for `category` in `image`.

        Parameters
        ----------
        image : np.ndarray
            BGR image (H, W, 3) as returned by AI2-THOR cv2 frame.
        category : str
            AI2-THOR object category name (e.g. "Fork", "Apple").

        Returns
        -------
        float
            Max confidence score in [0, 1]. 0.0 if not detected.
        """
        scores = self.detect_all(image)
        return scores.get(category, 0.0)

    def detect_all(self, image: np.ndarray) -> Dict[str, float]:
        """Run Detic on image, return {ai2thor_category: max_score} for all detections.

        Only returns categories with score >= score_thresh.
        """
        if self._predictor is None:
            return {}

        os.chdir(str(_DETIC_ROOT))
        try:
            outputs = self._predictor(image)
        finally:
            os.chdir(_ORIG_CWD)

        instances = outputs["instances"].to("cpu")
        if len(instances) == 0:
            return {}

        scores = instances.scores.numpy()
        classes = instances.pred_classes.numpy()

        result: Dict[str, float] = {}

        if self._using_custom_vocab:
            # Custom vocab mode: cls_idx is an index into _custom_ai2thor_cats
            for score, cls_idx in zip(scores, classes):
                if cls_idx >= len(self._custom_ai2thor_cats):
                    continue
                ai2thor_cat = self._custom_ai2thor_cats[cls_idx]
                if ai2thor_cat not in result or score > result[ai2thor_cat]:
                    result[ai2thor_cat] = float(score)
        else:
            # LVIS 1203 mode: map LVIS indices → LVIS names → AI2-THOR categories
            lvis_to_ai2thor: Dict[str, str] = {}
            for ai2thor_cat, lvis_names in _AI2THOR_TO_LVIS.items():
                for lvis_name in lvis_names:
                    lvis_to_ai2thor[lvis_name] = ai2thor_cat

            for score, cls_idx in zip(scores, classes):
                if cls_idx >= len(self._vocab):
                    continue
                lvis_name = self._vocab[cls_idx]
                ai2thor_cat = lvis_to_ai2thor.get(lvis_name)
                if ai2thor_cat is None:
                    continue
                if ai2thor_cat not in result or score > result[ai2thor_cat]:
                    result[ai2thor_cat] = float(score)

        return result

    def set_vocabulary(self, ai2thor_categories: List[str]) -> int:
        """Switch Detic classifier to a custom vocabulary (scene objects only).

        Subsets the pre-computed LVIS CLIP embeddings to only those LVIS
        classes that correspond to the given AI2-THOR categories.  No new
        CLIP inference is required — we reuse the existing embeddings.

        Parameters
        ----------
        ai2thor_categories : list of str
            AI2-THOR category names present in the current scene.

        Returns
        -------
        int
            Number of LVIS classes included in the custom vocabulary.
        """
        import torch
        from detic.modeling.utils import reset_cls_test

        lvis_indices: List[int] = []
        ai2thor_labels: List[str] = []

        for cat in ai2thor_categories:
            for lvis_name in _AI2THOR_TO_LVIS.get(cat, []):
                if lvis_name in self._vocab_index:
                    lvis_indices.append(self._vocab_index[lvis_name])
                    ai2thor_labels.append(cat)

        if not lvis_indices:
            print(f"[DeticDetector] set_vocabulary: no LVIS matches found — keeping current vocab")
            return 0

        # lvis_v1_clip_a+cname.npy shape: (1203, 512) = (C, D)
        lvis_embs = np.load(
            str(_DETIC_ROOT / "datasets/metadata/lvis_v1_clip_a+cname.npy")
        )
        subset = lvis_embs[lvis_indices].astype(np.float32)  # (N, 512)

        # reset_cls_test expects (D, C) tensor when not a string path
        subset_tensor = torch.tensor(subset).T.contiguous()  # (512, N)

        os.chdir(str(_DETIC_ROOT))
        try:
            reset_cls_test(self._predictor.model, subset_tensor, len(lvis_indices))
        finally:
            os.chdir(_ORIG_CWD)

        self._custom_ai2thor_cats = ai2thor_labels
        self._using_custom_vocab = True
        print(
            f"[DeticDetector] Custom vocab: {len(lvis_indices)} LVIS classes "
            f"covering {len(set(ai2thor_labels))} AI2-THOR categories"
        )
        return len(lvis_indices)

    def reset_vocabulary(self) -> None:
        """Restore full LVIS 1203-class vocabulary."""
        from detic.modeling.utils import reset_cls_test

        os.chdir(str(_DETIC_ROOT))
        try:
            reset_cls_test(
                self._predictor.model,
                str(_DETIC_ROOT / "datasets/metadata/lvis_v1_clip_a+cname.npy"),
                len(self._vocab),
            )
        finally:
            os.chdir(_ORIG_CWD)

        self._using_custom_vocab = False
        self._custom_ai2thor_cats = []
        print(f"[DeticDetector] Restored LVIS vocab ({len(self._vocab)} classes)")

    def set_ai2thor_vocabulary(self) -> int:
        """Switch to a fixed universal AI2-THOR vocabulary (~100 LVIS classes).

        This covers all known AI2-THOR iTHOR object types and is suitable for
        use across any scene without prior scene knowledge.  It is the
        recommended default instead of full LVIS 1203.

        Returns the number of LVIS classes loaded.
        """
        return self.set_vocabulary(_ALL_AI2THOR_CATEGORIES)

    def set_score_thresh(self, thresh: float) -> None:
        """Dynamically update the detection score threshold on the loaded model."""
        self._score_thresh = thresh
        model = self._predictor.model
        for k in range(len(model.roi_heads.box_predictor)):
            model.roi_heads.box_predictor[k].test_score_thresh = thresh

    def detect_views(
        self,
        images: Sequence[np.ndarray],
        *,
        roi: Optional[tuple[int, int, int, int]] = None,
        upscale_small_roi: bool = True,
    ) -> Dict[str, float]:
        """Run Detic over multiple views and fuse category scores.

        If `roi` is provided, each image is cropped to that region before
        detection. Cropped views can optionally be upscaled to improve small
        object recall on table/counter scans.
        """
        import cv2 as _cv2

        fused: Dict[str, float] = {}
        for image in images:
            view = image
            if roi is not None:
                x0, y0, x1, y1 = roi
                h, w = view.shape[:2]
                x0 = max(0, min(w - 1, x0))
                x1 = max(x0 + 1, min(w, x1))
                y0 = max(0, min(h - 1, y0))
                y1 = max(y0 + 1, min(h, y1))
                view = view[y0:y1, x0:x1]
                if upscale_small_roi and min(view.shape[:2]) < 480:
                    scale = max(1.0, 600.0 / float(min(view.shape[:2])))
                    new_w = int(round(view.shape[1] * scale))
                    new_h = int(round(view.shape[0] * scale))
                    view = _cv2.resize(view, (new_w, new_h), interpolation=_cv2.INTER_LINEAR)

            detected = self.detect_all(view)
            for category, score in detected.items():
                if score > fused.get(category, 0.0):
                    fused[category] = score
        return fused

    def detection_confidence(self, image: np.ndarray, category: str) -> float:
        """Alias for detect() — returns P(object_found | image, category)."""
        return self.detect(image, category)
