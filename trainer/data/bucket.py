"""Aspect-ratio bucketing, ported verbatim from sd-scripts.

Ported, not imported: sd-scripts' `library.model_util` pulls in `original_unet` -> `library.utils`
-> `cv2`, and `library.train_util` drags the whole arg/config surface behind it. The bucketing
logic itself is ~150 lines of pure arithmetic with no dependencies, so it is copied exactly
(including the `multires_training` extension in the LoRA_Easy_Training_Scripts fork) and pinned
by a test that diffs against sd-scripts' own cached bucket decisions on 2000 real images.

Sources:
  make_bucket_resolutions  -- sd_scripts/library/model_util.py:1413
  BucketManager            -- sd_scripts/library/train_util.py:230

Why this rather than diffusion-pipe's bucketing: on a 1920x1080 source, diffusion-pipe assigned a
1616x1024 bucket (11.2% aspect distortion); this picks 1344x768 (1.6%), or an exact 1024x576 with
multires_training enabled.

Mage-Flow bucketing has no artificial 2048-pixel per-side ceiling.
"""

import math
import random
from typing import Any

import numpy as np



def _validate_positive_int(name: str, value: int, *, multiple_of: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if multiple_of is not None and value % multiple_of != 0:
        raise ValueError(
            f"{name} must be a positive multiple of {multiple_of} "
            f"(required by 16x latent / FLUX.2 2x2 packing), got {value}"
        )
    return value


def make_bucket_resolutions(
    max_reso: tuple[int, int],
    min_size: int = 256,
    max_size: int = 1024,
    divisible: int = 64,
    multires_training: bool = False,
) -> list[tuple[int, int]]:
    """Enumerate candidate bucket resolutions under a fixed max area.

    With multires_training the inner loop walks every height rather than only the tallest that
    fits, producing far more buckets (407 vs 41 at 1024/64) and therefore much closer aspect
    matches -- at the cost of smaller areas for some ratios.
    """
    max_width, max_height = max_reso
    _validate_positive_int("max_reso[0]", max_width)
    _validate_positive_int("max_reso[1]", max_height)
    _validate_positive_int("min_size", min_size)
    _validate_positive_int("max_size", max_size)
    _validate_positive_int("divisible", divisible, multiple_of=16)
    max_area = max_width * max_height

    resos = set()

    width = int(math.sqrt(max_area) // divisible) * divisible
    if width >= divisible:
        resos.add((width, width))

    width = ((min_size + divisible - 1) // divisible) * divisible
    while width <= max_size:
        max_h = min(max_size, int((max_area // width) // divisible) * divisible)

        if not multires_training:
            height = max_h
            if height >= min_size:
                resos.add((width, height))
                resos.add((height, width))
        else:
            height = ((min_size + divisible - 1) // divisible) * divisible
            while height <= max_h:
                resos.add((width, height))
                resos.add((height, width))
                height += divisible

        width += divisible

    return sorted(resos)


class BucketManager:
    """Assigns images to buckets. Two distinct modes:

    - `no_upscale=False`: snap to the nearest predefined resolution by aspect ratio, scaling up
      or down as needed.
    - `no_upscale=True`: never enlarge. Bucket dimensions are chosen per image by searching
      feasible `reso_steps`-aligned `(w, h)` candidates within `w <= img_w`, `h <= img_h`,
      `w * h <= max_area`, and `max(w, h) <= max_size` to jointly optimize retained area and
      aspect accuracy without ever regressing in area as `max_area` increases.
    """

    def __init__(
        self,
        no_upscale: bool,
        max_reso: tuple[int, int] | None,
        min_size: int | None,
        max_size: int | None,
        reso_steps: int,
        multires_training: bool = False,
    ) -> None:
        self.multires_training = multires_training
        _validate_positive_int("reso_steps", reso_steps, multiple_of=16)
        if min_size is not None:
            _validate_positive_int("min_size", min_size)
        if max_size is not None:
            _validate_positive_int("max_size", max_size)
        if max_reso is not None:
            _validate_positive_int("max_reso[0]", max_reso[0])
            _validate_positive_int("max_reso[1]", max_reso[1])
        if max_size is not None:
            if max_reso is not None:
                assert max_size >= max_reso[0], "max_size should be larger than the width of max_reso"
                assert max_size >= max_reso[1], "max_size should be larger than the height of max_reso"
            if min_size is not None:
                assert max_size >= min_size, "max_size should be larger than min_size"

        self.no_upscale = no_upscale
        if max_reso is None:
            self.max_reso = None
            self.max_area = None
        else:
            self.max_reso = max_reso
            self.max_area = max_reso[0] * max_reso[1]
        self.min_size = min_size
        self.max_size = max_size
        self.reso_steps = reso_steps

        self.resos: list[tuple[int, int]] = []
        self.reso_to_id: dict[tuple[int, int], int] = {}
        self.buckets: list[list[Any]] = []
        self.predefined_resos: list[tuple[int, int]] = []
        self.predefined_resos_set: set[tuple[int, int]] = set()
        self.predefined_aspect_ratios = np.array([], dtype=np.float64)

    def add_image(self, reso: tuple[int, int], image_or_info: Any) -> None:
        self.buckets[self.reso_to_id[reso]].append(image_or_info)

    def shuffle(self) -> None:
        for bucket in self.buckets:
            random.shuffle(bucket)

    def sort(self) -> None:
        sorted_resos = sorted(self.resos)
        sorted_buckets = []
        sorted_reso_to_id = {}
        for i, reso in enumerate(sorted_resos):
            sorted_buckets.append(self.buckets[self.reso_to_id[reso]])
            sorted_reso_to_id[reso] = i
        self.resos = sorted_resos
        self.buckets = sorted_buckets
        self.reso_to_id = sorted_reso_to_id

    def make_buckets(self) -> None:
        resos = make_bucket_resolutions(
            self.max_reso, self.min_size, self.max_size, self.reso_steps, self.multires_training
        )
        self.set_predefined_resos(resos)

    def set_predefined_resos(self, resos: list[tuple[int, int]]) -> None:
        verify_max_resolution(resos)
        self.predefined_resos = resos.copy()
        self.predefined_resos_set = set(resos)
        self.predefined_aspect_ratios = np.array([w / h for w, h in resos], dtype=np.float64)

    def add_if_new_reso(self, reso: tuple[int, int]) -> None:
        if reso not in self.reso_to_id:
            self.reso_to_id[reso] = len(self.resos)
            self.resos.append(reso)
            self.buckets.append([])

    def round_to_steps(self, x: float) -> int:
        x = int(x + 0.5)
        return x - x % self.reso_steps

    def _select_no_upscale(self, image_width: int, image_height: int) -> tuple[int, int]:
        """Search feasible aligned `(w, h)` candidates within image, area, and per-side limits.

        Because the objective `score(w, h) = (w * h) * retained_frac(w, h)^2` depends only on
        `(w, h)` and `(image_width, image_height)` -- never on `max_area` -- enlarging `max_area`
        only enlarges the feasible set `F(max_area)`. Any newly winning candidate therefore lies
        in `F(A2) \\ F(A1)` and strictly satisfies `area(b2) > A1 >= area(b1)`, guaranteeing
        zero bucket-area regressions across ascending resolution tiers.
        """
        step = self.reso_steps
        aspect_ratio = image_width / image_height
        max_w = min(image_width, self.max_size) if self.max_size is not None else image_width
        max_h = min(image_height, self.max_size) if self.max_size is not None else image_height
        max_w = (max_w // step) * step
        max_h = (max_h // step) * step
        max_area = self.max_area if self.max_area is not None else image_width * image_height

        if max_w < step or max_h < step or max_area < step * step:
            raise ValueError(
                f"Cannot fit a positive multiple-of-{step} bucket for source "
                f"{image_width}x{image_height} within max_area={max_area}, max_size={self.max_size}"
            )

        wider_or_sq = image_width >= image_height

        def _search(min_side: int) -> tuple[int, int] | None:
            bw_limit = min(max_w, (max_area // min_side // step) * step)
            if bw_limit < min_side or max_h < min_side:
                return None
            best: tuple[int, int] | None = None
            best_key: tuple[float, float, int, int, int, int, int] | None = None
            bw = min_side
            while bw <= bw_limit:
                bh_cap = min(max_h, (max_area // bw // step) * step)
                if bh_cap >= min_side:
                    # For fixed `bw`, score(bw, bh) = bw * bh * min(bar/ar, ar/bar)^2 is strictly
                    # increasing for bh <= bw/ar and strictly decreasing for bh >= bw/ar, so the
                    # global maximum over [min_side, bh_cap] lies in {min_side, bh_cap, h_fl, h_fl+step}.
                    ideal_h = bw / aspect_ratio
                    h_fl = (int(ideal_h) // step) * step
                    cands = {min_side, bh_cap}
                    if min_side <= h_fl <= bh_cap:
                        cands.add(h_fl)
                    if min_side <= h_fl + step <= bh_cap:
                        cands.add(h_fl + step)
                    for bh in cands:
                        bar = bw / bh
                        ret = bar / aspect_ratio if bar < aspect_ratio else aspect_ratio / bar
                        area = bw * bh
                        score = area * (ret * ret)
                        same_orient = 1 if (bw >= bh) == wider_or_sq else 0
                        key = (score, ret, area, same_orient, -abs(bw - bh), bw, bh)
                        if best_key is None or key > best_key:
                            best_key = key
                            best = (bw, bh)
                bw += step
            return best

        if self.min_size is not None and self.min_size > step:
            min_aligned = ((self.min_size + step - 1) // step) * step
            found = _search(min_aligned)
            if found is not None:
                return found

        found = _search(step)
        if found is None:
            raise ValueError(
                f"Cannot fit a positive multiple-of-{step} bucket for source "
                f"{image_width}x{image_height} within max_area={max_area}, max_size={self.max_size}"
            )
        return found

    def select_bucket(
        self, image_width: int, image_height: int
    ) -> tuple[tuple[int, int], tuple[int, int], float]:
        """Returns (bucket_reso, resized_size, ar_error)."""
        if (
            isinstance(image_width, bool)
            or isinstance(image_height, bool)
            or image_width <= 0
            or image_height <= 0
        ):
            raise ValueError(f"Image dimensions must be positive, got {image_width}x{image_height}")
        aspect_ratio = image_width / image_height

        if not self.no_upscale:
            if not self.predefined_resos:
                raise ValueError("No predefined bucket resolutions configured; call make_buckets() first")
            # Scale up or down onto a predefined resolution.
            reso = (image_width, image_height)
            if reso in self.predefined_resos_set:
                pass
            else:
                ar_errors = np.abs(self.predefined_aspect_ratios - aspect_ratio)
                if self.multires_training:
                    # Require reasonable area utilization before breaking ties by exact AR, so
                    # large sources cannot collapse onto tiny exact-ratio buckets (e.g. 1600x2200 -> 512x704).
                    areas_all = np.array(
                        [w * h for w, h in self.predefined_resos], dtype=np.float64
                    )
                    target_area = float(image_width * image_height)
                    desired_area = (
                        min(target_area, float(self.max_area))
                        if self.max_area is not None
                        else target_area
                    )
                    eligible = np.where(areas_all >= 0.75 * desired_area)[0]
                    if len(eligible) == 0:
                        eligible = np.arange(len(self.predefined_resos))
                    sub_ar = ar_errors[eligible]
                    min_ar_error = sub_ar.min()
                    closest_indices = eligible[sub_ar <= min_ar_error + 1e-4]
                    reso = self.predefined_resos[
                        closest_indices[np.abs(areas_all[closest_indices] - target_area).argmin()]
                    ]
                else:
                    reso = self.predefined_resos[ar_errors.argmin()]

            ar_reso = reso[0] / reso[1]
            if aspect_ratio > ar_reso:  # image is wider -> match height
                scale = reso[1] / image_height
            else:
                scale = reso[0] / image_width

            resized_size = (
                max(reso[0], int(image_width * scale + 0.5)),
                max(reso[1], int(image_height * scale + 0.5)),
            )
        else:
            bucket_width, bucket_height = self._select_no_upscale(image_width, image_height)
            reso = (bucket_width, bucket_height)
            scale = max(bucket_width / image_width, bucket_height / image_height)
            resized_size = (
                max(bucket_width, int(image_width * scale + 0.5)),
                max(bucket_height, int(image_height * scale + 0.5)),
            )

        self.add_if_new_reso(reso)

        ar_error = (reso[0] / reso[1]) - aspect_ratio
        return reso, resized_size, ar_error

    @staticmethod
    def get_crop_ltrb(
        bucket_reso: tuple[int, int], image_size: tuple[int, int]
    ) -> tuple[int, int, int, int]:
        """Centre-crop box, matching Stability AI's preprocessing.

        crop right/bottom are returned so flip augmentation can mirror the box.
        """
        if min(bucket_reso) <= 0 or min(image_size) <= 0:
            raise ValueError(
                f"Bucket and image dimensions must be positive: bucket={bucket_reso}, image={image_size}"
            )
        bucket_ar = bucket_reso[0] / bucket_reso[1]
        image_ar = image_size[0] / image_size[1]
        if bucket_ar > image_ar:
            # bucket is wider -> match height
            resized_width = bucket_reso[1] * image_ar
            resized_height = bucket_reso[1]
        else:
            resized_width = bucket_reso[0]
            resized_height = bucket_reso[0] / image_ar
        crop_left = (bucket_reso[0] - resized_width) // 2
        crop_top = (bucket_reso[1] - resized_height) // 2
        return crop_left, crop_top, crop_left + resized_width, crop_top + resized_height


def verify_max_resolution(resos, divisible: int = 16):
    """Validate dimensions are positive width/height pairs divisible by `divisible` (16 for 16x/FLUX.2)."""
    _validate_positive_int("divisible", divisible)
    bad = [
        r for r in resos
        if len(r) != 2
        or any(
            isinstance(v, bool) or not isinstance(v, int) or v <= 0 or v % divisible != 0
            for v in r
        )
    ]
    if bad:
        raise ValueError(
            f"Bucket dimensions must be positive width/height multiples of {divisible}: {bad[:3]}"
        )
