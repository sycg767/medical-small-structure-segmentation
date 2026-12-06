"""Image-only box candidates for the CHASE_DB1 and Duke DME validation runs."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from shared.contracts import Prompt, validate_image, validate_prompt


def _grid(left, top, right, bottom, columns, rows, overlap):
    dx = (right - left) / columns
    dy = (bottom - top) / rows
    return tuple((max(left, int(np.floor(left + (col - overlap) * dx))),
                  max(top, int(np.floor(top + (row - overlap) * dy))),
                  min(right, int(np.ceil(left + (col + 1 + overlap) * dx))),
                  min(bottom, int(np.ceil(top + (row + 1 + overlap) * dy))))
                 for row in range(rows) for col in range(columns))


def candidate_prompt(image, strategy):
    validate_image(image)
    h, w = image.shape[:2]
    if int(image.max()) - int(image.min()) < strategy["min_dynamic_range"]:
        return Prompt((), "auto")
    region = strategy["region"]
    if region == "retinal_field":
        valid = image.max(axis=2) >= strategy["field_min_intensity"]
        yy, xx = np.nonzero(valid)
        if not len(yy):
            return Prompt((), "auto")
        left, top, right, bottom = int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1
    elif region == "oct_bright_band":
        margin = w // 5
        profile = image[:, margin:w - margin, :].mean(axis=(1, 2))
        profile = gaussian_filter1d(profile, sigma=max(1, h * strategy["profile_sigma_fraction"]))
        lower, upper = int(0.15 * h), max(1, int(np.ceil(0.78 * h)))
        center = lower + int(np.argmax(profile[lower:upper]))
        radius = max(1, int(np.ceil(h * strategy["band_half_height"])))
        left, top, right, bottom = 0, max(0, center - radius), w, min(h, center + radius + 1)
    elif region == "fixed":
        x0, y0, x1, y1 = strategy["relative_roi"]
        left, top, right, bottom = int(x0 * w), int(y0 * h), int(np.ceil(x1 * w)), int(np.ceil(y1 * h))
    else:
        raise ValueError(f"Unknown prompt region: {region}")
    boxes = _grid(left, top, right, bottom, strategy["columns"], strategy["rows"], strategy["overlap"])
    prompt = Prompt(boxes, "auto")
    validate_prompt(prompt, (h, w))
    return prompt
