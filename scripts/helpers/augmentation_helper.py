"""Validate and apply finite, seeded image/instance-mask transformations."""

import copy
import hashlib
import json
import math

import numpy as np
from PIL import Image

# These bounds define supported inputs, not an empirically selected training recipe.
PARAMETERS = {
    "horizontal_flip": {},
    "vertical_flip": {},
    "rotate90": {"turns": (1, 3, 1, "integer")},
    "brightness": {"delta": (-0.5, 0.5, 0.12, "number")},
    "contrast": {"factor": (0.25, 2.0, 1.3, "number")},
    "gamma": {"gamma": (0.25, 3.0, 0.8, "number")},
    "gaussian_noise": {"sigma": (0.0, 0.15, 0.025, "number")},
    "gaussian_blur": {"sigma": (0.1, 2.0, 0.8, "number")},
    "scale": {
        "factor": (0.5, 1.5, 0.85, "number"),
        "keep_size": (None, None, True, "boolean"),
    },
    "elastic": {
        "amplitude_fraction": (0.0, 0.08, 0.025, "number"),
        "grid_size": (3, 12, 4, "integer"),
    },
    "crop": {
        "height_fraction": (0.1, 1.0, 0.75, "number"),
        "width_fraction": (0.1, 1.0, 0.75, "number"),
        "top_fraction": (0.0, 1.0, [0.0, 1.0], "number"),
        "left_fraction": (0.0, 1.0, [0.0, 1.0], "number"),
    },
}


def validate_configuration(configuration):
    """Resolve a plain recipe, rejecting unknown, nonfinite, or unbounded values."""
    if not isinstance(configuration, dict) or set(configuration) - {
        "operations",
        "seed",
        "variants_per_image",
    }:
        raise ValueError("Expected operations, seed, and variants_per_image only.")
    seed = configuration.get("seed", 20261228)
    count = configuration.get("variants_per_image", 1)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Seed must be an integer in [0, 2**63).")
    if type(count) is not int or not 1 <= count <= 100:
        raise ValueError("variants_per_image must be an integer from 1 to 100.")
    operations = configuration.get("operations", [])
    if not isinstance(operations, list) or len(operations) > 32:
        raise ValueError("Use a finite ordered list of at most 32 operations.")
    resolved = []
    for operation in operations:
        if (
            not isinstance(operation, dict)
            or not isinstance(operation.get("name"), str)
            or operation["name"] not in PARAMETERS
        ):
            raise ValueError("Unknown augmentation operation.")
        name = operation["name"]
        schema = PARAMETERS[name]
        if set(operation) - {"name", "enabled", "probability", *schema}:
            raise ValueError(f"Unknown parameter for {name}.")
        enabled = operation.get("enabled", True)
        probability = operation.get("probability", 1.0)
        if type(enabled) is not bool or not _number(probability, 0, 1):
            raise ValueError(
                "enabled must be boolean and probability must be in [0,1]."
            )
        item = {"name": name, "enabled": enabled, "probability": float(probability)}
        for key, (low, high, default, kind) in schema.items():
            value = copy.deepcopy(operation.get(key, default))
            if kind == "boolean":
                valid = type(value) is bool
            else:
                values = value if isinstance(value, list) else [value]
                valid = (
                    len(values) in (1, 2)
                    and all(_number(v, low, high) for v in values)
                    and (kind != "integer" or all(type(v) is int for v in values))
                    and (len(values) != 2 or values[0] <= values[1])
                )
                # Lists always mean a bounded interval, never an enumeration.
                if isinstance(value, list) and len(value) != 2:
                    valid = False
            if not valid:
                raise ValueError(f"Invalid {name}.{key}: {value!r}.")
            item[key] = value
        resolved.append(item)
    return {"seed": seed, "variants_per_image": count, "operations": resolved}


def _number(value, low, high):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def _draw(value, kind, rng):
    if not isinstance(value, list):
        return value
    low, high = value
    return (
        int(rng.integers(low, high + 1))
        if kind == "integer"
        else float(rng.uniform(low, high))
    )


def sample_seed(seed, source_id, variant):
    """Key PCG64 draws by source and variant, independently of call/worker order."""
    encoded = json.dumps(
        [seed, str(source_id), variant], separators=(",", ":")
    ).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little")


def gaussian_blur(image, sigma):
    """Apply a normalized separable Gaussian with reflected image boundaries."""
    radius = max(1, math.ceil(3 * sigma))
    coordinates = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(coordinates**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    result = image.astype(np.float32, copy=True)
    for axis in (0, 1):
        padding = [(0, 0), (0, 0)]
        padding[axis] = (radius, radius)
        padded = np.pad(result, padding, mode="reflect")
        result = np.zeros_like(result)
        for offset, weight in enumerate(kernel):
            slices = [slice(None), slice(None)]
            slices[axis] = slice(offset, offset + image.shape[axis])
            result += padded[tuple(slices)] * np.float32(weight)
    return result


def _resize_sample(sample, height, width):
    if (
        height * width > 4_194_304
        or height * width * len(sample["masks"]) > 268_435_456
    ):
        raise ValueError("Resized geometry exceeds the bounded sample-size contract.")
    sample["image"] = np.asarray(
        Image.fromarray(sample["image"]).resize(
            (width, height), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ).copy()
    sample["masks"] = (
        np.stack(
            [
                np.asarray(
                    Image.fromarray(mask).resize(
                        (width, height), Image.Resampling.NEAREST
                    )
                )
                != 0
                for mask in sample["masks"]
            ]
        )
        if len(sample["masks"])
        else np.empty((0, height, width), dtype=bool)
    )
    sample["validity"] = (
        np.asarray(
            Image.fromarray(sample["validity"]).resize(
                (width, height), Image.Resampling.NEAREST
            )
        )
        != 0
    )


def _window(sample, top, left, height, width):
    """Copy an integer window; out-of-image padding is invalid for later loss."""
    old_height, old_width = sample["image"].shape
    source_y = slice(max(top, 0), min(top + height, old_height))
    source_x = slice(max(left, 0), min(left + width, old_width))
    target_y = slice(max(-top, 0), max(-top, 0) + source_y.stop - source_y.start)
    target_x = slice(max(-left, 0), max(-left, 0) + source_x.stop - source_x.start)
    before = sample["masks"].sum(axis=(1, 2))
    for key in ("image", "masks", "validity"):
        old = sample[key]
        shape = (len(old), height, width) if key == "masks" else (height, width)
        output = np.zeros(shape, dtype=old.dtype)
        output[..., target_y, target_x] = old[..., source_y, source_x]
        sample[key] = output
    after = sample["masks"].sum(axis=(1, 2))
    return sample["instance_ids"][after < before].tolist()


def _elastic(sample, parameters, rng):
    """Backward warp with a shared smooth field, tapered to zero at the border."""
    height, width = sample["image"].shape
    grid = parameters["grid_size"]
    fields = []
    amplitude = parameters["amplitude_fraction"] * min(height, width)
    taper = (
        np.sin(np.linspace(0, np.pi, height))[:, None]
        * np.sin(np.linspace(0, np.pi, width))[None, :]
    )
    for _ in range(2):
        coarse = rng.uniform(-1, 1, (grid, grid)).astype(np.float32)
        field = np.asarray(
            Image.fromarray(coarse).resize((width, height), Image.Resampling.BICUBIC)
        )
        field = field / max(float(np.abs(field).max()), 1e-12) * amplitude * taper
        fields.append(field)
    yy, xx = np.indices((height, width), dtype=np.float64)
    yy = np.clip(yy + fields[0], 0, height - 1)
    xx = np.clip(xx + fields[1], 0, width - 1)
    y0, x0 = np.floor(yy).astype(int), np.floor(xx).astype(int)
    y1, x1 = np.minimum(y0 + 1, height - 1), np.minimum(x0 + 1, width - 1)
    wy, wx = yy - y0, xx - x0
    image = sample["image"]
    sample["image"] = (
        (1 - wy) * ((1 - wx) * image[y0, x0] + wx * image[y0, x1])
        + wy * ((1 - wx) * image[y1, x0] + wx * image[y1, x1])
    ).astype(np.float32)
    nearest_y, nearest_x = (
        np.floor(yy + 0.5).astype(int),
        np.floor(xx + 0.5).astype(int),
    )
    sample["masks"] = sample["masks"][:, nearest_y, nearest_x]
    sample["validity"] = sample["validity"][nearest_y, nearest_x]
    parameters.update(
        amplitude_pixels=amplitude,
        boundary="zero-displacement border taper; coordinates clamped to source canvas",
    )


def _validate_sample(sample):
    image, masks, ids, validity = (
        sample[key] for key in ("image", "masks", "instance_ids", "validity")
    )
    if not all(
        isinstance(value, np.ndarray) for value in (image, masks, ids, validity)
    ):
        raise ValueError(
            "Images, masks, instance IDs and validity must be NumPy arrays."
        )
    if image.ndim != 2 or image.dtype != np.float32 or min(image.shape) < 1:
        raise ValueError("Expected a nonempty HxW float32 grayscale image.")
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("Image must be finite and normalized to [0,1].")
    if masks.dtype != bool or masks.shape != (len(ids), *image.shape):
        raise ValueError("Expected separate NxHxW boolean instance masks.")
    if len(masks) and not masks.any(axis=(1, 2)).all():
        raise ValueError(
            "Input instance masks must be nonempty; use N=0 for empty foreground."
        )
    if ids.ndim != 1 or ids.dtype != np.int64 or len(set(ids.tolist())) != len(ids):
        raise ValueError("Expected unique int64 source-instance identifiers.")
    if validity.dtype != bool or validity.shape != image.shape:
        raise ValueError("Expected an HxW boolean source-validity mask.")
    if np.any(masks[:, ~validity]):
        raise ValueError("Instance annotations may not occupy synthetic padding.")


def transform_sample(sample, configuration, source_id, variant=0):
    """Return a transformed copy plus exact operation draws and boundary events."""
    config = validate_configuration(configuration)
    if type(variant) is not int or not 0 <= variant < config["variants_per_image"]:
        raise ValueError(
            "Variant index is outside the configured finite variant count."
        )
    _validate_sample(sample)
    result = {key: value.copy() for key, value in sample.items()}
    seed = sample_seed(config["seed"], source_id, variant)
    rng = np.random.Generator(np.random.PCG64(seed))
    trace = []
    for operation in config["operations"]:
        name = operation["name"]
        applied = operation["enabled"] and rng.random() < operation["probability"]
        event = {
            "name": name,
            "applied": bool(applied),
            "input_shape": list(result["image"].shape),
            "input_boundary_contact_instance_ids": _boundary_contacts(result),
        }
        if not applied:
            trace.append(event)
            continue
        parameters = {
            key: _draw(operation[key], spec[3], rng)
            for key, spec in PARAMETERS[name].items()
        }
        draw_seed = int(rng.integers(0, 2**63))
        local_rng = np.random.Generator(np.random.PCG64(draw_seed))
        clipped = []
        image = result["image"]
        height, width = image.shape
        if name in ("horizontal_flip", "vertical_flip", "rotate90"):
            for key in ("image", "masks", "validity"):
                if name == "rotate90":
                    result[key] = np.rot90(
                        result[key], parameters["turns"], axes=(-2, -1)
                    ).copy()
                else:
                    result[key] = np.flip(
                        result[key], axis=-1 if name == "horizontal_flip" else -2
                    ).copy()
        elif name == "brightness":
            result["image"] = image + parameters["delta"]
        elif name == "contrast":
            reference = (
                float(image[result["validity"]].mean())
                if result["validity"].any()
                else 0.0
            )
            parameters["reference_mean"] = reference
            result["image"] = (image - reference) * parameters["factor"] + reference
        elif name == "gamma":
            result["image"] = image ** parameters["gamma"]
        elif name == "gaussian_noise":
            result["image"] = image + local_rng.normal(
                0, parameters["sigma"], image.shape
            ).astype(np.float32)
        elif name == "gaussian_blur":
            result["image"] = gaussian_blur(image, parameters["sigma"])
        elif name == "crop":
            new_height = max(1, round(height * parameters["height_fraction"]))
            new_width = max(1, round(width * parameters["width_fraction"]))
            top = round((height - new_height) * parameters["top_fraction"])
            left = round((width - new_width) * parameters["left_fraction"])
            clipped = _window(result, top, left, new_height, new_width)
            parameters["rectangle_yxhw"] = [top, left, new_height, new_width]
        elif name == "scale":
            new_height = max(1, round(height * parameters["factor"]))
            new_width = max(1, round(width * parameters["factor"]))
            _resize_sample(result, new_height, new_width)
            parameters["resized_shape"] = [new_height, new_width]
            if parameters["keep_size"]:
                top, left = (new_height - height) // 2, (new_width - width) // 2
                clipped = _window(result, top, left, height, width)
                parameters["canvas_window_yxhw"] = [top, left, height, width]
        elif name == "elastic":
            _elastic(result, parameters, local_rng)
        result["image"] = np.clip(result["image"], 0, 1).astype(np.float32)
        result["image"][~result["validity"]] = 0
        remaining = result["masks"].any(axis=(1, 2))
        removed = result["instance_ids"][~remaining].tolist()
        event.update(
            parameters=parameters,
            random_seed=draw_seed,
            clipped_instance_ids=clipped,
            removed_instance_ids=removed,
            removal_reason="empty after clipping/resampling",
        )
        result["masks"] = result["masks"][remaining]
        result["instance_ids"] = result["instance_ids"][remaining]
        event["output_shape"] = list(result["image"].shape)
        event["output_boundary_contact_instance_ids"] = _boundary_contacts(result)
        trace.append(event)
    _validate_sample(result)
    return result, {"sample_seed": seed, "operations": trace}


def _boundary_contacts(sample):
    masks = sample["masks"]
    contact = (
        masks[:, 0, :].any(axis=1)
        | masks[:, -1, :].any(axis=1)
        | masks[:, :, 0].any(axis=1)
        | masks[:, :, -1].any(axis=1)
    )
    return sample["instance_ids"][contact].tolist()


def boundary_summary(sample):
    """Report canvas contact and coincident masks without merging source IDs."""
    masks = sample["masks"]
    equal_masks = {}
    for source_row, mask in zip(sample["instance_ids"], masks, strict=True):
        key = hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
        equal_masks.setdefault(key, []).append(int(source_row))
    return {
        "shape": list(sample["image"].shape),
        "instance_count": len(masks),
        "overlap_pixels": int((masks.sum(axis=0) > 1).sum()),
        "boundary_contact_instance_ids": _boundary_contacts(sample),
        "coincident_instance_ids": [
            ids for ids in equal_masks.values() if len(ids) > 1
        ],
        "invalid_padding_pixels": int((~sample["validity"]).sum()),
    }
