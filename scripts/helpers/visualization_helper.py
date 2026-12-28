"""Construct reference-mask views, live controls, and focused data evidence."""

import colorsys
import html
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .annotation_helper import decode_rle, read_annotations
from .io_helper import _write_json as _json
from .path_helper import GROUND_TRUTH_DIR, RAW_DIR


def _image_layers(image_id, annotations, data_dir):
    image = annotations[image_id]
    with Image.open(Path(data_dir) / "train" / f"{image_id}.png") as opened:
        original = np.array(opened.convert("RGB"))
    if original.shape[:2] != (image["height"], image["width"]):
        raise ValueError("Image dimensions changed relative to annotations.")
    colors = np.zeros_like(original, dtype=np.float32)
    counts = np.zeros(original.shape[:2], dtype=np.uint32)
    outlines = np.zeros(original.shape[:2], dtype=bool)
    for index, row in enumerate(image["annotations"]):
        mask = decode_rle(row["rle"], image["height"], image["width"])
        color = (
            np.array(colorsys.hsv_to_rgb((index * 0.618033988749895) % 1, 0.85, 1))
            * 255
        )
        colors[mask] += color
        counts += mask
        interior = np.zeros_like(mask)
        interior[1:-1, 1:-1] = (
            mask[1:-1, 1:-1]
            & mask[:-2, 1:-1]
            & mask[2:, 1:-1]
            & mask[1:-1, :-2]
            & mask[1:-1, 2:]
        )
        outlines |= mask & ~interior
    foreground = counts > 0
    colors[foreground] /= counts[foreground, None]
    colors[outlines] *= 0.35
    return original, colors, foreground


def _blend(layers, opacity):
    if not 0 <= opacity <= 1:
        raise ValueError("Opacity must be between zero and one.")
    original, colors, foreground = layers
    result = original.copy()
    result[foreground] = np.rint(
        original[foreground] * (1 - opacity) + colors[foreground] * opacity
    ).astype(np.uint8)
    return Image.fromarray(result)


def render_overlay(image_id, opacity=0.45, data_dir=RAW_DIR):
    """Render unique derived instances in original geometry, retaining partial overlaps."""
    return _blend(
        _image_layers(image_id, read_annotations(data_dir), data_dir), opacity
    )


def _png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def create_mask_viewer(image_ids=None, opacity=0.45, data_dir=RAW_DIR):
    """Return a live image selector, opacity slider, original, and colored overlay."""
    import ipywidgets as widgets

    annotations = read_annotations(data_dir)
    ids = sorted(annotations if image_ids is None else image_ids)
    if not ids or any(image_id not in annotations for image_id in ids):
        raise ValueError("Select at least one valid annotated image.")
    selector = widgets.Dropdown(
        options=[
            (
                f"{annotations[key]['cell_type']} | {key} | {len(annotations[key]['annotations'])} cells",
                key,
            )
            for key in ids
        ],
        description="Image:",
        layout=widgets.Layout(width="100%", max_width="650px"),
    )
    slider = widgets.FloatSlider(
        value=opacity,
        min=0,
        max=1,
        step=0.05,
        description="Opacity:",
        continuous_update=False,
    )
    info = widgets.HTML()
    original_widget = widgets.Image(format="png", layout=widgets.Layout(width="100%"))
    overlay_widget = widgets.Image(format="png", layout=widgets.Layout(width="100%"))
    cache = {"image_id": None}

    def update(change=None):
        image_id = selector.value
        if cache["image_id"] != image_id:
            cache.update(
                image_id=image_id, layers=_image_layers(image_id, annotations, data_dir)
            )
            original_widget.value = _png(Image.fromarray(cache["layers"][0]))
        overlay_widget.value = _png(_blend(cache["layers"], slider.value))
        image = annotations[image_id]
        info.value = f"<b>{html.escape(image_id)}</b> · {html.escape(image['cell_type'])} · {len(image['annotations'])} derived instances · opacity {slider.value:.2f}<br>sample_id: {html.escape(image['sample_id'])}<br>{len(image['duplicate_instances'])} exact duplicate rows removed from {image['original_annotation_count']} original rows. Partial overlaps are preserved and display averaged colors. Colors identify instances within this image."

    selector.observe(update, names="value")
    slider.observe(update, names="value")
    update()
    panels = widgets.HBox(
        [
            widgets.VBox(
                [widgets.HTML("<b>Original image</b>"), original_widget],
                layout=widgets.Layout(width="49%"),
            ),
            widgets.VBox(
                [widgets.HTML("<b>Derived reference instances</b>"), overlay_widget],
                layout=widgets.Layout(width="49%"),
            ),
        ]
    )
    return widgets.VBox([selector, slider, info, panels])


def export_examples(images, baseline, data_dir=RAW_DIR, output_dir=GROUND_TRUTH_DIR):
    """Export sparse/dense development examples of every type, never test examples."""
    roles = {row["image_id"]: row["role"] for row in baseline["assignments"]}
    annotations = read_annotations(data_dir)
    examples = []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for cell_type in sorted({row["cell_type"] for row in images}):
        choices = sorted(
            (
                row
                for row in images
                if row["cell_type"] == cell_type and roles[row["image_id"]] != "test"
            ),
            key=lambda row: (row["annotation_count"], row["image_id"]),
        )
        for label, row in (("sparse", choices[0]), ("dense", choices[-1])):
            layers = _image_layers(row["image_id"], annotations, data_dir)
            pair = Image.new("RGB", (row["width"] * 2, row["height"] + 32), "white")
            pair.paste(Image.fromarray(layers[0]), (0, 32))
            pair.paste(_blend(layers, 0.45), (row["width"], 32))
            ImageDraw.Draw(pair).text(
                (8, 8),
                f"{cell_type} {label}: {row['image_id']} | {row['annotation_count']} unique instances | original / derived reference (opacity 0.45)",
                fill="black",
            )
            filename = f"{cell_type}-{label}-{row['image_id']}.png"
            pair.save(output_dir / filename)
            examples.append(
                {
                    "image_id": row["image_id"],
                    "cell_type": cell_type,
                    "kind": label,
                    "instances": row["annotation_count"],
                    "role": roles[row["image_id"]],
                    "file": filename,
                }
            )
    _json(output_dir / "examples.json", examples)
    return examples


def related_image_example(image_ids, data_dir=RAW_DIR, output_dir=GROUND_TRUTH_DIR):
    """Display two unchanged original views as evidence of a shared sample field."""
    from IPython.display import Image as DisplayImage

    if len(image_ids) != 2:
        raise ValueError("Select two original image IDs for the related-view example.")
    annotations = read_annotations(data_dir)
    metadata = [annotations[image_id] for image_id in image_ids]
    if metadata[0]["sample_id"] != metadata[1]["sample_id"]:
        raise ValueError("The evidence pair must share its full sample_id.")
    originals = []
    for image_id in image_ids:
        with Image.open(Path(data_dir) / "train" / f"{image_id}.png") as image:
            originals.append(image.convert("RGB"))
    canvas = Image.new(
        "RGB",
        (
            sum(image.width for image in originals),
            max(image.height for image in originals) + 52,
        ),
        "white",
    )
    x = 0
    for image_id, image, meta in zip(image_ids, originals, metadata, strict=True):
        canvas.paste(image, (x, 52))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (x + 8, 8),
            f"Original {image_id} | sample_date: {meta['sample_date']}",
            fill="black",
        )
        draw.text((x + 8, 27), f"sample_id: {meta['sample_id']}", fill="black")
        x += image.width
    output = Path(output_dir) / "related-original-views.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return DisplayImage(filename=str(output))


def data_summary(result):
    """Build readable notebook inventory and partition tables from saved findings."""
    from IPython.display import HTML

    inventory = result["inventory"]
    parts = [
        f"<p><b>{inventory['image_count']} images; {inventory['annotation_count']:,} derived unique instances; {inventory['sample_groups']} sample groups.</b><br>{inventory['original_annotation_count']:,} unchanged original annotation rows; {inventory['removed_duplicate_count']} exact image-local duplicates removed from derived data.<br>{inventory['images_with_overlap']} images retain partial overlaps between distinct masks.</p>"
    ]
    parts.append(
        "<table><thead><tr><th>Protocol</th><th>Fold</th><th>Role</th><th>Images</th><th>Groups</th><th>astro</th><th>cort</th><th>shsy5y</th></tr></thead><tbody>"
    )
    for name, split in result["splits"].items():
        for fold, counts in split["contexts"].items():
            for role, count in counts.items():
                values = [
                    name,
                    fold,
                    role,
                    count["images"],
                    count["groups"],
                    *[
                        count["cell_type_images"].get(key, 0)
                        for key in ("astro", "cort", "shsy5y")
                    ],
                ]
                parts.append(
                    "<tr>"
                    + "".join(f"<td>{html.escape(str(value))}</td>" for value in values)
                    + "</tr>"
                )
    parts.append(
        "</tbody></table><p>The fixed test set is identical in every row context. CV folds are for later development validation; no model has been trained. Final refit has no validation subset.</p>"
    )
    return HTML("".join(parts))
