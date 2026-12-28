"""Visualize source-instance identity, geometry, and finite augmentation examples."""

import base64
import colorsys
import html
import io
import json

import numpy as np
from PIL import Image, ImageDraw

from .augmentation_helper import PARAMETERS, boundary_summary, transform_sample
from .augmentation_storage_helper import original_sample, read_sample, resolve_run


def overlay(sample, opacity):
    """Average overlapping source-instance colors without changing the masks."""
    if not 0 <= opacity <= 1:
        raise ValueError("Opacity must lie in [0,1].")
    gray = np.rint(sample["image"] * 255).astype(np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    colors = np.zeros_like(rgb, dtype=np.float32)
    counts = np.zeros(gray.shape, dtype=np.int32)
    for source_row, mask in zip(sample["instance_ids"], sample["masks"], strict=True):
        color = (
            np.array(
                colorsys.hsv_to_rgb((int(source_row) * 0.618033988749895) % 1, 0.85, 1)
            )
            * 255
        )
        colors[mask] += color
        counts += mask
    foreground = counts > 0
    colors[foreground] /= counts[foreground, None]
    rgb[foreground] = np.rint(
        (1 - opacity) * rgb[foreground] + opacity * colors[foreground]
    ).astype(np.uint8)
    # Invalid padding is a display annotation only, never a new reference label.
    rgb[~sample["validity"]] = [110, 30, 110]
    return Image.fromarray(rgb)


def png_bytes(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def comparison_image(original, transformed, opacity=0.45, title=""):
    """Render original/transformed pixels and overlays with truthful aspect ratios."""
    panels = [
        ("Original pixels", overlay(original, 0)),
        ("Augmented pixels", overlay(transformed, 0)),
        ("Original instances", overlay(original, opacity)),
        ("Augmented instances", overlay(transformed, opacity)),
    ]
    cell_width = max(image.width for _, image in panels)
    cell_height = max(image.height for _, image in panels)
    canvas = Image.new("RGB", (2 * cell_width, 2 * (cell_height + 25) + 32), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill="black")
    for index, (label, image) in enumerate(panels):
        x, y = (index % 2) * cell_width, 32 + (index // 2) * (cell_height + 25)
        draw.text(
            (x + 8, y + 5), f"{label}: {image.width} x {image.height}", fill="black"
        )
        canvas.paste(image, (x, y + 25))
    return canvas


def gallery(run_dir, context, opacity=0.45):
    """Save finite diagnostic previews and return a self-contained HTML display."""
    from IPython.display import HTML

    directory = resolve_run(run_dir) / "augmentation"
    manifest = json.loads((directory / "manifest.json").read_text())
    previews = directory / "previews"
    previews.mkdir(exist_ok=True)
    cards = []
    for entry in manifest["entries"]:
        original = original_sample(context, entry["source"]["image_id"])
        sample = read_sample(directory / entry["file"])
        title = f"{entry['source']['cell_type']} | {entry['source']['image_id']} | {entry['recipe']}"
        comparison = comparison_image(original, sample, opacity, title)
        comparison.thumbnail((1000, 1000))
        encoded = png_bytes(comparison)
        path = previews / f"{entry['sample_id']}.png"
        if path.exists() and path.read_bytes() != encoded:
            raise FileExistsError(f"Different existing preview preserved: {path}")
        if not path.exists():
            path.write_bytes(encoded)
        info = html.escape(
            json.dumps({"summary": entry["summary"], "draws": entry["trace"]}, indent=2)
        )
        cards.append(
            f'<section><h3>{html.escape(title)}</h3><img style="max-width:100%;width:800px" src="data:image/png;base64,{base64.b64encode(encoded).decode()}"/><details><summary>Realized parameters and boundary events</summary><pre>{info}</pre></details></section>'
        )
    body = (
        "<h2>Finite augmentation diagnostics</h2><p>Examples only; no training recipe or accuracy benefit is selected. Purple indicates invalid padding. Instance colors follow original CSV rows; overlaps display averaged colors.</p>"
        + "".join(cards)
    )
    index = previews / "index.html"
    document = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Augmentation diagnostics</title><body>'
        + body
        + "</body></html>"
    )
    if index.exists() and index.read_text() != document:
        raise FileExistsError("A different saved gallery was preserved.")
    if not index.exists():
        index.write_text(document)
    return HTML(body)


def create_viewer(context, configuration, image_ids, seed, opacity):
    """Build live controls; callbacks retain only the currently viewed image pair."""
    import ipywidgets as widgets

    selector = widgets.Dropdown(
        options=[
            (
                f"{context['images'][key]['cell_type']} | {key} | {context['assignments'][key]['role']}",
                key,
            )
            for key in image_ids
        ],
        description="Image:",
        layout=widgets.Layout(width="650px"),
    )
    operation = widgets.Dropdown(
        options=["identity", *PARAMETERS, "configured_composition"],
        description="Operation:",
        layout=widgets.Layout(width="450px"),
    )
    seed_widget = widgets.BoundedIntText(
        value=seed, min=0, max=2**53 - 1, description="Seed:"
    )
    opacity_widget = widgets.FloatSlider(
        value=opacity,
        min=0,
        max=1,
        step=0.05,
        description="Opacity:",
        continuous_update=False,
    )
    regenerate = widgets.Button(
        description="Next seed", tooltip="Increment the visible seed and regenerate"
    )
    composition = widgets.Textarea(
        value=json.dumps(configuration, indent=2),
        description="Recipe JSON:",
        layout=widgets.Layout(width="700px", height="180px"),
    )
    parameters = widgets.VBox()
    info = widgets.HTML()
    error = widgets.HTML()
    images = [
        widgets.Image(format="png", layout=widgets.Layout(width="100%"))
        for _ in range(4)
    ]
    state = {"image_id": None, "original": None, "controls": {}}

    def update(change=None):
        try:
            image_id = selector.value
            if state["image_id"] != image_id:
                state.update(
                    image_id=image_id, original=original_sample(context, image_id)
                )
            name = operation.value
            config = {"seed": seed_widget.value, "operations": []}
            if name == "configured_composition":
                config = json.loads(composition.value)
                config["seed"] = seed_widget.value
            elif name != "identity":
                config["operations"] = [
                    {
                        "name": name,
                        **{
                            key: control.value
                            for key, control in state["controls"].items()
                        },
                    }
                ]
            sample, trace = transform_sample(state["original"], config, image_id)
            for widget, value in zip(
                images,
                [
                    overlay(state["original"], 0),
                    overlay(sample, 0),
                    overlay(state["original"], opacity_widget.value),
                    overlay(sample, opacity_widget.value),
                ],
                strict=True,
            ):
                widget.value = png_bytes(value)
            summary = {
                "original": boundary_summary(state["original"]),
                "augmented": boundary_summary(sample),
                "realized": trace,
            }
            info.value = (
                "<p>Exploratory live preview, not saved training data. Purple = invalid padding; source-row colors remain stable. Boundary contact alone does not prove a new truncation.</p><pre style='max-height:300px;overflow:auto'>"
                + html.escape(json.dumps(summary, indent=2))
                + "</pre>"
            )
            error.value = ""
            state.update(sample=sample, trace=trace, configuration=config)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as failure:
            error.value = f"<b>Configuration error:</b> {html.escape(str(failure))}"

    def change_operation(change=None):
        controls = {}
        for key, (low, high, default, kind) in PARAMETERS.get(
            operation.value, {}
        ).items():
            initial = sum(default) / 2 if isinstance(default, list) else default
            if kind == "boolean":
                control = widgets.Checkbox(value=initial, description=key)
            elif kind == "integer":
                control = widgets.BoundedIntText(
                    value=initial,
                    min=low,
                    max=high,
                    description=key,
                    style={"description_width": "initial"},
                )
            else:
                control = widgets.BoundedFloatText(
                    value=initial,
                    min=low,
                    max=high,
                    step=0.01,
                    description=key,
                    style={"description_width": "initial"},
                )
            control.observe(update, names="value")
            controls[key] = control
        state["controls"] = controls
        parameters.children = tuple(controls.values())
        update()

    def next_seed(button):
        seed_widget.value += 1

    operation.observe(change_operation, names="value")
    for control in (selector, seed_widget, opacity_widget, composition):
        control.observe(update, names="value")
    regenerate.on_click(next_seed)
    change_operation()
    panels = widgets.VBox(
        [
            widgets.HBox(
                [
                    widgets.VBox(
                        [widgets.HTML("<b>Original pixels</b>"), images[0]],
                        layout=widgets.Layout(width="49%"),
                    ),
                    widgets.VBox(
                        [widgets.HTML("<b>Augmented pixels</b>"), images[1]],
                        layout=widgets.Layout(width="49%"),
                    ),
                ]
            ),
            widgets.HBox(
                [
                    widgets.VBox(
                        [widgets.HTML("<b>Original instances</b>"), images[2]],
                        layout=widgets.Layout(width="49%"),
                    ),
                    widgets.VBox(
                        [widgets.HTML("<b>Augmented instances</b>"), images[3]],
                        layout=widgets.Layout(width="49%"),
                    ),
                ]
            ),
        ]
    )
    return widgets.VBox(
        [
            selector,
            operation,
            parameters,
            widgets.HBox([seed_widget, regenerate]),
            opacity_widget,
            composition,
            error,
            panels,
            info,
        ]
    )
