"""The complete small, notebook-independent foreground U-Net definition."""

import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Module):
    """Apply two same-padded 3x3 convolutions, each followed by ReLU.

    Parameters are registered by ``nn.Sequential``. ``in_channels`` and
    ``out_channels`` must be positive integers. A [B,C,H,W] floating tensor is
    mapped to [B,out_channels,H,W]; geometry is preserved. No normalization,
    dropout, file I/O or learned weights are loaded by construction.
    """

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )

    def forward(self, x):
        """Return registered convolution/ReLU operations on a floating BCHW input."""
        return self.layers(x)


class UNet(nn.Module):
    """Four-level scratch U-Net producing one foreground logit per input pixel.

    ``base_width`` defaults to 16 and must be a positive integer. Encoder widths
    are w,2w,4w,8w, with a 16w bottleneck; transpose convolutions learn upsampling.
    Inputs must be nonempty floating [B,1,H,W] tensors on the model's device.
    Zero padding on the bottom/right makes H/W multiples of 16; the returned
    [B,1,H,W] logits are cropped to exact input geometry. These same-padded blocks
    are a small modern teaching variant, not the original paper's valid convolutions.
    Apply sigmoid for probabilities, not before BCEWithLogits. Construction
    initializes random parameters but reads/writes no files. The architecture
    alone contains no learned cell knowledge; a checkpoint supplies fitted weights.
    """

    spatial_multiple = 16

    def __init__(self, base_width=16):
        super().__init__()
        if type(base_width) is not int or base_width < 1:
            raise ValueError("base_width must be a positive integer.")
        self.base_width = base_width
        widths = [base_width * 2**level for level in range(5)]
        self.encoder = nn.ModuleList(
            DoubleConv(1 if level == 0 else widths[level - 1], widths[level])
            for level in range(4)
        )
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(widths[3], widths[4])
        self.upsampling = nn.ModuleList(
            nn.ConvTranspose2d(widths[level + 1], widths[level], 2, stride=2)
            for level in reversed(range(4))
        )
        self.decoder = nn.ModuleList(
            DoubleConv(2 * widths[level], widths[level]) for level in reversed(range(4))
        )
        self.head = nn.Conv2d(base_width, 1, kernel_size=1)

    def forward(self, x):
        """Compute logits through skips and restore the exact original H/W."""
        if x.ndim != 4 or x.shape[1] != 1 or min(x.shape) < 1:
            raise ValueError("Expected nonempty [B,1,H,W] input.")
        height, width = x.shape[-2:]
        x = F.pad(x, (0, (-width) % 16, 0, (-height) % 16))
        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, block, skip in zip(self.upsampling, self.decoder, reversed(skips)):
            x = up(x)
            x = block(torch.cat((skip, x), dim=1))
        return self.head(x)[..., :height, :width]


def inspect_unet(device="mps", shape=(1, 1, 35, 51), base_width=16):
    """Exercise the actual model and capture block/skip geometry without fitting.

    ``device`` defaults to MPS and is never silently replaced. ``shape`` is an
    instructional BCHW synthetic fixture, independent of all real images.
    ``base_width`` selects the same model parameter used by training. Returns
    parameter/state counts, registered block shapes, original/restored geometry,
    output range and actual device/dtype. Missing MPS or invalid input raises an
    error. Uses no optimizer or files and does not establish training performance.
    A local forked CPU RNG seed makes this example independent of prior cells.
    """
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; no CPU fallback is used.")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261228)
        model = UNet(base_width).to(device)
    observed = {}
    handles = [
        layer.register_forward_hook(
            lambda module, inputs, output, name=name: observed.update(
                {name: list(output.shape)}
            )
        )
        for name, layer in model.named_modules()
        if name.startswith(("encoder.", "decoder.", "upsampling."))
        and name.count(".") == 1
        or name in ("bottleneck", "head")
    ]
    try:
        model.eval()
        with torch.no_grad():
            logits = model(torch.zeros(shape, device=device))
        if device == "mps":
            torch.mps.synchronize()
        return {
            "fixture": "synthetic zeros; no optimization",
            "input_shape": list(shape),
            "blocks": observed,
            "output_shape": list(logits.shape),
            "parameters": sum(p.numel() for p in model.parameters()),
            "state_tensors": len(model.state_dict()),
            "first_registered_parameter": next(iter(model.named_parameters()))[0],
            "device": str(logits.device),
            "dtype": str(logits.dtype),
            "probability_range": [
                logits.sigmoid().min().item(),
                logits.sigmoid().max().item(),
            ],
        }
    finally:
        for handle in handles:
            handle.remove()


def execute_model_notebook(output_dir="data/checks/milestone4/model-notebook"):
    """Run notebook 04 in a fresh project kernel, saving its executed evidence.

    ``output_dir`` is an unused directory under ignored data/. Returns the ordinary
    execution/source report. Requires the locked uv kernel and MPS; no real inputs
    or earlier notebook execution is required. Invalid paths, existing evidence or
    kernel/cell failures raise and preserve existing outputs. No training occurs.
    """
    from .helpers.augmentation_storage_helper import resolve_run
    from .helpers.notebook_helper import execute_notebook

    directory = resolve_run(output_dir)
    if (directory / "04_pytorch_unet.executed.ipynb").exists():
        raise FileExistsError("Existing notebook evidence is preserved.")
    return execute_notebook("04_pytorch_unet.ipynb", directory)
