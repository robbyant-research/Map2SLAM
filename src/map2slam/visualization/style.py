"""One portable font for Matplotlib figures and Pillow video labels."""

from functools import lru_cache
from pathlib import Path


def font_path(font: Path | None = None) -> Path:
    if font is not None:
        path = Path(font).expanduser().resolve()

        if not path.is_file():
            raise FileNotFoundError(f"Font file not found: {path}")

        return path
    return Path(__file__).resolve().parent / "fonts/LibertinusSans-Regular.ttf"


def font_metadata(font: Path | None = None) -> dict:
    from PIL import ImageFont

    path = font_path(font)
    family, style = ImageFont.truetype(str(path), size=12).getname()

    return {
        "family": family,
        "style": style,
        "file": str(path),
    }


def configure_matplotlib(font: Path | None = None) -> dict:
    import matplotlib
    from matplotlib import font_manager

    metadata = font_metadata(font)

    font_manager.fontManager.addfont(str(font_path(font)))

    matplotlib.rcParams.update(
        {
            "font.family": metadata["family"],
            "font.size": 12,
            "axes.titlesize": 16,
            "axes.labelsize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "pdf.fonttype": 42,
        }
    )

    return metadata


@lru_cache(maxsize=32)
def pillow_font(size: int, font: Path | None = None):
    from PIL import ImageFont

    return ImageFont.truetype(str(font_path(font)), size=max(1, int(size)))
