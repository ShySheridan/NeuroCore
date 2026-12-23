#!/usr/bin/env python3
import argparse
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]


def prepare_digit(path):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
    background = Image.new("RGBA", image.size, "white")
    gray = Image.alpha_composite(background, image).convert("L")
    width, height = gray.size
    border = (
        list(gray.crop((0, 0, width, 1)).getdata())
        + list(gray.crop((0, height - 1, width, height)).getdata())
        + list(gray.crop((0, 0, 1, height)).getdata())
        + list(gray.crop((width - 1, 0, width, height)).getdata())
    )
    background_level = round(median(border))
    if background_level >= 128:
        ink = gray.point(lambda value: max(0, background_level - value))
    else:
        ink = gray.point(lambda value: max(0, value - background_level))
    peak = ink.getextrema()[1]
    if peak < 16:
        raise ValueError("на картинке не видно цифры на фоне")
    bounds = ink.point(lambda value: 255 if value > peak // 5 else 0).getbbox()
    digit = ImageOps.autocontrast(ink.crop(bounds))
    scale = 20 / max(digit.size)
    size = tuple(max(1, round(side * scale)) for side in digit.size)
    digit = digit.resize(size, Image.Resampling.LANCZOS)
    weights = digit.tobytes()
    mass = sum(weights)
    if mass == 0:
        raise ValueError("цифра исчезла при уменьшении картинки до 28×28")
    center_x = sum((index % digit.width) * weight for index, weight in enumerate(weights)) / mass
    center_y = sum((index // digit.width) * weight for index, weight in enumerate(weights)) / mass
    left = min(max(0, round(13.5 - center_x)), 28 - digit.width)
    top = min(max(0, round(13.5 - center_y)), 28 - digit.height)
    canvas = Image.new("L", (28, 28))
    canvas.paste(digit, (left, top))
    return canvas.tobytes()


def main():
    parser = argparse.ArgumentParser(description="Распознать одну рукописную цифру на изображении.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "build-release/neurocore_mnist")
    parser.add_argument("--data", type=Path, default=ROOT / "data/mnist")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs должно быть положительным числом")
    try:
        pixels = prepare_digit(args.image)
        with TemporaryDirectory(prefix="neurocore-digit-") as directory:
            path = Path(directory) / "digit.raw"
            path.write_bytes(pixels)
            return subprocess.run(
                [args.binary.resolve(), args.data, str(args.epochs), path], check=False
            ).returncode
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
