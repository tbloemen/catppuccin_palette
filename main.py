import argparse
from pathlib import Path
from time import time

import numpy as np
from PIL import Image

from algorithms import Modes, apply_custom_palette, quantize_palette


def run_and_save(
    image_path: Path, custom_palette: list[tuple[int, int, int]], mode: Modes
):
    print(mode.name)
    start = time()
    result = apply_custom_palette(image_path, custom_palette, mode)
    end = time()
    print("Elapsed time:", end - start)
    output_path = Path.cwd().joinpath(f"output/{mode.name}")
    output_path.mkdir(parents=True, exist_ok=True)
    result.save(output_path.joinpath(f"{image_path.name}"))
    result.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "image_path",
        help="The path to the image you want to convert into catpppuccin mocha colors.",
    )
    parser.add_argument(
        "--mode",
        "-m",
        help=f"The mode you want to use to convert the image.\nOptions: {[mode.name for mode in Modes]}",
    )
    parser.add_argument(
        "--use-image-palette",
        "-i",
        action="store_true",
        help="Use the image's own color palette instead of catppuccin mocha colors.",
    )
    args = parser.parse_args()

    image_path = Path(args.image_path)
    if not image_path.exists():
        print(f"The image file {args.image_path} doesn't exist.")
        raise SystemExit(1)

    selected_mode = Modes.ALL
    if args.mode:
        clean_str = str(args.mode).upper().strip()
        for mode in Modes:
            if mode.name == clean_str:
                selected_mode = mode
                break

    catppuccin_mocha = [
        (245, 224, 220),  # Rosewater
        (242, 205, 205),  # Flamingo
        (245, 194, 231),  # Pink
        (203, 166, 247),  # Mauve
        (243, 139, 168),  # Red
        (235, 160, 172),  # Maroon
        (250, 179, 135),  # Peach
        (249, 226, 175),  # Yellow
        (166, 227, 161),  # Green
        (148, 226, 213),  # Teal
        (137, 220, 235),  # Sky
        (116, 199, 236),  # Sapphire
        (137, 180, 250),  # Blue
        (180, 190, 254),  # Lavender
        (205, 214, 244),  # Text
        (186, 194, 222),  # Subtext 1
        (166, 173, 200),  # Subtext 0
        (147, 153, 178),  # Overlay 2
        (127, 132, 156),  # Overlay 1
        (108, 112, 134),  # Overlay 0
        (88, 91, 112),  # Surface 2
        (69, 71, 90),  # Surface 1
        (49, 50, 68),  # Surface 0
        (30, 30, 46),  # Base
        (24, 24, 37),  # Mantle
        (17, 17, 27),  # Crust
    ]

    # Determine which palette to use
    if args.use_image_palette:
        image = Image.open(image_path).convert("RGB")
        image_array = np.array(image)
        palette_to_use = quantize_palette(image_array)
    else:
        palette_to_use = catppuccin_mocha

    if selected_mode == Modes.ALL:
        for mode in Modes:
            if mode == Modes.ALL:
                continue
            run_and_save(image_path, palette_to_use, mode)
    else:
        run_and_save(image_path, palette_to_use, selected_mode)


if __name__ == "__main__":
    main()
