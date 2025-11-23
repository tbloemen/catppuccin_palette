from enum import Enum
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.exposure import match_histograms
from skimage.measure import block_reduce
from sklearn.cluster import BisectingKMeans, KMeans
from sklearn.mixture import GaussianMixture


class Modes(Enum):
    ALL = 0
    KMEANS = 1
    HISTOGRAM_MATCHING = 2
    NEAREST_NEIGHBOR = 3
    DITHERING = 4
    GMM = 5
    BISECTING_KMEANS = 6


def quantize_palette(
    image_array: np.ndarray, num_colors: int = 16
) -> list[tuple[int, int, int]]:
    pixels = np.array(image_array).reshape(-1, 3)

    # Use a small subsample for large images to speed up clustering
    if len(pixels) > 100_000:
        idx = np.random.choice(len(pixels), 100_000, replace=False)
        pixels_sample = pixels[idx]
    else:
        pixels_sample = pixels

    # Perform KMeans clustering
    kmeans = KMeans(n_clusters=num_colors, n_init="auto")
    kmeans.fit(pixels_sample)

    # Extract cluster centers as the palette
    palette = np.clip(kmeans.cluster_centers_, 0, 255)
    return [(c[0], c[1], c[2]) for c in palette]


def find_nearest_color(
    color: np.ndarray, palette: list[tuple[int, int, int]]
) -> np.ndarray:
    if len(color.shape) < 2:
        color = color.reshape(1, -1)
    palette_array = np.array(palette)
    distances = np.sum((palette_array[None, :, :] - color[:, None, :]) ** 2, axis=2)
    nearest = np.argmin(distances, axis=1)
    return palette_array[nearest]


def kmeans(
    image_array: np.ndarray, custom_palette: list[tuple[int, int, int]]
) -> np.ndarray:
    original_shape = image_array.shape

    pixels = image_array.reshape(-1, 3)
    kmeans = KMeans(n_clusters=len(custom_palette))
    kmeans.fit(pixels)
    new_palette = find_nearest_color(kmeans.cluster_centers_, custom_palette)
    cluster_to_color = {i: new_palette[i] for i in range(len(new_palette))}
    assert kmeans.labels_ is not None
    new_pixels = [cluster_to_color[int(label)] for label in kmeans.labels_]
    new_image_array = np.array(new_pixels).reshape(original_shape).astype(np.uint8)
    return new_image_array


def bisecting_kmeans(
    image_array: np.ndarray, custom_palette: list[tuple[int, int, int]]
) -> np.ndarray:
    original_shape = image_array.shape

    pixels = image_array.reshape(-1, 3)
    kmeans = BisectingKMeans(n_clusters=len(custom_palette))
    kmeans.fit(pixels)
    new_palette = find_nearest_color(kmeans.cluster_centers_, custom_palette)
    cluster_to_color = {i: new_palette[i] for i in range(len(new_palette))}
    assert kmeans.labels_ is not None
    new_pixels = [cluster_to_color[int(label)] for label in kmeans.labels_]
    new_image_array = np.array(new_pixels).reshape(original_shape).astype(np.uint8)
    return new_image_array


def nearest_neighbor(
    image_array: np.ndarray, custom_palette: list[tuple[int, int, int]]
) -> np.ndarray:
    original_shape = image_array.shape

    pixels = image_array.reshape(-1, 3)
    new_pixels = find_nearest_color(pixels, custom_palette)
    new_image_array = np.array(new_pixels).reshape(original_shape).astype(np.uint8)
    return new_image_array


def histogram_matching(
    image_array: np.ndarray, custom_palette: list[tuple[int, int, int]]
) -> np.ndarray:
    palette_size = len(custom_palette)
    palette_image_array = np.array(
        [
            [custom_palette[i % palette_size] for i in range(image_array.shape[1])]
            for _ in range(image_array.shape[0])
        ],
        dtype=np.uint8,
    )
    matched_image_array = match_histograms(
        image_array, palette_image_array, channel_axis=-1
    ).astype(np.uint8)
    return matched_image_array


def dithering(
    image_array: np.ndarray,
    custom_palette: list[tuple[int, int, int]],
    downscale_exp: int = 3,
) -> np.ndarray:
    downscale_factor = 2**downscale_exp
    image_array = block_reduce(
        image_array,
        block_size=(downscale_factor, downscale_factor, 1),  # type: ignore
        func=np.mean,
    )
    height, width, _ = image_array.shape
    image_array = image_array.astype(np.float64)
    for y in range(height):
        for x in range(width):
            old_pixel = image_array[y, x].copy()
            new_pixel = find_nearest_color(old_pixel, custom_palette)
            image_array[y, x] = new_pixel
            error = old_pixel - new_pixel
            error = error.astype(np.float64).squeeze()

            if x + 1 < width:
                image_array[y, x + 1] += error * 7 / 16
            if y + 1 < height:
                if x > 0:
                    image_array[y + 1, x - 1] += error * 3 / 16
                image_array[y + 1, x] += error * 5 / 16
                if x + 1 < width:
                    image_array[y + 1, x + 1] += error * 1 / 16
    result = np.clip(image_array, 0, 255).astype(np.uint8)
    return result.repeat(downscale_factor, axis=0).repeat(downscale_factor, axis=1)


def gaussian_mixture_model(
    image_array: np.ndarray, custom_palette: list[tuple[int, int, int]]
) -> np.ndarray:
    original_shape = image_array.shape
    pixels = image_array.reshape(-1, 3)
    palette_array = np.array(custom_palette, dtype=np.float64)
    gmm = GaussianMixture(
        n_components=len(custom_palette),
        means_init=palette_array,
        covariance_type="tied",
    )
    gmm.fit(palette_array)
    probabilities = gmm.predict_proba(pixels)
    new_pixels = np.dot(probabilities, palette_array)
    return new_pixels.reshape(original_shape).astype(np.uint8)


def apply_custom_palette(
    image_path: Path, custom_palette: list[tuple[int, int, int]], mode: Modes
):
    image = Image.open(image_path).convert("RGB")
    image_array = np.array(image)
    result_array = image_array
    match mode:
        case Modes.KMEANS:
            result_array = kmeans(image_array, custom_palette)
        case Modes.HISTOGRAM_MATCHING:
            result_array = histogram_matching(image_array, custom_palette)
        case Modes.NEAREST_NEIGHBOR:
            result_array = nearest_neighbor(image_array, custom_palette)
        case Modes.DITHERING:
            result_array = dithering(image_array, custom_palette)
        case Modes.GMM:
            result_array = gaussian_mixture_model(image_array, custom_palette)
        case Modes.BISECTING_KMEANS:
            result_array = bisecting_kmeans(image_array, custom_palette)
    return Image.fromarray(result_array)
