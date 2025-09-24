# Catppuccin Pallete

This is a personal project to apply the [catppuccin](https://catppuccin.com/) color palette to any image, using various algorithms.
Install this project by cloning the repository and installing the necessary packages through uv.
Run the project by running `uv run main.py [--mode MODE] path/to/img`, where MODE is one of the modes listed below.
If you don't specify any mode, all algorithms will be run.
The results can be found in the output folder.

## Comparison of algorithms

### Normal

![Normal](./resources/cherry-blossom-at-night.jpg)

### Bisecting K-Means

![Bisecting K-Means](./output/BISECTING_KMEANS/cherry-blossom-at-night.jpg)

### K-Means

![K-Means](./output/KMEANS/cherry-blossom-at-night.jpg)

### Nearest Neighbor

![Nearest Neighbor](./output/NEAREST_NEIGHBOR/cherry-blossom-at-night.jpg)

### GMM

![GMM](./output/GMM/cherry-blossom-at-night.jpg)

### Dithering

![Dithering](./output/DITHERING/cherry-blossom-at-night.jpg)

### Histogram Matching

![Histogram Matching](./output/HISTOGRAM_MATCHING/cherry-blossom-at-night.jpg)
