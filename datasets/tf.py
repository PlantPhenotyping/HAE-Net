"""Point-cloud augmentations used during HAE-Net training."""

import numpy as np
import open3d as o3d
from matplotlib.colors import hsv_to_rgb, rgb_to_hsv
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import convolve


def get_geom_aug(config):
    """Sample a homogeneous scale, rotation, and shear transformation."""
    transform_cfg = config["transform"]

    scale = np.random.uniform(
        transform_cfg["scale"]["min_factor"],
        transform_cfg["scale"]["max_factor"],
        size=4,
    )
    scale[-1] = 1
    transform = np.diag(scale)

    rotations = (
        (2, transform_cfg["rotation"]["max_z"]),
        (1, transform_cfg["rotation"]["max_y"]),
        (0, transform_cfg["rotation"]["max_x"]),
    )
    for axis, maximum_degrees in rotations:
        angle = np.random.uniform(-maximum_degrees, maximum_degrees) * np.pi / 180.0
        angles = np.zeros(3)
        angles[axis] = angle
        rotation = np.eye(4)
        rotation[:3, :3] = o3d.geometry.get_rotation_matrix_from_xyz(angles)
        transform = rotation @ transform

    shear_cfg = transform_cfg["shear"]
    shear = np.random.uniform(
        -shear_cfg["max_factor"], shear_cfg["max_factor"], size=3
    )
    shear_transform = np.eye(4)
    shear_transform[0, 1] = shear[0]
    shear_transform[0, 2] = shear[1]
    shear_transform[1, 2] = shear[2]
    return shear_transform @ transform


def color_jitter(config, colors):
    """Apply random contrast, brightness, hue, and saturation changes."""
    color_cfg = config["transform"]["color"]
    contrast = np.random.uniform(*color_cfg["contrast"])
    brightness = np.random.uniform(-color_cfg["brightness"], color_cfg["brightness"])
    colors = contrast * colors + brightness

    try:
        hsv = rgb_to_hsv(colors.numpy())
    except IndexError:
        return colors

    hsv[:, 0] += np.random.uniform(-color_cfg["hue"], color_cfg["hue"])
    hsv[:, 1] += np.random.uniform(
        -color_cfg["saturation"], color_cfg["saturation"]
    )
    return o3d.core.Tensor(hsv_to_rgb(hsv))


def elastic_distortion(pointcloud, granularity, magnitude):
    """Apply smooth random displacement to sparse 3D coordinates.

    This implementation follows the public augmentation routine from
    chrischoy/SpatioTemporalSegmentation.
    """
    blur_x = np.ones((3, 1, 1, 1), dtype="float32") / 3
    blur_y = np.ones((1, 3, 1, 1), dtype="float32") / 3
    blur_z = np.ones((1, 1, 3, 1), dtype="float32") / 3
    coords = pointcloud[:, :3]
    coords_min = coords.min(axis=0)

    noise_dim = ((coords - coords_min).max(axis=0) // granularity).astype(int) + 3
    noise = np.random.randn(*noise_dim, 3).astype(np.float32)
    for _ in range(2):
        noise = convolve(noise, blur_x, mode="constant", cval=0)
        noise = convolve(noise, blur_y, mode="constant", cval=0)
        noise = convolve(noise, blur_z, mode="constant", cval=0)

    axes = [
        np.linspace(axis_min, axis_max, size)
        for axis_min, axis_max, size in zip(
            coords_min - granularity,
            coords_min + granularity * (noise_dim - 2),
            noise_dim,
        )
    ]
    interpolator = RegularGridInterpolator(
        axes, noise, bounds_error=False, fill_value=0
    )
    pointcloud[:, :3] = coords + interpolator(coords) * magnitude
    return pointcloud
