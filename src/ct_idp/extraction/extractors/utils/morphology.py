"""
Morphological Feature Extraction Utilities

Functions for computing geometric and morphological features from 3D masks.

All functions assume RAS orientation:
- Axis 0 (X): Left → Right
- Axis 1 (Y): Posterior → Anterior
- Axis 2 (Z): Inferior → Superior (feet → head)
"""

import numpy as np
from typing import Tuple, Dict
from scipy import ndimage


def compute_bounding_box(
    mask: np.ndarray,
    spacing: Tuple[float, float, float]
) -> Dict[str, float]:
    """
    Compute 3D bounding box dimensions in mm.

    Args:
        mask: Binary 3D mask
        spacing: Voxel spacing (sx, sy, sz) in mm

    Returns:
        Dictionary with:
            - bbox_x_mm: Width in X direction (left-right)
            - bbox_y_mm: Width in Y direction (posterior-anterior)
            - bbox_z_mm: Width in Z direction (inferior-superior)
            - bbox_min_x, bbox_max_x: X extent in voxels
            - bbox_min_y, bbox_max_y: Y extent in voxels
            - bbox_min_z, bbox_max_z: Z extent in voxels
    """
    if not np.any(mask):
        return {
            "bbox_x_mm": 0.0,
            "bbox_y_mm": 0.0,
            "bbox_z_mm": 0.0,
            "bbox_min_x": 0,
            "bbox_max_x": 0,
            "bbox_min_y": 0,
            "bbox_max_y": 0,
            "bbox_min_z": 0,
            "bbox_max_z": 0,
        }

    # Find non-zero coordinates
    coords = np.argwhere(mask > 0)

    # Get min/max for each axis
    min_coords = coords.min(axis=0)
    max_coords = coords.max(axis=0)

    # Compute dimensions in voxels
    dims_voxels = max_coords - min_coords + 1

    # Convert to mm
    bbox_x_mm = float(dims_voxels[0] * spacing[0])
    bbox_y_mm = float(dims_voxels[1] * spacing[1])
    bbox_z_mm = float(dims_voxels[2] * spacing[2])

    return {
        "bbox_x_mm": bbox_x_mm,
        "bbox_y_mm": bbox_y_mm,
        "bbox_z_mm": bbox_z_mm,
        "bbox_min_x": int(min_coords[0]),
        "bbox_max_x": int(max_coords[0]),
        "bbox_min_y": int(min_coords[1]),
        "bbox_max_y": int(max_coords[1]),
        "bbox_min_z": int(min_coords[2]),
        "bbox_max_z": int(max_coords[2]),
    }


def compute_extent(
    mask: np.ndarray,
    spacing: Tuple[float, float, float]
) -> Dict[str, float]:
    """
    Compute extent (organ volume / bounding box volume).

    Extent measures how "spread out" an organ is within its bounding box.
    - Extent = 1.0: organ fills entire bounding box (perfect box shape)
    - Extent < 1.0: organ is more irregular/sparse

    Args:
        mask: Binary 3D mask
        spacing: Voxel spacing (sx, sy, sz) in mm

    Returns:
        Dictionary with:
            - extent: Ratio of organ volume to bounding box volume
    """
    if not np.any(mask):
        return {"extent": 0.0}

    # Organ volume
    organ_volume = np.count_nonzero(mask) * np.prod(spacing)

    # Bounding box volume
    bbox = compute_bounding_box(mask, spacing)
    bbox_volume = bbox["bbox_x_mm"] * bbox["bbox_y_mm"] * bbox["bbox_z_mm"]

    if bbox_volume == 0:
        return {"extent": 0.0}

    extent = organ_volume / bbox_volume

    return {"extent": float(extent)}


def compute_centroid(
    mask: np.ndarray,
    spacing: Tuple[float, float, float]
) -> Dict[str, float]:
    """
    Compute center of mass (centroid) in mm coordinates.

    Args:
        mask: Binary 3D mask
        spacing: Voxel spacing (sx, sy, sz) in mm

    Returns:
        Dictionary with:
            - centroid_x_mm: X coordinate of centroid
            - centroid_y_mm: Y coordinate of centroid
            - centroid_z_mm: Z coordinate of centroid
    """
    if not np.any(mask):
        return {
            "centroid_x_mm": 0.0,
            "centroid_y_mm": 0.0,
            "centroid_z_mm": 0.0,
        }

    # Compute center of mass in voxel coordinates
    centroid_voxels = ndimage.center_of_mass(mask)

    # Convert to mm
    centroid_x_mm = float(centroid_voxels[0] * spacing[0])
    centroid_y_mm = float(centroid_voxels[1] * spacing[1])
    centroid_z_mm = float(centroid_voxels[2] * spacing[2])

    return {
        "centroid_x_mm": centroid_x_mm,
        "centroid_y_mm": centroid_y_mm,
        "centroid_z_mm": centroid_z_mm,
    }


def compute_surface_area(
    mask: np.ndarray,
    spacing: Tuple[float, float, float]
) -> float:
    """
    Estimate surface area in mm² using marching cubes approximation.

    Note: This is an approximation. For more accurate surface area,
    use skimage.measure.marching_cubes with proper mesh analysis.

    Args:
        mask: Binary 3D mask
        spacing: Voxel spacing (sx, sy, sz) in mm

    Returns:
        Estimated surface area in mm²
    """
    if not np.any(mask):
        return 0.0

    # Simple approximation: count face boundaries
    # Each internal face has area = spacing[i] * spacing[j]

    # Gradients along each axis (magnitude > 0 means boundary)
    grad_x = np.abs(np.diff(mask.astype(np.int8), axis=0))
    grad_y = np.abs(np.diff(mask.astype(np.int8), axis=1))
    grad_z = np.abs(np.diff(mask.astype(np.int8), axis=2))

    # Count boundary faces and compute areas
    area_yz = np.sum(grad_x) * spacing[1] * spacing[2]  # Faces perpendicular to X
    area_xz = np.sum(grad_y) * spacing[0] * spacing[2]  # Faces perpendicular to Y
    area_xy = np.sum(grad_z) * spacing[0] * spacing[1]  # Faces perpendicular to Z

    total_area = area_yz + area_xz + area_xy

    return float(total_area)


def compute_sphericity(
    mask: np.ndarray,
    spacing: Tuple[float, float, float]
) -> float:
    """
    Compute sphericity: how sphere-like is the organ?

    Sphericity = (π^(1/3) * (6*V)^(2/3)) / A

    Where:
    - V = volume
    - A = surface area

    Sphericity ranges from 0 to 1:
    - 1.0 = perfect sphere
    - < 1.0 = less spherical (more irregular)

    Args:
        mask: Binary 3D mask
        spacing: Voxel spacing (sx, sy, sz) in mm

    Returns:
        Sphericity value (0 to 1)
    """
    if not np.any(mask):
        return 0.0

    # Compute volume
    volume = np.count_nonzero(mask) * np.prod(spacing)

    # Compute surface area
    surface_area = compute_surface_area(mask, spacing)

    if surface_area == 0:
        return 0.0

    # Sphericity formula
    pi = np.pi
    numerator = (pi ** (1.0 / 3.0)) * ((6.0 * volume) ** (2.0 / 3.0))
    sphericity = numerator / surface_area

    # Clamp to [0, 1] (numerical errors might push slightly over 1)
    sphericity = min(sphericity, 1.0)

    return float(sphericity)


def compute_max_diameter(
    mask: np.ndarray,
    spacing: Tuple[float, float, float]
) -> Dict[str, float]:
    """
    Compute maximum diameter along each axis.

    Args:
        mask: Binary 3D mask
        spacing: Voxel spacing (sx, sy, sz) in mm

    Returns:
        Dictionary with:
            - max_diameter_x_mm: Max extent in X direction
            - max_diameter_y_mm: Max extent in Y direction
            - max_diameter_z_mm: Max extent in Z direction
            - max_diameter_3d_mm: Maximum of the three
    """
    bbox = compute_bounding_box(mask, spacing)

    max_diameter_x = bbox["bbox_x_mm"]
    max_diameter_y = bbox["bbox_y_mm"]
    max_diameter_z = bbox["bbox_z_mm"]

    max_diameter_3d = max(max_diameter_x, max_diameter_y, max_diameter_z)

    return {
        "max_diameter_x_mm": max_diameter_x,
        "max_diameter_y_mm": max_diameter_y,
        "max_diameter_z_mm": max_diameter_z,
        "max_diameter_3d_mm": float(max_diameter_3d),
    }


def compute_axial_diameter(
    mask: np.ndarray,
    spacing: Tuple[float, float, float]
) -> float:
    """
    Compute diameter in axial plane (X-Y plane).

    This is the maximum extent in the transverse slice.

    Args:
        mask: Binary 3D mask
        spacing: Voxel spacing (sx, sy, sz) in mm

    Returns:
        Axial diameter in mm
    """
    bbox = compute_bounding_box(mask, spacing)

    # Axial plane is X-Y
    diameter_x = bbox["bbox_x_mm"]
    diameter_y = bbox["bbox_y_mm"]

    # Max of the two
    axial_diameter = max(diameter_x, diameter_y)

    return float(axial_diameter)


def compute_craniocaudal_extent(
    mask: np.ndarray,
    spacing: Tuple[float, float, float]
) -> float:
    """
    Compute craniocaudal (head-to-feet) extent.

    In RAS orientation, this is the Z-axis extent.

    Args:
        mask: Binary 3D mask
        spacing: Voxel spacing (sx, sy, sz) in mm

    Returns:
        Craniocaudal extent in mm
    """
    bbox = compute_bounding_box(mask, spacing)
    return bbox["bbox_z_mm"]
