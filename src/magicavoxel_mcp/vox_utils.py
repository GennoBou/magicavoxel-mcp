"""Utility functions for reading, writing, and manipulating MagicaVoxel .vox files."""

import math
import os
import random
import struct
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


GRID = 256
NEIGHBORS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
MAX_VOXELS = 1 << 22
MAX_SLICE_SPAN = 64
SNAPSHOT_ANGLES = ("front", "back", "left", "right", "top", "bottom")


def _span(a: int, b: int) -> range:
    """Return an inclusive range between a and b clamped to the 0-255 grid."""
    return range(max(0, min(a, b)), min(GRID - 1, max(a, b)) + 1)


def _check_volume(*spans: range) -> None:
    """Reject a bounding box whose volume exceeds MAX_VOXELS."""
    volume = len(spans[0]) * len(spans[1]) * len(spans[2])
    if volume > MAX_VOXELS:
        raise ValueError(f"Region of {volume} voxels is larger than the {MAX_VOXELS} allowed in one operation")


def _check_color(color_index: int) -> None:
    """Validate that a color index is within 0-255."""
    if not 0 <= color_index <= 255:
        raise ValueError(f"Color index {color_index} is outside 0-255")


def _normalize_region(
    x1: Optional[int] = None,
    y1: Optional[int] = None,
    z1: Optional[int] = None,
    x2: Optional[int] = None,
    y2: Optional[int] = None,
    z2: Optional[int] = None,
) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """Validate optional region bounds on 0-255 and return inclusive (lo, hi) corners."""
    pairs = ((x1, x2), (y1, y2), (z1, z2))
    lo = []
    hi = []
    for name_pair, (a, b) in zip((("x1", "x2"), ("y1", "y2"), ("z1", "z2")), pairs):
        for label, val in zip(name_pair, (a, b)):
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or not 0 <= val < GRID):
                raise ValueError(f"Coordinate {label}={val!r} is outside 0-{GRID - 1}")
        if a is not None and b is not None:
            lo.append(min(a, b))
            hi.append(max(a, b))
        else:
            lo.append(0 if a is None else a)
            hi.append(GRID - 1 if b is None else b)
    return (lo[0], lo[1], lo[2]), (hi[0], hi[1], hi[2])


class VoxelModel:
    """Represents a voxel model using MagicaVoxel's Z-up coordinate system."""

    def __init__(self, size_x: int = 0, size_y: int = 0, size_z: int = 0):
        for size in (size_x, size_y, size_z):
            if not 0 <= size <= GRID:
                raise ValueError(f"Model size {size} is outside 0-{GRID}")
        self.size_x = size_x
        self.size_y = size_y
        self.size_z = size_z
        self.voxels: dict[Tuple[int, int, int], int] = {}
        self.palette = self._default_palette()
        self.clipped = 0
        self.version = 150
        self.layout: list = ["MODEL", "RGBA"]
        self.model_count = 1
        self.spare_rgba = bytes(4)
        self.loaded_size: Optional[Tuple[int, int, int]] = None
        self.loaded_count = 0
        self.shift = (0, 0, 0)

    def file_size(self) -> Tuple[int, int, int]:
        """Return the SIZE written to disk: max of declared size and voxel bounds, at least 1."""
        bounds = self.get_bounds()
        declared = (self.size_x, self.size_y, self.size_z)
        return tuple(max(1, min(GRID, max(declared[i], bounds[i]))) for i in range(3))

    def _default_palette(self) -> List[Tuple[int, int, int, int]]:
        """Return the default 256-entry RGBA palette where index 0 is empty."""
        palette = [(0, 0, 0, 0)]
        basic_colors = [
            (255, 255, 255, 255),
            (255, 0, 0, 255),
            (0, 255, 0, 255),
            (0, 0, 255, 255),
            (255, 255, 0, 255),
            (255, 0, 255, 255),
            (0, 255, 255, 255),
        ]
        palette.extend(basic_colors)
        for i in range(8, 256):
            gray = i % 256
            palette.append((gray, gray, gray, 255))
        return palette

    def set_voxel(self, x: int, y: int, z: int, color_index: int) -> None:
        """Set a voxel at (x, y, z); 0 removes it and out-of-bounds positions increment clipped."""
        _check_color(color_index)
        if 0 <= x < GRID and 0 <= y < GRID and 0 <= z < GRID:
            if color_index > 0:
                if len(self.voxels) >= MAX_VOXELS and (x, y, z) not in self.voxels:
                    raise ValueError(f"Model would exceed {MAX_VOXELS} voxels")
                self.voxels[(x, y, z)] = color_index
            elif (x, y, z) in self.voxels:
                del self.voxels[(x, y, z)]
        elif color_index > 0:
            self.clipped += 1

    def get_voxel(self, x: int, y: int, z: int) -> int:
        """Return color index at (x, y, z), or 0 if empty."""
        return self.voxels.get((x, y, z), 0)

    def remove_voxel(self, x: int, y: int, z: int) -> None:
        """Remove a voxel at (x, y, z) if present."""
        if (x, y, z) in self.voxels:
            del self.voxels[(x, y, z)]

    def fill_box(self, x1: int, y1: int, z1: int, x2: int, y2: int, z2: int, color_index: int) -> None:
        """Fill an inclusive axis-aligned box with color_index."""
        xs, ys, zs = self._clamp_box((x1, y1, z1), (x2, y2, z2), color_index)
        for x in xs:
            for y in ys:
                for z in zs:
                    self.set_voxel(x, y, z, color_index)

    def _clamp_box(self, lo, hi, color_index: int = 1) -> Tuple[range, range, range]:
        """Clamp an inclusive box to the grid and track clipped voxels."""
        spans = tuple(_span(lo[i], hi[i]) for i in range(3))
        _check_volume(*spans)
        full = 1
        for i in range(3):
            full *= abs(hi[i] - lo[i]) + 1
        if color_index > 0 and full > len(spans[0]) * len(spans[1]) * len(spans[2]):
            self.clipped += full - len(spans[0]) * len(spans[1]) * len(spans[2])
        return spans

    def _region(self, x1: int, y1: int, z1: int, x2: int, y2: int, z2: int) -> Dict[Tuple[int, int, int], int]:
        """Return voxels inside an inclusive box."""
        lo = (min(x1, x2), min(y1, y2), min(z1, z2))
        hi = (max(x1, x2), max(y1, y2), max(z1, z2))
        return {
            pos: c
            for pos, c in self.voxels.items()
            if all(lo[i] <= pos[i] <= hi[i] for i in range(3))
        }

    def get_voxel_count(self) -> int:
        """Return total number of non-empty voxels."""
        return len(self.voxels)

    def get_bounds(self) -> Tuple[int, int, int]:
        """Return (max_x + 1, max_y + 1, max_z + 1), or (0, 0, 0) if empty."""
        if not self.voxels:
            return (0, 0, 0)
        xs = [x for x, y, z in self.voxels.keys()]
        ys = [y for x, y, z in self.voxels.keys()]
        zs = [z for x, y, z in self.voxels.keys()]
        return (max(xs) + 1, max(ys) + 1, max(zs) + 1)

    def get_extent(self) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        """Return inclusive (min, max) corners of the occupied voxels."""
        keys = self.voxels.keys()
        lo = tuple(min(p[i] for p in keys) for i in range(3))
        hi = tuple(max(p[i] for p in keys) for i in range(3))
        return lo, hi

    def _fill_shape(self, lo, hi, inside, color_index: int, hollow: bool) -> None:
        """Fill voxels inside lo..hi where inside(x, y, z) holds, optionally keeping only surface."""
        spans = tuple(_span(lo[i], hi[i]) for i in range(3))
        if any(len(spans[i]) < hi[i] - lo[i] + 1 for i in range(3)):
            self.clipped += 1
        for x in spans[0]:
            for y in spans[1]:
                for z in spans[2]:
                    if not inside(x, y, z):
                        continue
                    if hollow and all(inside(x + dx, y + dy, z + dz) for dx, dy, dz in NEIGHBORS):
                        continue
                    self.set_voxel(x, y, z, color_index)

    def create_sphere(self, center_x: int, center_y: int, center_z: int, radius: int, color_index: int, hollow: bool = False) -> None:
        """Create a solid or hollow sphere centered at (center_x, center_y, center_z)."""
        radius_sq = radius * radius

        def inside(x: int, y: int, z: int) -> bool:
            return (x - center_x) ** 2 + (y - center_y) ** 2 + (z - center_z) ** 2 <= radius_sq

        self._fill_shape(
            (center_x - radius, center_y - radius, center_z - radius),
            (center_x + radius, center_y + radius, center_z + radius),
            inside,
            color_index,
            hollow,
        )

    def _fill_along_axis(
        self,
        origin: Tuple[int, int, int],
        axis: str,
        length: int,
        reach: int,
        inside_local,
        color_index: int,
        hollow: bool,
    ) -> None:
        """Fill a shape defined in local (along, u, v) coordinates along the given axis."""
        if axis not in ("x", "y", "z"):
            raise ValueError(f"Axis must be 'x', 'y' or 'z', not {axis!r}")
        ox, oy, oz = origin
        along = {"x": 0, "y": 1, "z": 2}[axis]
        across = [i for i in range(3) if i != along]
        lo, hi = [0, 0, 0], [0, 0, 0]
        lo[along], hi[along] = origin[along], origin[along] + length - 1
        for i in across:
            lo[i], hi[i] = origin[i] - reach, origin[i] + reach

        def inside(x: int, y: int, z: int) -> bool:
            d = (x - ox, y - oy, z - oz)
            return inside_local(d[along], d[across[0]], d[across[1]])

        self._fill_shape(lo, hi, inside, color_index, hollow)

    def create_cylinder(
        self,
        center_x: int,
        center_y: int,
        center_z: int,
        radius: int,
        height: int,
        axis: str = "z",
        color_index: int = 1,
        hollow: bool = False,
    ) -> None:
        """Create a cylinder rising from its base center along the axis ('x', 'y', or 'z')."""
        radius_sq = radius * radius

        def inside(a: int, u: int, v: int) -> bool:
            return 0 <= a < height and u * u + v * v <= radius_sq

        self._fill_along_axis((center_x, center_y, center_z), axis, height, radius, inside, color_index, hollow)

    def create_pyramid(
        self,
        base_x: int,
        base_y: int,
        base_z: int,
        base_width: int,
        base_depth: int,
        height: int,
        color_index: int = 1,
        hollow: bool = False,
    ) -> None:
        """Create a pyramid rising along +Z from a base corner with width on X and depth on Y."""
        def inside(x: int, y: int, z: int) -> bool:
            layer = z - base_z
            if not 0 <= layer < height:
                return False
            current_width = max(1, int(base_width * (1 - layer / height)))
            current_depth = max(1, int(base_depth * (1 - layer / height)))
            x0 = base_x + (base_width - current_width) // 2
            y0 = base_y + (base_depth - current_depth) // 2
            return x0 <= x < x0 + current_width and y0 <= y < y0 + current_depth

        self._fill_shape(
            (base_x, base_y, base_z),
            (base_x + base_width - 1, base_y + base_depth - 1, base_z + height - 1),
            inside,
            color_index,
            hollow,
        )

    def replace_color(
        self,
        old_color: int,
        new_color: int,
        x1: Optional[int] = None,
        y1: Optional[int] = None,
        z1: Optional[int] = None,
        x2: Optional[int] = None,
        y2: Optional[int] = None,
        z2: Optional[int] = None,
        surface_only: bool = False,
    ) -> int:
        """Replace matching voxels of old_color with new_color (0 removes them) and return the count."""
        _check_color(old_color)
        _check_color(new_color)
        lo, hi = _normalize_region(x1, y1, z1, x2, y2, z2)
        matches = []
        for pos, c in self.voxels.items():
            if c != old_color:
                continue
            if not (lo[0] <= pos[0] <= hi[0] and lo[1] <= pos[1] <= hi[1] and lo[2] <= pos[2] <= hi[2]):
                continue
            if surface_only and all((pos[0] + dx, pos[1] + dy, pos[2] + dz) in self.voxels for dx, dy, dz in NEIGHBORS):
                continue
            matches.append(pos)
        for pos in matches:
            self.set_voxel(*pos, new_color)
        return len(matches)

    def set_palette_color(self, color_index: int, r: int, g: int, b: int, a: int = 255) -> None:
        """Set a palette entry for index 1-255."""
        if not 1 <= color_index <= 255:
            raise ValueError(f"Palette index {color_index} is outside 1-255")
        for component in (r, g, b, a):
            if not 0 <= component <= 255:
                raise ValueError(f"Colour component {component} is outside 0-255")
        self.palette[color_index] = (r, g, b, a)

    def count_colors(self) -> dict:
        """Return a mapping of color_index to voxel count."""
        color_counts: dict[int, int] = {}
        for color_idx in self.voxels.values():
            color_counts[color_idx] = color_counts.get(color_idx, 0) + 1
        return color_counts

    def copy_region(
        self,
        x1: int,
        y1: int,
        z1: int,
        x2: int,
        y2: int,
        z2: int,
        target_x: int,
        target_y: int,
        target_z: int,
        overwrite: bool = True,
    ) -> None:
        """Copy a region of voxels to target minimum corner."""
        source_voxels = self._region(x1, y1, z1, x2, y2, z2)
        offset_x = target_x - min(x1, x2)
        offset_y = target_y - min(y1, y2)
        offset_z = target_z - min(z1, z2)

        for (x, y, z), color_idx in source_voxels.items():
            new_x = x + offset_x
            new_y = y + offset_y
            new_z = z + offset_z
            if overwrite or (new_x, new_y, new_z) not in self.voxels:
                self.set_voxel(new_x, new_y, new_z, color_idx)

    def create_stairs(
        self,
        start_x: int,
        start_y: int,
        start_z: int,
        width: int,
        depth: int,
        num_steps: int,
        step_height: int = 1,
        color_index: int = 1,
    ) -> None:
        """Create a staircase rising along +Z and stepping along +Y."""
        for step in range(num_steps):
            step_y = start_y + (step * depth)
            step_z = start_z + (step * step_height)
            self.fill_box(
                start_x,
                step_y,
                step_z,
                start_x + width - 1,
                step_y + depth - 1,
                step_z + step_height - 1,
                color_index,
            )

    def create_wall(
        self,
        start_x: int,
        start_y: int,
        start_z: int,
        length: int,
        height: int,
        direction: str = "x",
        thickness: int = 1,
        color_index: int = 1,
    ) -> None:
        """Create a vertical wall rising along +Z in the 'x' or 'y' direction."""
        if direction not in ("x", "y"):
            raise ValueError(f"Direction must be 'x' or 'y', not {direction!r}")
        if direction == "x":
            self.fill_box(
                start_x,
                start_y,
                start_z,
                start_x + length - 1,
                start_y + thickness - 1,
                start_z + height - 1,
                color_index,
            )
        else:
            self.fill_box(
                start_x,
                start_y,
                start_z,
                start_x + thickness - 1,
                start_y + length - 1,
                start_z + height - 1,
                color_index,
            )

    def clear_region(self, x1: int, y1: int, z1: int, x2: int, y2: int, z2: int) -> None:
        """Remove all voxels inside an inclusive box region."""
        for pos in self._region(x1, y1, z1, x2, y2, z2):
            del self.voxels[pos]

    def create_torus(
        self,
        center_x: int,
        center_y: int,
        center_z: int,
        major_radius: int,
        minor_radius: int,
        axis: str = "z",
        color_index: int = 1,
        hollow: bool = False,
    ) -> None:
        """Create a torus whose symmetry axis is 'x', 'y', or 'z'."""
        minor_r_sq = minor_radius * minor_radius
        max_r = major_radius + minor_radius

        def inside(a: int, u: int, v: int) -> bool:
            ring = (u * u + v * v) ** 0.5 - major_radius
            return ring * ring + (a - minor_radius) ** 2 <= minor_r_sq

        origin = [center_x, center_y, center_z]
        if axis not in ("x", "y", "z"):
            raise ValueError(f"Axis must be 'x', 'y' or 'z', not {axis!r}")
        origin[{"x": 0, "y": 1, "z": 2}[axis]] -= minor_radius
        self._fill_along_axis(tuple(origin), axis, 2 * minor_radius + 1, max_r, inside, color_index, hollow)

    def create_cone(
        self,
        base_x: int,
        base_y: int,
        base_z: int,
        base_radius: int,
        height: int,
        axis: str = "z",
        color_index: int = 1,
        hollow: bool = False,
    ) -> None:
        """Create a cone rising from its base center along the axis ('x', 'y', or 'z')."""
        def inside(a: int, u: int, v: int) -> bool:
            if not 0 <= a < height:
                return False
            radius = max(1, int(base_radius * (1 - a / height)))
            return u * u + v * v <= radius * radius

        self._fill_along_axis((base_x, base_y, base_z), axis, height, base_radius, inside, color_index, hollow)

    def rotate_region(
        self,
        x1: int,
        y1: int,
        z1: int,
        x2: int,
        y2: int,
        z2: int,
        center_x: int,
        center_y: int,
        center_z: int,
        axis: str,
        degrees: int,
    ) -> None:
        """Rotate a region around a center point by 90, 180, or 270 degrees."""
        if axis not in ("x", "y", "z") or degrees not in (90, 180, 270):
            raise ValueError("Rotation needs axis 'x', 'y' or 'z' and degrees 90, 180 or 270")
        region_voxels = self._region(x1, y1, z1, x2, y2, z2)

        for pos in region_voxels:
            del self.voxels[pos]

        for (x, y, z), color in region_voxels.items():
            dx = x - center_x
            dy = y - center_y
            dz = z - center_z

            if axis == "x":
                if degrees == 90:
                    new_x, new_y, new_z = dx, -dz, dy
                elif degrees == 180:
                    new_x, new_y, new_z = dx, -dy, -dz
                else:
                    new_x, new_y, new_z = dx, dz, -dy
            elif axis == "y":
                if degrees == 90:
                    new_x, new_y, new_z = dz, dy, -dx
                elif degrees == 180:
                    new_x, new_y, new_z = -dx, dy, -dz
                else:
                    new_x, new_y, new_z = -dz, dy, dx
            else:
                if degrees == 90:
                    new_x, new_y, new_z = -dy, dx, dz
                elif degrees == 180:
                    new_x, new_y, new_z = -dx, -dy, dz
                else:
                    new_x, new_y, new_z = dy, -dx, dz

            self.set_voxel(new_x + center_x, new_y + center_y, new_z + center_z, color)

    def mirror_region(
        self,
        x1: int,
        y1: int,
        z1: int,
        x2: int,
        y2: int,
        z2: int,
        plane: str,
        position: float,
    ) -> None:
        """Mirror a region across a plane perpendicular to 'x', 'y', or 'z'."""
        if plane not in ("x", "y", "z"):
            raise ValueError(f"Plane must be 'x', 'y' or 'z', not {plane!r}")
        if (2 * position) % 1:
            raise ValueError("Mirror position must be a whole or half voxel coordinate")
        region_voxels = self._region(x1, y1, z1, x2, y2, z2)

        for (x, y, z), color in region_voxels.items():
            if plane == "x":
                new_x = int(2 * position - x)
                new_y, new_z = y, z
            elif plane == "y":
                new_y = int(2 * position - y)
                new_x, new_z = x, z
            else:
                new_z = int(2 * position - z)
                new_x, new_y = x, y

            self.set_voxel(new_x, new_y, new_z, color)

    def find_connected_components(self) -> List[Dict]:
        """Find all 6-connected components in the model with voxel count and bounds."""
        visited = set()
        components = []

        for pos in self.voxels.keys():
            if pos in visited:
                continue

            component_voxels = []
            queue = deque([pos])
            visited.add(pos)

            while queue:
                x, y, z = queue.popleft()
                component_voxels.append((x, y, z))

                for dx, dy, dz in NEIGHBORS:
                    neighbor = (x + dx, y + dy, z + dz)
                    if neighbor in self.voxels and neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)

            xs = [x for x, y, z in component_voxels]
            ys = [y for x, y, z in component_voxels]
            zs = [z for x, y, z in component_voxels]

            components.append({
                "voxel_count": len(component_voxels),
                "bounds": {
                    "min_x": min(xs),
                    "max_x": max(xs),
                    "min_y": min(ys),
                    "max_y": max(ys),
                    "min_z": min(zs),
                    "max_z": max(zs),
                },
            })

        return components

    def get_surface_voxels(self) -> List[Tuple[int, int, int]]:
        """Return all voxels that have at least one exposed face."""
        surface = []
        for (x, y, z) in self.voxels.keys():
            for dx, dy, dz in NEIGHBORS:
                if (x + dx, y + dy, z + dz) not in self.voxels:
                    surface.append((x, y, z))
                    break
        return surface

    def find_voxels(
        self,
        color_index: Optional[int] = None,
        surface_only: bool = False,
        x1: Optional[int] = None,
        y1: Optional[int] = None,
        z1: Optional[int] = None,
        x2: Optional[int] = None,
        y2: Optional[int] = None,
        z2: Optional[int] = None,
        limit: int = 200,
    ) -> Dict[str, Any]:
        """Find voxels matching color, surface exposure, and region filters up to limit."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"Limit {limit!r} must be a positive integer")
        if color_index is not None and not 1 <= color_index <= 255:
            raise ValueError(f"Color index {color_index} is outside 1-255")
        lo, hi = _normalize_region(x1, y1, z1, x2, y2, z2)

        matched: List[Tuple[int, int, int, int]] = []
        color_counts: Dict[int, int] = {}
        for pos in sorted(self.voxels):
            c = self.voxels[pos]
            if color_index is not None and c != color_index:
                continue
            if not (lo[0] <= pos[0] <= hi[0] and lo[1] <= pos[1] <= hi[1] and lo[2] <= pos[2] <= hi[2]):
                continue
            if surface_only and all((pos[0] + dx, pos[1] + dy, pos[2] + dz) in self.voxels for dx, dy, dz in NEIGHBORS):
                continue
            matched.append((pos[0], pos[1], pos[2], c))
            color_counts[c] = color_counts.get(c, 0) + 1

        bounds = None
        if matched:
            xs = [p[0] for p in matched]
            ys = [p[1] for p in matched]
            zs = [p[2] for p in matched]
            bounds = ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))

        total_count = len(matched)
        return {
            "total_count": total_count,
            "bounds": bounds,
            "color_counts": dict(sorted(color_counts.items())),
            "voxels": matched[:limit],
            "truncated": total_count > limit,
        }

    def get_slice(
        self,
        axis: str,
        index: int,
        x1: Optional[int] = None,
        y1: Optional[int] = None,
        z1: Optional[int] = None,
        x2: Optional[int] = None,
        y2: Optional[int] = None,
        z2: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Return a 2D cross-section grid at axis=index, auto-trimmed when bounds are omitted."""
        if axis not in ("x", "y", "z"):
            raise ValueError(f"Axis must be 'x', 'y' or 'z', not {axis!r}")
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < GRID:
            raise ValueError(f"Slice index {index!r} is outside 0-{GRID - 1}")
        lo, hi = _normalize_region(x1, y1, z1, x2, y2, z2)

        axis_map = {
            "y": (1, 0, 2, "x", "z", x1, x2, z1, z2),
            "x": (0, 1, 2, "y", "z", y1, y2, z1, z2),
            "z": (2, 0, 1, "x", "y", x1, x2, y1, y2),
        }
        fixed_idx, col_idx, row_idx, col_name, row_name, u1, u2, v1, v2 = axis_map[axis]

        slice_map: Dict[Tuple[int, int], int] = {}
        for pos, color in self.voxels.items():
            if pos[fixed_idx] != index:
                continue
            if not (lo[col_idx] <= pos[col_idx] <= hi[col_idx] and lo[row_idx] <= pos[row_idx] <= hi[row_idx]):
                continue
            slice_map[(pos[col_idx], pos[row_idx])] = color

        if not slice_map:
            return {
                "axis": axis,
                "index": index,
                "voxel_count": 0,
                "col_axis": col_name,
                "row_axis": row_name,
                "col_range": None,
                "row_range": None,
                "rows": [],
            }

        us = [u for u, _ in slice_map]
        vs = [v for _, v in slice_map]

        def _axis_span(b1: Optional[int], b2: Optional[int], vals: List[int]) -> Tuple[int, int]:
            if b1 is None and b2 is None:
                return min(vals), max(vals)
            if b1 is not None and b2 is not None:
                return min(b1, b2), max(b1, b2)
            if b1 is not None:
                return b1, max(b1, max(vals))
            return min(b2, min(vals)), b2

        col_lo, col_hi = _axis_span(u1, u2, us)
        row_lo, row_hi = _axis_span(v1, v2, vs)
        width = col_hi - col_lo + 1
        height = row_hi - row_lo + 1
        if width > MAX_SLICE_SPAN or height > MAX_SLICE_SPAN:
            raise ValueError(
                f"Slice {axis}={index} span {width}x{height} exceeds {MAX_SLICE_SPAN}x{MAX_SLICE_SPAN}; "
                f"occupied {col_name}={min(us)}..{max(us)}, {row_name}={min(vs)}..{max(vs)} "
                f"({len(slice_map)} voxels). Narrow the range with {col_name}1/{col_name}2 and {row_name}1/{row_name}2."
            )

        rows = [
            (r, [slice_map.get((c, r), 0) for c in range(col_lo, col_hi + 1)])
            for r in range(row_hi, row_lo - 1, -1)
        ]
        return {
            "axis": axis,
            "index": index,
            "voxel_count": len(slice_map),
            "col_axis": col_name,
            "row_axis": row_name,
            "col_range": (col_lo, col_hi),
            "row_range": (row_lo, row_hi),
            "rows": rows,
        }

    def subtract_region(self, x1: int, y1: int, z1: int, x2: int, y2: int, z2: int) -> None:
        """Remove all voxels in a region (boolean subtract)."""
        self.clear_region(x1, y1, z1, x2, y2, z2)

    def union_with_model(self, other_model: "VoxelModel", offset_x: int = 0, offset_y: int = 0, offset_z: int = 0) -> None:
        """Combine this model with another model at the given offset."""
        for (x, y, z), color in list(other_model.voxels.items()):
            self.set_voxel(x + offset_x, y + offset_y, z + offset_z, color)

    def intersect_region(self, x1: int, y1: int, z1: int, x2: int, y2: int, z2: int) -> None:
        """Keep only voxels within the specified region."""
        to_remove = [
            (x, y, z)
            for (x, y, z) in self.voxels.keys()
            if not (
                min(x1, x2) <= x <= max(x1, x2)
                and min(y1, y2) <= y <= max(y1, y2)
                and min(z1, z2) <= z <= max(z1, z2)
            )
        ]
        for pos in to_remove:
            del self.voxels[pos]

    def scale_model(self, factor_x: float = 1.0, factor_y: float = 1.0, factor_z: float = 1.0) -> None:
        """Scale the model about the origin without gaps when scaling up."""
        if factor_x <= 0 or factor_y <= 0 or factor_z <= 0:
            raise ValueError("Scale factors must be greater than 0")
        if factor_x == 1.0 and factor_y == 1.0 and factor_z == 1.0:
            return

        def block(c: int, f: float) -> range:
            start = int(c * f)
            return range(start, max(start + 1, int((c + 1) * f)))

        old_voxels = self.voxels
        self.voxels = {}
        for (x, y, z), color in old_voxels.items():
            for nx in block(x, factor_x):
                for ny in block(y, factor_y):
                    for nz in block(z, factor_z):
                        self.set_voxel(nx, ny, nz, color)

        self.size_x = min(GRID, int(self.size_x * factor_x))
        self.size_y = min(GRID, int(self.size_y * factor_y))
        self.size_z = min(GRID, int(self.size_z * factor_z))

    def dilate(self, iterations: int = 1) -> None:
        """Expand surface voxels outward by one layer per iteration."""
        for _ in range(iterations):
            additions = {}
            for (x, y, z), color in self.voxels.items():
                for dx, dy, dz in NEIGHBORS:
                    neighbor = (x + dx, y + dy, z + dz)
                    if neighbor not in self.voxels:
                        additions[neighbor] = color
            for pos, color in additions.items():
                self.set_voxel(*pos, color)

    def erode(self, iterations: int = 1) -> None:
        """Remove surface voxels on each iteration."""
        for _ in range(iterations):
            for pos in self.get_surface_voxels():
                del self.voxels[pos]

    def flood_fill(self, color_index: int = 1) -> None:
        """Fill all enclosed hollow spaces with color_index (1-255)."""
        if not 1 <= color_index <= 255:
            raise ValueError("flood_fill needs a color index from 1 to 255")
        if not self.voxels:
            return

        lo, hi = self.get_extent()
        lo = tuple(c - 1 for c in lo)
        hi = tuple(c + 1 for c in hi)
        _check_volume(*(range(lo[i], hi[i] + 1) for i in range(3)))
        outside = {lo}
        queue = deque([lo])
        while queue:
            x, y, z = queue.popleft()
            for dx, dy, dz in NEIGHBORS:
                n = (x + dx, y + dy, z + dz)
                if (
                    n not in outside
                    and n not in self.voxels
                    and all(lo[i] <= n[i] <= hi[i] for i in range(3))
                ):
                    outside.add(n)
                    queue.append(n)

        for x in range(lo[0] + 1, hi[0]):
            for y in range(lo[1] + 1, hi[1]):
                for z in range(lo[2] + 1, hi[2]):
                    if (x, y, z) not in self.voxels and (x, y, z) not in outside:
                        self.set_voxel(x, y, z, color_index)

    def shell(self) -> None:
        """Remove all interior voxels, keeping only surface voxels."""
        surface_set = set(self.get_surface_voxels())
        to_remove = [pos for pos in self.voxels.keys() if pos not in surface_set]
        for pos in to_remove:
            del self.voxels[pos]

    def invert(self) -> None:
        """Swap solid and empty space within the occupied bounding box."""
        if not self.voxels:
            return
        lo, hi = self.get_extent()
        _check_volume(*(range(lo[i], hi[i] + 1) for i in range(3)))
        new_voxels = {}
        for x in range(lo[0], hi[0] + 1):
            for y in range(lo[1], hi[1] + 1):
                for z in range(lo[2], hi[2] + 1):
                    if (x, y, z) not in self.voxels:
                        new_voxels[(x, y, z)] = 1
        self.voxels = new_voxels

    def shrink(self) -> None:
        """Move voxels to the origin and trim empty space on all sides."""
        if not self.voxels:
            self.size_x = self.size_y = self.size_z = 0
            return

        lo, hi = self.get_extent()
        self.voxels = {(x - lo[0], y - lo[1], z - lo[2]): c for (x, y, z), c in self.voxels.items()}
        self.shift = tuple(self.shift[i] - lo[i] for i in range(3))
        self.size_x, self.size_y, self.size_z = (hi[i] - lo[i] + 1 for i in range(3))

    def repeat_pattern(self, count_x: int = 1, count_y: int = 1, count_z: int = 1, mirror: bool = False) -> None:
        """Repeat or tile the occupied pattern across axes."""
        if count_x == 1 and count_y == 1 and count_z == 1:
            return
        if not self.voxels:
            return

        lo, hi = self.get_extent()
        tile = tuple(hi[i] - lo[i] + 1 for i in range(3))
        original_voxels = dict(self.voxels)
        fits = [-(-(GRID - lo[i]) // tile[i]) for i in range(3)]

        for tx in range(min(count_x, fits[0])):
            for ty in range(min(count_y, fits[1])):
                for tz in range(min(count_z, fits[2])):
                    if tx == 0 and ty == 0 and tz == 0:
                        continue

                    for (x, y, z), color in original_voxels.items():
                        pos = [x, y, z]
                        for i, t in enumerate((tx, ty, tz)):
                            if mirror and t % 2 == 1:
                                pos[i] = lo[i] + hi[i] - pos[i]
                            pos[i] += t * tile[i]
                        self.set_voxel(*pos, color)

        bounds = self.get_bounds()
        self.size_x, self.size_y, self.size_z = bounds

    def apply_noise(self, seed: int = 0, min_val: float = 0.0, max_val: float = 1.0) -> int:
        """Nudge voxel color indices deterministically using an isolated RNG and return changed count."""
        rng = random.Random(seed)
        changed = 0
        for (x, y, z) in list(self.voxels.keys()):
            noise_val = rng.uniform(min_val, max_val)
            if noise_val > 0.5:
                current_color = self.voxels[(x, y, z)]
                new_color = max(1, min(255, int(current_color + (noise_val - 0.5) * 10)))
                if new_color != current_color:
                    self.voxels[(x, y, z)] = new_color
                    changed += 1
        return changed

    def randomize_colors(self, min_index: int = 1, max_index: int = 255) -> None:
        """Randomize voxel colors within the given palette range."""
        if not 1 <= min_index <= max_index <= 255:
            raise ValueError("Need 1 <= min_index <= max_index <= 255")
        for (x, y, z) in self.voxels.keys():
            self.voxels[(x, y, z)] = random.randint(min_index, max_index)

    def optimize_palette(self) -> int:
        """Compact used colors to indices 1..N while keeping palette, voxels, and MATL synchronized."""
        if self.model_count > 1:
            raise ValueError("optimize_palette would recolour the file's other models, which share its palette")
        used = sorted(set(self.voxels.values()))
        order = used + [i for i in range(1, 256) if i not in set(used)]
        new_index = {old: new for new, old in enumerate(order, start=1)}

        self.voxels = {pos: new_index[c] for pos, c in self.voxels.items()}
        self.palette = [self.palette[0]] + [self.palette[old] for old in order]
        layout = []
        for item in self.layout:
            if isinstance(item, bytes) and item[:4] == b"MATL":
                material = struct.unpack_from("<i", item, 12)[0]
                if material in new_index:
                    item = item[:12] + struct.pack("<i", new_index[material]) + item[16:]
            layout.append(item)
        self.layout = layout
        return len(used)

    def extrude_region(
        self,
        x1: int,
        y1: int,
        z1: int,
        x2: int,
        y2: int,
        z2: int,
        direction: str,
        distance: int,
        color_index: Optional[int] = None,
    ) -> None:
        """Extrude a region step-by-step in direction ('x+', 'x-', 'y+', 'y-', 'z+', 'z-')."""
        offsets = {
            "x+": (1, 0, 0),
            "x-": (-1, 0, 0),
            "y+": (0, 1, 0),
            "y-": (0, -1, 0),
            "z+": (0, 0, 1),
            "z-": (0, 0, -1),
        }
        if direction not in offsets:
            raise ValueError(f"Direction must be one of {', '.join(offsets)}, not {direction!r}")
        offset = offsets[direction]
        original_voxels = self._region(x1, y1, z1, x2, y2, z2)

        for step in range(min(distance, GRID)):
            for (x, y, z), color in list(original_voxels.items()):
                new_x = x + offset[0] * (step + 1)
                new_y = y + offset[1] * (step + 1)
                new_z = z + offset[2] * (step + 1)
                use_color = color_index if color_index is not None else color
                self.set_voxel(new_x, new_y, new_z, use_color)


IDENTITY_ROTATION = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
VALID_ANGLES = (0, 90, 180, 270)


def _chunk(chunk_id: bytes, content: bytes, children: bytes = b"") -> bytes:
    """Encode one .vox chunk with id, content size, children size, content, and children."""
    return chunk_id + struct.pack("<II", len(content), len(children)) + content + children


def _read_string(buf: bytes, pos: int) -> Tuple[str, int]:
    length = struct.unpack_from("<i", buf, pos)[0]
    return buf[pos + 4:pos + 4 + length].decode("latin-1"), pos + 4 + length


def _read_dict(buf: bytes, pos: int) -> Tuple[Dict[str, str], int]:
    count = struct.unpack_from("<i", buf, pos)[0]
    pos += 4
    result = {}
    for _ in range(count):
        key, pos = _read_string(buf, pos)
        result[key], pos = _read_string(buf, pos)
    return result, pos


def _pack_dict(values: Dict[str, str]) -> bytes:
    out = struct.pack("<i", len(values))
    for key, value in values.items():
        for text in (key, value):
            encoded = text.encode("latin-1")
            out += struct.pack("<i", len(encoded)) + encoded
    return out


def _unpack_rotation(packed: int) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
    """Decode a .vox packed rotation (_r) byte into a 3x3 orthogonal integer matrix."""
    c0 = packed & 3
    c1 = (packed >> 2) & 3
    if c0 == 3 or c1 == 3 or c0 == c1:
        raise ValueError(f"Invalid packed rotation value: {packed}")
    c2 = 3 - c0 - c1
    cols = (c0, c1, c2)
    signs = [-1 if (packed >> bit) & 1 else 1 for bit in (4, 5, 6)]
    return tuple(
        tuple(signs[row] if col == cols[row] else 0 for col in range(3))
        for row in range(3)
    )


def _pack_rotation(mat: Tuple[Tuple[int, int, int], ...]) -> int:
    """Encode a 3x3 signed permutation matrix into a .vox packed rotation (_r) byte."""
    if len(mat) != 3 or any(len(row) != 3 for row in mat):
        raise ValueError("Rotation matrix must be 3x3")
    cols = []
    signs = []
    for row in mat:
        nz = [(col, val) for col, val in enumerate(row) if val != 0]
        if len(nz) != 1 or nz[0][1] not in (-1, 1):
            raise ValueError(f"Invalid rotation matrix row: {row!r}")
        cols.append(nz[0][0])
        signs.append(nz[0][1])
    if set(cols) != {0, 1, 2}:
        raise ValueError(f"Rotation matrix columns must permute axes: {cols!r}")
    packed = cols[0] | (cols[1] << 2)
    for row_idx, sign in enumerate(signs):
        if sign < 0:
            packed |= 1 << (4 + row_idx)
    return packed


def _apply_matrix(mat: Tuple[Tuple[int, int, int], ...], v: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Multiply a 3x3 integer matrix by a 3D integer vector."""
    return (
        mat[0][0] * v[0] + mat[0][1] * v[1] + mat[0][2] * v[2],
        mat[1][0] * v[0] + mat[1][1] * v[1] + mat[1][2] * v[2],
        mat[2][0] * v[0] + mat[2][1] * v[1] + mat[2][2] * v[2],
    )


def _matmul(
    a: Tuple[Tuple[int, int, int], ...],
    b: Tuple[Tuple[int, int, int], ...],
) -> Tuple[Tuple[int, int, int], ...]:
    """Multiply two 3x3 integer matrices."""
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
        for i in range(3)
    )


def _axis_rot_matrix(axis: str, degrees: int) -> Tuple[Tuple[int, int, int], ...]:
    """Return a right-handed 90-degree step rotation matrix around a single axis."""
    if degrees not in VALID_ANGLES:
        raise ValueError(f"Rotation degrees must be 0, 90, 180, or 270, not {degrees!r}")
    step = {
        "x": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
        "y": ((0, 0, 1), (0, 1, 0), (-1, 0, 0)),
        "z": ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    }[axis]
    mat = IDENTITY_ROTATION
    for _ in range(degrees // 90):
        mat = _matmul(step, mat)
    return mat


def _euler_90_matrix(rot_x: int = 0, rot_y: int = 0, rot_z: int = 0) -> Tuple[Tuple[int, int, int], ...]:
    """Compose right-handed 90-degree step rotations in X -> Y -> Z order."""
    mx = _axis_rot_matrix("x", rot_x)
    my = _axis_rot_matrix("y", rot_y)
    mz = _axis_rot_matrix("z", rot_z)
    return _matmul(mz, _matmul(my, mx))


def _build_matrix_to_euler() -> Dict[Tuple[Tuple[int, int, int], ...], Tuple[int, int, int]]:
    """Build a canonical lookup table from rotation matrix to (rot_x, rot_y, rot_z)."""
    combos = sorted(
        ((rx, ry, rz) for rx in VALID_ANGLES for ry in VALID_ANGLES for rz in VALID_ANGLES),
        key=lambda t: (sum(1 for a in t if a != 0), t),
    )
    table: Dict[Tuple[Tuple[int, int, int], ...], Tuple[int, int, int]] = {}
    for rx, ry, rz in combos:
        mat = _euler_90_matrix(rx, ry, rz)
        if mat not in table:
            table[mat] = (rx, ry, rz)
    return table


_MATRIX_TO_EULER = _build_matrix_to_euler()


def _matrix_to_euler(mat: Tuple[Tuple[int, int, int], ...]) -> Optional[Tuple[int, int, int]]:
    """Return canonical (rot_x, rot_y, rot_z) for a proper 90-degree step rotation matrix."""
    return _MATRIX_TO_EULER.get(mat)


def _rotate(packed: int, v: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Apply a .vox packed rotation matrix (_r) to a 3D integer vector."""
    return _apply_matrix(_unpack_rotation(packed), v)


def _parse_t(value: Optional[str]) -> Tuple[int, int, int]:
    """Parse a space-separated translation string into a 3D integer tuple."""
    if not value:
        return (0, 0, 0)
    parts = [int(c) for c in value.split()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 coordinates in _t, got {value!r}")
    return (parts[0], parts[1], parts[2])


def _format_t(t: Tuple[int, int, int]) -> str:
    """Format a 3D integer translation tuple into a _t string."""
    return f"{t[0]} {t[1]} {t[2]}"


def _parse_trn(item: bytes) -> Dict[str, Any]:
    """Parse an nTRN chunk into structured fields."""
    n_content = struct.unpack_from("<I", item, 4)[0]
    node_id = struct.unpack_from("<i", item, 12)[0]
    attributes, pos = _read_dict(item, 16)
    child_id, reserved_id, layer_id, num_frames = struct.unpack_from("<iiii", item, pos)
    pos += 16
    frames = []
    for _ in range(num_frames):
        frame, pos = _read_dict(item, pos)
        frames.append(frame)
    return {
        "kind": "nTRN",
        "node_id": node_id,
        "attributes": attributes,
        "child_id": child_id,
        "reserved_id": reserved_id,
        "layer_id": layer_id,
        "frames": frames,
        "trailing": item[12 + n_content:],
    }


def _pack_trn(trn: Dict[str, Any]) -> bytes:
    """Serialize a structured nTRN dictionary back into chunk bytes."""
    frames = trn["frames"] or [{}]
    content = (
        struct.pack("<i", trn["node_id"])
        + _pack_dict(trn["attributes"])
        + struct.pack("<iiii", trn["child_id"], trn["reserved_id"], trn["layer_id"], len(frames))
        + b"".join(_pack_dict(frame) for frame in frames)
    )
    return _chunk(b"nTRN", content, trn.get("trailing", b""))


def _parse_grp(item: bytes) -> Dict[str, Any]:
    """Parse an nGRP chunk into structured fields."""
    n_content = struct.unpack_from("<I", item, 4)[0]
    node_id = struct.unpack_from("<i", item, 12)[0]
    attributes, pos = _read_dict(item, 16)
    num_children = struct.unpack_from("<i", item, pos)[0]
    pos += 4
    children = [struct.unpack_from("<i", item, pos + 4 * i)[0] for i in range(num_children)]
    return {
        "kind": "nGRP",
        "node_id": node_id,
        "attributes": attributes,
        "children": children,
        "trailing": item[12 + n_content:],
    }


def _pack_grp(grp: Dict[str, Any]) -> bytes:
    """Serialize a structured nGRP dictionary back into chunk bytes."""
    content = (
        struct.pack("<i", grp["node_id"])
        + _pack_dict(grp["attributes"])
        + struct.pack("<i", len(grp["children"]))
        + b"".join(struct.pack("<i", c) for c in grp["children"])
    )
    return _chunk(b"nGRP", content, grp.get("trailing", b""))


def _parse_shp(item: bytes) -> Dict[str, Any]:
    """Parse an nSHP chunk into structured fields."""
    n_content = struct.unpack_from("<I", item, 4)[0]
    node_id = struct.unpack_from("<i", item, 12)[0]
    attributes, pos = _read_dict(item, 16)
    num_models = struct.unpack_from("<i", item, pos)[0]
    pos += 4
    models = []
    for _ in range(num_models):
        model_id = struct.unpack_from("<i", item, pos)[0]
        model_attrs, pos = _read_dict(item, pos + 4)
        models.append((model_id, model_attrs))
    return {
        "kind": "nSHP",
        "node_id": node_id,
        "attributes": attributes,
        "models": models,
        "trailing": item[12 + n_content:],
    }


def _pack_shp(shp: Dict[str, Any]) -> bytes:
    """Serialize a structured nSHP dictionary back into chunk bytes."""
    content = (
        struct.pack("<i", shp["node_id"])
        + _pack_dict(shp["attributes"])
        + struct.pack("<i", len(shp["models"]))
        + b"".join(struct.pack("<i", mid) + _pack_dict(attrs) for mid, attrs in shp["models"])
    )
    return _chunk(b"nSHP", content, shp.get("trailing", b""))


def _parse_layr(item: bytes) -> Dict[str, Any]:
    """Parse a LAYR chunk into structured fields."""
    n_content = struct.unpack_from("<I", item, 4)[0]
    layer_id = struct.unpack_from("<i", item, 12)[0]
    attributes, pos = _read_dict(item, 16)
    reserved_id = struct.unpack_from("<i", item, pos)[0]
    return {
        "kind": "LAYR",
        "layer_id": layer_id,
        "attributes": attributes,
        "reserved_id": reserved_id,
        "trailing": item[12 + n_content:],
    }


def _pack_layr(layr: Dict[str, Any]) -> bytes:
    """Serialize a structured LAYR dictionary back into chunk bytes."""
    content = (
        struct.pack("<i", layr["layer_id"])
        + _pack_dict(layr["attributes"])
        + struct.pack("<i", layr["reserved_id"])
    )
    return _chunk(b"LAYR", content, layr.get("trailing", b""))


class VoxScene:
    """Container for one or more VoxelModel chunks, shared palette, and scene graph."""

    def __init__(
        self,
        models: Optional[List[VoxelModel]] = None,
        palette: Optional[List[Tuple[int, int, int, int]]] = None,
        spare_rgba: bytes = b"\x00\x00\x00\x00",
        version: int = 150,
        layout: Optional[list] = None,
    ):
        if models is None:
            models = [VoxelModel(1, 1, 1)]
        if not models:
            raise ValueError("VoxScene must contain at least one model")
        self.models: List[VoxelModel] = list(models)
        self.palette: List[Tuple[int, int, int, int]] = (
            list(palette) if palette is not None else list(self.models[0].palette)
        )
        self.spare_rgba = spare_rgba
        self.version = version
        self.layout: list = list(layout) if layout is not None else ["MODELS", "RGBA"]
        self._sync_models()

    def _sync_models(self) -> None:
        """Keep shared palette, model_count, and version synchronized across all models."""
        count = len(self.models)
        for model in self.models:
            model.palette = self.palette
            model.model_count = count
            model.version = self.version
            model.spare_rgba = self.spare_rgba

    def get_model(self, model_index: int = 0) -> VoxelModel:
        """Return the VoxelModel at model_index or raise ValueError if out of range."""
        if not 0 <= model_index < len(self.models):
            raise ValueError(
                f"Model index {model_index} is out of range (0-{len(self.models) - 1})"
            )
        return self.models[model_index]

    def _has_scene_chunks(self) -> bool:
        """Return True if layout contains any scene graph node chunks."""
        return any(
            isinstance(item, bytes) and item[:4] in (b"nTRN", b"nGRP", b"nSHP")
            for item in self.layout
        )

    def _parse_scene_chunks(self) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]], list]:
        """Parse nTRN, nGRP, nSHP, and LAYR chunks from layout."""
        nodes: Dict[int, Dict[str, Any]] = {}
        layers: Dict[int, Dict[str, Any]] = {}
        entries = []
        for idx, item in enumerate(self.layout):
            if not isinstance(item, bytes):
                entries.append(("raw", item))
                continue
            cid = item[:4]
            if cid == b"nTRN":
                parsed = _parse_trn(item)
                nodes[parsed["node_id"]] = parsed
                entries.append(("node", parsed["node_id"]))
            elif cid == b"nGRP":
                parsed = _parse_grp(item)
                nodes[parsed["node_id"]] = parsed
                entries.append(("node", parsed["node_id"]))
            elif cid == b"nSHP":
                parsed = _parse_shp(item)
                nodes[parsed["node_id"]] = parsed
                entries.append(("node", parsed["node_id"]))
            elif cid == b"LAYR":
                parsed = _parse_layr(item)
                layers[parsed["layer_id"]] = parsed
                entries.append(("layer", parsed["layer_id"]))
            else:
                entries.append(("raw", item))
        return nodes, layers, entries

    def _rebuild_layout(
        self,
        nodes: Dict[int, Dict[str, Any]],
        layers: Dict[int, Dict[str, Any]],
        entries: list,
        extra_nodes: Optional[List[Dict[str, Any]]] = None,
        extra_layers: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Reconstruct layout preserving non-scene chunk order while writing updated nodes and layers."""
        packers = {
            "nTRN": _pack_trn,
            "nGRP": _pack_grp,
            "nSHP": _pack_shp,
        }
        new_layout = []
        seen_nodes = set()
        seen_layers = set()
        for kind, val in entries:
            if kind == "raw":
                new_layout.append(val)
            elif kind == "node":
                if val in nodes and val not in seen_nodes:
                    node = nodes[val]
                    new_layout.append(packers[node["kind"]](node))
                    seen_nodes.add(val)
            elif kind == "layer":
                if val in layers and val not in seen_layers:
                    new_layout.append(_pack_layr(layers[val]))
                    seen_layers.add(val)

        pending_nodes = [
            packers[n["kind"]](n)
            for n in (extra_nodes or [])
            if n["node_id"] in nodes and n["node_id"] not in seen_nodes
        ]
        pending_layers = [
            _pack_layr(layr)
            for layr in (extra_layers or [])
            if layr["layer_id"] in layers and layr["layer_id"] not in seen_layers
        ]

        if pending_nodes or pending_layers:
            insert_at = len(new_layout)
            for i, item in enumerate(new_layout):
                if item == "RGBA":
                    insert_at = i
                    break
            new_layout[insert_at:insert_at] = pending_nodes + pending_layers
        self.layout = new_layout

    def _next_node_id(self, nodes: Dict[int, Dict[str, Any]]) -> int:
        """Return the smallest unused non-negative node_id."""
        candidate = 0
        while candidate in nodes:
            candidate += 1
        return candidate

    def _find_root_node_id(self, nodes: Dict[int, Dict[str, Any]]) -> Optional[int]:
        """Return the root scene graph node_id (not referenced as a child by any node)."""
        if not nodes:
            return None
        children = set()
        for node in nodes.values():
            if node["kind"] == "nTRN":
                children.add(node["child_id"])
            elif node["kind"] == "nGRP":
                children.update(node["children"])
        roots = sorted(nid for nid in nodes if nid not in children)
        if 0 in roots:
            return 0
        if roots:
            return roots[0]
        return 0 if 0 in nodes else min(nodes)

    def _ensure_scene_graph(self) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]], list, int]:
        """Ensure layout has a valid scene graph with a root nGRP, returning (nodes, layers, entries, root_grp_id)."""
        if not self._has_scene_chunks():
            nodes: Dict[int, Dict[str, Any]] = {}
            layers: Dict[int, Dict[str, Any]] = {}
            created_nodes: List[Dict[str, Any]] = []
            children_ids = []
            for idx, model in enumerate(self.models):
                size = model.file_size()
                trn_id = 2 + 2 * idx
                shp_id = 3 + 2 * idx
                children_ids.append(trn_id)
                t = (size[0] // 2, size[1] // 2, size[2] // 2)
                trn = {
                    "kind": "nTRN",
                    "node_id": trn_id,
                    "attributes": {},
                    "child_id": shp_id,
                    "reserved_id": -1,
                    "layer_id": 0,
                    "frames": [{"_t": _format_t(t)}],
                    "trailing": b"",
                }
                shp = {
                    "kind": "nSHP",
                    "node_id": shp_id,
                    "attributes": {},
                    "models": [(idx, {})],
                    "trailing": b"",
                }
                nodes[trn_id] = trn
                nodes[shp_id] = shp
                created_nodes.extend((trn, shp))
                model.loaded_size = size
                model.shift = (0, 0, 0)

            root_trn = {
                "kind": "nTRN",
                "node_id": 0,
                "attributes": {},
                "child_id": 1,
                "reserved_id": -1,
                "layer_id": -1,
                "frames": [{}],
                "trailing": b"",
            }
            root_grp = {
                "kind": "nGRP",
                "node_id": 1,
                "attributes": {},
                "children": children_ids,
                "trailing": b"",
            }
            nodes[0] = root_trn
            nodes[1] = root_grp
            all_created = [root_trn, root_grp] + created_nodes
            for i, item in enumerate(self.layout):
                if isinstance(item, bytes) and item[:4] == b"LAYR":
                    parsed = _parse_layr(item)
                    layers[parsed["layer_id"]] = parsed
            entries = []
            inserted = False
            for item in self.layout:
                if isinstance(item, bytes) and item[:4] == b"LAYR":
                    entries.append(("layer", _parse_layr(item)["layer_id"]))
                    continue
                entries.append(("raw", item))
                if item == "MODELS" and not inserted:
                    for n in all_created:
                        entries.append(("node", n["node_id"]))
                    inserted = True
            if not inserted:
                for n in all_created:
                    entries.append(("node", n["node_id"]))
            self._rebuild_layout(nodes, layers, entries)
            return nodes, layers, entries, 1

        try:
            nodes, layers, entries = self._parse_scene_chunks()
        except (struct.error, ValueError, KeyError) as exc:
            raise ValueError("Cannot modify malformed scene graph chunks in file") from exc

        extra_nodes: List[Dict[str, Any]] = []
        root_id = self._find_root_node_id(nodes)
        if root_id is None:
            raise ValueError("Cannot modify scene graph without root node")

        root_node = nodes[root_id]
        if root_node["kind"] == "nGRP":
            return nodes, layers, entries, root_id

        if root_node["kind"] == "nTRN":
            child = nodes.get(root_node["child_id"])
            if child is not None and child["kind"] == "nGRP":
                return nodes, layers, entries, child["node_id"]
            if child is not None and child["kind"] == "nSHP":
                grp_id = self._next_node_id(nodes)
                nodes[grp_id] = {"kind": "nGRP", "node_id": grp_id, "attributes": {}, "children": [], "trailing": b""}
                wrap_id = self._next_node_id(nodes)
                wrap_trn = {
                    "kind": "nTRN",
                    "node_id": wrap_id,
                    "attributes": dict(root_node["attributes"]),
                    "child_id": child["node_id"],
                    "reserved_id": -1,
                    "layer_id": root_node["layer_id"] if root_node["layer_id"] >= 0 else 0,
                    "frames": [dict(f) for f in root_node["frames"]],
                    "trailing": b"",
                }
                nodes[wrap_id] = wrap_trn
                nodes[grp_id]["children"] = [wrap_id]
                root_node["child_id"] = grp_id
                root_node["attributes"] = {}
                root_node["layer_id"] = -1
                root_node["frames"] = [{}]
                extra_nodes.extend((nodes[grp_id], wrap_trn))
                self._rebuild_layout(nodes, layers, entries, extra_nodes=extra_nodes)
                nodes, layers, entries = self._parse_scene_chunks()
                return nodes, layers, entries, grp_id

        grp_nodes = [nid for nid, n in nodes.items() if n["kind"] == "nGRP"]
        if grp_nodes:
            return nodes, layers, entries, grp_nodes[0]

        grp_id = self._next_node_id(nodes)
        nodes[grp_id] = {"kind": "nGRP", "node_id": grp_id, "attributes": {}, "children": [], "trailing": b""}
        trn_id = self._next_node_id(nodes)
        nodes[trn_id] = {
            "kind": "nTRN",
            "node_id": trn_id,
            "attributes": {},
            "child_id": grp_id,
            "reserved_id": -1,
            "layer_id": -1,
            "frames": [{}],
            "trailing": b"",
        }
        extra_nodes.extend((nodes[trn_id], nodes[grp_id]))
        self._rebuild_layout(nodes, layers, entries, extra_nodes=extra_nodes)
        nodes, layers, entries = self._parse_scene_chunks()
        return nodes, layers, entries, grp_id

    def _find_model_primary_trn(
        self,
        nodes: Dict[int, Dict[str, Any]],
        model_index: int,
    ) -> Tuple[Optional[int], Optional[int]]:
        """Find (trn_id, shp_id) referencing model_index."""
        shp_candidates = [
            nid
            for nid, node in nodes.items()
            if node["kind"] == "nSHP" and any(mid == model_index for mid, _ in node["models"])
        ]
        if not shp_candidates:
            return None, None
        preferred_shps = sorted(
            shp_candidates,
            key=lambda sid: (len(nodes[sid]["models"]), sid),
        )
        for shp_id in preferred_shps:
            for nid, node in nodes.items():
                if node["kind"] == "nTRN" and node["child_id"] == shp_id:
                    return nid, shp_id
        return None, preferred_shps[0]

    def _ensure_dedicated_model_trn(
        self,
        nodes: Dict[int, Dict[str, Any]],
        layers: Dict[int, Dict[str, Any]],
        entries: list,
        root_grp_id: int,
        model_index: int,
    ) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, Dict[str, Any]], list, int, int, List[Dict[str, Any]]]:
        """Ensure model_index has a dedicated nTRN -> nSHP pair and return updated structures."""
        trn_id, shp_id = self._find_model_primary_trn(nodes, model_index)
        extra_nodes: List[Dict[str, Any]] = []
        if trn_id is not None and shp_id is not None and len(nodes[shp_id]["models"]) == 1:
            return nodes, layers, entries, trn_id, shp_id, extra_nodes

        model = self.models[model_index]
        size = model.file_size()
        t = (size[0] // 2, size[1] // 2, size[2] // 2)
        new_trn_id = self._next_node_id(nodes)
        nodes[new_trn_id] = {
            "kind": "nTRN",
            "node_id": new_trn_id,
            "attributes": {},
            "child_id": -1,
            "reserved_id": -1,
            "layer_id": 0,
            "frames": [{"_t": _format_t(t)}],
            "trailing": b"",
        }
        if shp_id is not None and trn_id is None and len(nodes[shp_id]["models"]) == 1:
            new_shp_id = shp_id
        else:
            new_shp_id = self._next_node_id(nodes)
            nodes[new_shp_id] = {
                "kind": "nSHP",
                "node_id": new_shp_id,
                "attributes": {},
                "models": [(model_index, {})],
                "trailing": b"",
            }
            extra_nodes.append(nodes[new_shp_id])
            if shp_id is not None and len(nodes[shp_id]["models"]) > 1:
                nodes[shp_id]["models"] = [
                    (mid, attrs) for mid, attrs in nodes[shp_id]["models"] if mid != model_index
                ]
        nodes[new_trn_id]["child_id"] = new_shp_id
        extra_nodes.append(nodes[new_trn_id])
        nodes[root_grp_id]["children"].append(new_trn_id)
        return nodes, layers, entries, new_trn_id, new_shp_id, extra_nodes

    def add_model(
        self,
        width: int = 10,
        depth: int = 10,
        height: int = 10,
        name: str = "",
        pos_x: int = 0,
        pos_y: int = 0,
        pos_z: int = 0,
        layer_id: int = 0,
    ) -> int:
        """Add a new model to the scene and place it at world origin (pos_x, pos_y, pos_z)."""
        nodes, layers, entries, root_grp_id = self._ensure_scene_graph()
        model = VoxelModel(width, depth, height)
        size = model.file_size()
        model.loaded_size = size
        model_index = len(self.models)
        self.models.append(model)
        self._sync_models()

        trn_id = self._next_node_id(nodes)
        nodes[trn_id] = {
            "kind": "nTRN",
            "node_id": trn_id,
            "attributes": {"_name": name} if name else {},
            "child_id": -1,
            "reserved_id": -1,
            "layer_id": layer_id,
            "frames": [{"_t": _format_t((pos_x + size[0] // 2, pos_y + size[1] // 2, pos_z + size[2] // 2))}],
            "trailing": b"",
        }
        shp_id = self._next_node_id(nodes)
        nodes[shp_id] = {
            "kind": "nSHP",
            "node_id": shp_id,
            "attributes": {},
            "models": [(model_index, {})],
            "trailing": b"",
        }
        nodes[trn_id]["child_id"] = shp_id
        nodes[root_grp_id]["children"].append(trn_id)
        self._rebuild_layout(nodes, layers, entries, extra_nodes=[nodes[trn_id], nodes[shp_id]])
        return model_index

    def duplicate_model(
        self,
        source_model_index: int = 0,
        name: Optional[str] = None,
        pos_x: Optional[int] = None,
        pos_y: Optional[int] = None,
        pos_z: Optional[int] = None,
        layer_id: Optional[int] = None,
    ) -> int:
        """Duplicate a model in the scene, optionally overriding its name, origin, or layer."""
        src = self.get_model(source_model_index)
        nodes, layers, entries, root_grp_id = self._ensure_scene_graph()

        src_trn_id, _ = self._find_model_primary_trn(nodes, source_model_index)
        src_size = src.file_size()
        src_name = ""
        src_layer = 0
        src_mat = IDENTITY_ROTATION
        src_origin = (0, 0, 0)
        src_r_str: Optional[str] = None

        if src_trn_id is not None:
            src_trn = nodes[src_trn_id]
            src_name = src_trn["attributes"].get("_name", "")
            src_layer = src_trn["layer_id"] if src_trn["layer_id"] >= 0 else 0
            frame = src_trn["frames"][0] if src_trn["frames"] else {}
            src_r_str = frame.get("_r")
            src_mat = _unpack_rotation(int(src_r_str)) if src_r_str is not None else IDENTITY_ROTATION
            src_t = _parse_t(frame.get("_t"))
            half = _apply_matrix(src_mat, (src_size[0] // 2, src_size[1] // 2, src_size[2] // 2))
            src_origin = (src_t[0] - half[0], src_t[1] - half[1], src_t[2] - half[2])

        dup = VoxelModel(src.size_x, src.size_y, src.size_z)
        dup.voxels = dict(src.voxels)
        dup.loaded_size = dup.file_size()
        dup.loaded_count = len(dup.voxels)
        new_index = len(self.models)
        self.models.append(dup)
        self._sync_models()

        use_name = src_name if name is None else name
        use_layer = src_layer if layer_id is None else layer_id
        use_origin = (
            src_origin[0] if pos_x is None else pos_x,
            src_origin[1] if pos_y is None else pos_y,
            src_origin[2] if pos_z is None else pos_z,
        )
        half = _apply_matrix(src_mat, (src_size[0] // 2, src_size[1] // 2, src_size[2] // 2))
        new_t = (use_origin[0] + half[0], use_origin[1] + half[1], use_origin[2] + half[2])
        new_frame: Dict[str, str] = {"_t": _format_t(new_t)}
        if src_r_str is not None:
            new_frame["_r"] = src_r_str

        trn_id = self._next_node_id(nodes)
        nodes[trn_id] = {
            "kind": "nTRN",
            "node_id": trn_id,
            "attributes": {"_name": use_name} if use_name else {},
            "child_id": -1,
            "reserved_id": -1,
            "layer_id": use_layer,
            "frames": [new_frame],
            "trailing": b"",
        }
        shp_id = self._next_node_id(nodes)
        nodes[shp_id] = {
            "kind": "nSHP",
            "node_id": shp_id,
            "attributes": {},
            "models": [(new_index, {})],
            "trailing": b"",
        }
        nodes[trn_id]["child_id"] = shp_id
        nodes[root_grp_id]["children"].append(trn_id)
        self._rebuild_layout(nodes, layers, entries, extra_nodes=[nodes[trn_id], nodes[shp_id]])
        return new_index

    def remove_model(self, model_index: int) -> None:
        """Remove a model and its scene graph nodes, reindexing remaining model references."""
        if len(self.models) <= 1:
            raise ValueError("Cannot remove the last remaining model from a file")
        if not 0 <= model_index < len(self.models):
            raise ValueError(
                f"Model index {model_index} is out of range (0-{len(self.models) - 1})"
            )

        if self._has_scene_chunks():
            try:
                nodes, layers, entries = self._parse_scene_chunks()
            except (struct.error, ValueError, KeyError) as exc:
                raise ValueError("Cannot modify malformed scene graph chunks in file") from exc

            empty_shps = set()
            for node in nodes.values():
                if node["kind"] == "nSHP":
                    updated = []
                    for mid, attrs in node["models"]:
                        if mid == model_index:
                            continue
                        updated.append((mid - 1 if mid > model_index else mid, attrs))
                    node["models"] = updated
                    if not updated:
                        empty_shps.add(node["node_id"])

            removed_trns = {
                nid
                for nid, node in nodes.items()
                if node["kind"] == "nTRN" and node["child_id"] in empty_shps
            }
            for nid in empty_shps | removed_trns:
                nodes.pop(nid, None)
            for node in nodes.values():
                if node["kind"] == "nGRP":
                    node["children"] = [c for c in node["children"] if c not in removed_trns]
            self._rebuild_layout(nodes, layers, entries)

        self.models.pop(model_index)
        self._sync_models()

    def set_model_transform(
        self,
        model_index: int = 0,
        name: Optional[str] = None,
        pos_x: Optional[int] = None,
        pos_y: Optional[int] = None,
        pos_z: Optional[int] = None,
        pivot: str = "origin",
        rot_x: Optional[int] = None,
        rot_y: Optional[int] = None,
        rot_z: Optional[int] = None,
        layer_id: Optional[int] = None,
        hidden: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Update name, world position, 90-degree step rotation, layer, or visibility of a model."""
        model = self.get_model(model_index)
        if pivot not in ("origin", "center"):
            raise ValueError(f"Pivot must be 'origin' or 'center', not {pivot!r}")
        if layer_id is not None and not 0 <= layer_id <= 255:
            raise ValueError(f"Layer id {layer_id} is outside 0-255")

        nodes, layers, entries, root_grp_id = self._ensure_scene_graph()
        nodes, layers, entries, trn_id, _, extra_nodes = self._ensure_dedicated_model_trn(
            nodes, layers, entries, root_grp_id, model_index
        )
        trn = nodes[trn_id]
        if not trn["frames"]:
            trn["frames"] = [{}]
        frame = trn["frames"][0]

        size = model.file_size()
        half_raw = (size[0] // 2, size[1] // 2, size[2] // 2)
        cur_mat = _unpack_rotation(int(frame["_r"])) if "_r" in frame else IDENTITY_ROTATION
        cur_t = _parse_t(frame.get("_t"))
        cur_half = _apply_matrix(cur_mat, half_raw)
        cur_origin = (cur_t[0] - cur_half[0], cur_t[1] - cur_half[1], cur_t[2] - cur_half[2])

        if any(r is not None for r in (rot_x, rot_y, rot_z)):
            new_mat = _euler_90_matrix(rot_x or 0, rot_y or 0, rot_z or 0)
            packed_r = _pack_rotation(new_mat)
            if packed_r == 4:
                frame.pop("_r", None)
            else:
                frame["_r"] = str(packed_r)
        else:
            new_mat = cur_mat

        if pivot == "center":
            new_t = (
                cur_t[0] if pos_x is None else pos_x,
                cur_t[1] if pos_y is None else pos_y,
                cur_t[2] if pos_z is None else pos_z,
            )
            new_half = _apply_matrix(new_mat, half_raw)
            new_origin = (new_t[0] - new_half[0], new_t[1] - new_half[1], new_t[2] - new_half[2])
        else:
            new_origin = (
                cur_origin[0] if pos_x is None else pos_x,
                cur_origin[1] if pos_y is None else pos_y,
                cur_origin[2] if pos_z is None else pos_z,
            )
            new_half = _apply_matrix(new_mat, half_raw)
            new_t = (new_origin[0] + new_half[0], new_origin[1] + new_half[1], new_origin[2] + new_half[2])

        frame["_t"] = _format_t(new_t)

        if name is not None:
            if name == "":
                trn["attributes"].pop("_name", None)
            else:
                trn["attributes"]["_name"] = name
        if layer_id is not None:
            trn["layer_id"] = layer_id
        if hidden is not None:
            if hidden:
                trn["attributes"]["_hidden"] = "1"
            else:
                trn["attributes"].pop("_hidden", None)

        self._rebuild_layout(nodes, layers, entries, extra_nodes=extra_nodes)
        euler = _matrix_to_euler(new_mat)
        return {
            "model_index": model_index,
            "name": trn["attributes"].get("_name", ""),
            "origin": new_origin,
            "t": new_t,
            "rotation": euler,
            "layer_id": trn["layer_id"],
            "hidden": trn["attributes"].get("_hidden") == "1",
        }

    def set_layer(
        self,
        layer_id: int,
        name: Optional[str] = None,
        color: Optional[Tuple[int, int, int]] = None,
        hidden: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Create or update a LAYR chunk in the scene."""
        if not 0 <= layer_id <= 255:
            raise ValueError(f"Layer id {layer_id} is outside 0-255")
        if color is not None:
            for c in color:
                if not 0 <= c <= 255:
                    raise ValueError(f"Layer colour component {c} is outside 0-255")

        nodes, layers, entries, _ = self._ensure_scene_graph()
        extra_layers: List[Dict[str, Any]] = []
        if layer_id in layers:
            layr = layers[layer_id]
        else:
            layr = {
                "kind": "LAYR",
                "layer_id": layer_id,
                "attributes": {},
                "reserved_id": -1,
                "trailing": b"",
            }
            layers[layer_id] = layr
            extra_layers.append(layr)

        if name is not None:
            if name == "":
                layr["attributes"].pop("_name", None)
            else:
                layr["attributes"]["_name"] = name
        if color is not None:
            layr["attributes"]["_color"] = f"{color[0]} {color[1]} {color[2]}"
        if hidden is not None:
            if hidden:
                layr["attributes"]["_hidden"] = "1"
            else:
                layr["attributes"].pop("_hidden", None)

        self._rebuild_layout(nodes, layers, entries, extra_layers=extra_layers)
        return {
            "layer_id": layer_id,
            "name": layr["attributes"].get("_name", ""),
            "color": layr["attributes"].get("_color"),
            "hidden": layr["attributes"].get("_hidden") == "1",
        }

    def optimize_palette(self) -> int:
        """Compact all colours used across all models to indices 1..N, synchronizing MATL chunks."""
        used_set = set()
        for model in self.models:
            used_set.update(model.voxels.values())
        used = sorted(used_set)
        order = used + [i for i in range(1, 256) if i not in used_set]
        new_index = {old: new for new, old in enumerate(order, start=1)}

        for model in self.models:
            model.voxels = {pos: new_index[c] for pos, c in model.voxels.items()}

        new_palette = [self.palette[0]] + [self.palette[old] for old in order]
        self.palette[:] = new_palette

        layout = []
        for item in self.layout:
            if isinstance(item, bytes) and item[:4] == b"MATL":
                material = struct.unpack_from("<i", item, 12)[0]
                if material in new_index:
                    item = item[:12] + struct.pack("<i", new_index[material]) + item[16:]
            layout.append(item)
        self.layout = layout
        self._sync_models()
        return len(used)

    def _collect_placed_instances(self) -> Tuple[List[Dict[str, Any]], Dict[int, Dict[str, Any]], bool]:
        """Traverse the scene graph and return placed instances and layer metadata."""
        if not self._has_scene_chunks():
            return [], {}, False
        try:
            nodes, layers, _ = self._parse_scene_chunks()
        except (struct.error, ValueError, KeyError):
            return [], {}, False

        root_id = self._find_root_node_id(nodes)
        if root_id is None:
            return [], layers, False

        hidden_layers = {
            lid for lid, layr in layers.items() if layr["attributes"].get("_hidden") == "1"
        }
        instances: List[Dict[str, Any]] = []

        def visit(
            node_id: int,
            acc_mat: Tuple[Tuple[int, int, int], ...],
            acc_t: Tuple[int, int, int],
            inherited_name: str,
            inherited_layer: int,
            inherited_hidden: bool,
            visiting: set,
        ) -> None:
            if node_id in visiting or node_id not in nodes:
                return
            node = nodes[node_id]
            visiting = visiting | {node_id}
            kind = node["kind"]
            if kind == "nTRN":
                attrs = node["attributes"]
                layer_id = node["layer_id"] if node["layer_id"] >= 0 else inherited_layer
                is_hidden = inherited_hidden or attrs.get("_hidden") == "1" or (layer_id in hidden_layers)
                frame = node["frames"][0] if node["frames"] else {}
                mat = _unpack_rotation(int(frame["_r"])) if "_r" in frame else IDENTITY_ROTATION
                t = _parse_t(frame.get("_t"))
                rot_t = _apply_matrix(acc_mat, t)
                new_t = (acc_t[0] + rot_t[0], acc_t[1] + rot_t[1], acc_t[2] + rot_t[2])
                new_mat = _matmul(acc_mat, mat)
                name = attrs.get("_name", inherited_name)
                visit(node["child_id"], new_mat, new_t, name, layer_id, is_hidden, visiting)
            elif kind == "nGRP":
                for cid in node["children"]:
                    visit(cid, acc_mat, acc_t, inherited_name, inherited_layer, inherited_hidden, visiting)
            elif kind == "nSHP":
                if not node["models"]:
                    return
                model_id = node["models"][0][0]
                if not 0 <= model_id < len(self.models):
                    return
                m = self.models[model_id]
                size = m.file_size()
                half = _apply_matrix(acc_mat, (size[0] // 2, size[1] // 2, size[2] // 2))
                origin = (acc_t[0] - half[0], acc_t[1] - half[1], acc_t[2] - half[2])
                instances.append({
                    "model_index": model_id,
                    "name": inherited_name,
                    "mat": acc_mat,
                    "t": acc_t,
                    "origin": origin,
                    "rotation": _matrix_to_euler(acc_mat),
                    "layer_id": inherited_layer if inherited_layer >= 0 else 0,
                    "hidden": inherited_hidden,
                })

        visit(root_id, IDENTITY_ROTATION, (0, 0, 0), "", 0, False, set())
        return instances, layers, True

    def describe_scene(self) -> Dict[str, Any]:
        """Return structured metadata for every model and layer in the scene."""
        instances, layers, has_graph = self._collect_placed_instances()
        by_model: Dict[int, List[Dict[str, Any]]] = {}
        for inst in instances:
            by_model.setdefault(inst["model_index"], []).append(inst)

        model_infos = []
        for idx, model in enumerate(self.models):
            size = model.file_size()
            inst_list = by_model.get(idx, [])
            primary = inst_list[0] if inst_list else None
            world_bounds = None
            if primary is not None and model.voxels:
                mat = primary["mat"]
                t = primary["t"]
                cx, cy, cz = size[0] // 2, size[1] // 2, size[2] // 2
                wxs, wys, wzs = [], [], []
                for x, y, z in model.voxels:
                    wx, wy, wz = _apply_matrix(mat, (x - cx, y - cy, z - cz))
                    wxs.append(wx + t[0])
                    wys.append(wy + t[1])
                    wzs.append(wz + t[2])
                world_bounds = ((min(wxs), min(wys), min(wzs)), (max(wxs), max(wys), max(wzs)))

            model_infos.append({
                "model_index": idx,
                "name": primary["name"] if primary else "",
                "size": size,
                "voxel_count": model.get_voxel_count(),
                "colors_used": len(set(model.voxels.values())),
                "extent": model.get_extent() if model.voxels else None,
                "origin": primary["origin"] if primary else (0, 0, 0),
                "t": primary["t"] if primary else None,
                "rotation": primary["rotation"] if primary else (0, 0, 0),
                "layer_id": primary["layer_id"] if primary else 0,
                "hidden": primary["hidden"] if primary else False,
                "world_bounds": world_bounds,
                "instance_count": len(inst_list),
            })

        layer_infos = []
        for lid in sorted(layers):
            attrs = layers[lid]["attributes"]
            layer_infos.append({
                "layer_id": lid,
                "name": attrs.get("_name", ""),
                "color": attrs.get("_color"),
                "hidden": attrs.get("_hidden") == "1",
            })

        return {
            "has_scene_graph": has_graph,
            "models": model_infos,
            "layers": layer_infos,
        }

    def world_voxels(self) -> Dict[Tuple[int, int, int], int]:
        """Compose all visible model instances into a single world-space voxel dictionary."""
        instances, _, has_graph = self._collect_placed_instances()
        if not has_graph:
            return dict(self.models[0].voxels)

        world: Dict[Tuple[int, int, int], int] = {}
        for inst in instances:
            if inst["hidden"]:
                continue
            model = self.models[inst["model_index"]]
            if not model.voxels:
                continue
            size = model.file_size()
            cx, cy, cz = size[0] // 2, size[1] // 2, size[2] // 2
            mat = inst["mat"]
            t = inst["t"]
            for (x, y, z), color in model.voxels.items():
                rx, ry, rz = _apply_matrix(mat, (x - cx, y - cy, z - cz))
                world[(rx + t[0], ry + t[1], rz + t[2])] = color
        return world

    def find_overlaps(
        self,
        model_index: Optional[int] = None,
        include_hidden: bool = False,
    ) -> List[Dict[str, Any]]:
        """Find world-space voxel overlaps between placed model instances."""
        if model_index is not None:
            self.get_model(model_index)

        instances, _, has_graph = self._collect_placed_instances()
        if not has_graph:
            if len(self.models) <= 1:
                return []
            instances = []
            for idx, m in enumerate(self.models):
                size = m.file_size()
                instances.append({
                    "model_index": idx,
                    "name": "",
                    "mat": IDENTITY_ROTATION,
                    "t": (size[0] // 2, size[1] // 2, size[2] // 2),
                    "origin": (0, 0, 0),
                    "rotation": (0, 0, 0),
                    "layer_id": 0,
                    "hidden": False,
                })

        active = [inst for inst in instances if include_hidden or not inst["hidden"]]
        world_map: Dict[Tuple[int, int, int], List[Tuple[int, Tuple[int, int, int]]]] = {}
        for inst_idx, inst in enumerate(active):
            model = self.models[inst["model_index"]]
            if not model.voxels:
                continue
            size = model.file_size()
            cx, cy, cz = size[0] // 2, size[1] // 2, size[2] // 2
            mat = inst["mat"]
            t = inst["t"]
            for x, y, z in model.voxels:
                rx, ry, rz = _apply_matrix(mat, (x - cx, y - cy, z - cz))
                wpos = (rx + t[0], ry + t[1], rz + t[2])
                world_map.setdefault(wpos, []).append((inst_idx, (x, y, z)))

        pair_points: Dict[Tuple[int, int], Dict[str, List[Tuple[int, int, int]]]] = {}
        for wpos, entries in world_map.items():
            if len(entries) < 2:
                continue
            for a_idx in range(len(entries)):
                for b_idx in range(a_idx + 1, len(entries)):
                    i, pos_a = entries[a_idx]
                    j, pos_b = entries[b_idx]
                    if i == j:
                        continue
                    if i > j:
                        i, j = j, i
                        pos_a, pos_b = pos_b, pos_a
                    inst_a, inst_b = active[i], active[j]
                    if model_index is not None and inst_a["model_index"] != model_index and inst_b["model_index"] != model_index:
                        continue
                    bucket = pair_points.setdefault((i, j), {"world": [], "local_a": [], "local_b": []})
                    bucket["world"].append(wpos)
                    bucket["local_a"].append(pos_a)
                    bucket["local_b"].append(pos_b)

        def _bounds(pts: List[Tuple[int, int, int]]) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
            return (
                (min(p[0] for p in pts), min(p[1] for p in pts), min(p[2] for p in pts)),
                (max(p[0] for p in pts), max(p[1] for p in pts), max(p[2] for p in pts)),
            )

        overlaps = []
        for (i, j), bucket in pair_points.items():
            inst_a, inst_b = active[i], active[j]
            overlaps.append({
                "model_a": inst_a["model_index"],
                "name_a": inst_a["name"],
                "instance_a": i,
                "model_b": inst_b["model_index"],
                "name_b": inst_b["name"],
                "instance_b": j,
                "voxel_count": len(bucket["world"]),
                "world_bounds": _bounds(bucket["world"]),
                "local_bounds_a": _bounds(bucket["local_a"]),
                "local_bounds_b": _bounds(bucket["local_b"]),
            })

        overlaps.sort(key=lambda e: (-e["voxel_count"], e["model_a"], e["model_b"], e["instance_a"], e["instance_b"]))
        return overlaps


def _parse_vox_chunks(data: bytes) -> Tuple[int, List[Tuple[bytes, bytes, bytes]]]:
    """Parse header and top-level MAIN child chunks from raw .vox bytes."""
    if data[:4] != b"VOX ":
        raise ValueError("Invalid .vox file format")
    version = struct.unpack_from("<I", data, 4)[0]
    if data[8:12] != b"MAIN":
        raise ValueError("Expected MAIN chunk")
    main_content = struct.unpack_from("<I", data, 12)[0]

    chunks = []
    pos = 20 + main_content
    while pos + 12 <= len(data):
        chunk_id = data[pos:pos + 4]
        n_content, n_children = struct.unpack_from("<II", data, pos + 4)
        end = pos + 12 + n_content + n_children
        if end > len(data):
            raise ValueError(f"Chunk {chunk_id!r} at byte {pos} runs past the end of the file")
        chunks.append((chunk_id, data[pos + 12:pos + 12 + n_content], data[pos:end]))
        pos = end
    return version, chunks


def parse_vox_scene(data: bytes) -> VoxScene:
    """Parse raw .vox bytes into a VoxScene containing all models and preserved chunks."""
    version, chunks = _parse_vox_chunks(data)

    models: List[VoxelModel] = []
    palette = None
    spare_rgba = bytes(4)
    layout: list = []
    i = 0
    while i < len(chunks):
        chunk_id, content, raw = chunks[i]
        if chunk_id == b"SIZE":
            if i + 1 >= len(chunks) or chunks[i + 1][0] != b"XYZI":
                raise ValueError("SIZE chunk is not followed by XYZI")
            size_x, size_y, size_z = struct.unpack_from("<III", content)
            model = VoxelModel(min(size_x, GRID), min(size_y, GRID), min(size_z, GRID))
            xyzi = chunks[i + 1][1]
            num_voxels = struct.unpack_from("<I", xyzi)[0]
            for j in range(num_voxels):
                x, y, z, color_index = xyzi[4 + 4 * j:8 + 4 * j]
                if color_index:
                    model.voxels[(x, y, z)] = color_index
            model.loaded_size = (model.size_x, model.size_y, model.size_z)
            model.loaded_count = len(model.voxels)
            if not models:
                layout.append("MODELS")
            models.append(model)
            i += 2
            continue
        if chunk_id == b"PACK":
            layout.append("PACK")
        elif chunk_id == b"RGBA":
            entries = [tuple(content[4 * k:4 * k + 4]) for k in range(256)]
            palette = [(0, 0, 0, 0)] + entries[:255]
            spare_rgba = content[1020:1024]
            layout.append("RGBA")
        else:
            layout.append(raw)
        i += 1

    if not models:
        raise ValueError("No model (SIZE and XYZI chunks) in file")
    scene = VoxScene(
        models=models,
        palette=palette,
        spare_rgba=spare_rgba,
        version=version,
        layout=layout,
    )
    return scene


def read_vox_scene(filepath: Path) -> VoxScene:
    """Read a .vox file into a VoxScene containing all models and preserved chunks."""
    return parse_vox_scene(read_bytes_with_retry(filepath))


def read_vox_file(filepath: Path, model_index: int = 0) -> VoxelModel:
    """Read a .vox file and return the requested VoxelModel attached to its VoxScene."""
    scene = read_vox_scene(filepath)
    model = scene.get_model(model_index)
    model._scene = scene
    model.layout = scene.layout
    return model


def _keep_scene_placement_scene(scene: VoxScene) -> Tuple[list, Optional[str]]:
    """Adjust nTRN transforms for every model whose size or origin shift changed."""
    deltas: Dict[int, Tuple[int, int, int]] = {}
    for idx, model in enumerate(scene.models):
        if model.loaded_size is None:
            continue
        size = model.file_size()
        delta = tuple(size[k] // 2 - model.loaded_size[k] // 2 - model.shift[k] for k in range(3))
        if delta != (0, 0, 0):
            deltas[idx] = delta

    if not deltas:
        return scene.layout, None

    try:
        shape_delta: Dict[int, Tuple[int, int, int]] = {}
        animated_models: List[int] = []
        for item in scene.layout:
            if isinstance(item, bytes) and item[:4] == b"nSHP":
                shp = _parse_shp(item)
                model_ids = [mid for mid, _ in shp["models"]]
                for mid in model_ids:
                    if mid in deltas:
                        if len(model_ids) > 1:
                            animated_models.append(mid)
                        else:
                            shape_delta[shp["node_id"]] = deltas[mid]
        if animated_models:
            if 0 in animated_models:
                return scene.layout, (
                    "The first model is one frame of an animation; its size changed, "
                    "so this frame may appear shifted against the others in MagicaVoxel"
                )
            return scene.layout, (
                f"Model {animated_models[0]} is one frame of an animation; its size changed, "
                "so this frame may appear shifted against the others in MagicaVoxel"
            )
        if not shape_delta:
            return scene.layout, None

        layout = []
        for item in scene.layout:
            if isinstance(item, bytes) and item[:4] == b"nTRN":
                trn = _parse_trn(item)
                if trn["child_id"] in shape_delta:
                    delta = shape_delta[trn["child_id"]]
                    for frame in trn["frames"]:
                        offset = _rotate(int(frame.get("_r", "4")), delta)
                        t = [int(c) for c in frame.get("_t", "0 0 0").split()]
                        frame["_t"] = " ".join(str(t[i] + offset[i]) for i in range(3))
                    item = _pack_trn(trn)
            layout.append(item)
        return layout, None
    except (struct.error, ValueError):
        return scene.layout, (
            "Couldn't read the file's scene graph to keep the model in place; "
            "it may appear shifted in MagicaVoxel"
        )


def _keep_scene_placement(model: VoxelModel, size: Tuple[int, int, int]) -> Tuple[list, Optional[str]]:
    """Adjust nTRN transforms for a standalone VoxelModel when its size or origin shift changes."""
    if model.loaded_size is None:
        return model.layout, None
    delta = tuple(size[i] // 2 - model.loaded_size[i] // 2 - model.shift[i] for i in range(3))
    if delta == (0, 0, 0):
        return model.layout, None

    try:
        shapes, animated = set(), False
        for item in model.layout:
            if isinstance(item, bytes) and item[:4] == b"nSHP":
                shp = _parse_shp(item)
                model_ids = [mid for mid, _ in shp["models"]]
                if 0 in model_ids:
                    shapes.add(shp["node_id"])
                    animated |= len(model_ids) > 1
        if animated:
            return model.layout, (
                "The first model is one frame of an animation; its size changed, "
                "so this frame may appear shifted against the others in MagicaVoxel"
            )
        if not shapes:
            return model.layout, None

        layout = []
        for item in model.layout:
            if isinstance(item, bytes) and item[:4] == b"nTRN":
                trn = _parse_trn(item)
                if trn["child_id"] in shapes:
                    for frame in trn["frames"]:
                        offset = _rotate(int(frame.get("_r", "4")), delta)
                        t = [int(c) for c in frame.get("_t", "0 0 0").split()]
                        frame["_t"] = " ".join(str(t[i] + offset[i]) for i in range(3))
                    item = _pack_trn(trn)
            layout.append(item)
        return layout, None
    except (struct.error, ValueError):
        return model.layout, (
            "Couldn't read the file's scene graph to keep the model in place; "
            "it may appear shifted in MagicaVoxel"
        )


def _validate_model_for_write(model: VoxelModel) -> None:
    """Validate voxel coordinates, colour indices, and palette length before writing."""
    for (x, y, z), color_index in model.voxels.items():
        if not (0 <= x < GRID and 0 <= y < GRID and 0 <= z < GRID):
            raise ValueError(f"Voxel ({x}, {y}, {z}) is outside the 0-255 grid")
        if not 1 <= color_index <= 255:
            raise ValueError(f"Voxel ({x}, {y}, {z}) has color index {color_index}, outside 1-255")
    if len(model.palette) != 256:
        raise ValueError(f"Palette has {len(model.palette)} entries, expected 256")


def _encode_model_chunks(model: VoxelModel, size: Tuple[int, int, int]) -> bytes:
    """Serialize one VoxelModel into SIZE + XYZI chunks."""
    return (
        _chunk(b"SIZE", struct.pack("<III", *size))
        + _chunk(
            b"XYZI",
            struct.pack("<I", len(model.voxels))
            + b"".join(struct.pack("<4B", x, y, z, c) for (x, y, z), c in model.voxels.items()),
        )
    )


_IO_RETRY_DELAYS = (0.01, 0.02, 0.04, 0.05, 0.05, 0.1, 0.1)


def _replace_with_retry(src: str | Path, dst: Path) -> None:
    """Replace dst with src, retrying transient Windows sharing violations."""
    for delay in _IO_RETRY_DELAYS:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(src, dst)


def read_bytes_with_retry(filepath: Path) -> bytes:
    """Read raw bytes from filepath, retrying transient PermissionError."""
    target = Path(filepath)
    for delay in _IO_RETRY_DELAYS:
        try:
            return target.read_bytes()
        except PermissionError:
            time.sleep(delay)
    return target.read_bytes()


def unlink_with_retry(filepath: Path) -> None:
    """Remove filepath, retrying transient PermissionError."""
    target = Path(filepath)
    for delay in _IO_RETRY_DELAYS:
        try:
            target.unlink()
            return
        except PermissionError:
            time.sleep(delay)
    target.unlink()


def atomic_write_bytes(filepath: Path, data: bytes) -> None:
    """Write raw bytes to filepath atomically via a temporary file in the same directory."""
    filepath = Path(filepath)
    fd, tmp_path = tempfile.mkstemp(dir=filepath.parent, prefix=f".{filepath.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        _replace_with_retry(tmp_path, filepath)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


_atomic_write_bytes = atomic_write_bytes


def write_vox_scene(filepath: Path, scene: VoxScene) -> Optional[str]:
    """Validate and atomically write a VoxScene to disk, returning any scene placement note."""
    scene._sync_models()
    if len(scene.palette) != 256:
        raise ValueError(f"Palette has {len(scene.palette)} entries, expected 256")
    for model in scene.models:
        _validate_model_for_write(model)

    layout, note = _keep_scene_placement_scene(scene)
    models_bytes = b"".join(_encode_model_chunks(m, m.file_size()) for m in scene.models)
    rgba_chunk = _chunk(
        b"RGBA",
        b"".join(struct.pack("<4B", *scene.palette[i]) for i in range(1, 256)) + scene.spare_rgba,
    )
    pack_chunk = _chunk(b"PACK", struct.pack("<I", len(scene.models)))

    children = []
    for item in layout:
        if item in ("MODELS", "MODEL"):
            children.append(models_bytes)
        elif item == "PACK":
            children.append(pack_chunk)
        elif item == "RGBA":
            children.append(rgba_chunk)
        else:
            children.append(item)
    if "RGBA" not in layout:
        children.append(rgba_chunk)

    data = b"VOX " + struct.pack("<I", scene.version) + _chunk(b"MAIN", b"", b"".join(children))
    _atomic_write_bytes(filepath, data)
    return note


def write_vox_file(filepath: Path, model: VoxelModel) -> Optional[str]:
    """Validate and atomically write a VoxelModel (or its parent VoxScene) to disk."""
    scene = getattr(model, "_scene", None)
    if scene is not None:
        scene.palette = model.palette
        return write_vox_scene(filepath, scene)

    _validate_model_for_write(model)
    size = model.file_size()
    layout, note = _keep_scene_placement(model, size)
    model_chunks = _encode_model_chunks(model, size)
    rgba_chunk = _chunk(
        b"RGBA",
        b"".join(struct.pack("<4B", *model.palette[i]) for i in range(1, 256)) + model.spare_rgba,
    )

    children = []
    for item in layout:
        if item == "MODEL":
            children.append(model_chunks)
        elif item == "RGBA":
            children.append(rgba_chunk)
        else:
            children.append(item)
    if "RGBA" not in layout:
        children.append(rgba_chunk)
    data = b"VOX " + struct.pack("<I", model.version) + _chunk(b"MAIN", b"", b"".join(children))
    _atomic_write_bytes(filepath, data)
    return note


def _render_voxels_to_image(
    voxels: Dict[Tuple[int, int, int], int],
    palette: List[Tuple[int, int, int, int]],
    angle: str,
    output_path: Path,
    shading: str = "depth",
    scale: Optional[int] = None,
) -> bool:
    """Render an orthographic PNG view from an arbitrary voxel dictionary."""
    if shading not in ("depth", "flat"):
        raise ValueError(f"Shading must be 'depth' or 'flat', not {shading!r}")
    if scale is not None and (isinstance(scale, bool) or not isinstance(scale, int) or not 1 <= scale <= 16):
        raise ValueError(f"Scale {scale!r} must be an integer between 1 and 16")
    if not PIL_AVAILABLE or not voxels:
        return False

    xs = [x for x, _, _ in voxels]
    ys = [y for _, y, _ in voxels]
    zs = [z for _, _, z in voxels]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    z0, z1 = min(zs), max(zs)

    views = {
        "front": (x1 - x0 + 1, z1 - z0 + 1, lambda x, y, z: (x - x0, z1 - z, y)),
        "back": (x1 - x0 + 1, z1 - z0 + 1, lambda x, y, z: (x1 - x, z1 - z, -y)),
        "left": (y1 - y0 + 1, z1 - z0 + 1, lambda x, y, z: (y1 - y, z1 - z, x)),
        "right": (y1 - y0 + 1, z1 - z0 + 1, lambda x, y, z: (y - y0, z1 - z, -x)),
        "top": (x1 - x0 + 1, y1 - y0 + 1, lambda x, y, z: (x - x0, y1 - y, -z)),
        "bottom": (x1 - x0 + 1, y1 - y0 + 1, lambda x, y, z: (x1 - x, y1 - y, z)),
    }
    if angle not in views:
        return False
    width, height, project = views[angle]
    max_dim = 2048
    stride = max(1, math.ceil(max(width, height) / max_dim))
    img_w = max(1, math.ceil(width / stride))
    img_h = max(1, math.ceil(height / stride))

    nearest: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for (x, y, z), color_index in voxels.items():
        column, row, depth = project(x, y, z)
        key = (column // stride, row // stride)
        if key not in nearest or depth < nearest[key][0]:
            nearest[key] = (depth, color_index)

    depths = [d for d, _ in nearest.values()]
    near, span = min(depths), (max(depths) - min(depths)) or 1

    img = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
    pixels = img.load()
    for (column, row), (depth, color_index) in nearest.items():
        r, g, b, a = palette[color_index]
        light = 1.0 if shading == "flat" else 1 - 0.55 * (depth - near) / span
        pixels[column, row] = (int(r * light), int(g * light), int(b * light), a)
    if scale is None:
        use_scale = max(1, 512 // max(img_w, img_h))
    else:
        use_scale = min(scale, max(1, 4096 // max(img_w, img_h)))
    img = img.resize((img_w * use_scale, img_h * use_scale), Image.NEAREST)

    output_path = Path(output_path)
    fd, tmp_path = tempfile.mkstemp(dir=output_path.parent, prefix=f".{output_path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            img.save(f, "PNG")
        _replace_with_retry(tmp_path, output_path)
        return True
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _normalize_angles(angles: Optional[List[str]]) -> List[str]:
    """Validate and deduplicate requested snapshot view angles."""
    if angles is None:
        return list(SNAPSHOT_ANGLES)
    for angle in angles:
        if angle not in SNAPSHOT_ANGLES:
            raise ValueError(f"Unknown snapshot angle {angle!r}; expected one of {', '.join(SNAPSHOT_ANGLES)}")
    return list(dict.fromkeys(angles))


def render_model_to_image(
    model: VoxelModel,
    angle: str,
    output_path: Path,
    shading: str = "depth",
    scale: Optional[int] = None,
) -> bool:
    """Render an orthographic PNG view of a single Z-up VoxelModel."""
    return _render_voxels_to_image(model.voxels, model.palette, angle, output_path, shading=shading, scale=scale)


def render_model_all_angles(
    model: VoxelModel,
    base_output_path: Path,
    angles: Optional[List[str]] = None,
    shading: str = "depth",
    scale: Optional[int] = None,
) -> Dict[str, Path]:
    """Render orthographic PNG views of a single model for the requested angles."""
    results = {}

    for angle in _normalize_angles(angles):
        output_path = base_output_path.parent / f"{base_output_path.stem}_{angle}.png"
        if render_model_to_image(model, angle, output_path, shading=shading, scale=scale):
            results[angle] = output_path

    return results


def render_scene_to_image(
    scene: VoxScene,
    angle: str,
    output_path: Path,
    shading: str = "depth",
    scale: Optional[int] = None,
) -> bool:
    """Render an orthographic PNG view of the composed VoxScene."""
    return _render_voxels_to_image(scene.world_voxels(), scene.palette, angle, output_path, shading=shading, scale=scale)


def render_scene_all_angles(
    scene: VoxScene,
    base_output_path: Path,
    angles: Optional[List[str]] = None,
    shading: str = "depth",
    scale: Optional[int] = None,
) -> Dict[str, Path]:
    """Render orthographic PNG views of the composed VoxScene for the requested angles."""
    results = {}

    for angle in _normalize_angles(angles):
        output_path = base_output_path.parent / f"{base_output_path.stem}_{angle}.png"
        if render_scene_to_image(scene, angle, output_path, shading=shading, scale=scale):
            results[angle] = output_path

    return results
