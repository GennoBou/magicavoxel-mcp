"""MCP server for creating and modifying MagicaVoxel .vox files."""

import argparse
import asyncio
import os
import re
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import jsonschema
import mcp.types as types
from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server

from magicavoxel_mcp.vox_utils import (
    SNAPSHOT_ANGLES,
    VoxScene,
    VoxelModel,
    atomic_write_bytes,
    parse_vox_scene,
    read_bytes_with_retry,
    read_vox_scene,
    render_model_all_angles,
    render_scene_all_angles,
    unlink_with_retry,
    write_vox_scene,
)

INSTRUCTIONS = """\
Edits MagicaVoxel .vox models and multi-model scenes in the server's vox folder. Every edit is saved to the file immediately.
- Axes match MagicaVoxel: X is width, Y is depth, Z is up. Build upward along +Z.
- Coordinates inside each model run 0-255 on each axis; voxels placed outside that are dropped and reported.
- Colour index 0 means empty; 1-255 are palette colours shared across all models in the file.
- Filenames are bare names inside the vox folder, without paths.
- Files can hold multiple voxel models arranged in a MagicaVoxel scene graph; pass model_index (default 0) to target a specific model.
- Use add_scene_model, duplicate_scene_model, remove_scene_model, set_model_transform, set_layer, and list_scene_models to compose parts, positions, 90-degree rotations, names, and layers.
- Concurrent tool calls on the same .vox file are safely serialized per file path by the server; for multiple voxel, box, or palette edits on one model, prefer the batch tools (place_voxels, fill_boxes, set_palette_colors) to apply edits in a single atomic save.
- Tools that create files (create_voxel_model, copy_model, take_snapshot) refuse to replace an existing file unless overwrite is true.
- Default palette for new models: 1 white, 2 red, 3 green, 4 blue, 5 yellow, 6 magenta, 7 cyan, 8-255 a grey ramp (index i is grey level i). Use set_palette_color for your own colours.
- Use find_voxels (colour, surface_only, and region filters with limit), get_slice (2D colour cross-sections), and check_scene_overlaps (world-space part intersections) to inspect models before editing, and replace_color with optional x1..z2 and surface_only to recolour exposed surfaces cleanly.
- To check a result visually, call take_snapshot and look at the PNG renders it lists. By default it renders the composed scene (respecting transforms and visibility); pass model_index for one model, angles to select views, save_vox=false to skip the backup .vox, shading='flat' for exact palette colours, or scale to enlarge small views."""

_vox_dir: Path | None = None
_export_dir: Path | None = None


class _PathLockEntry:
    """Reference-counted mutex entry for one normalized filesystem path."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.refcount = 0


class _PathLockManager:
    """Acquire exclusive per-path locks in deterministic sorted order to prevent deadlocks."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._entries: dict[str, _PathLockEntry] = {}

    @staticmethod
    def _key(path: Path) -> str:
        return os.path.normcase(str(path.resolve()))

    @contextmanager
    def lock(self, *paths: Path) -> Iterator[None]:
        """Acquire locks for all unique paths in sorted order and release them cleanly."""
        keys = sorted({self._key(p) for p in paths})
        acquired: list[tuple[str, _PathLockEntry]] = []
        with self._guard:
            entries = []
            for key in keys:
                entry = self._entries.get(key)
                if entry is None:
                    entry = _PathLockEntry()
                    self._entries[key] = entry
                entry.refcount += 1
                entries.append((key, entry))
        try:
            for key, entry in entries:
                entry.lock.acquire()
                acquired.append((key, entry))
            yield
        finally:
            for _, entry in reversed(acquired):
                entry.lock.release()
            with self._guard:
                for key, entry in entries:
                    entry.refcount -= 1
                    if entry.refcount == 0 and self._entries.get(key) is entry:
                        del self._entries[key]


_PATH_LOCKS = _PathLockManager()
_SNAPSHOT_NAME_GUARD = threading.Lock()
_RESERVED_SNAPSHOT_KEYS: set[str] = set()


@contextmanager
def _reserve_auto_snapshot(export_dir: Path, base_prefix: str) -> Iterator[tuple[str, Path]]:
    """Reserve a collision-free auto-generated snapshot name and path in export_dir."""
    with _SNAPSHOT_NAME_GUARD:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        base = f"{base_prefix}_snapshot_{timestamp}"
        candidate = base
        counter = 1
        while True:
            target_path = (export_dir / f"{candidate}.vox").resolve()
            key = os.path.normcase(str(target_path))
            if (
                key not in _RESERVED_SNAPSHOT_KEYS
                and not target_path.exists()
                and not any(export_dir.glob(f"{candidate}_*.png"))
            ):
                _RESERVED_SNAPSHOT_KEYS.add(key)
                break
            candidate = f"{base}_{counter}"
            counter += 1
    try:
        yield candidate, target_path
    finally:
        with _SNAPSHOT_NAME_GUARD:
            _RESERVED_SNAPSHOT_KEYS.discard(key)


def configure_dirs(vox_dir: str | Path | None = None, export_dir: str | Path | None = None) -> None:
    """Set explicit directories for voxel models and snapshot exports."""
    global _vox_dir, _export_dir
    _vox_dir = Path(vox_dir) if vox_dir is not None else None
    _export_dir = Path(export_dir) if export_dir is not None else None


def get_vox_dir() -> Path:
    """Return the active vox directory, creating it on demand."""
    directory = _vox_dir if _vox_dir is not None else Path(os.getenv("VOX_DIR") or Path.cwd() / "vox")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def get_export_dir() -> Path:
    """Return the active export directory, creating it on demand."""
    directory = _export_dir if _export_dir is not None else Path(os.getenv("EXPORT_DIR") or Path.cwd() / "export")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def model_name(filename: str) -> str:
    """Validate a model name confined to the vox folder and strip any .vox extension."""
    name = filename[:-4] if filename.lower().endswith(".vox") else filename
    if not re.fullmatch(r"[A-Za-z0-9_\- ][A-Za-z0-9_\-. ]*", name) or ".." in name:
        raise ValueError(f"Invalid model name {filename!r}: use letters, digits, spaces, '_', '-' and '.' only")
    return name


def get_vox_path(filename: str) -> Path:
    """Return the resolved path for a model inside the active vox directory."""
    vox_dir = get_vox_dir().resolve()
    path = (vox_dir / f"{model_name(filename)}.vox").resolve()
    if path.parent != vox_dir:
        raise ValueError(f"Invalid model name {filename!r}")
    return path


def fmt_size(size: tuple[int, int, int]) -> str:
    """Format an (X, Y, Z) dimension tuple as 'XxYxZ'."""
    return "x".join(str(n) for n in size)


def save(filepath: Path, scene: VoxScene, model: VoxelModel, message: str) -> list[types.TextContent]:
    """Persist the scene and format voxel count, size changes, clipping, and scene notes."""
    note = write_vox_scene(filepath, scene)
    count = model.get_voxel_count()
    if model.loaded_size is None:
        message += f"\nVoxels: {count}"
    else:
        message += f"\nVoxels: {model.loaded_count} -> {count}"
        size = model.file_size()
        if size != model.loaded_size:
            message += f"\nModel size (X x Y x Z) changed from {fmt_size(model.loaded_size)} to {fmt_size(size)}"
    if model.clipped:
        message += "\nWarning: part of this edit fell outside the 0-255 grid and was dropped"
    if note:
        message += f"\nNote: {note}"
    return [types.TextContent(type="text", text=message)]


def refuse_overwrite(path: Path, arguments: dict[str, Any]) -> None:
    """Prevent replacing an existing file unless overwrite=true is explicitly passed."""
    if path.exists() and not arguments.get("overwrite", False):
        raise FileExistsError(f"'{path.name}' already exists; pass overwrite=true to replace it")


def _format_scene_model_line(entry: dict[str, Any]) -> str:
    """Format one scene model summary line for describe_model and list_scene_models."""
    label = f" '{entry['name']}'" if entry["name"] else ""
    line = (
        f"  [{entry['model_index']}]{label}: size {fmt_size(entry['size'])}, "
        f"{entry['voxel_count']} voxels, {entry['colors_used']} colour(s)"
    )
    if entry["t"] is not None:
        rot = entry["rotation"] if entry["rotation"] is not None else "custom"
        line += f", origin={entry['origin']}, _t={entry['t']}, rot={rot}, layer={entry['layer_id']}"
        if entry["hidden"]:
            line += " (hidden)"
    return line


def describe_model(filename: str, filepath: Path, model_index: int | None = None) -> str:
    """Return a summary of a file or a specific model inside it, including scene transforms."""
    scene = read_vox_scene(filepath)
    info = scene.describe_scene()

    if model_index is not None:
        model = scene.get_model(model_index)
        entry = info["models"][model_index]
        label = f" '{entry['name']}'" if entry["name"] else ""
        text = (
            f"Model '{filename}' [{model_index}]{label}:\n"
            f"  Size (X x Y x Z, as MagicaVoxel shows it): {fmt_size(model.file_size())}"
            f"\n  Voxel count: {model.get_voxel_count()}, colours used: {entry['colors_used']}"
        )
        if model.voxels:
            lo, hi = model.get_extent()
            text += f"\n  Voxels occupy {lo} to {hi}"
        if entry["t"] is not None:
            rot = entry["rotation"] if entry["rotation"] is not None else "custom"
            text += (
                f"\n  Scene placement: origin={entry['origin']}, _t={entry['t']}, "
                f"rotation={rot}, layer={entry['layer_id']}, hidden={entry['hidden']}"
            )
            if entry["world_bounds"] is not None:
                text += f"\n  World bounds: {entry['world_bounds'][0]} to {entry['world_bounds'][1]}"
        return text

    first = scene.models[0]
    text = (
        f"Model '{filename}':\n  Size (X x Y x Z, as MagicaVoxel shows it): {fmt_size(first.file_size())}"
        f"\n  Voxel count: {first.get_voxel_count()}, colours used: {len(set(first.voxels.values()))}"
    )
    if first.voxels:
        lo, hi = first.get_extent()
        text += f"\n  Voxels occupy {lo} to {hi}"
    if len(scene.models) > 1 or info["has_scene_graph"]:
        text += f"\n  Models in file ({len(scene.models)}):"
        for entry in info["models"]:
            text += "\n" + _format_scene_model_line(entry)
    if info["layers"]:
        text += "\n  Layers:"
        for layr in info["layers"]:
            lname = f" '{layr['name']}'" if layr["name"] else ""
            lhid = " (hidden)" if layr["hidden"] else ""
            lcol = f" color={layr['color']}" if layr["color"] else ""
            text += f"\n    Layer {layr['layer_id']}{lname}{lcol}{lhid}"
    chunks: dict[str, int] = {}
    for item in scene.layout:
        if isinstance(item, bytes) and item[:4] not in (b"SIZE", b"XYZI"):
            chunk_id = item[:4].decode("latin-1")
            chunks[chunk_id] = chunks.get(chunk_id, 0) + 1
    if chunks:
        text += "\n  Other chunks, kept as they are: " + ", ".join(f"{k} x{n}" for k, n in chunks.items())
    return text


def describe_scene_models(filename: str, filepath: Path) -> str:
    """Return a detailed listing of every model and layer in a .vox file."""
    scene = read_vox_scene(filepath)
    info = scene.describe_scene()
    lines = [f"Scene '{filename}' ({len(scene.models)} model(s)):"]
    for entry in info["models"]:
        lines.append(_format_scene_model_line(entry))
        if entry["world_bounds"] is not None:
            lines.append(f"      world bounds: {entry['world_bounds'][0]} to {entry['world_bounds'][1]}")
    if info["layers"]:
        lines.append("Layers:")
        for layr in info["layers"]:
            lname = f" '{layr['name']}'" if layr["name"] else ""
            lhid = " (hidden)" if layr["hidden"] else ""
            lcol = f" color={layr['color']}" if layr["color"] else ""
            lines.append(f"  [{layr['layer_id']}]{lname}{lcol}{lhid}")
    return "\n".join(lines)


PARAM_LIMITS = {
    **{
        key: (0, 255)
        for key in (
            "x",
            "y",
            "z",
            "x1",
            "y1",
            "z1",
            "x2",
            "y2",
            "z2",
            "center_x",
            "center_y",
            "center_z",
            "base_x",
            "base_y",
            "base_z",
            "target_x",
            "target_y",
            "target_z",
            "index",
            "color_index",
            "old_color",
            "new_color",
            "r",
            "g",
            "b",
            "a",
            "radius",
            "base_radius",
            "major_radius",
            "minor_radius",
        )
    },
    **{key: (-255, 255) for key in ("offset_x", "offset_y", "offset_z")},
    **{key: (-2000, 2000) for key in ("pos_x", "pos_y", "pos_z")},
    **{key: (0, 255) for key in ("model_index", "source_model_index", "target_model_index", "layer_id")},
    **{
        key: (1, 256)
        for key in (
            "width",
            "height",
            "depth",
            "base_width",
            "base_depth",
            "count_x",
            "count_y",
            "count_z",
        )
    },
    **{key: (0.01, 256) for key in ("factor", "factor_x", "factor_y", "factor_z")},
    "distance": (1, 255),
    "iterations": (1, 64),
    "min_index": (1, 255),
    "max_index": (1, 255),
    "limit": (1, 2000),
    "scale": (1, 16),
}


def with_limits(tools: list[types.Tool]) -> list[types.Tool]:
    """Populate PARAM_LIMITS bounds on each tool's input schema."""
    for tool in tools:
        for key, prop in tool.input_schema.get("properties", {}).items():
            if key in PARAM_LIMITS:
                prop.setdefault("minimum", PARAM_LIMITS[key][0])
                prop.setdefault("maximum", PARAM_LIMITS[key][1])
    return tools


TOOLS: list[types.Tool] = with_limits([
    types.Tool(
        name="create_voxel_model",
        description="Create a new empty voxel model with specified dimensions. Refuses to replace an existing model unless overwrite is true.",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file (without .vox extension)"},
                "width": {"type": "integer", "description": "Width (X dimension)", "default": 10},
                "height": {"type": "integer", "description": "Height (Z dimension, up)", "default": 10},
                "depth": {"type": "integer", "description": "Depth (Y dimension)", "default": 10},
                "overwrite": {"type": "boolean", "description": "Replace the target if it already exists (default: refuse)", "default": False},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="read_voxel_model",
        description="Inspect a .vox file or a specific model in it: model size, occupied extent, voxel and colour counts, scene placement, layers, and other chunks",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file (without .vox extension)"},
                "model_index": {"type": "integer", "description": "Optional 0-based model index to inspect; omits for whole-file summary"},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="place_voxel",
        description="Place a voxel at a specific coordinate in a model",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "x": {"type": "integer", "description": "X coordinate"},
                "y": {"type": "integer", "description": "Y coordinate"},
                "z": {"type": "integer", "description": "Z coordinate"},
                "color_index": {"type": "integer", "description": "Color index (0-255)", "default": 1},
            },
            "required": ["filename", "x", "y", "z"],
        },
    ),
    types.Tool(
        name="remove_voxel",
        description="Remove a voxel at specific coordinates in a model",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "x": {"type": "integer", "description": "X coordinate"},
                "y": {"type": "integer", "description": "Y coordinate"},
                "z": {"type": "integer", "description": "Z coordinate"},
            },
            "required": ["filename", "x", "y", "z"],
        },
    ),
    types.Tool(
        name="fill_box",
        description="Fill a rectangular region with voxels",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "x1": {"type": "integer", "description": "Start X coordinate"},
                "y1": {"type": "integer", "description": "Start Y coordinate"},
                "z1": {"type": "integer", "description": "Start Z coordinate"},
                "x2": {"type": "integer", "description": "End X coordinate"},
                "y2": {"type": "integer", "description": "End Y coordinate"},
                "z2": {"type": "integer", "description": "End Z coordinate"},
                "color_index": {"type": "integer", "description": "Color index (0-255)", "default": 1},
            },
            "required": ["filename", "x1", "y1", "z1", "x2", "y2", "z2"],
        },
    ),
    types.Tool(
        name="clear_region",
        description="Remove all voxels in a rectangular region",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "x1": {"type": "integer", "description": "Start X coordinate"},
                "y1": {"type": "integer", "description": "Start Y coordinate"},
                "z1": {"type": "integer", "description": "Start Z coordinate"},
                "x2": {"type": "integer", "description": "End X coordinate"},
                "y2": {"type": "integer", "description": "End Y coordinate"},
                "z2": {"type": "integer", "description": "End Z coordinate"},
            },
            "required": ["filename", "x1", "y1", "z1", "x2", "y2", "z2"],
        },
    ),
    types.Tool(
        name="create_sphere",
        description="Create a sphere in a model at specified center with given radius",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "center_x": {"type": "integer", "description": "X coordinate of sphere center"},
                "center_y": {"type": "integer", "description": "Y coordinate of sphere center"},
                "center_z": {"type": "integer", "description": "Z coordinate of sphere center"},
                "radius": {"type": "integer", "description": "Radius of the sphere"},
                "color_index": {"type": "integer", "description": "Color index (0-255)", "default": 1},
                "hollow": {"type": "boolean", "description": "Create hollow sphere (surface only)", "default": False},
            },
            "required": ["filename", "center_x", "center_y", "center_z", "radius"],
        },
    ),
    types.Tool(
        name="create_cylinder",
        description="Create a cylinder in a model",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "center_x": {"type": "integer", "description": "X coordinate of cylinder base center"},
                "center_y": {"type": "integer", "description": "Y coordinate of cylinder base center"},
                "center_z": {"type": "integer", "description": "Z coordinate of cylinder base center (bottom for the default Z axis)"},
                "radius": {"type": "integer", "description": "Radius of the cylinder"},
                "height": {"type": "integer", "description": "Height of the cylinder"},
                "axis": {"type": "string", "enum": ["x", "y", "z"], "description": "Axis the cylinder rises along (z is up)", "default": "z"},
                "color_index": {"type": "integer", "description": "Color index (0-255)", "default": 1},
                "hollow": {"type": "boolean", "description": "Create a closed hollow shell", "default": False},
            },
            "required": ["filename", "center_x", "center_y", "center_z", "radius", "height"],
        },
    ),
    types.Tool(
        name="create_pyramid",
        description="Create a pyramid in a model, rising along +Z from its base",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "base_x": {"type": "integer", "description": "X coordinate of pyramid base corner"},
                "base_y": {"type": "integer", "description": "Y coordinate of pyramid base corner"},
                "base_z": {"type": "integer", "description": "Z coordinate of pyramid base (bottom)"},
                "base_width": {"type": "integer", "description": "Width of pyramid base (along X)"},
                "base_depth": {"type": "integer", "description": "Depth of pyramid base (along Y)"},
                "height": {"type": "integer", "description": "Height of the pyramid"},
                "color_index": {"type": "integer", "description": "Color index (0-255)", "default": 1},
                "hollow": {"type": "boolean", "description": "Create hollow pyramid", "default": False},
            },
            "required": ["filename", "base_x", "base_y", "base_z", "base_width", "base_depth", "height"],
        },
    ),
    types.Tool(
        name="create_torus",
        description="Create a torus (donut) shape in a model",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "center_x": {"type": "integer", "description": "X coordinate of center"},
                "center_y": {"type": "integer", "description": "Y coordinate of center"},
                "center_z": {"type": "integer", "description": "Z coordinate of center"},
                "major_radius": {"type": "integer", "description": "Distance from center to tube center"},
                "minor_radius": {"type": "integer", "description": "Radius of the tube"},
                "axis": {"type": "string", "enum": ["x", "y", "z"], "description": "Axis through the hole; the default z lays the ring flat", "default": "z"},
                "color_index": {"type": "integer", "description": "Color index (0-255)", "default": 1},
                "hollow": {"type": "boolean", "description": "Create hollow torus", "default": False},
            },
            "required": ["filename", "center_x", "center_y", "center_z", "major_radius", "minor_radius"],
        },
    ),
    types.Tool(
        name="create_cone",
        description="Create a cone shape in a model",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "base_x": {"type": "integer", "description": "X coordinate of base center"},
                "base_y": {"type": "integer", "description": "Y coordinate of base center"},
                "base_z": {"type": "integer", "description": "Z coordinate of base (bottom for the default Z axis)"},
                "base_radius": {"type": "integer", "description": "Radius of base"},
                "height": {"type": "integer", "description": "Height of cone"},
                "axis": {"type": "string", "enum": ["x", "y", "z"], "description": "Axis the cone rises along (z is up)", "default": "z"},
                "color_index": {"type": "integer", "description": "Color index (0-255)", "default": 1},
                "hollow": {"type": "boolean", "description": "Create hollow cone", "default": False},
            },
            "required": ["filename", "base_x", "base_y", "base_z", "base_radius", "height"],
        },
    ),
    types.Tool(
        name="set_palette_color",
        description="Set a specific color in the file's shared palette",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "color_index": {"type": "integer", "description": "Palette index to set (1-255)", "minimum": 1},
                "r": {"type": "integer", "description": "Red component (0-255)"},
                "g": {"type": "integer", "description": "Green component (0-255)"},
                "b": {"type": "integer", "description": "Blue component (0-255)"},
                "a": {"type": "integer", "description": "Alpha component (0-255)", "default": 255},
            },
            "required": ["filename", "color_index", "r", "g", "b"],
        },
    ),
    types.Tool(
        name="replace_color",
        description="Replace matching voxels of one color with another color in a model, optionally limited to a region and/or exposed surface voxels; reports how many changed",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "old_color": {"type": "integer", "description": "Color index to replace (0-255)"},
                "new_color": {"type": "integer", "description": "New color index (0-255; 0 removes the voxels)"},
                "x1": {"type": "integer", "description": "Optional start X coordinate of region"},
                "y1": {"type": "integer", "description": "Optional start Y coordinate of region"},
                "z1": {"type": "integer", "description": "Optional start Z coordinate of region"},
                "x2": {"type": "integer", "description": "Optional end X coordinate of region"},
                "y2": {"type": "integer", "description": "Optional end Y coordinate of region"},
                "z2": {"type": "integer", "description": "Optional end Z coordinate of region"},
                "surface_only": {"type": "boolean", "description": "Only replace voxels with at least one exposed face", "default": False},
            },
            "required": ["filename", "old_color", "new_color"],
        },
    ),
    types.Tool(
        name="get_voxel",
        description="Get the color index of a voxel at specific coordinates",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "x": {"type": "integer", "description": "X coordinate"},
                "y": {"type": "integer", "description": "Y coordinate"},
                "z": {"type": "integer", "description": "Z coordinate"},
            },
            "required": ["filename", "x", "y", "z"],
        },
    ),
    types.Tool(
        name="get_palette",
        description="List the RGBA colour of every palette index used in the file (or in a specific model), plus indices 1-8 for reference",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "Optional 0-based model index; omits to check colours used across all models"},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="get_model_info",
        description="Get a model's size (as MagicaVoxel shows it, X x Y x Z), the extent its voxels occupy, voxel count, and scene placement",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "Optional 0-based model index to inspect; omits for whole-file summary"},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="delete_model",
        description="Delete a .vox file from the vox directory",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="copy_model",
        description="Copy a .vox file to a new filename. Refuses to replace an existing model unless overwrite is true.",
        input_schema={
            "type": "object",
            "properties": {
                "source_filename": {"type": "string", "description": "Source .vox file name"},
                "target_filename": {"type": "string", "description": "Target .vox file name"},
                "overwrite": {"type": "boolean", "description": "Replace the target if it already exists (default: refuse)", "default": False},
            },
            "required": ["source_filename", "target_filename"],
        },
    ),
    types.Tool(
        name="take_snapshot",
        description="Snapshot a model or composed scene into the export folder: an optional backup .vox copy plus orthographic PNG views from selected or all 6 sides (front from -Y, back, left from -X, right, top from +Z, bottom). Renders the full composed scene by default, or a single model when model_index is provided.",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file to snapshot"},
                "model_index": {"type": "integer", "description": "Optional 0-based model index to render alone; omits to render the full composed scene"},
                "snapshot_name": {"type": "string", "description": "Optional name for the snapshot (without .vox). If not provided, uses timestamp"},
                "overwrite": {"type": "boolean", "description": "Replace target files if they already exist (default: refuse)", "default": False},
                "angles": {
                    "type": "array",
                    "description": "Subset of views to render (default: all 6 sides)",
                    "minItems": 1,
                    "maxItems": 6,
                    "items": {"type": "string", "enum": ["front", "back", "left", "right", "top", "bottom"]},
                },
                "save_vox": {"type": "boolean", "description": "Write a backup .vox copy alongside the PNG views (default: true)", "default": True},
                "shading": {"type": "string", "enum": ["depth", "flat"], "description": "Shading mode: 'depth' shades by distance; 'flat' renders exact palette colours", "default": "depth"},
                "scale": {"type": "integer", "description": "Optional integer pixel scale per voxel (1-16; default auto-scales to ~512px)"},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="rotate_region",
        description="Rotate a region of voxels around a center point. The region is moved: its original voxels are cleared. Rotation follows the right-hand rule, e.g. 90 degrees about z turns +X toward +Y.",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "x1": {"type": "integer", "description": "Start X coordinate of region"},
                "y1": {"type": "integer", "description": "Start Y coordinate of region"},
                "z1": {"type": "integer", "description": "Start Z coordinate of region"},
                "x2": {"type": "integer", "description": "End X coordinate of region"},
                "y2": {"type": "integer", "description": "End Y coordinate of region"},
                "z2": {"type": "integer", "description": "End Z coordinate of region"},
                "center_x": {"type": "integer", "description": "X coordinate of rotation center"},
                "center_y": {"type": "integer", "description": "Y coordinate of rotation center"},
                "center_z": {"type": "integer", "description": "Z coordinate of rotation center"},
                "axis": {"type": "string", "enum": ["x", "y", "z"], "description": "Rotation axis"},
                "degrees": {"type": "integer", "enum": [90, 180, 270], "description": "Rotation angle"},
            },
            "required": ["filename", "x1", "y1", "z1", "x2", "y2", "z2", "center_x", "center_y", "center_z", "axis", "degrees"],
        },
    ),
    types.Tool(
        name="mirror_region",
        description="Add a mirrored copy of a region on the other side of a plane. The original voxels stay; overlapping voxels take the copy's colour.",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "x1": {"type": "integer", "description": "Start X coordinate of region"},
                "y1": {"type": "integer", "description": "Start Y coordinate of region"},
                "z1": {"type": "integer", "description": "Start Z coordinate of region"},
                "x2": {"type": "integer", "description": "End X coordinate of region"},
                "y2": {"type": "integer", "description": "End Y coordinate of region"},
                "z2": {"type": "integer", "description": "End Z coordinate of region"},
                "plane": {"type": "string", "enum": ["x", "y", "z"], "description": "Axis the mirror plane is perpendicular to"},
                "position": {"type": "number", "description": "Position of the mirror plane along the axis; use a .5 value (e.g. 4.5) to mirror between two voxel layers", "minimum": 0, "maximum": 255},
            },
            "required": ["filename", "x1", "y1", "z1", "x2", "y2", "z2", "plane", "position"],
        },
    ),
    types.Tool(
        name="copy_region",
        description="Copy a region of voxels to a new location; the copy overwrites voxels already there",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "x1": {"type": "integer", "description": "Start X coordinate of source region"},
                "y1": {"type": "integer", "description": "Start Y coordinate of source region"},
                "z1": {"type": "integer", "description": "Start Z coordinate of source region"},
                "x2": {"type": "integer", "description": "End X coordinate of source region"},
                "y2": {"type": "integer", "description": "End Y coordinate of source region"},
                "z2": {"type": "integer", "description": "End Z coordinate of source region"},
                "target_x": {"type": "integer", "description": "Target X of the copy's minimum corner (lowest x, y, z)"},
                "target_y": {"type": "integer", "description": "Target Y of the copy's minimum corner"},
                "target_z": {"type": "integer", "description": "Target Z of the copy's minimum corner"},
            },
            "required": ["filename", "x1", "y1", "z1", "x2", "y2", "z2", "target_x", "target_y", "target_z"],
        },
    ),
    types.Tool(
        name="extrude_region",
        description="Extrude a region: repeat its voxels step by step in a direction for the given distance, overwriting any voxels in the way",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "x1": {"type": "integer", "description": "Start X coordinate of region"},
                "y1": {"type": "integer", "description": "Start Y coordinate of region"},
                "z1": {"type": "integer", "description": "Start Z coordinate of region"},
                "x2": {"type": "integer", "description": "End X coordinate of region"},
                "y2": {"type": "integer", "description": "End Y coordinate of region"},
                "z2": {"type": "integer", "description": "End Z coordinate of region"},
                "direction": {"type": "string", "enum": ["x+", "x-", "y+", "y-", "z+", "z-"], "description": "Extrusion direction"},
                "distance": {"type": "integer", "description": "Distance to extrude"},
                "color_index": {"type": "integer", "description": "Optional color override (uses original colors if not specified)"},
            },
            "required": ["filename", "x1", "y1", "z1", "x2", "y2", "z2", "direction", "distance"],
        },
    ),
    types.Tool(
        name="find_connected_components",
        description="Find all disconnected parts in a model (useful for detecting floating pieces)",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="get_surface_voxels",
        description="Get all surface (exposed) voxels in a model",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="subtract_region",
        description="Remove all voxels in a region (boolean subtract operation)",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "x1": {"type": "integer", "description": "Start X coordinate"},
                "y1": {"type": "integer", "description": "Start Y coordinate"},
                "z1": {"type": "integer", "description": "Start Z coordinate"},
                "x2": {"type": "integer", "description": "End X coordinate"},
                "y2": {"type": "integer", "description": "End Y coordinate"},
                "z2": {"type": "integer", "description": "End Z coordinate"},
            },
            "required": ["filename", "x1", "y1", "z1", "x2", "y2", "z2"],
        },
    ),
    types.Tool(
        name="union_models",
        description="Combine two models together (boolean union operation), including models within the same file",
        input_schema={
            "type": "object",
            "properties": {
                "target_filename": {"type": "string", "description": "Target model file to modify"},
                "source_filename": {"type": "string", "description": "Source model file to add"},
                "target_model_index": {"type": "integer", "description": "0-based target model index inside target_filename", "default": 0},
                "source_model_index": {"type": "integer", "description": "0-based source model index inside source_filename", "default": 0},
                "offset_x": {"type": "integer", "description": "X offset for source model", "default": 0},
                "offset_y": {"type": "integer", "description": "Y offset for source model", "default": 0},
                "offset_z": {"type": "integer", "description": "Z offset for source model", "default": 0},
            },
            "required": ["target_filename", "source_filename"],
        },
    ),
    types.Tool(
        name="intersect_region",
        description="Keep only voxels within a region (boolean intersect operation)",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "x1": {"type": "integer", "description": "Start X coordinate"},
                "y1": {"type": "integer", "description": "Start Y coordinate"},
                "z1": {"type": "integer", "description": "Start Z coordinate"},
                "x2": {"type": "integer", "description": "End X coordinate"},
                "y2": {"type": "integer", "description": "End Y coordinate"},
                "z2": {"type": "integer", "description": "End Z coordinate"},
            },
            "required": ["filename", "x1", "y1", "z1", "x2", "y2", "z2"],
        },
    ),
    types.Tool(
        name="scale_model",
        description="Scale the model uniformly or per-axis, about the origin; each voxel becomes the block it covers, so scaling up leaves no gaps",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "factor": {"type": "number", "description": "Uniform scale factor", "default": 2.0},
                "factor_x": {"type": "number", "description": "X-axis scale factor (overrides factor if set)"},
                "factor_y": {"type": "number", "description": "Y-axis scale factor (overrides factor if set)"},
                "factor_z": {"type": "number", "description": "Z-axis scale factor (overrides factor if set)"},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="dilate",
        description="Dilate: grow the model by one voxel layer per iteration; new voxels take the colour of the voxel they grow from",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "iterations": {"type": "integer", "description": "Number of dilation iterations", "default": 1},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="erode",
        description="Erode: remove surface voxels (shrinks model, refines shape)",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "iterations": {"type": "integer", "description": "Number of erosion iterations", "default": 1},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="flood_fill",
        description="Fill all fully enclosed hollow spaces with a color",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "color_index": {"type": "integer", "description": "Color index to fill with (1-255)", "minimum": 1, "default": 1},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="shell",
        description="Remove all interior voxels, keep only surface (hull operation)",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="invert",
        description="Invert: swap solid and empty space within the occupied bounding box (new voxels use color 1)",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="shrink",
        description="Shrink the model to fit its voxels: move them to the origin and trim the empty space on every side. In a MagicaVoxel scene the model keeps its place.",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="repeat_pattern",
        description="Repeat/tile the model pattern across axes (create patterns)",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "count_x": {"type": "integer", "description": "Repeat count on X axis", "default": 2},
                "count_y": {"type": "integer", "description": "Repeat count on Y axis", "default": 1},
                "count_z": {"type": "integer", "description": "Repeat count on Z axis", "default": 1},
                "mirror": {"type": "boolean", "description": "Mirror on odd repetitions", "default": False},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="apply_noise",
        description="Add colour variation: each voxel draws a random value between min_val and max_val, and where it is above 0.5 the voxel's colour index rises by (value - 0.5) * 10, up to 5. Works best with a palette whose neighbouring indices are similar shades.",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "seed": {"type": "integer", "description": "Random seed for noise", "default": 0},
                "min_val": {"type": "number", "description": "Lowest random value (raise it to change more voxels)", "default": 0.0, "minimum": 0, "maximum": 1},
                "max_val": {"type": "number", "description": "Highest random value (at most 1.0, a shift of 5 indices)", "default": 1.0, "minimum": 0, "maximum": 1},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="randomize_colors",
        description="Randomize voxel colors within palette range",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "min_index": {"type": "integer", "description": "Minimum color index", "default": 1},
                "max_index": {"type": "integer", "description": "Maximum color index", "default": 255},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="optimize_palette",
        description="Renumber the colours used across all models in the file to indices 1..N, moving unused palette entries after them; voxels, palette and materials move together so nothing changes appearance.",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="list_models",
        description="List all .vox files in the vox directory",
        input_schema={
            "type": "object",
            "properties": {},
        },
    ),
    types.Tool(
        name="list_scene_models",
        description="List all models and layers inside a .vox file with their index, name, size, voxel count, world origin, rotation, and visibility",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="add_scene_model",
        description="Add a new empty model chunk to a .vox file and place it in the scene graph at the given world origin",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "name": {"type": "string", "description": "Optional object name in the MagicaVoxel scene", "default": ""},
                "width": {"type": "integer", "description": "Width (X dimension)", "default": 10},
                "height": {"type": "integer", "description": "Height (Z dimension, up)", "default": 10},
                "depth": {"type": "integer", "description": "Depth (Y dimension)", "default": 10},
                "pos_x": {"type": "integer", "description": "World X position of the model's local (0, 0, 0) origin", "default": 0},
                "pos_y": {"type": "integer", "description": "World Y position of the model's local (0, 0, 0) origin", "default": 0},
                "pos_z": {"type": "integer", "description": "World Z position of the model's local (0, 0, 0) origin", "default": 0},
                "layer_id": {"type": "integer", "description": "Scene layer id (0-255)", "default": 0},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="duplicate_scene_model",
        description="Duplicate an existing model inside a .vox file as a new scene part, optionally overriding name, position, or layer",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "source_model_index": {"type": "integer", "description": "0-based model index to duplicate", "default": 0},
                "name": {"type": "string", "description": "Optional object name for the copy"},
                "pos_x": {"type": "integer", "description": "Optional world X origin for the copy"},
                "pos_y": {"type": "integer", "description": "Optional world Y origin for the copy"},
                "pos_z": {"type": "integer", "description": "Optional world Z origin for the copy"},
                "layer_id": {"type": "integer", "description": "Optional scene layer id (0-255) for the copy"},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="remove_scene_model",
        description="Remove a model chunk and its scene graph node from a .vox file, shifting later model indices down (refused if only one model remains)",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index to remove"},
            },
            "required": ["filename", "model_index"],
        },
    ),
    types.Tool(
        name="set_model_transform",
        description="Set a scene model's name, world position (by origin or raw center _t), 90-degree step rotation (X -> Y -> Z), layer, or visibility",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "name": {"type": "string", "description": "Object name (empty string clears _name)"},
                "pos_x": {"type": "integer", "description": "World X position"},
                "pos_y": {"type": "integer", "description": "World Y position"},
                "pos_z": {"type": "integer", "description": "World Z position"},
                "pivot": {"type": "string", "enum": ["origin", "center"], "description": "Position reference: 'origin' places local (0,0,0) at pos; 'center' sets raw MagicaVoxel _t", "default": "origin"},
                "rot_x": {"type": "integer", "enum": [0, 90, 180, 270], "description": "Right-handed rotation around X in degrees"},
                "rot_y": {"type": "integer", "enum": [0, 90, 180, 270], "description": "Right-handed rotation around Y in degrees"},
                "rot_z": {"type": "integer", "enum": [0, 90, 180, 270], "description": "Right-handed rotation around Z in degrees"},
                "layer_id": {"type": "integer", "description": "Scene layer id (0-255)"},
                "hidden": {"type": "boolean", "description": "Hide or show this model in the scene"},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="set_layer",
        description="Create or update a scene layer's name, colour, or visibility",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "layer_id": {"type": "integer", "description": "Layer id (0-255)"},
                "name": {"type": "string", "description": "Layer name (empty string clears _name)"},
                "r": {"type": "integer", "description": "Layer colour red component (0-255; provide with g and b)"},
                "g": {"type": "integer", "description": "Layer colour green component (0-255; provide with r and b)"},
                "b": {"type": "integer", "description": "Layer colour blue component (0-255; provide with r and g)"},
                "hidden": {"type": "boolean", "description": "Hide or show all models on this layer"},
            },
            "required": ["filename", "layer_id"],
        },
    ),
    types.Tool(
        name="place_voxels",
        description="Place or remove multiple voxels in a model in a single atomic save (color_index 0 removes a voxel)",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "voxels": {
                    "type": "array",
                    "description": "Ordered list of voxel edits to apply",
                    "minItems": 1,
                    "maxItems": 65536,
                    "items": {
                        "type": "object",
                        "properties": {
                            "x": {"type": "integer", "minimum": 0, "maximum": 255},
                            "y": {"type": "integer", "minimum": 0, "maximum": 255},
                            "z": {"type": "integer", "minimum": 0, "maximum": 255},
                            "color_index": {"type": "integer", "minimum": 0, "maximum": 255, "default": 1},
                        },
                        "required": ["x", "y", "z"],
                    },
                },
            },
            "required": ["filename", "voxels"],
        },
    ),
    types.Tool(
        name="fill_boxes",
        description="Fill or clear multiple axis-aligned boxes in a model in a single atomic save (color_index 0 clears a box)",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "boxes": {
                    "type": "array",
                    "description": "Ordered list of axis-aligned box operations to apply",
                    "minItems": 1,
                    "maxItems": 1024,
                    "items": {
                        "type": "object",
                        "properties": {
                            "x1": {"type": "integer", "minimum": 0, "maximum": 255},
                            "y1": {"type": "integer", "minimum": 0, "maximum": 255},
                            "z1": {"type": "integer", "minimum": 0, "maximum": 255},
                            "x2": {"type": "integer", "minimum": 0, "maximum": 255},
                            "y2": {"type": "integer", "minimum": 0, "maximum": 255},
                            "z2": {"type": "integer", "minimum": 0, "maximum": 255},
                            "color_index": {"type": "integer", "minimum": 0, "maximum": 255, "default": 1},
                        },
                        "required": ["x1", "y1", "z1", "x2", "y2", "z2"],
                    },
                },
            },
            "required": ["filename", "boxes"],
        },
    ),
    types.Tool(
        name="set_palette_colors",
        description="Set multiple colors in the file's shared palette in a single atomic save",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "colors": {
                    "type": "array",
                    "description": "Palette entries to update",
                    "minItems": 1,
                    "maxItems": 255,
                    "items": {
                        "type": "object",
                        "properties": {
                            "color_index": {"type": "integer", "minimum": 1, "maximum": 255},
                            "r": {"type": "integer", "minimum": 0, "maximum": 255},
                            "g": {"type": "integer", "minimum": 0, "maximum": 255},
                            "b": {"type": "integer", "minimum": 0, "maximum": 255},
                            "a": {"type": "integer", "minimum": 0, "maximum": 255, "default": 255},
                        },
                        "required": ["color_index", "r", "g", "b"],
                    },
                },
            },
            "required": ["filename", "colors"],
        },
    ),
    types.Tool(
        name="find_voxels",
        description="Search voxels in a model by optional color_index, surface_only exposure, and x1..z2 region bounds, returning total count, bounds, color breakdown, and up to limit coordinates",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "color_index": {"type": "integer", "description": "Optional palette color index to filter (1-255)", "minimum": 1, "maximum": 255},
                "surface_only": {"type": "boolean", "description": "Only return voxels with at least one exposed face", "default": False},
                "x1": {"type": "integer", "description": "Optional start X coordinate"},
                "y1": {"type": "integer", "description": "Optional start Y coordinate"},
                "z1": {"type": "integer", "description": "Optional start Z coordinate"},
                "x2": {"type": "integer", "description": "Optional end X coordinate"},
                "y2": {"type": "integer", "description": "Optional end Y coordinate"},
                "z2": {"type": "integer", "description": "Optional end Z coordinate"},
                "limit": {"type": "integer", "description": "Maximum number of coordinates to return (1-2000)", "default": 200},
            },
            "required": ["filename"],
        },
    ),
    types.Tool(
        name="get_slice",
        description="Return a 2D cross-section grid of palette color indices at axis=index (auto-trimmed to occupied bounds when x1..z2 are omitted; maximum 64x64 span)",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "0-based model index inside the file", "default": 0},
                "axis": {"type": "string", "enum": ["x", "y", "z"], "description": "Slice plane axis ('y' gives front X-by-Z view, 'x' gives Y-by-Z, 'z' gives X-by-Y)"},
                "index": {"type": "integer", "description": "Slice coordinate along the chosen axis (0-255)"},
                "x1": {"type": "integer", "description": "Optional start X coordinate"},
                "y1": {"type": "integer", "description": "Optional start Y coordinate"},
                "z1": {"type": "integer", "description": "Optional start Z coordinate"},
                "x2": {"type": "integer", "description": "Optional end X coordinate"},
                "y2": {"type": "integer", "description": "Optional end Y coordinate"},
                "z2": {"type": "integer", "description": "Optional end Z coordinate"},
            },
            "required": ["filename", "axis", "index"],
        },
    ),
    types.Tool(
        name="check_scene_overlaps",
        description="Detect world-space voxel overlaps between placed models in a multi-model scene, reporting overlap count, world bounds, and local bounds per model",
        input_schema={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Name of the .vox file"},
                "model_index": {"type": "integer", "description": "Optional 0-based model index to check only pairs involving this model"},
                "include_hidden": {"type": "boolean", "description": "Include hidden models and hidden layers in overlap checks", "default": False},
            },
            "required": ["filename"],
        },
    ),
])

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {tool.name: tool.input_schema for tool in TOOLS}


def _load_scene_and_model(filename: str, model_index: int = 0) -> tuple[Path, VoxScene, VoxelModel]:
    """Load an existing .vox file as a VoxScene and return (filepath, scene, target_model)."""
    filepath = get_vox_path(filename)
    if not filepath.exists():
        raise FileNotFoundError(f"File '{filename}' not found")
    scene = read_vox_scene(filepath)
    return filepath, scene, scene.get_model(model_index)


def _load_or_init_scene_and_model(filename: str, model_index: int = 0) -> tuple[Path, VoxScene, VoxelModel]:
    """Load an existing .vox file or initialize a new single-model VoxScene when model_index is 0."""
    filepath = get_vox_path(filename)
    if filepath.exists():
        scene = read_vox_scene(filepath)
        return filepath, scene, scene.get_model(model_index)
    if model_index != 0:
        raise FileNotFoundError(f"File '{filename}' not found")
    scene = VoxScene([VoxelModel(1, 1, 1)])
    return filepath, scene, scene.get_model(0)


def _dispatch_tool(name: str, arguments: dict[str, Any]) -> list[types.TextContent]:
    """Execute one voxel tool call synchronously assuming required path locks are held."""
    if name == "create_voxel_model":
        filename = arguments["filename"]
        width = arguments.get("width", 10)
        height = arguments.get("height", 10)
        depth = arguments.get("depth", 10)

        filepath = get_vox_path(filename)
        refuse_overwrite(filepath, arguments)
        scene = VoxScene([VoxelModel(width, depth, height)])
        return save(filepath, scene, scene.models[0], f"Created model '{filename}' with size {width}x{depth}x{height} (X x Y x Z)")

    elif name in ("read_voxel_model", "get_model_info"):
        filename = arguments["filename"]
        model_index = arguments.get("model_index")
        filepath = get_vox_path(filename)
        if not filepath.exists():
            raise FileNotFoundError(f"File '{filename}' not found")
        return [types.TextContent(type="text", text=describe_model(filename, filepath, model_index))]

    elif name == "place_voxel":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        x, y, z = arguments["x"], arguments["y"], arguments["z"]
        color_index = arguments.get("color_index", 1)

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.set_voxel(x, y, z, color_index)
        return save(filepath, scene, model, f"Placed voxel at ({x}, {y}, {z}) with color {color_index} in model {model_index}")

    elif name == "remove_voxel":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        x, y, z = arguments["x"], arguments["y"], arguments["z"]

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.remove_voxel(x, y, z)
        return save(filepath, scene, model, f"Removed voxel at ({x}, {y}, {z}) in model {model_index}")

    elif name == "fill_box":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        x1, y1, z1 = arguments["x1"], arguments["y1"], arguments["z1"]
        x2, y2, z2 = arguments["x2"], arguments["y2"], arguments["z2"]
        color_index = arguments.get("color_index", 1)

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.fill_box(x1, y1, z1, x2, y2, z2, color_index)
        return save(filepath, scene, model, f"Filled box from ({x1}, {y1}, {z1}) to ({x2}, {y2}, {z2}) in model {model_index}")

    elif name == "clear_region":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        x1, y1, z1 = arguments["x1"], arguments["y1"], arguments["z1"]
        x2, y2, z2 = arguments["x2"], arguments["y2"], arguments["z2"]

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.clear_region(x1, y1, z1, x2, y2, z2)
        return save(filepath, scene, model, f"Cleared region from ({x1}, {y1}, {z1}) to ({x2}, {y2}, {z2}) in model {model_index}")

    elif name == "create_sphere":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        center_x = arguments["center_x"]
        center_y = arguments["center_y"]
        center_z = arguments["center_z"]
        radius = arguments["radius"]
        color_index = arguments.get("color_index", 1)
        hollow = arguments.get("hollow", False)

        filepath, scene, model = _load_or_init_scene_and_model(filename, model_index)
        model.create_sphere(center_x, center_y, center_z, radius, color_index, hollow)
        return save(filepath, scene, model, f"Created sphere at ({center_x}, {center_y}, {center_z}) with radius {radius} in model {model_index}")

    elif name == "create_cylinder":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        center_x = arguments["center_x"]
        center_y = arguments["center_y"]
        center_z = arguments["center_z"]
        radius = arguments["radius"]
        height = arguments["height"]
        axis = arguments.get("axis", "z")
        color_index = arguments.get("color_index", 1)
        hollow = arguments.get("hollow", False)

        filepath, scene, model = _load_or_init_scene_and_model(filename, model_index)
        model.create_cylinder(center_x, center_y, center_z, radius, height, axis, color_index, hollow)
        return save(filepath, scene, model, f"Created cylinder at ({center_x}, {center_y}, {center_z}) with radius {radius} and height {height} in model {model_index}")

    elif name == "create_pyramid":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        base_x = arguments["base_x"]
        base_y = arguments["base_y"]
        base_z = arguments["base_z"]
        base_width = arguments["base_width"]
        base_depth = arguments["base_depth"]
        height = arguments["height"]
        color_index = arguments.get("color_index", 1)
        hollow = arguments.get("hollow", False)

        filepath, scene, model = _load_or_init_scene_and_model(filename, model_index)
        model.create_pyramid(base_x, base_y, base_z, base_width, base_depth, height, color_index, hollow)
        return save(filepath, scene, model, f"Created pyramid at ({base_x}, {base_y}, {base_z}) in model {model_index}")

    elif name == "create_torus":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        center_x = arguments["center_x"]
        center_y = arguments["center_y"]
        center_z = arguments["center_z"]
        major_radius = arguments["major_radius"]
        minor_radius = arguments["minor_radius"]
        axis = arguments.get("axis", "z")
        color_index = arguments.get("color_index", 1)
        hollow = arguments.get("hollow", False)

        filepath, scene, model = _load_or_init_scene_and_model(filename, model_index)
        model.create_torus(center_x, center_y, center_z, major_radius, minor_radius, axis, color_index, hollow)
        return save(filepath, scene, model, f"Created torus at ({center_x}, {center_y}, {center_z}) in model {model_index}")

    elif name == "create_cone":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        base_x = arguments["base_x"]
        base_y = arguments["base_y"]
        base_z = arguments["base_z"]
        base_radius = arguments["base_radius"]
        height = arguments["height"]
        axis = arguments.get("axis", "z")
        color_index = arguments.get("color_index", 1)
        hollow = arguments.get("hollow", False)

        filepath, scene, model = _load_or_init_scene_and_model(filename, model_index)
        model.create_cone(base_x, base_y, base_z, base_radius, height, axis, color_index, hollow)
        return save(filepath, scene, model, f"Created cone at ({base_x}, {base_y}, {base_z}) in model {model_index}")

    elif name == "set_palette_color":
        filename = arguments["filename"]
        color_index = arguments["color_index"]
        r, g, b = arguments["r"], arguments["g"], arguments["b"]
        a = arguments.get("a", 255)

        filepath, scene, model = _load_scene_and_model(filename, 0)
        model.set_palette_color(color_index, r, g, b, a)
        return save(filepath, scene, model, f"Set palette color {color_index} to RGBA({r}, {g}, {b}, {a})")

    elif name == "replace_color":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        old_color = arguments["old_color"]
        new_color = arguments["new_color"]
        surface_only = arguments.get("surface_only", False)

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        replaced = model.replace_color(
            old_color,
            new_color,
            x1=arguments.get("x1"),
            y1=arguments.get("y1"),
            z1=arguments.get("z1"),
            x2=arguments.get("x2"),
            y2=arguments.get("y2"),
            z2=arguments.get("z2"),
            surface_only=surface_only,
        )
        return save(filepath, scene, model, f"Replaced color {old_color} with {new_color} on {replaced} voxel(s) in model {model_index}")

    elif name == "get_voxel":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        x, y, z = arguments["x"], arguments["y"], arguments["z"]

        _, _, model = _load_scene_and_model(filename, model_index)
        color = model.get_voxel(x, y, z)
        return [types.TextContent(type="text", text=f"Voxel at ({x}, {y}, {z}) in model {model_index} has color index {color}")]

    elif name == "get_palette":
        filename = arguments["filename"]
        model_index = arguments.get("model_index")
        filepath = get_vox_path(filename)
        if not filepath.exists():
            raise FileNotFoundError(f"File '{filename}' not found")

        scene = read_vox_scene(filepath)
        if model_index is not None:
            model = scene.get_model(model_index)
            used = sorted(set(model.voxels.values()))
            header = f"Palette for '{filename}' (model {model_index}):"
        else:
            used_set = set()
            for m in scene.models:
                used_set.update(m.voxels.values())
            used = sorted(used_set)
            header = f"Palette for '{filename}':"
        shown = used + [i for i in range(1, 9) if i not in used]
        palette_info = [f"  {i}: RGBA{scene.palette[i]}" + (" (used)" if i in used else "") for i in shown]
        return [types.TextContent(type="text", text=header + "\n" + "\n".join(palette_info))]

    elif name == "rotate_region":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        x1, y1, z1 = arguments["x1"], arguments["y1"], arguments["z1"]
        x2, y2, z2 = arguments["x2"], arguments["y2"], arguments["z2"]
        center_x = arguments["center_x"]
        center_y = arguments["center_y"]
        center_z = arguments["center_z"]
        axis = arguments["axis"]
        degrees = arguments["degrees"]

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.rotate_region(x1, y1, z1, x2, y2, z2, center_x, center_y, center_z, axis, degrees)
        return save(filepath, scene, model, f"Rotated region {degrees} degrees around {axis}-axis in model {model_index}")

    elif name == "mirror_region":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        x1, y1, z1 = arguments["x1"], arguments["y1"], arguments["z1"]
        x2, y2, z2 = arguments["x2"], arguments["y2"], arguments["z2"]
        plane = arguments["plane"]
        position = arguments["position"]

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.mirror_region(x1, y1, z1, x2, y2, z2, plane, position)
        return save(filepath, scene, model, f"Mirrored region across {plane}={position} plane in model {model_index}")

    elif name == "copy_region":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        x1, y1, z1 = arguments["x1"], arguments["y1"], arguments["z1"]
        x2, y2, z2 = arguments["x2"], arguments["y2"], arguments["z2"]
        target_x = arguments["target_x"]
        target_y = arguments["target_y"]
        target_z = arguments["target_z"]

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.copy_region(x1, y1, z1, x2, y2, z2, target_x, target_y, target_z)
        return save(filepath, scene, model, f"Copied region to ({target_x}, {target_y}, {target_z}) in model {model_index}")

    elif name == "extrude_region":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        x1, y1, z1 = arguments["x1"], arguments["y1"], arguments["z1"]
        x2, y2, z2 = arguments["x2"], arguments["y2"], arguments["z2"]
        direction = arguments["direction"]
        distance = arguments["distance"]
        color_index = arguments.get("color_index")

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.extrude_region(x1, y1, z1, x2, y2, z2, direction, distance, color_index)
        return save(filepath, scene, model, f"Extruded region {distance} units in {direction} direction in model {model_index}")

    elif name == "find_connected_components":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        _, _, model = _load_scene_and_model(filename, model_index)
        components = model.find_connected_components()
        result_text = f"Found {len(components)} connected component(s) in model {model_index}:\n"
        for i, comp in enumerate(components, 1):
            result_text += f"  Component {i}: {comp['voxel_count']} voxels, bounds {comp['bounds']}\n"
        return [types.TextContent(type="text", text=result_text)]

    elif name == "get_surface_voxels":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        _, _, model = _load_scene_and_model(filename, model_index)
        surface = model.get_surface_voxels()
        return [types.TextContent(type="text", text=f"Found {len(surface)} surface voxels (exposed faces) in model {model_index}")]

    elif name == "subtract_region":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        x1, y1, z1 = arguments["x1"], arguments["y1"], arguments["z1"]
        x2, y2, z2 = arguments["x2"], arguments["y2"], arguments["z2"]

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.subtract_region(x1, y1, z1, x2, y2, z2)
        return save(filepath, scene, model, f"Subtracted region from ({x1}, {y1}, {z1}) to ({x2}, {y2}, {z2}) in model {model_index}")

    elif name == "union_models":
        target_filename = arguments["target_filename"]
        source_filename = arguments["source_filename"]
        target_model_index = arguments.get("target_model_index", 0)
        source_model_index = arguments.get("source_model_index", 0)
        offset_x = arguments.get("offset_x", 0)
        offset_y = arguments.get("offset_y", 0)
        offset_z = arguments.get("offset_z", 0)

        target_path = get_vox_path(target_filename)
        source_path = get_vox_path(source_filename)
        if not target_path.exists():
            raise FileNotFoundError(f"Target file '{target_filename}' not found")
        if not source_path.exists():
            raise FileNotFoundError(f"Source file '{source_filename}' not found")

        target_scene = read_vox_scene(target_path)
        target_model = target_scene.get_model(target_model_index)
        if source_path == target_path:
            source_model = target_scene.get_model(source_model_index)
        else:
            source_model = read_vox_scene(source_path).get_model(source_model_index)
        target_model.union_with_model(source_model, offset_x, offset_y, offset_z)
        return save(
            target_path,
            target_scene,
            target_model,
            f"Combined '{source_filename}'[{source_model_index}] into '{target_filename}'[{target_model_index}] with offset ({offset_x}, {offset_y}, {offset_z})",
        )

    elif name == "intersect_region":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        x1, y1, z1 = arguments["x1"], arguments["y1"], arguments["z1"]
        x2, y2, z2 = arguments["x2"], arguments["y2"], arguments["z2"]

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        before_count = model.get_voxel_count()
        model.intersect_region(x1, y1, z1, x2, y2, z2)
        after_count = model.get_voxel_count()
        return save(filepath, scene, model, f"Intersected region in model {model_index}: kept {after_count} voxels (removed {before_count - after_count})")

    elif name == "scale_model":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        factor = arguments.get("factor", 2.0)
        factor_x = arguments.get("factor_x", factor)
        factor_y = arguments.get("factor_y", factor)
        factor_z = arguments.get("factor_z", factor)

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.scale_model(factor_x, factor_y, factor_z)
        return save(filepath, scene, model, f"Scaled model {model_index} by ({factor_x}, {factor_y}, {factor_z})")

    elif name == "dilate":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        iterations = arguments.get("iterations", 1)

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.dilate(iterations)
        return save(filepath, scene, model, f"Dilated model {model_index} {iterations} time(s)")

    elif name == "erode":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        iterations = arguments.get("iterations", 1)

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.erode(iterations)
        return save(filepath, scene, model, f"Eroded model {model_index} {iterations} time(s)")

    elif name == "flood_fill":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        color_index = arguments.get("color_index", 1)

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        before_count = model.get_voxel_count()
        model.flood_fill(color_index)
        filled = model.get_voxel_count() - before_count
        return save(filepath, scene, model, f"Flood fill in model {model_index}: filled {filled} enclosed voxel(s) with color {color_index}")

    elif name == "shell":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        filepath, scene, model = _load_scene_and_model(filename, model_index)
        before_count = model.get_voxel_count()
        model.shell()
        after_count = model.get_voxel_count()
        return save(filepath, scene, model, f"Shell operation on model {model_index}: {after_count} surface voxels (removed {before_count - after_count} interior)")

    elif name == "invert":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.invert()
        return save(filepath, scene, model, f"Inverted model {model_index} (swapped solid/empty space)")

    elif name == "shrink":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.shrink()
        message = f"Shrank model {model_index} to fit its voxels"
        if any(model.shift):
            message += f"; voxels moved by {model.shift} so the model starts at the origin"
        return save(filepath, scene, model, message)

    elif name == "repeat_pattern":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        count_x = arguments.get("count_x", 2)
        count_y = arguments.get("count_y", 1)
        count_z = arguments.get("count_z", 1)
        mirror = arguments.get("mirror", False)

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.repeat_pattern(count_x, count_y, count_z, mirror)
        return save(filepath, scene, model, f"Repeated pattern {count_x}x{count_y}x{count_z} times in model {model_index}")

    elif name == "apply_noise":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        seed = arguments.get("seed", 0)
        min_val = arguments.get("min_val", 0.0)
        max_val = arguments.get("max_val", 1.0)

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        changed = model.apply_noise(seed, min_val, max_val)
        return save(filepath, scene, model, f"Applied noise with seed {seed} to model {model_index}: {changed} voxel(s) changed colour")

    elif name == "randomize_colors":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        min_index = arguments.get("min_index", 1)
        max_index = arguments.get("max_index", 255)

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        model.randomize_colors(min_index, max_index)
        return save(filepath, scene, model, f"Randomized colors between {min_index} and {max_index} in model {model_index}")

    elif name == "optimize_palette":
        filename = arguments["filename"]
        filepath = get_vox_path(filename)
        if not filepath.exists():
            raise FileNotFoundError(f"File '{filename}' not found")

        scene = read_vox_scene(filepath)
        used = scene.optimize_palette()
        note = write_vox_scene(filepath, scene)
        msg = f"Optimized palette across {len(scene.models)} model(s): the {used} colour(s) in use are now indices 1-{used}; unused entries follow"
        if note:
            msg += f"\nNote: {note}"
        return [types.TextContent(type="text", text=msg)]

    elif name == "list_models":
        vox_files = sorted(get_vox_dir().glob("*.vox"))
        if not vox_files:
            return [types.TextContent(type="text", text="No .vox files found in vox directory")]

        file_list = "\n".join([f"  - {f.name}" for f in vox_files])
        return [types.TextContent(type="text", text=f"Found {len(vox_files)} .vox files:\n{file_list}")]

    elif name == "list_scene_models":
        filename = arguments["filename"]
        filepath = get_vox_path(filename)
        if not filepath.exists():
            raise FileNotFoundError(f"File '{filename}' not found")
        return [types.TextContent(type="text", text=describe_scene_models(filename, filepath))]

    elif name == "add_scene_model":
        filename = arguments["filename"]
        filepath = get_vox_path(filename)
        if not filepath.exists():
            raise FileNotFoundError(f"File '{filename}' not found")
        scene = read_vox_scene(filepath)
        model_index = scene.add_model(
            width=arguments.get("width", 10),
            depth=arguments.get("depth", 10),
            height=arguments.get("height", 10),
            name=arguments.get("name", ""),
            pos_x=arguments.get("pos_x", 0),
            pos_y=arguments.get("pos_y", 0),
            pos_z=arguments.get("pos_z", 0),
            layer_id=arguments.get("layer_id", 0),
        )
        note = write_vox_scene(filepath, scene)
        m = scene.models[model_index]
        msg = f"Added model {model_index} to '{filename}' with size {fmt_size(m.file_size())} at origin ({arguments.get('pos_x', 0)}, {arguments.get('pos_y', 0)}, {arguments.get('pos_z', 0)})"
        if note:
            msg += f"\nNote: {note}"
        return [types.TextContent(type="text", text=msg)]

    elif name == "duplicate_scene_model":
        filename = arguments["filename"]
        filepath = get_vox_path(filename)
        if not filepath.exists():
            raise FileNotFoundError(f"File '{filename}' not found")
        scene = read_vox_scene(filepath)
        source_model_index = arguments.get("source_model_index", 0)
        new_index = scene.duplicate_model(
            source_model_index=source_model_index,
            name=arguments.get("name"),
            pos_x=arguments.get("pos_x"),
            pos_y=arguments.get("pos_y"),
            pos_z=arguments.get("pos_z"),
            layer_id=arguments.get("layer_id"),
        )
        note = write_vox_scene(filepath, scene)
        msg = f"Duplicated model {source_model_index} as model {new_index} in '{filename}'"
        if note:
            msg += f"\nNote: {note}"
        return [types.TextContent(type="text", text=msg)]

    elif name == "remove_scene_model":
        filename = arguments["filename"]
        model_index = arguments["model_index"]
        filepath = get_vox_path(filename)
        if not filepath.exists():
            raise FileNotFoundError(f"File '{filename}' not found")
        scene = read_vox_scene(filepath)
        scene.remove_model(model_index)
        note = write_vox_scene(filepath, scene)
        msg = f"Removed model {model_index} from '{filename}' ({len(scene.models)} model(s) remaining)"
        if note:
            msg += f"\nNote: {note}"
        return [types.TextContent(type="text", text=msg)]

    elif name == "set_model_transform":
        filename = arguments["filename"]
        filepath = get_vox_path(filename)
        if not filepath.exists():
            raise FileNotFoundError(f"File '{filename}' not found")
        scene = read_vox_scene(filepath)
        res = scene.set_model_transform(
            model_index=arguments.get("model_index", 0),
            name=arguments.get("name"),
            pos_x=arguments.get("pos_x"),
            pos_y=arguments.get("pos_y"),
            pos_z=arguments.get("pos_z"),
            pivot=arguments.get("pivot", "origin"),
            rot_x=arguments.get("rot_x"),
            rot_y=arguments.get("rot_y"),
            rot_z=arguments.get("rot_z"),
            layer_id=arguments.get("layer_id"),
            hidden=arguments.get("hidden"),
        )
        note = write_vox_scene(filepath, scene)
        msg = (
            f"Updated transform for model {res['model_index']} in '{filename}': "
            f"origin={res['origin']}, _t={res['t']}, rot={res['rotation']}, "
            f"layer={res['layer_id']}, hidden={res['hidden']}"
        )
        if res["name"]:
            msg += f", name='{res['name']}'"
        if note:
            msg += f"\nNote: {note}"
        return [types.TextContent(type="text", text=msg)]

    elif name == "set_layer":
        filename = arguments["filename"]
        filepath = get_vox_path(filename)
        if not filepath.exists():
            raise FileNotFoundError(f"File '{filename}' not found")
        r, g, b = arguments.get("r"), arguments.get("g"), arguments.get("b")
        if any(c is not None for c in (r, g, b)):
            if any(c is None for c in (r, g, b)):
                raise ValueError("r, g, and b must all be provided together to set layer color")
            color = (r, g, b)
        else:
            color = None
        scene = read_vox_scene(filepath)
        res = scene.set_layer(
            layer_id=arguments["layer_id"],
            name=arguments.get("name"),
            color=color,
            hidden=arguments.get("hidden"),
        )
        note = write_vox_scene(filepath, scene)
        msg = f"Updated layer {res['layer_id']} in '{filename}': name='{res['name']}', color={res['color']}, hidden={res['hidden']}"
        if note:
            msg += f"\nNote: {note}"
        return [types.TextContent(type="text", text=msg)]

    elif name == "place_voxels":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        voxels = arguments["voxels"]

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        for v in voxels:
            model.set_voxel(v["x"], v["y"], v["z"], v.get("color_index", 1))
        return save(filepath, scene, model, f"Applied {len(voxels)} voxel edit(s) in model {model_index}")

    elif name == "fill_boxes":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        boxes = arguments["boxes"]

        filepath, scene, model = _load_scene_and_model(filename, model_index)
        for box in boxes:
            model.fill_box(
                box["x1"],
                box["y1"],
                box["z1"],
                box["x2"],
                box["y2"],
                box["z2"],
                box.get("color_index", 1),
            )
        return save(filepath, scene, model, f"Applied {len(boxes)} box operation(s) in model {model_index}")

    elif name == "set_palette_colors":
        filename = arguments["filename"]
        colors = arguments["colors"]

        filepath, scene, model = _load_scene_and_model(filename, 0)
        for entry in colors:
            model.set_palette_color(
                entry["color_index"],
                entry["r"],
                entry["g"],
                entry["b"],
                entry.get("a", 255),
            )
        return save(filepath, scene, model, f"Set {len(colors)} palette color(s)")

    elif name == "find_voxels":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        _, _, model = _load_scene_and_model(filename, model_index)
        res = model.find_voxels(
            color_index=arguments.get("color_index"),
            surface_only=arguments.get("surface_only", False),
            x1=arguments.get("x1"),
            y1=arguments.get("y1"),
            z1=arguments.get("z1"),
            x2=arguments.get("x2"),
            y2=arguments.get("y2"),
            z2=arguments.get("z2"),
            limit=arguments.get("limit", 200),
        )
        total = res["total_count"]
        if total == 0:
            return [types.TextContent(type="text", text=f"No matching voxels found in model {model_index}")]
        lines = [
            f"Found {total} matching voxel(s) in model {model_index} (bounds {res['bounds'][0]} to {res['bounds'][1]})",
            "Colours: " + ", ".join(f"{c}: {n}" for c, n in res["color_counts"].items()),
        ]
        entries = [f"({x},{y},{z})={c}" for x, y, z, c in res["voxels"]]
        for i in range(0, len(entries), 8):
            lines.append("  " + " ".join(entries[i:i + 8]))
        if res["truncated"]:
            lines.append(f"... truncated to {len(res['voxels'])} of {total} voxels (increase limit or narrow region)")
        return [types.TextContent(type="text", text="\n".join(lines))]

    elif name == "get_slice":
        filename = arguments["filename"]
        model_index = arguments.get("model_index", 0)
        axis = arguments["axis"]
        index = arguments["index"]
        _, _, model = _load_scene_and_model(filename, model_index)
        res = model.get_slice(
            axis=axis,
            index=index,
            x1=arguments.get("x1"),
            y1=arguments.get("y1"),
            z1=arguments.get("z1"),
            x2=arguments.get("x2"),
            y2=arguments.get("y2"),
            z2=arguments.get("z2"),
        )
        if res["voxel_count"] == 0:
            return [types.TextContent(type="text", text=f"Slice {axis}={index} in model {model_index} is empty")]
        c_lo, c_hi = res["col_range"]
        r_lo, r_hi = res["row_range"]
        max_col = max(c for _, row in res["rows"] for c in row)
        cell_w = max(1, len(str(max_col)))
        lines = [
            f"Slice {axis}={index} in model {model_index}: {res['voxel_count']} voxel(s), "
            f"{res['col_axis']}={c_lo}..{c_hi}, {res['row_axis']}={r_lo}..{r_hi}"
        ]
        for r, row in res["rows"]:
            cells = " ".join(("." if c == 0 else str(c)).rjust(cell_w) for c in row)
            lines.append(f"{res['row_axis']}={r:>3}: {cells}")
        return [types.TextContent(type="text", text="\n".join(lines))]

    elif name == "check_scene_overlaps":
        filename = arguments["filename"]
        model_index = arguments.get("model_index")
        include_hidden = arguments.get("include_hidden", False)
        filepath = get_vox_path(filename)
        if not filepath.exists():
            raise FileNotFoundError(f"File '{filename}' not found")
        scene = read_vox_scene(filepath)
        overlaps = scene.find_overlaps(model_index=model_index, include_hidden=include_hidden)
        if not overlaps:
            return [types.TextContent(type="text", text=f"No world-space voxel overlaps found in '{filename}'")]
        lines = [f"Found {len(overlaps)} overlapping model pair(s) in '{filename}':"]
        for entry in overlaps:
            label_a = f" '{entry['name_a']}'" if entry["name_a"] else ""
            label_b = f" '{entry['name_b']}'" if entry["name_b"] else ""
            lines.append(
                f"  - model [{entry['model_a']}]{label_a} <-> model [{entry['model_b']}]{label_b}: "
                f"{entry['voxel_count']} voxel(s), world bounds {entry['world_bounds'][0]} to {entry['world_bounds'][1]}, "
                f"model {entry['model_a']} local bounds {entry['local_bounds_a'][0]} to {entry['local_bounds_a'][1]}, "
                f"model {entry['model_b']} local bounds {entry['local_bounds_b'][0]} to {entry['local_bounds_b'][1]}"
            )
        return [types.TextContent(type="text", text="\n".join(lines))]

    else:
        raise ValueError(f"Unknown tool: {name}")


def handle_tool(name: str, arguments: dict[str, Any]) -> list[types.TextContent]:
    """Execute one voxel tool call synchronously with per-path mutual exclusion."""
    if name not in TOOL_SCHEMAS:
        raise ValueError(f"Unknown tool: {name}")

    if name == "list_models":
        return _dispatch_tool(name, arguments)

    if name == "copy_model":
        source_filename = arguments["source_filename"]
        target_filename = arguments["target_filename"]
        source_path = get_vox_path(source_filename)
        target_path = get_vox_path(target_filename)
        with _PATH_LOCKS.lock(source_path, target_path):
            if not source_path.exists():
                raise FileNotFoundError(f"Source file '{source_filename}' not found")
            refuse_overwrite(target_path, arguments)
            raw = read_bytes_with_retry(source_path)
            atomic_write_bytes(target_path, raw)
            return [types.TextContent(type="text", text=f"Copied '{source_filename}' to '{target_filename}'")]

    if name == "union_models":
        target_path = get_vox_path(arguments["target_filename"])
        source_path = get_vox_path(arguments["source_filename"])
        with _PATH_LOCKS.lock(target_path, source_path):
            return _dispatch_tool(name, arguments)

    if name == "take_snapshot":
        filename = arguments["filename"]
        model_index = arguments.get("model_index")
        snapshot_name = arguments.get("snapshot_name")
        save_vox = arguments.get("save_vox", True)
        shading = arguments.get("shading", "depth")
        scale = arguments.get("scale")
        raw_angles = arguments.get("angles")
        angles = list(dict.fromkeys(raw_angles)) if raw_angles is not None else list(SNAPSHOT_ANGLES)
        for angle in angles:
            if angle not in SNAPSHOT_ANGLES:
                raise ValueError(f"Unknown snapshot angle {angle!r}; expected one of {', '.join(SNAPSHOT_ANGLES)}")
        if shading not in ("depth", "flat"):
            raise ValueError(f"Shading must be 'depth' or 'flat', not {shading!r}")
        if scale is not None and (isinstance(scale, bool) or not isinstance(scale, int) or not 1 <= scale <= 16):
            raise ValueError(f"Scale {scale!r} must be an integer between 1 and 16")

        base_prefix = model_name(filename)
        explicit_snap = model_name(snapshot_name) if snapshot_name else None

        source_path = get_vox_path(filename)
        with _PATH_LOCKS.lock(source_path):
            if not source_path.exists():
                raise FileNotFoundError(f"File '{filename}' not found")
            raw = read_bytes_with_retry(source_path)

        scene = parse_vox_scene(raw)
        single_model = scene.get_model(model_index) if model_index is not None else None
        export_dir = get_export_dir().resolve()

        def _finish_snapshot(snap_stem: str, target_path: Path) -> list[types.TextContent]:
            if save_vox:
                atomic_write_bytes(target_path, raw)
            image_base_path = export_dir / snap_stem
            if single_model is not None:
                image_results = render_model_all_angles(
                    single_model,
                    image_base_path,
                    angles=angles,
                    shading=shading,
                    scale=scale,
                )
            else:
                image_results = render_scene_all_angles(
                    scene,
                    image_base_path,
                    angles=angles,
                    shading=shading,
                    scale=scale,
                )
            if save_vox:
                result_text = f"Snapshot saved as {target_path}"
            else:
                result_text = f"Snapshot '{snap_stem}' rendered to {export_dir} (backup .vox skipped)"
            if image_results:
                result_text += f"\nImages saved from {len(image_results)} angles:"
                for angle, img_path in image_results.items():
                    result_text += f"\n  - {angle}: {img_path}"
            else:
                result_text += "\nNote: Image rendering requires Pillow (pip install Pillow)"
            return [types.TextContent(type="text", text=result_text)]

        if explicit_snap is not None:
            target_path = (export_dir / f"{explicit_snap}.vox").resolve()
            if target_path.parent != export_dir:
                raise ValueError(f"Invalid snapshot name {snapshot_name!r}")
            png_paths = [(export_dir / f"{explicit_snap}_{angle}.png").resolve() for angle in angles]
            with _PATH_LOCKS.lock(target_path, *png_paths):
                if save_vox:
                    refuse_overwrite(target_path, arguments)
                for png_path in png_paths:
                    refuse_overwrite(png_path, arguments)
                return _finish_snapshot(explicit_snap, target_path)

        with _reserve_auto_snapshot(export_dir, base_prefix) as (auto_snap, target_path):
            png_paths = [(export_dir / f"{auto_snap}_{angle}.png").resolve() for angle in angles]
            with _PATH_LOCKS.lock(target_path, *png_paths):
                return _finish_snapshot(auto_snap, target_path)

    if name == "delete_model":
        filename = arguments["filename"]
        filepath = get_vox_path(filename)
        with _PATH_LOCKS.lock(filepath):
            if not filepath.exists():
                raise FileNotFoundError(f"File '{filename}' not found")
            unlink_with_retry(filepath)
            return [types.TextContent(type="text", text=f"Deleted model '{filename}'")]

    filepath = get_vox_path(arguments["filename"])
    with _PATH_LOCKS.lock(filepath):
        return _dispatch_tool(name, arguments)


async def on_list_tools(
    ctx: ServerRequestContext[Any],
    params: types.PaginatedRequestParams | None,
) -> types.ListToolsResult:
    """Return all registered MagicaVoxel MCP tools."""
    return types.ListToolsResult(tools=TOOLS)


async def on_call_tool(
    ctx: ServerRequestContext[Any],
    params: types.CallToolRequestParams,
) -> types.CallToolResult:
    """Validate arguments and dispatch a tool call, returning errors as is_error=True."""
    name = params.name
    arguments = params.arguments or {}

    schema = TOOL_SCHEMAS.get(name)
    if schema is None:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"Unknown tool: {name}")],
            is_error=True,
        )

    try:
        jsonschema.validate(instance=arguments, schema=schema)
    except jsonschema.ValidationError as exc:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"Invalid arguments: {exc.message}")],
            is_error=True,
        )

    try:
        content = await asyncio.to_thread(handle_tool, name, arguments)
        return types.CallToolResult(content=content, is_error=False)
    except Exception as exc:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"Error: {exc}")],
            is_error=True,
        )


app = Server(
    name="magicavoxel-mcp",
    instructions=INSTRUCTIONS,
    get_tool_input_schema=TOOL_SCHEMAS.get,
    on_list_tools=on_list_tools,
    on_call_tool=on_call_tool,
)


async def run_server() -> None:
    """Run the MCP server over stdio."""
    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


def main(argv: list[str] | None = None) -> None:
    """Parse CLI options and start the MagicaVoxel MCP stdio server."""
    parser = argparse.ArgumentParser(
        prog="magicavoxel-mcp",
        description="MCP server for creating and modifying MagicaVoxel .vox files.",
    )
    parser.add_argument(
        "--vox-dir",
        type=Path,
        default=None,
        help="Directory containing .vox files (overrides VOX_DIR).",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Directory for take_snapshot exports (overrides EXPORT_DIR).",
    )
    args = parser.parse_args(argv)
    configure_dirs(args.vox_dir, args.export_dir)
    asyncio.run(run_server())


if __name__ == "__main__":
    main()
