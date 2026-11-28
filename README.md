# MagicaVoxel MCP Server

> [!NOTE]
> **Fork & Migration Notice**
> - This repository is a fork of [`Mahinika/magicavoxel-mcp`](https://github.com/Mahinika/magicavoxel-mcp) with extensive bug fixes, MagicaVoxel **Z-up** coordinate alignment, lossless `.vox` scene/material preservation, atomic writes, and path-safety hardening (incorporating improvements inspired by [`samcole-p1/magicavoxel-mcp`](https://github.com/samcole-p1/magicavoxel-mcp)).
> - Upgraded to **MCP Python SDK 2.x** (`mcp>=2.0.0`).
> - **Not published to PyPI** — designed to run directly from GitHub via **`uvx`**.

An MCP (Model Context Protocol) server for creating, editing, and inspecting MagicaVoxel `.vox` files over `stdio`.

## Requirements

- [uv](https://docs.astral.sh/uv/) (provides `uvx` and manages Python 3.10+ automatically)
- Python 3.10 or newer (when running from a local clone)
- `mcp>=2.0.0`, `Pillow>=10.0.0`, `jsonschema>=4.0.0` (installed automatically by `uvx`)

## Example configuration

Run directly from GitHub with `uvx` (no local clone or PyPI installation required):

```json
{
  "mcpServers": {
    "magicavoxel": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/GennoBou/magicavoxel-mcp",
        "magicavoxel-mcp"
      ],
      "env": {
        "VOX_DIR": "/path/to/MagicaVoxel/vox",
        "EXPORT_DIR": "/path/to/MagicaVoxel/export"
      }
    }
  }
}
```

### Windows example using CLI flags

You can also pass `--vox-dir` and `--export-dir` directly instead of environment variables:

```json
{
  "mcpServers": {
    "magicavoxel": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/GennoBou/magicavoxel-mcp",
        "magicavoxel-mcp",
        "--vox-dir",
        "C:/MagicaVoxel/vox",
        "--export-dir",
        "C:/MagicaVoxel/export"
      ]
    }
  }
}
```

### Configuration options

| Setting | CLI Flag | Default | Purpose |
| --- | --- | --- | --- |
| `VOX_DIR` | `--vox-dir` | `./vox` | Directory where `.vox` models are read and written |
| `EXPORT_DIR` | `--export-dir` | `./export` | Directory where `take_snapshot` writes backup `.vox` and PNG renders |

Point `VOX_DIR` at MagicaVoxel's `vox/` folder to open generated models directly in the editor.

### Local development run

```bash
uv run magicavoxel-mcp --vox-dir ./vox --export-dir ./export
```

Or invoke via `uvx` from the local checkout:

```bash
uvx --from . magicavoxel-mcp --help
```

## Tools

The server exposes 52 tools. Model names are bare names inside `VOX_DIR` (without paths; `.vox` extension is optional). Model editing and inspection tools accept an optional `model_index` (0-based, defaulting to `0`) to target individual models inside a multi-model `.vox` file.

- **Models:** `create_voxel_model`, `read_voxel_model`, `get_model_info`, `list_models`, `copy_model`, `delete_model`, `take_snapshot`
- **Multi-Model & Scene Graph:** `list_scene_models`, `add_scene_model`, `duplicate_scene_model`, `remove_scene_model`, `set_model_transform`, `set_layer`
- **Voxels & Regions:** `place_voxel`, `place_voxels`, `remove_voxel`, `get_voxel`, `fill_box`, `fill_boxes`, `clear_region`, `copy_region`, `rotate_region`, `mirror_region`, `extrude_region`
- **Shapes:** `create_sphere`, `create_cylinder`, `create_pyramid`, `create_torus`, `create_cone`
- **Booleans:** `union_models`, `subtract_region`, `intersect_region`
- **Morphology & Resizing:** `dilate`, `erode`, `shell`, `invert`, `flood_fill`, `shrink`, `scale_model`, `repeat_pattern`
- **Colour & Palette:** `get_palette`, `set_palette_color`, `set_palette_colors`, `replace_color`, `randomize_colors`, `apply_noise`, `optimize_palette`
- **Analysis:** `find_connected_components`, `get_surface_voxels`, `find_voxels`, `get_slice`, `check_scene_overlaps`

## Notes

- **Z-up coordinate system (MagicaVoxel standard):** `X` is width, `Y` is depth, and **`Z` is up**. Shapes rise along `+Z` by default, and `create_voxel_model` maps `width`/`depth`/`height` to `X`/`Y`/`Z`.
- **Grid limits:** Coordinates inside each model are `0-255` per axis. Voxels outside `0-255` are clipped and reported. Single models and operations are capped at `4,194,304` voxels (`2^22`).
- **Palette:** Color index `0` is empty; `1-255` are palette entries shared across all models in a file. New models start with `1` white, `2` red, `3` green, `4` blue, `5` yellow, `6` magenta, `7` cyan, and `8-255` grayscale.
- **Atomic writes & safety:** All `.vox` reads/writes/copies/deletes and snapshot PNG renders write via temporary files + atomic `os.replace` (with Windows sharing-violation retries) and are serialized per normalized file path to prevent lost updates and race conditions. `create_voxel_model`, `copy_model`, and `take_snapshot` refuse to overwrite existing files unless `overwrite: true` is passed. Filenames are confined to `VOX_DIR`.
- **Snapshots:** `take_snapshot` writes a backup `.vox` (optional via `save_vox: false`) and orthographic PNG views (`front`, `back`, `left`, `right`, `top`, `bottom`, customizable via `angles`) into `EXPORT_DIR`, with `shading` (`"depth"` or `"flat"`) and optional integer `scale`. By default it renders the full composed scene (respecting `nTRN` transforms, rotations, and layer/object visibility); pass `model_index` to render a single model.
- **Targeted inspection & colour replacement:** `find_voxels` searches voxels by colour, surface exposure, and region bounds (capped by `limit`); `get_slice` returns an ASCII 2D colour-index slice (`64x64` max span); `check_scene_overlaps` reports world-space overlaps and local bounds across placed scene models; `replace_color` accepts optional `x1..z2` region bounds and `surface_only`.
- **Multi-model & MagicaVoxel scene preservation:** Multi-model files can be created, inspected, and edited via `model_index` and the scene tools (`add_scene_model`, `duplicate_scene_model`, `remove_scene_model`, `set_model_transform`, `set_layer`, `list_scene_models`). Existing scene graph nodes (`nTRN`, `nGRP`, `nSHP`), layers (`LAYR`), materials (`MATL`), and cameras are preserved; scene transforms are adjusted automatically when any non-animated model changes size or `shrink` moves its voxels, and `optimize_palette` renumbers colours across all models and `MATL` chunks together.

## Tests

Run the unit and stdio MCP integration test suites:

```bash
uv run --with pytest pytest -v
```
