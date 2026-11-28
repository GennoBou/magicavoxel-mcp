"""Tests for magicavoxel_mcp.vox_utils covering format, geometry, rendering, and scenes."""

import os
import random
import struct
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from magicavoxel_mcp.vox_utils import (
    MAX_VOXELS,
    VoxScene,
    VoxelModel,
    _chunk,
    _euler_90_matrix,
    _pack_dict,
    _pack_rotation,
    _read_dict,
    _unpack_rotation,
    atomic_write_bytes,
    parse_vox_scene,
    read_bytes_with_retry,
    read_vox_file,
    read_vox_scene,
    render_model_all_angles,
    render_model_to_image,
    render_scene_all_angles,
    write_vox_file,
    write_vox_scene,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def chunk_ids(data: bytes) -> list[bytes]:
    """Return top-level chunk ids inside MAIN."""
    ids, pos = [], 20
    while pos < len(data):
        n_content, n_children = struct.unpack_from("<II", data, pos + 4)
        ids.append(data[pos:pos + 4])
        pos += 12 + n_content + n_children
    return ids


def magicavoxel_style_file() -> bytes:
    """Build a two-model .vox file laid out like MagicaVoxel 0.99."""
    def model(voxels):
        return (
            _chunk(b"SIZE", struct.pack("<III", 4, 4, 4))
            + _chunk(b"XYZI", struct.pack("<I", len(voxels)) + b"".join(bytes(v) for v in voxels))
        )

    palette = b"".join(bytes((i, 255 - i, 7, 255)) for i in range(256))
    children = (
        model([(0, 0, 0, 1), (1, 0, 0, 2)])
        + model([(3, 3, 3, 5)])
        + _chunk(b"nTRN", b"scene-graph-transform")
        + _chunk(b"nGRP", b"group")
        + _chunk(b"nSHP", b"shape")
        + _chunk(b"LAYR", b"layer")
        + _chunk(b"RGBA", palette)
        + _chunk(b"MATL", b"material")
    )
    return b"VOX " + struct.pack("<I", 150) + _chunk(b"MAIN", b"", children)


def scene_file(rotation: str, shape_models=((0,), (1,)), materials=()) -> bytes:
    """Build a version 200 scene with root transform, group, transforms, and shapes."""
    def model(size, voxels):
        return (
            _chunk(b"SIZE", struct.pack("<III", *size))
            + _chunk(b"XYZI", struct.pack("<I", len(voxels)) + b"".join(bytes(v) for v in voxels))
        )

    def transform(node, child, frame):
        return (
            _chunk(
                b"nTRN",
                struct.pack("<i", node)
                + _pack_dict({})
                + struct.pack("<iiii", child, -1, 0, 1)
                + _pack_dict(frame),
            )
        )

    nodes = [transform(0, 1, {})]
    children = []
    for k, models in enumerate(shape_models):
        trn, shp = 2 + 2 * k, 3 + 2 * k
        children.append(trn)
        frame = {"_r": rotation, "_t": "10 20 30"} if k == 0 else {"_t": "0 0 0"}
        nodes.append(transform(trn, shp, frame))
        nodes.append(
            _chunk(
                b"nSHP",
                struct.pack("<ii", shp, 0)
                + struct.pack("<i", len(models))
                + b"".join(struct.pack("<i", m) + _pack_dict({}) for m in models),
            )
        )
    group = _chunk(
        b"nGRP",
        struct.pack("<ii", 1, 0)
        + struct.pack("<i", len(children))
        + b"".join(struct.pack("<i", c) for c in children),
    )
    body = (
        model((4, 6, 8), [(0, 0, 0, 1), (3, 5, 7, 2)])
        + model((2, 2, 2), [(0, 0, 0, 3)])
        + nodes[0]
        + group
        + b"".join(nodes[1:])
        + _chunk(b"RGBA", b"".join(bytes((i, i, i, 255)) for i in range(256)))
        + b"".join(_chunk(b"MATL", struct.pack("<i", i) + _pack_dict(attrs)) for i, attrs in materials)
    )
    return b"VOX " + struct.pack("<I", 200) + _chunk(b"MAIN", b"", body)


def first_transform(path: Path) -> dict:
    """Read the frame dict of the transform placing model 0 in scene_file."""
    data = path.read_bytes()
    at = data.index(b"nTRN", data.index(b"nGRP"))
    return _read_dict(data, at + 12 + 4 + 4 + 16)[0]


def materials(model: VoxelModel) -> dict:
    """Extract MATL dictionaries keyed by material index from model.layout."""
    out = {}
    for item in model.layout:
        if isinstance(item, bytes) and item[:4] == b"MATL":
            out[struct.unpack_from("<i", item, 12)[0]] = _read_dict(item, 16)[0]
    return out


class TempDirTest(unittest.TestCase):
    """Base test case providing a clean temporary directory."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class FormatTests(TempDirTest):
    """Tests for .vox binary format compliance and atomic persistence."""

    def test_palette_entry_i_is_color_index_i_plus_1(self):
        model = VoxelModel(2, 2, 2)
        model.set_voxel(0, 0, 0, 1)
        model.set_palette_color(1, 10, 20, 30)
        path = self.dir / "p.vox"
        write_vox_file(path, model)
        data = path.read_bytes()
        rgba = data.index(b"RGBA") + 12
        self.assertEqual(tuple(data[rgba:rgba + 4]), (10, 20, 30, 255))
        self.assertEqual(read_vox_file(path).palette[1], (10, 20, 30, 255))

    def test_main_children_size_matches_file(self):
        model = VoxelModel(3, 3, 3)
        model.fill_box(0, 0, 0, 2, 2, 2, 1)
        path = self.dir / "m.vox"
        write_vox_file(path, model)
        data = path.read_bytes()
        self.assertEqual(struct.unpack_from("<I", data, 16)[0], len(data) - 20)

    def test_magicavoxel_file_keeps_other_models_and_scene(self):
        path = self.dir / "mv.vox"
        original = magicavoxel_style_file()
        path.write_bytes(original)

        model = read_vox_file(path)
        self.assertEqual(model.model_count, 2)
        self.assertEqual(model.voxels, {(0, 0, 0): 1, (1, 0, 0): 2})
        self.assertEqual(model.palette[1], (0, 255, 7, 255))
        model.set_voxel(2, 2, 2, 3)
        write_vox_file(path, model)

        data = path.read_bytes()
        self.assertEqual(chunk_ids(data), chunk_ids(original))
        for kept in (b"nTRN", b"nGRP", b"nSHP", b"LAYR", b"MATL", bytes((3, 3, 3, 5))):
            self.assertIn(kept, data)
        self.assertEqual(data[data.index(b"RGBA"):], original[original.index(b"RGBA"):])
        self.assertEqual(read_vox_file(path).voxels[(2, 2, 2)], 3)

    def test_failed_write_leaves_file_untouched(self):
        model = VoxelModel(2, 2, 2)
        model.set_voxel(0, 0, 0, 1)
        path = self.dir / "safe.vox"
        write_vox_file(path, model)
        before = path.read_bytes()

        model.voxels[(1, 1, 1)] = 300
        with self.assertRaises(ValueError):
            write_vox_file(path, model)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(self.dir.iterdir()), [path])

    def test_parse_vox_scene_matches_read_vox_scene(self):
        path = self.dir / "roundtrip.vox"
        scene = VoxScene([VoxelModel(4, 4, 4)])
        scene.models[0].set_voxel(1, 2, 3, 4)
        scene.add_model(width=2, depth=2, height=2, name="part", pos_x=5)
        scene.models[1].set_voxel(0, 0, 0, 2)
        write_vox_scene(path, scene)

        parsed = parse_vox_scene(path.read_bytes())
        loaded = read_vox_scene(path)
        self.assertEqual(len(parsed.models), len(loaded.models))
        self.assertEqual(parsed.models[0].voxels, loaded.models[0].voxels)
        self.assertEqual(parsed.models[1].voxels, loaded.models[1].voxels)
        self.assertEqual(parsed.describe_scene(), loaded.describe_scene())

    def test_atomic_write_bytes_retries_permission_error_and_leaves_no_temp_file(self):
        path = self.dir / "retry.vox"
        real_replace = os.replace
        attempts = 0

        def flaky_replace(src, dst):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise PermissionError("sharing violation")
            return real_replace(src, dst)

        with mock.patch("magicavoxel_mcp.vox_utils.os.replace", side_effect=flaky_replace), mock.patch(
            "magicavoxel_mcp.vox_utils.time.sleep"
        ):
            atomic_write_bytes(path, b"payload")

        self.assertEqual(attempts, 3)
        self.assertEqual(path.read_bytes(), b"payload")
        self.assertEqual(list(self.dir.iterdir()), [path])

    def test_read_bytes_with_retry_retries_permission_error(self):
        path = self.dir / "read_retry.vox"
        path.write_bytes(b"hello")
        real_read_bytes = Path.read_bytes
        attempts = 0

        def flaky_read(self_path):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise PermissionError("locked")
            return real_read_bytes(self_path)

        with mock.patch.object(Path, "read_bytes", autospec=True, side_effect=flaky_read), mock.patch(
            "magicavoxel_mcp.vox_utils.time.sleep"
        ):
            data = read_bytes_with_retry(path)

        self.assertEqual(attempts, 3)
        self.assertEqual(data, b"hello")

    def test_set_voxel_validates_color_and_counts_clipping(self):
        model = VoxelModel()
        with self.assertRaises(ValueError):
            model.set_voxel(0, 0, 0, 300)
        model.fill_box(250, 0, 0, 260, 0, 0, 1)
        self.assertEqual(len(model.voxels), 6)
        self.assertEqual(model.clipped, 5)

    def test_voxel_cap(self):
        model = VoxelModel()
        with self.assertRaises(ValueError):
            model.fill_box(0, 0, 0, 255, 255, 255, 1)
        self.assertLess(256 * 128 * 64, MAX_VOXELS + 1)

    def test_bundled_sample_models_are_valid_z_up(self):
        samples = sorted((REPO_ROOT / "vox").glob("*.vox"))
        self.assertGreaterEqual(len(samples), 11)
        for sample in samples:
            data = sample.read_bytes()
            self.assertEqual(struct.unpack_from("<I", data, 16)[0], len(data) - 20, sample.name)
            model = read_vox_file(sample)
            self.assertGreater(model.get_voxel_count(), 0, sample.name)
        sword = read_vox_file(REPO_ROOT / "vox" / "item_sword.vox")
        self.assertEqual(sword.file_size(), (5, 5, 32))


class GeometryTests(unittest.TestCase):
    """Tests for voxel geometry, morphology, and color operations."""

    def test_dilate_at_grid_edge_stays_on_grid(self):
        model = VoxelModel()
        model.fill_box(0, 0, 0, 1, 1, 1, 1)
        model.dilate()
        self.assertTrue(all(min(p) >= 0 for p in model.voxels))
        self.assertGreater(model.clipped, 0)

    def test_scale_up_leaves_no_gaps(self):
        model = VoxelModel(4, 4, 4)
        model.fill_box(0, 0, 0, 3, 3, 3, 1)
        model.scale_model(2, 2, 2)
        self.assertEqual(len(model.voxels), 512)

    def test_erode_removes_surface(self):
        model = VoxelModel()
        model.fill_box(0, 0, 0, 4, 4, 4, 1)
        model.erode()
        self.assertEqual(
            set(model.voxels),
            {(x, y, z) for x in range(1, 4) for y in range(1, 4) for z in range(1, 4)},
        )

    def test_flood_fill_fills_closed_box_only(self):
        closed = VoxelModel()
        closed.fill_box(10, 10, 10, 14, 14, 14, 1)
        closed.clear_region(11, 11, 11, 13, 13, 13)
        closed.flood_fill(2)
        self.assertEqual(len(closed.voxels), 125)
        self.assertEqual(closed.get_voxel(12, 12, 12), 2)

        cup = VoxelModel()
        cup.fill_box(0, 0, 0, 39, 39, 39, 1)
        cup.clear_region(1, 1, 1, 38, 38, 39)
        count = len(cup.voxels)
        start = time.perf_counter()
        cup.flood_fill(2)
        self.assertEqual(len(cup.voxels), count)
        self.assertLess(time.perf_counter() - start, 5)

    def test_hollow_pyramid_is_closed(self):
        for base, height in ((9, 5), (12, 3)):
            solid, hollow = VoxelModel(), VoxelModel()
            solid.create_pyramid(0, 0, 0, base, base, height)
            hollow.create_pyramid(0, 0, 0, base, base, height, hollow=True)
            self.assertLess(len(hollow.voxels), len(solid.voxels))
            hollow.flood_fill(1)
            self.assertEqual(len(hollow.voxels), len(solid.voxels), (base, height))

    def test_hollow_sphere_is_inside_solid_sphere(self):
        solid, hollow = VoxelModel(), VoxelModel()
        solid.create_sphere(10, 10, 10, 4, 1)
        hollow.create_sphere(10, 10, 10, 4, 1, hollow=True)
        self.assertTrue(set(hollow.voxels) < set(solid.voxels))
        self.assertNotIn((10, 10, 10), hollow.voxels)

    def test_shapes_rise_along_z_by_default(self):
        model = VoxelModel()
        model.create_cylinder(5, 5, 0, 1, 10)
        lo, hi = model.get_extent()
        self.assertEqual((lo[2], hi[2]), (0, 9))
        self.assertEqual(hi[0] - lo[0], 2)

        cone = VoxelModel()
        cone.create_cone(5, 5, 0, 3, 6)
        self.assertEqual(cone.get_extent()[1][2], 5)

        pyramid = VoxelModel()
        pyramid.create_pyramid(0, 0, 0, 5, 5, 3)
        self.assertEqual([sum(1 for p in pyramid.voxels if p[2] == z) for z in range(3)], [25, 9, 1])

    def test_stairs_and_wall_are_z_up(self):
        stairs = VoxelModel()
        stairs.create_stairs(0, 0, 0, width=2, depth=3, num_steps=4, step_height=2, color_index=1)
        self.assertEqual(stairs.get_extent(), ((0, 0, 0), (1, 11, 7)))

        wall_x = VoxelModel()
        wall_x.create_wall(0, 0, 0, length=5, height=4, direction="x", thickness=2, color_index=1)
        self.assertEqual(wall_x.get_extent(), ((0, 0, 0), (4, 1, 3)))

        wall_y = VoxelModel()
        wall_y.create_wall(0, 0, 0, length=5, height=4, direction="y", thickness=2, color_index=1)
        self.assertEqual(wall_y.get_extent(), ((0, 0, 0), (1, 4, 3)))

    def test_mirror_between_layers(self):
        model = VoxelModel()
        model.set_voxel(0, 0, 0, 1)
        model.mirror_region(0, 0, 0, 0, 0, 0, "x", 4.5)
        self.assertIn((9, 0, 0), model.voxels)

    def test_invert_uses_occupied_box(self):
        model = VoxelModel()
        model.set_voxel(5, 5, 5, 1)
        model.set_voxel(6, 5, 5, 1)
        model.invert()
        self.assertEqual(model.voxels, {})

    def test_replace_color_zero_deletes_voxels(self):
        model = VoxelModel()
        model.fill_box(0, 0, 0, 1, 1, 1, 2)
        model.set_voxel(5, 5, 5, 3)
        replaced = model.replace_color(2, 0)
        self.assertEqual(replaced, 8)
        self.assertEqual(model.voxels, {(5, 5, 5): 3})

    def test_find_connected_components_with_multiple_pieces(self):
        model = VoxelModel()
        model.fill_box(0, 0, 0, 1, 1, 1, 1)
        model.fill_box(5, 5, 5, 5, 5, 6, 2)
        components = model.find_connected_components()
        counts = sorted(comp["voxel_count"] for comp in components)
        self.assertEqual(counts, [2, 8])

    def test_apply_noise_does_not_mutate_global_random(self):
        random.seed(999)
        expected = random.random()

        random.seed(999)
        model = VoxelModel()
        model.fill_box(0, 0, 0, 3, 3, 3, 10)
        changed = model.apply_noise(seed=42, min_val=0.6, max_val=1.0)
        self.assertGreater(changed, 0)
        self.assertEqual(random.random(), expected)

    def test_replace_color_region_and_surface_only(self):
        model = VoxelModel()
        model.fill_box(0, 0, 0, 2, 2, 2, 2)
        model.fill_box(0, 0, 5, 2, 2, 5, 2)
        replaced = model.replace_color(2, 4, z1=2, z2=0, surface_only=True)
        self.assertEqual(replaced, 26)
        self.assertEqual(model.get_voxel(1, 1, 1), 2)
        self.assertEqual(model.get_voxel(0, 0, 0), 4)
        self.assertEqual(model.get_voxel(0, 0, 5), 2)

        shell_model = VoxelModel()
        shell_model.fill_box(10, 10, 10, 12, 12, 12, 5)
        removed = shell_model.replace_color(5, 0, surface_only=True)
        self.assertEqual(removed, 26)
        self.assertEqual(shell_model.voxels, {(11, 11, 11): 5})

    def test_find_voxels_filters_and_limit(self):
        model = VoxelModel()
        model.fill_box(0, 0, 0, 2, 2, 2, 1)
        model.set_voxel(1, 1, 1, 2)
        model.set_voxel(0, 1, 1, 2)

        surface = model.find_voxels(color_index=2, surface_only=True)
        self.assertEqual(surface["total_count"], 1)
        self.assertEqual(surface["voxels"], [(0, 1, 1, 2)])

        all_c2 = model.find_voxels(color_index=2, surface_only=False)
        self.assertEqual(all_c2["total_count"], 2)
        self.assertEqual(all_c2["bounds"], ((0, 1, 1), (1, 1, 1)))

        limited = model.find_voxels(x1=1, x2=2, limit=3)
        self.assertEqual(limited["total_count"], 18)
        self.assertEqual(len(limited["voxels"]), 3)
        self.assertTrue(limited["truncated"])

    def test_get_slice_axes_auto_trim_and_span_guard(self):
        model = VoxelModel()
        model.set_voxel(2, 5, 1, 3)
        model.set_voxel(4, 5, 3, 7)

        y_slice = model.get_slice("y", 5)
        self.assertEqual(y_slice["col_axis"], "x")
        self.assertEqual(y_slice["row_axis"], "z")
        self.assertEqual(y_slice["col_range"], (2, 4))
        self.assertEqual(y_slice["row_range"], (1, 3))
        self.assertEqual(y_slice["rows"], [(3, [0, 0, 7]), (2, [0, 0, 0]), (1, [3, 0, 0])])

        x_slice = model.get_slice("x", 2)
        self.assertEqual(x_slice["col_axis"], "y")
        self.assertEqual(x_slice["rows"], [(1, [3])])

        z_slice = model.get_slice("z", 1)
        self.assertEqual(z_slice["col_axis"], "x")
        self.assertEqual(z_slice["row_axis"], "y")
        self.assertEqual(z_slice["rows"], [(5, [3])])

        empty_slice = model.get_slice("y", 99)
        self.assertEqual(empty_slice["voxel_count"], 0)
        self.assertEqual(empty_slice["rows"], [])

        wide = VoxelModel()
        wide.set_voxel(0, 0, 0, 1)
        wide.set_voxel(70, 0, 0, 1)
        with self.assertRaises(ValueError) as ctx:
            wide.get_slice("y", 0)
        self.assertIn("x=0..70", str(ctx.exception))


class RenderTests(TempDirTest):
    """Tests for orthographic PNG rendering."""

    def test_views_show_nearest_voxel_upright(self):
        from PIL import Image

        model = VoxelModel()
        model.set_voxel(0, 0, 0, 1)
        model.set_voxel(0, 3, 0, 2)
        model.set_voxel(0, 0, 4, 3)
        model.palette[1] = (255, 0, 0, 255)
        model.palette[2] = (0, 255, 0, 255)
        model.palette[3] = (0, 0, 255, 255)

        def view(angle):
            path = self.dir / f"{angle}.png"
            self.assertTrue(render_model_to_image(model, angle, path))
            img = Image.open(path)
            scale = img.height // 5
            return lambda col, row: img.getpixel((col * scale, row * scale))[:3]

        front, back = view("front"), view("back")
        self.assertEqual(front(0, 4), (255, 0, 0))
        self.assertEqual(front(0, 0), (0, 0, 255))
        self.assertEqual(back(0, 4), (0, 255, 0))

    def test_holes_show_darker(self):
        from PIL import Image

        model = VoxelModel()
        model.fill_box(0, 0, 0, 4, 0, 4, 1)
        model.fill_box(0, 5, 0, 4, 5, 4, 1)
        model.clear_region(2, 0, 0, 2, 0, 2)
        path = self.dir / "door.png"
        render_model_to_image(model, "front", path)
        img = Image.open(path)
        scale = img.width // 5
        wall = img.getpixel((0, 4 * scale))
        door = img.getpixel((2 * scale, 4 * scale))
        self.assertLess(sum(door[:3]), sum(wall[:3]) * 0.6)

    def test_flat_shading_angles_subset_and_explicit_scale(self):
        from PIL import Image

        model = VoxelModel()
        model.palette[1] = (200, 100, 50, 255)
        model.palette[2] = (10, 20, 30, 255)
        model.set_voxel(0, 0, 0, 1)
        model.set_voxel(1, 5, 0, 2)

        flat_path = self.dir / "flat_front.png"
        self.assertTrue(render_model_to_image(model, "front", flat_path, shading="flat", scale=3))
        img = Image.open(flat_path)
        self.assertEqual(img.size, (6, 3))
        self.assertEqual(img.getpixel((0, 0)), (200, 100, 50, 255))
        self.assertEqual(img.getpixel((3, 0)), (10, 20, 30, 255))

        subset = render_model_all_angles(model, self.dir / "subset", angles=["front", "left", "front"], shading="flat", scale=2)
        self.assertEqual(list(subset.keys()), ["front", "left"])
        self.assertTrue(subset["front"].exists())
        self.assertTrue(subset["left"].exists())
        self.assertFalse((self.dir / "subset_back.png").exists())


class SceneTests(TempDirTest):
    """Tests for MagicaVoxel scene graph placement and material renumbering."""

    def test_growing_keeps_scene_placement(self):
        path = self.dir / "s.vox"
        path.write_bytes(scene_file("4"))
        model = read_vox_file(path)
        model.set_voxel(9, 0, 0, 1)
        model.set_voxel(0, 0, 12, 1)
        self.assertIsNone(write_vox_file(path, model))
        self.assertEqual(first_transform(path), {"_r": "4", "_t": "13 20 32"})

    def test_rotated_transform_moves_by_rotated_offset(self):
        path = self.dir / "s.vox"
        path.write_bytes(scene_file("17"))
        model = read_vox_file(path)
        model.set_voxel(9, 0, 0, 1)
        write_vox_file(path, model)
        self.assertEqual(first_transform(path)["_t"], "10 23 30")

    def test_shrink_moves_voxels_to_origin_and_keeps_placement(self):
        path = self.dir / "s.vox"
        path.write_bytes(scene_file("4"))
        model = read_vox_file(path)
        model.remove_voxel(0, 0, 0)
        model.shrink()
        self.assertEqual(model.voxels, {(0, 0, 0): 2})
        write_vox_file(path, model)
        self.assertEqual(first_transform(path)["_t"], "11 22 33")
        self.assertEqual(read_vox_file(path).loaded_size, (1, 1, 1))

    def test_animation_frame_gets_a_note(self):
        path = self.dir / "anim.vox"
        path.write_bytes(scene_file("4", shape_models=((0, 1),)))
        model = read_vox_file(path)
        model.set_voxel(9, 0, 0, 1)
        self.assertIn("animation", write_vox_file(path, model))
        self.assertEqual(first_transform(path)["_t"], "10 20 30")

    def test_optimize_palette_refuses_multi_model_files(self):
        path = self.dir / "s.vox"
        path.write_bytes(scene_file("4"))
        with self.assertRaises(ValueError):
            read_vox_file(path).optimize_palette()

    def test_optimize_palette_moves_materials_with_colours(self):
        model = VoxelModel(4, 4, 4)
        model.set_voxel(0, 0, 0, 7)
        model.set_voxel(1, 0, 0, 200)
        model.palette[200] = (9, 8, 7, 255)
        model.layout = ["MODEL", "RGBA"] + [
            _chunk(b"MATL", struct.pack("<i", i) + _pack_dict({"_type": kind}))
            for i, kind in ((1, "_diffuse"), (7, "_metal"), (200, "_emit"))
        ]
        old_palette = list(model.palette)
        self.assertEqual(model.optimize_palette(), 2)
        self.assertEqual(model.voxels, {(0, 0, 0): 1, (1, 0, 0): 2})
        self.assertEqual(model.palette[1], old_palette[7])
        self.assertEqual(model.palette[2], (9, 8, 7, 255))
        self.assertEqual(model.palette[3], old_palette[1])
        self.assertEqual(
            {i: m["_type"] for i, m in materials(model).items()},
            {1: "_metal", 2: "_emit", 3: "_diffuse"},
        )


class MultiModelSceneTests(TempDirTest):
    """Tests for multi-model scene composition, transforms, layers, and rendering."""

    def test_all_24_rotations_round_trip(self):
        seen = set()
        for rx in (0, 90, 180, 270):
            for ry in (0, 90, 180, 270):
                for rz in (0, 90, 180, 270):
                    mat = _euler_90_matrix(rx, ry, rz)
                    packed = _pack_rotation(mat)
                    self.assertEqual(_unpack_rotation(packed), mat)
                    seen.add(packed)
        self.assertEqual(len(seen), 24)

    def test_add_duplicate_and_remove_models_keep_indices_valid(self):
        path = self.dir / "multi.vox"
        scene = VoxScene([VoxelModel(4, 4, 4)])
        scene.models[0].set_voxel(0, 0, 0, 1)
        idx1 = scene.add_model(width=6, depth=6, height=6, name="part_a", pos_x=10, pos_y=0, pos_z=0)
        self.assertEqual(idx1, 1)
        scene.models[1].set_voxel(1, 1, 1, 2)
        idx2 = scene.duplicate_model(source_model_index=1, name="part_b", pos_x=20)
        self.assertEqual(idx2, 2)
        write_vox_scene(path, scene)

        loaded = read_vox_scene(path)
        self.assertEqual(len(loaded.models), 3)
        self.assertEqual(loaded.describe_scene()["models"][2]["origin"], (20, 0, 0))

        loaded.remove_model(1)
        write_vox_scene(path, loaded)
        reloaded = read_vox_scene(path)
        self.assertEqual(len(reloaded.models), 2)
        info = reloaded.describe_scene()
        self.assertEqual(info["models"][1]["name"], "part_b")
        self.assertEqual(info["models"][1]["origin"], (20, 0, 0))

        reloaded.remove_model(0)
        with self.assertRaises(ValueError):
            reloaded.remove_model(0)

    def test_second_model_growth_and_shrink_keep_placement(self):
        path = self.dir / "s2.vox"
        path.write_bytes(scene_file("4"))
        scene = read_vox_scene(path)
        m1 = scene.get_model(1)
        m1.set_voxel(5, 0, 0, 3)
        self.assertIsNone(write_vox_scene(path, scene))
        info = read_vox_scene(path).describe_scene()
        self.assertEqual(info["models"][1]["t"], (2, 0, 0))

        scene2 = read_vox_scene(path)
        m1 = scene2.get_model(1)
        m1.remove_voxel(0, 0, 0)
        m1.shrink()
        write_vox_scene(path, scene2)
        info2 = read_vox_scene(path).describe_scene()
        self.assertEqual(info2["models"][1]["t"], (4, -1, -1))

    def test_transform_pivots_rotation_and_layer_visibility(self):
        path = self.dir / "layers.vox"
        scene = VoxScene([VoxelModel(4, 2, 2)])
        scene.models[0].set_voxel(0, 0, 0, 1)
        scene.add_model(width=4, depth=2, height=2, name="arm", pos_x=10, pos_y=0, pos_z=0, layer_id=1)
        scene.models[1].set_voxel(0, 0, 0, 2)
        scene.set_model_transform(model_index=1, rot_z=90, pivot="origin")
        scene.set_layer(1, name="arms", color=(255, 0, 0), hidden=False)
        write_vox_scene(path, scene)

        loaded = read_vox_scene(path)
        world = loaded.world_voxels()
        self.assertIn((0, 0, 0), world)
        self.assertIn((10, 0, 0), world)

        loaded.set_model_transform(model_index=1, pos_x=5, pos_y=6, pos_z=7, pivot="center")
        self.assertEqual(loaded.describe_scene()["models"][1]["t"], (5, 6, 7))

        loaded.set_layer(1, hidden=True)
        world_hidden = loaded.world_voxels()
        self.assertIn((0, 0, 0), world_hidden)
        self.assertEqual(len(world_hidden), 1)

        loaded.set_layer(1, hidden=False)
        loaded.set_model_transform(model_index=1, hidden=True)
        self.assertEqual(len(loaded.world_voxels()), 1)

    def test_scene_optimize_palette_across_multiple_models(self):
        scene = VoxScene([VoxelModel(2, 2, 2), VoxelModel(2, 2, 2)])
        scene.models[0].set_voxel(0, 0, 0, 10)
        scene.models[1].set_voxel(1, 1, 1, 200)
        scene.palette[10] = (1, 2, 3, 255)
        scene.palette[200] = (9, 8, 7, 255)
        scene.layout = ["MODELS", "RGBA", _chunk(b"MATL", struct.pack("<i", 200) + _pack_dict({"_type": "_emit"}))]
        used = scene.optimize_palette()
        self.assertEqual(used, 2)
        self.assertEqual(scene.models[0].voxels, {(0, 0, 0): 1})
        self.assertEqual(scene.models[1].voxels, {(1, 1, 1): 2})
        self.assertEqual(scene.palette[1], (1, 2, 3, 255))
        self.assertEqual(scene.palette[2], (9, 8, 7, 255))
        matl_idx = struct.unpack_from("<i", [x for x in scene.layout if isinstance(x, bytes) and x[:4] == b"MATL"][0], 12)[0]
        self.assertEqual(matl_idx, 2)

    def test_render_scene_all_angles_composes_models(self):
        from PIL import Image

        scene = VoxScene([VoxelModel(2, 2, 2)])
        scene.models[0].set_voxel(0, 0, 0, 2)
        scene.add_model(width=2, depth=2, height=2, name="right", pos_x=6, pos_y=0, pos_z=0)
        scene.models[1].set_voxel(0, 0, 0, 3)

        renders = render_scene_all_angles(scene, self.dir / "composed")
        self.assertEqual(set(renders.keys()), {"front", "back", "left", "right", "top", "bottom"})
        img = Image.open(renders["front"])
        self.assertGreater(img.width, img.height)

    def test_find_overlaps_detects_translated_rotated_and_respects_visibility(self):
        scene = VoxScene([VoxelModel(3, 3, 3)])
        scene.models[0].fill_box(0, 0, 0, 2, 2, 2, 1)
        idx1 = scene.add_model(width=4, depth=2, height=2, name="part", pos_x=2, pos_y=1, pos_z=1, layer_id=1)
        scene.models[idx1].fill_box(0, 0, 0, 3, 1, 1, 2)
        scene.set_model_transform(model_index=idx1, rot_z=90, pivot="origin")

        overlaps = scene.find_overlaps()
        self.assertEqual(len(overlaps), 1)
        entry = overlaps[0]
        self.assertEqual(entry["model_a"], 0)
        self.assertEqual(entry["model_b"], 1)
        self.assertEqual(entry["voxel_count"], 8)
        self.assertEqual(entry["world_bounds"], ((1, 1, 1), (2, 2, 2)))
        self.assertEqual(entry["local_bounds_a"], ((1, 1, 1), (2, 2, 2)))
        self.assertEqual(entry["local_bounds_b"], ((0, 0, 0), (1, 1, 1)))

        self.assertEqual(len(scene.find_overlaps(model_index=1)), 1)

        scene.set_layer(1, hidden=True)
        self.assertEqual(scene.find_overlaps(), [])
        self.assertEqual(len(scene.find_overlaps(include_hidden=True)), 1)

        scene.set_layer(1, hidden=False)
        scene.set_model_transform(model_index=1, hidden=True)
        self.assertEqual(scene.find_overlaps(), [])
        self.assertEqual(len(scene.find_overlaps(include_hidden=True)), 1)


if __name__ == "__main__":
    unittest.main()
