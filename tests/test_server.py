"""End-to-end stdio MCP tests driving magicavoxel_mcp.server with the MCP 2.x client."""

import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from magicavoxel_mcp import server as vox_server
from magicavoxel_mcp.vox_utils import read_vox_scene


class ServerTests(unittest.TestCase):
    """Integration tests over stdio transport."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.vox_dir = self.root / "vox"
        self.export_dir = self.root / "export"

    def tearDown(self):
        self._tmp.cleanup()

    def run_session(self, steps):
        """Start the MCP server in an isolated temp folder and run async steps(session)."""
        async def main():
            params = StdioServerParameters(
                command=sys.executable,
                args=["-m", "magicavoxel_mcp.server"],
                env={
                    **os.environ,
                    "VOX_DIR": str(self.vox_dir),
                    "EXPORT_DIR": str(self.export_dir),
                },
                cwd=str(self.root),
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    init = await session.initialize()
                    self.assertIn("Z is up", init.instructions or "")
                    return await steps(session)

        return asyncio.run(main())

    def test_tools_and_basic_edit(self):
        async def steps(s):
            tools = (await s.list_tools()).tools
            self.assertEqual(len(tools), 52)
            fill = next(t for t in tools if t.name == "fill_box")
            self.assertEqual(fill.input_schema["properties"]["x1"]["maximum"], 255)

            await s.call_tool("create_voxel_model", {"filename": "box", "width": 4, "height": 6, "depth": 2})
            result = await s.call_tool(
                "fill_box",
                {"filename": "box", "x1": 0, "y1": 0, "z1": 0, "x2": 3, "y2": 1, "z2": 5, "color_index": 2},
            )
            self.assertFalse(result.is_error)
            info = await s.call_tool("get_model_info", {"filename": "box"})
            self.assertIn("4x2x6", info.content[0].text)

        self.run_session(steps)

    def test_errors_are_reported_as_errors(self):
        async def steps(s):
            missing = await s.call_tool("get_model_info", {"filename": "nope"})
            self.assertTrue(missing.is_error)
            unknown = await s.call_tool("no_such_tool", {})
            self.assertTrue(unknown.is_error)
            await s.call_tool("create_voxel_model", {"filename": "m"})
            out_of_range = await s.call_tool(
                "place_voxel",
                {"filename": "m", "x": 0, "y": 0, "z": 0, "color_index": 300},
            )
            self.assertTrue(out_of_range.is_error)

        self.run_session(steps)
        self.assertTrue((self.vox_dir / "m.vox").read_bytes().startswith(b"VOX "))

    def test_names_cannot_leave_vox_folder(self):
        outside = self.root / "outside.vox"
        outside.write_bytes(b"keep")

        async def steps(s):
            await s.call_tool("create_voxel_model", {"filename": "src"})
            for name in ["../outside", str(outside), "a/b", "a\\b", "x.txt:y", "", ".hidden"]:
                copied = await s.call_tool("copy_model", {"source_filename": "src", "target_filename": name})
                self.assertTrue(copied.is_error, name)
                deleted = await s.call_tool("delete_model", {"filename": name})
                self.assertTrue(deleted.is_error, name)
            snap = await s.call_tool("take_snapshot", {"filename": "src", "snapshot_name": "../../escape"})
            self.assertTrue(snap.is_error)
            ok = await s.call_tool("copy_model", {"source_filename": "src.VOX", "target_filename": "my copy"})
            self.assertFalse(ok.is_error)

        self.run_session(steps)
        self.assertEqual(outside.read_bytes(), b"keep")
        self.assertTrue((self.vox_dir / "my copy.vox").exists())
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["outside.vox", "vox"])

    def test_existing_files_are_not_replaced_silently(self):
        async def steps(s):
            await s.call_tool("create_voxel_model", {"filename": "keep"})
            await s.call_tool("place_voxel", {"filename": "keep", "x": 1, "y": 1, "z": 1})
            again = await s.call_tool("create_voxel_model", {"filename": "keep"})
            self.assertTrue(again.is_error)
            self.assertIn("overwrite", again.content[0].text)
            await s.call_tool("create_voxel_model", {"filename": "other"})
            copied = await s.call_tool("copy_model", {"source_filename": "other", "target_filename": "keep"})
            self.assertTrue(copied.is_error)
            info = await s.call_tool("get_model_info", {"filename": "keep"})
            self.assertIn("Voxel count: 1", info.content[0].text)

            snap = await s.call_tool("take_snapshot", {"filename": "keep", "snapshot_name": "snap"})
            self.assertFalse(snap.is_error)
            again = await s.call_tool("take_snapshot", {"filename": "keep", "snapshot_name": "snap"})
            self.assertTrue(again.is_error)
            replaced = await s.call_tool("create_voxel_model", {"filename": "keep", "overwrite": True})
            self.assertFalse(replaced.is_error)

        self.run_session(steps)
        self.assertEqual(sorted(p.name for p in self.vox_dir.iterdir()), ["keep.vox", "other.vox"])
        self.assertTrue((self.export_dir / "snap.vox").exists())

    def test_sizes_are_reported_as_magicavoxel_shows_them(self):
        async def steps(s):
            created = await s.call_tool(
                "create_voxel_model",
                {"filename": "box", "width": 16, "depth": 8, "height": 20},
            )
            self.assertIn("16x8x20 (X x Y x Z)", created.content[0].text)
            info = await s.call_tool("get_model_info", {"filename": "box"})
            self.assertIn("16x8x20", info.content[0].text)
            grown = await s.call_tool("place_voxel", {"filename": "box", "x": 30, "y": 0, "z": 0})
            self.assertIn("changed from 16x8x20 to 31x8x20", grown.content[0].text)
            self.assertIn("Voxels: 0 -> 1", grown.content[0].text)

        self.run_session(steps)

    def test_clipping_is_reported_and_snapshot_renders(self):
        async def steps(s):
            await s.call_tool("create_voxel_model", {"filename": "edge"})
            result = await s.call_tool(
                "fill_box",
                {"filename": "edge", "x1": 250, "y1": 0, "z1": 0, "x2": 255, "y2": 0, "z2": 0},
            )
            self.assertNotIn("Warning", result.content[0].text)
            result = await s.call_tool(
                "extrude_region",
                {
                    "filename": "edge",
                    "x1": 250,
                    "y1": 0,
                    "z1": 0,
                    "x2": 255,
                    "y2": 0,
                    "z2": 0,
                    "direction": "x+",
                    "distance": 3,
                },
            )
            self.assertIn("dropped", result.content[0].text)
            snap = await s.call_tool("take_snapshot", {"filename": "edge", "snapshot_name": "edge_snap"})
            self.assertIn("front", snap.content[0].text)

        self.run_session(steps)
        self.assertTrue((self.export_dir / "edge_snap_front.png").exists())

    def test_multi_model_scene_workflow(self):
        async def steps(s):
            await s.call_tool("create_voxel_model", {"filename": "robot", "width": 4, "depth": 4, "height": 4})
            await s.call_tool("fill_box", {"filename": "robot", "x1": 0, "y1": 0, "z1": 0, "x2": 3, "y2": 3, "z2": 3, "color_index": 2})

            added = await s.call_tool(
                "add_scene_model",
                {"filename": "robot", "name": "head", "width": 2, "depth": 2, "height": 2, "pos_x": 1, "pos_y": 1, "pos_z": 4, "layer_id": 1},
            )
            self.assertFalse(added.is_error)
            self.assertIn("Added model 1", added.content[0].text)

            box = await s.call_tool(
                "fill_box",
                {"filename": "robot", "model_index": 1, "x1": 0, "y1": 0, "z1": 0, "x2": 1, "y2": 1, "z2": 1, "color_index": 3},
            )
            self.assertFalse(box.is_error)

            dup = await s.call_tool(
                "duplicate_scene_model",
                {"filename": "robot", "source_model_index": 1, "name": "hat", "pos_z": 6},
            )
            self.assertFalse(dup.is_error)
            self.assertIn("as model 2", dup.content[0].text)

            trn = await s.call_tool(
                "set_model_transform",
                {"filename": "robot", "model_index": 2, "rot_z": 90, "layer_id": 2},
            )
            self.assertFalse(trn.is_error)

            layr = await s.call_tool(
                "set_layer",
                {"filename": "robot", "layer_id": 2, "name": "accessories", "r": 255, "g": 200, "b": 0, "hidden": False},
            )
            self.assertFalse(layr.is_error)

            listed = await s.call_tool("list_scene_models", {"filename": "robot"})
            self.assertFalse(listed.is_error)
            self.assertIn("3 model(s)", listed.content[0].text)
            self.assertIn("head", listed.content[0].text)
            self.assertIn("accessories", listed.content[0].text)

            snap_scene = await s.call_tool("take_snapshot", {"filename": "robot", "snapshot_name": "robot_full"})
            self.assertFalse(snap_scene.is_error)
            snap_part = await s.call_tool("take_snapshot", {"filename": "robot", "model_index": 1, "snapshot_name": "robot_head"})
            self.assertFalse(snap_part.is_error)

            opt = await s.call_tool("optimize_palette", {"filename": "robot"})
            self.assertFalse(opt.is_error)
            self.assertIn("across 3 model(s)", opt.content[0].text)

            rem = await s.call_tool("remove_scene_model", {"filename": "robot", "model_index": 2})
            self.assertFalse(rem.is_error)
            self.assertIn("2 model(s) remaining", rem.content[0].text)

        self.run_session(steps)
        self.assertTrue((self.export_dir / "robot_full_front.png").exists())
        self.assertTrue((self.export_dir / "robot_head_front.png").exists())

    def test_concurrent_edits_do_not_lose_updates(self):
        async def steps(s):
            await s.call_tool("create_voxel_model", {"filename": "shared", "width": 16, "depth": 16, "height": 16})
            voxel_calls = [
                s.call_tool("place_voxel", {"filename": "shared", "x": i, "y": i % 4, "z": i % 3, "color_index": (i % 7) + 1})
                for i in range(14)
            ]
            palette_calls = [
                s.call_tool("set_palette_color", {"filename": "shared", "color_index": 10 + i, "r": 20 * i, "g": 10 * i, "b": 255 - 15 * i})
                for i in range(4)
            ]
            results = await asyncio.gather(*voxel_calls, *palette_calls)
            for res in results:
                self.assertFalse(res.is_error, res.content[0].text)

        self.run_session(steps)
        scene = read_vox_scene(self.vox_dir / "shared.vox")
        self.assertEqual(len(scene.models[0].voxels), 14)
        for i in range(14):
            self.assertEqual(scene.models[0].voxels[(i, i % 4, i % 3)], (i % 7) + 1)
        for i in range(4):
            self.assertEqual(scene.palette[10 + i], (20 * i, 10 * i, 255 - 15 * i, 255))

    def test_concurrent_create_respects_overwrite_false(self):
        async def steps(s):
            results = await asyncio.gather(
                *[s.call_tool("create_voxel_model", {"filename": "once", "overwrite": False}) for _ in range(6)]
            )
            successes = [r for r in results if not r.is_error]
            failures = [r for r in results if r.is_error]
            self.assertEqual(len(successes), 1)
            self.assertEqual(len(failures), 5)
            for fail in failures:
                self.assertIn("overwrite", fail.content[0].text)

        self.run_session(steps)

    def test_concurrent_auto_snapshots_do_not_collide(self):
        async def steps(s):
            await s.call_tool("create_voxel_model", {"filename": "snapper"})
            await s.call_tool("place_voxel", {"filename": "snapper", "x": 1, "y": 2, "z": 3, "color_index": 2})
            results = await asyncio.gather(
                *[s.call_tool("take_snapshot", {"filename": "snapper"}) for _ in range(4)]
            )
            for res in results:
                self.assertFalse(res.is_error, res.content[0].text)

        self.run_session(steps)
        vox_snaps = sorted(self.export_dir.glob("snapper_snapshot_*.vox"))
        self.assertEqual(len(vox_snaps), 4)
        for snap in vox_snaps:
            self.assertTrue((self.export_dir / f"{snap.stem}_front.png").exists())

    def test_concurrent_cross_union_does_not_deadlock(self):
        async def steps(s):
            await s.call_tool("create_voxel_model", {"filename": "alpha"})
            await s.call_tool("place_voxel", {"filename": "alpha", "x": 0, "y": 0, "z": 0, "color_index": 2})
            await s.call_tool("create_voxel_model", {"filename": "beta"})
            await s.call_tool("place_voxel", {"filename": "beta", "x": 1, "y": 0, "z": 0, "color_index": 3})

            tasks = [
                s.call_tool("union_models", {"target_filename": "alpha", "source_filename": "beta"}),
                s.call_tool("union_models", {"target_filename": "beta", "source_filename": "alpha"}),
                s.call_tool("union_models", {"target_filename": "alpha", "source_filename": "beta"}),
                s.call_tool("union_models", {"target_filename": "beta", "source_filename": "alpha"}),
            ]
            results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=15.0)
            for res in results:
                self.assertFalse(res.is_error, res.content[0].text)

        self.run_session(steps)

    def test_case_insensitive_lock_keys_serialize_same_file(self):
        upper = self.vox_dir / "CaseModel.vox"
        lower = self.vox_dir / "casemodel.vox"
        if os.name == "nt":
            self.assertEqual(vox_server._PATH_LOCKS._key(upper), vox_server._PATH_LOCKS._key(lower))
            async def steps(s):
                await s.call_tool("create_voxel_model", {"filename": "CaseModel"})
                results = await asyncio.gather(
                    *[
                        s.call_tool(
                            "place_voxel",
                            {"filename": "CaseModel" if i % 2 == 0 else "casemodel", "x": i, "y": 0, "z": 0, "color_index": 2},
                        )
                        for i in range(8)
                    ]
                )
                for res in results:
                    self.assertFalse(res.is_error, res.content[0].text)

            self.run_session(steps)
            scene = read_vox_scene(upper)
            self.assertEqual(len(scene.models[0].voxels), 8)

    def test_batch_editing_tools(self):
        async def steps(s):
            await s.call_tool("create_voxel_model", {"filename": "batch", "width": 8, "depth": 8, "height": 8})
            await s.call_tool("add_scene_model", {"filename": "batch", "name": "part", "width": 4, "depth": 4, "height": 4})

            pv = await s.call_tool(
                "place_voxels",
                {
                    "filename": "batch",
                    "voxels": [
                        {"x": 0, "y": 0, "z": 0, "color_index": 2},
                        {"x": 1, "y": 0, "z": 0, "color_index": 3},
                        {"x": 0, "y": 0, "z": 0, "color_index": 4},
                        {"x": 1, "y": 0, "z": 0, "color_index": 0},
                        {"x": 2, "y": 1, "z": 3},
                    ],
                },
            )
            self.assertFalse(pv.is_error, pv.content[0].text)

            fb = await s.call_tool(
                "fill_boxes",
                {
                    "filename": "batch",
                    "model_index": 1,
                    "boxes": [
                        {"x1": 0, "y1": 0, "z1": 0, "x2": 2, "y2": 2, "z2": 2, "color_index": 5},
                        {"x1": 1, "y1": 1, "z1": 1, "x2": 1, "y2": 1, "z2": 1, "color_index": 0},
                    ],
                },
            )
            self.assertFalse(fb.is_error, fb.content[0].text)

            sp = await s.call_tool(
                "set_palette_colors",
                {
                    "filename": "batch",
                    "colors": [
                        {"color_index": 10, "r": 12, "g": 34, "b": 56},
                        {"color_index": 11, "r": 78, "g": 90, "b": 123, "a": 200},
                    ],
                },
            )
            self.assertFalse(sp.is_error, sp.content[0].text)

            before_bytes = (self.vox_dir / "batch.vox").read_bytes()
            empty_err = await s.call_tool("place_voxels", {"filename": "batch", "voxels": []})
            self.assertTrue(empty_err.is_error)
            oob_err = await s.call_tool(
                "place_voxels",
                {"filename": "batch", "voxels": [{"x": 0, "y": 0, "z": 0, "color_index": 300}]},
            )
            self.assertTrue(oob_err.is_error)
            pal_err = await s.call_tool(
                "set_palette_colors",
                {"filename": "batch", "colors": [{"color_index": 0, "r": 1, "g": 2, "b": 3}]},
            )
            self.assertTrue(pal_err.is_error)
            self.assertEqual((self.vox_dir / "batch.vox").read_bytes(), before_bytes)

        self.run_session(steps)
        scene = read_vox_scene(self.vox_dir / "batch.vox")
        self.assertEqual(scene.models[0].voxels, {(0, 0, 0): 4, (2, 1, 3): 1})
        self.assertEqual(len(scene.models[1].voxels), 26)
        self.assertEqual(scene.models[1].get_voxel(1, 1, 1), 0)
        self.assertEqual(scene.palette[10], (12, 34, 56, 255))
        self.assertEqual(scene.palette[11], (78, 90, 123, 200))

    def test_inspection_tools_and_targeted_replace_color(self):
        async def steps(s):
            await s.call_tool("create_voxel_model", {"filename": "inspect", "width": 4, "depth": 4, "height": 4})
            await s.call_tool("fill_box", {"filename": "inspect", "x1": 0, "y1": 0, "z1": 0, "x2": 2, "y2": 2, "z2": 2, "color_index": 2})
            await s.call_tool("add_scene_model", {"filename": "inspect", "name": "sleeve", "width": 2, "depth": 2, "height": 2, "pos_x": 2, "pos_y": 2, "pos_z": 2})
            await s.call_tool("fill_box", {"filename": "inspect", "model_index": 1, "x1": 0, "y1": 0, "z1": 0, "x2": 1, "y2": 1, "z2": 1, "color_index": 3})

            found = await s.call_tool(
                "find_voxels",
                {"filename": "inspect", "color_index": 2, "surface_only": True, "z1": 0, "z2": 2},
            )
            self.assertFalse(found.is_error, found.content[0].text)
            self.assertIn("Found 26 matching voxel(s)", found.content[0].text)

            sliced = await s.call_tool("get_slice", {"filename": "inspect", "axis": "y", "index": 1})
            self.assertFalse(sliced.is_error, sliced.content[0].text)
            self.assertIn("Slice y=1 in model 0: 9 voxel(s)", sliced.content[0].text)

            overlaps = await s.call_tool("check_scene_overlaps", {"filename": "inspect"})
            self.assertFalse(overlaps.is_error, overlaps.content[0].text)
            self.assertIn("1 voxel(s)", overlaps.content[0].text)
            self.assertIn("world bounds (2, 2, 2) to (2, 2, 2)", overlaps.content[0].text)

            replaced = await s.call_tool(
                "replace_color",
                {"filename": "inspect", "old_color": 2, "new_color": 5, "z1": 0, "z2": 2, "surface_only": True},
            )
            self.assertFalse(replaced.is_error, replaced.content[0].text)
            self.assertIn("26 voxel(s)", replaced.content[0].text)

        self.run_session(steps)
        scene = read_vox_scene(self.vox_dir / "inspect.vox")
        self.assertEqual(scene.models[0].get_voxel(1, 1, 1), 2)
        self.assertEqual(scene.models[0].get_voxel(0, 0, 0), 5)

    def test_snapshot_options_and_save_vox_false_safety(self):
        async def steps(s):
            await s.call_tool("create_voxel_model", {"filename": "views", "width": 4, "depth": 4, "height": 4})
            await s.call_tool("set_palette_color", {"filename": "views", "color_index": 2, "r": 210, "g": 40, "b": 60})
            await s.call_tool("place_voxel", {"filename": "views", "x": 0, "y": 2, "z": 0, "color_index": 2})

            snap = await s.call_tool(
                "take_snapshot",
                {
                    "filename": "views",
                    "snapshot_name": "lite",
                    "angles": ["front", "left"],
                    "save_vox": False,
                    "shading": "flat",
                    "scale": 3,
                },
            )
            self.assertFalse(snap.is_error, snap.content[0].text)
            self.assertIn("backup .vox skipped", snap.content[0].text)
            self.assertIn("2 angles", snap.content[0].text)

            again = await s.call_tool(
                "take_snapshot",
                {
                    "filename": "views",
                    "snapshot_name": "lite",
                    "angles": ["front"],
                    "save_vox": False,
                    "overwrite": False,
                },
            )
            self.assertTrue(again.is_error)
            self.assertIn("overwrite", again.content[0].text)

            auto_results = await asyncio.gather(
                *[
                    s.call_tool(
                        "take_snapshot",
                        {"filename": "views", "angles": ["front"], "save_vox": False, "shading": "flat"},
                    )
                    for _ in range(3)
                ]
            )
            for res in auto_results:
                self.assertFalse(res.is_error, res.content[0].text)

        self.run_session(steps)
        from PIL import Image

        self.assertFalse((self.export_dir / "lite.vox").exists())
        self.assertTrue((self.export_dir / "lite_front.png").exists())
        self.assertTrue((self.export_dir / "lite_left.png").exists())
        self.assertFalse((self.export_dir / "lite_back.png").exists())
        img = Image.open(self.export_dir / "lite_front.png")
        self.assertEqual(img.size, (3, 3))
        self.assertEqual(img.getpixel((0, 0)), (210, 40, 60, 255))
        self.assertEqual(len(list(self.export_dir.glob("views_snapshot_*.vox"))), 0)
        self.assertEqual(len(list(self.export_dir.glob("views_snapshot_*_front.png"))), 3)


if __name__ == "__main__":
    unittest.main()
