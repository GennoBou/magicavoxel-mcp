"""End-to-end stdio MCP tests driving magicavoxel_mcp.server with the MCP 2.x client."""

import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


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
            self.assertEqual(len(tools), 46)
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


if __name__ == "__main__":
    unittest.main()
