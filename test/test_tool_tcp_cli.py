"""
Tests for tool_tcp_cli: YAML -> xacro joint (flange -> tool TCP), both creating
a fresh xacro file and updating an existing one.

Run offline (no ROS):
  cd arms_ws/src/misc/ros2_handeye_calibration
  python3 -m pytest test/test_tool_tcp_cli.py -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

from hand_eye_calibration.tool_tcp_cli import main as cli_main

CAL_YAML = {
    "parent_frame": "link6",
    "tcp_name": "welding_tcp",
    "robot_base_frame": "base_link",
    "robot_flange_frame": "link6",
    "sample_count": 10,
    "condition_number": 4.2,
    "rms_residual_m": 0.0008,
    "max_residual_m": 0.0015,
    "transform": {
        "tx": 0.012, "ty": -0.006, "tz": 0.148,
        "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0,
    },
    "acceptance": {"passed": True, "summary": "ok", "checks": []},
}


class ToolTcpCliTest(unittest.TestCase):
    def test_creates_fresh_xacro_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            yaml_path = Path(tmp) / "tool_tcp_calibration.yaml"
            with open(yaml_path, "w") as f:
                yaml.dump(CAL_YAML, f)
            xacro_path = Path(tmp) / "piper_tool_tcp_macros.xacro"

            rc = cli_main([str(yaml_path), "--update-xacro", str(xacro_path)])
            self.assertEqual(rc, 0)
            self.assertTrue(xacro_path.is_file())

            content = xacro_path.read_text()
            self.assertIn('name="piper_tool_tcp_mount"', content)
            self.assertIn('child link="welding_tcp"', content)
            self.assertIn('xyz="0.012000000000 -0.006000000000 0.148000000000"', content)
            # Identity rotation -> rpy all zero.
            self.assertIn('rpy="0.000000000000 0.000000000000 0.000000000000"', content)

    def test_updates_existing_xacro_origin_in_place(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            yaml_path = Path(tmp) / "tool_tcp_calibration.yaml"
            with open(yaml_path, "w") as f:
                yaml.dump(CAL_YAML, f)
            xacro_path = Path(tmp) / "piper_tool_tcp_macros.xacro"

            # First run creates the file with a zero-ish placeholder origin.
            cli_main([str(yaml_path), "--update-xacro", str(xacro_path)])
            first_content = xacro_path.read_text()

            # Re-calibrate with a different translation and re-run: origin must change,
            # joint/macro scaffolding must be preserved.
            recalibrated = dict(CAL_YAML)
            recalibrated["transform"] = dict(CAL_YAML["transform"])
            recalibrated["transform"]["tx"] = 0.02
            with open(yaml_path, "w") as f:
                yaml.dump(recalibrated, f)

            rc = cli_main([str(yaml_path), "--update-xacro", str(xacro_path)])
            self.assertEqual(rc, 0)
            second_content = xacro_path.read_text()

            self.assertNotEqual(first_content, second_content)
            self.assertIn('xyz="0.020000000000 -0.006000000000 0.148000000000"', second_content)
            # Macro/joint scaffolding untouched by the origin-only rewrite.
            self.assertIn('name="piper_tool_tcp_mount"', second_content)
            self.assertIn('child link="welding_tcp"', second_content)

    def test_orientation_round_trips_through_urdf_rpy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = dict(CAL_YAML)
            quat = Rot.from_euler("xyz", [10, 20, 30], degrees=True).as_quat()
            data["transform"] = {
                "tx": 0.01, "ty": 0.02, "tz": 0.03,
                "qx": float(quat[0]), "qy": float(quat[1]),
                "qz": float(quat[2]), "qw": float(quat[3]),
            }
            yaml_path = Path(tmp) / "cal.yaml"
            with open(yaml_path, "w") as f:
                yaml.dump(data, f)
            xacro_path = Path(tmp) / "mount.xacro"

            cli_main([str(yaml_path), "--update-xacro", str(xacro_path)])
            content = xacro_path.read_text()

            import re
            m = re.search(r'rpy="([\d.eE+-]+) ([\d.eE+-]+) ([\d.eE+-]+)"', content)
            self.assertIsNotNone(m)
            rpy = [float(v) for v in m.groups()]
            rebuilt = Rot.from_euler("xyz", rpy).as_matrix()
            expected = Rot.from_quat(quat).as_matrix()
            np.testing.assert_allclose(rebuilt, expected, atol=1e-9)


if __name__ == "__main__":
    unittest.main()


class ApplyGateTest(unittest.TestCase):
    """Writing the xacro needs a passing verdict (apply_gate); printing does not."""

    def _yaml(self, tmp, **changes):
        data = {**CAL_YAML, **changes}
        path = Path(tmp) / "tcp.yaml"
        path.write_text(yaml.safe_dump(data))
        return path

    def test_missing_or_failed_verdict_is_refused_without_force(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xacro_path = Path(tmp) / "tcp.xacro"
            for acceptance in (None, {"passed": False, "summary": "rms"}):
                path = self._yaml(tmp, acceptance=acceptance)
                with self.assertRaises(SystemExit):
                    cli_main([str(path), "--update-xacro", str(xacro_path)])
                self.assertFalse(xacro_path.exists())
                self.assertEqual(cli_main([str(path)]), 0)   # print only: no gate
            self.assertEqual(cli_main([str(path), "--update-xacro", str(xacro_path), "--force"]), 0)
            self.assertTrue(xacro_path.exists())


def test_calibration_without_a_parent_link_is_refused(tmp_path):
    import pytest
    data = {k: v for k, v in CAL_YAML.items() if k not in ("parent_frame", "robot_flange_frame")}
    path = tmp_path / "tcp.yaml"
    path.write_text(yaml.dump(data))
    with pytest.raises(SystemExit, match="no robot_flange_frame"):
        cli_main([str(path)])


def test_tool_axis_is_parsed_strictly():
    import pytest
    from hand_eye_calibration.pivot_calibration_node import _parse_axis
    assert _parse_axis("1,0,0", strict=True) == [1.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        _parse_axis("", strict=True)
    assert _parse_axis("") == [0.0, 0.0, 1.0]   # spike direction in the base: vertical
