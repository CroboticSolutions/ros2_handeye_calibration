"""
Tests for the ChArUco detector's pose-quality gates.

These gates decide whether a board pose is published to TF at all, so they
directly control which samples reach hand-eye calibration. The thresholds are
pinned against this repo's real fixture so a future tuning change that would
silently stop accepting good captures fails here instead of in the lab.

Run offline (needs a ROS 2 environment sourced):
  cd arms_ws/src/misc/ros2_handeye_calibration
  python3 -m pytest test/test_charuco_gates.py -v
"""

from __future__ import annotations

import unittest
from pathlib import Path

import cv2
import numpy as np

try:
    from hand_eye_calibration.charuco_detector import CharucoBoardDetector
    ROS_AVAILABLE = True
except ImportError:  # pragma: no cover - environment without ROS
    ROS_AVAILABLE = False

from charuco_detection_helpers import (
    DEFAULT_DETECTOR_SPEC,
    BoardSpec,
    build_charuco_board,
    load_gray_image,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
LIVE_SNAPSHOT = FIXTURES / "live_board_snapshot.jpg"

# Defaults declared by charuco_detector.py; kept in sync deliberately.
MIN_CORNERS_DEFAULT = 24
MIN_SPREAD_DEFAULT = 0.04


def _detect(gray, try_refine: bool):
    spec = BoardSpec.from_dict(DEFAULT_DETECTOR_SPEC)
    board = build_charuco_board(spec)
    detector_params = cv2.aruco.DetectorParameters()
    detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    charuco_params = cv2.aruco.CharucoParameters()
    charuco_params.tryRefineMarkers = try_refine
    detector = cv2.aruco.CharucoDetector(board, charuco_params, detector_params)
    corners, ids, _, _ = detector.detectBoard(gray)
    return corners, ids


@unittest.skipUnless(ROS_AVAILABLE, "ROS 2 (rclpy) not available")
class CornerSpreadTest(unittest.TestCase):
    def test_live_capture_passes_both_default_gates(self) -> None:
        gray = load_gray_image(str(LIVE_SNAPSHOT))
        corners, ids = _detect(gray, try_refine=True)
        self.assertIsNotNone(ids)
        spread = CharucoBoardDetector.corner_spread(corners, gray.shape)

        self.assertGreaterEqual(
            len(ids), MIN_CORNERS_DEFAULT,
            f"a good live capture must clear min_charuco_corners={MIN_CORNERS_DEFAULT}")
        self.assertGreaterEqual(
            spread, MIN_SPREAD_DEFAULT,
            f"a good live capture must clear min_charuco_corner_spread={MIN_SPREAD_DEFAULT}")

    def test_try_refine_markers_recovers_more_corners(self) -> None:
        """Why try_refine_markers defaults to True: it roughly doubles usable corners."""
        gray = load_gray_image(str(LIVE_SNAPSHOT))
        _, ids_off = _detect(gray, try_refine=False)
        _, ids_on = _detect(gray, try_refine=True)
        n_off = 0 if ids_off is None else len(ids_off)
        n_on = 0 if ids_on is None else len(ids_on)
        self.assertGreater(n_on, n_off)

    def test_clustered_corners_score_lower_than_spread_out_corners(self) -> None:
        shape = (800, 1280)
        clustered = np.array([[[100.0 + i % 5, 100.0 + i // 5]] for i in range(25)])
        spread_out = np.array([
            [[float(x), float(y)]]
            for x in (100, 400, 700, 1000, 1150)
            for y in (80, 250, 400, 600, 750)
        ])
        s_clustered = CharucoBoardDetector.corner_spread(clustered, shape)
        s_spread = CharucoBoardDetector.corner_spread(spread_out, shape)

        self.assertLess(s_clustered, MIN_SPREAD_DEFAULT)
        self.assertGreater(s_spread, MIN_SPREAD_DEFAULT)
        self.assertLess(s_clustered, s_spread)

    def test_degenerate_inputs_do_not_raise(self) -> None:
        self.assertEqual(CharucoBoardDetector.corner_spread(np.empty((0, 1, 2)), (800, 1280)), 0.0)
        self.assertEqual(CharucoBoardDetector.corner_spread(np.array([[[5.0, 5.0]]]), (800, 1280)), 0.0)
        self.assertEqual(CharucoBoardDetector.corner_spread(np.array([[[5.0, 5.0]]]), (0, 0)), 0.0)


@unittest.skipUnless(ROS_AVAILABLE, "ROS 2 (rclpy) not available")
class EffectiveMinCornersTest(unittest.TestCase):
    def test_default_board_keeps_configured_gate(self) -> None:
        self.assertEqual(CharucoBoardDetector.effective_min_corners(MIN_CORNERS_DEFAULT, 13, 9), 24)

    def test_small_board_gate_is_reachable(self) -> None:
        """A fully visible 4x5 board (12 corners) was rejected by the 24-corner gate."""
        gate = CharucoBoardDetector.effective_min_corners(MIN_CORNERS_DEFAULT, 4, 5)
        self.assertEqual(gate, 6)
        self.assertEqual(CharucoBoardDetector.effective_min_corners(MIN_CORNERS_DEFAULT, 5, 4), 6)

    def test_gate_never_exceeds_board_corners(self) -> None:
        for sx in range(2, 15):
            for sy in range(2, 15):
                total = (sx - 1) * (sy - 1)
                gate = CharucoBoardDetector.effective_min_corners(MIN_CORNERS_DEFAULT, sx, sy)
                self.assertLessEqual(gate, total, f"{sx}x{sy}")
                self.assertLessEqual(gate, MIN_CORNERS_DEFAULT, f"{sx}x{sy}")


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(ROS_AVAILABLE, "ROS 2 (rclpy) not available")
class BoardCoverageGateTest(unittest.TestCase):
    """A small board seen whole is not clustered (ARC Mate, 2026-12-08: 4x6 board with
    50 mm squares, 12 of 15 corners, image spread 0.038 < 0.04 was rejected)."""

    @staticmethod
    def _corners(squares_x, squares_y, square_m):
        board = cv2.aruco.CharucoBoard(
            (squares_x, squares_y), square_m, square_m * 0.74,
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100))
        return board.getChessboardCorners()

    def test_small_board_nearly_whole_passes_at_lab_spread(self) -> None:
        corners = self._corners(4, 6, 0.05)  # 3 x 5 = 15 interior corners
        ids = [i for i in range(15) if i not in (0, 7, 14)]  # 12 of 15 seen
        cov = CharucoBoardDetector.board_coverage(np.array(ids), corners)
        self.assertGreaterEqual(cov, 0.6)
        self.assertTrue(CharucoBoardDetector.spread_ok(0.038, cov, MIN_SPREAD_DEFAULT, 0.6))

    def test_clustered_part_of_large_board_still_rejected(self) -> None:
        corners = self._corners(13, 9, 0.015)  # 12 x 8 = 96 interior corners
        ids = [r * 12 + c for r in range(3) for c in range(4)]  # 12 corners in one corner
        cov = CharucoBoardDetector.board_coverage(np.array(ids), corners)
        self.assertLess(cov, 0.6)
        self.assertFalse(CharucoBoardDetector.spread_ok(0.038, cov, MIN_SPREAD_DEFAULT, 0.6))

    def test_whole_board_far_away_has_a_floor(self) -> None:
        corners = self._corners(4, 6, 0.05)
        cov = CharucoBoardDetector.board_coverage(np.arange(15), corners)
        self.assertAlmostEqual(cov, 1.0, places=6)
        self.assertFalse(CharucoBoardDetector.spread_ok(0.015, cov, MIN_SPREAD_DEFAULT, 0.6))
        self.assertTrue(CharucoBoardDetector.spread_ok(0.025, cov, MIN_SPREAD_DEFAULT, 0.6))
