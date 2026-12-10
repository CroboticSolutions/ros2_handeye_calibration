"""What the operator needs to judge a hand-eye result before Apply (no ROS here).

- apply_preview: how far the candidate camera pose is from the one the robot model
  uses now, per axis, and how far that moves a point the camera sees. Information
  only: no gate compares it (decision: no calibration delta gates).
- board_noise: frame-to-frame scatter of the board pose while the robot is still.
  It bounds what any solver can reach: offline (2026-12-10) a 4x6 / 50 mm board
  (15 corners) at 0.75 m scattered 1-2 mm and gave 3-5 mm X error with a pose fit;
  35 corners at 0.42 m scattered 0.2 mm.
- fit_residuals: per-view residuals of the views the fit kept.
- thumbnail: small JPEG of a stored view, for rejected views in the GUI.
"""
import base64
import math

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# Board pose scatter (1 sigma, norm over axes) above which the board limits accuracy.
BOARD_NOISE_WARN_M = 0.0005
# Depths at which the scene shift of a camera change is evaluated.
SCENE_DEPTHS_M = (0.3, 0.5, 0.75, 1.0)


def matrix(pose):
    """[tx, ty, tz, qx, qy, qz, qw] -> 4x4."""
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(np.asarray(pose[3:7], float)).as_matrix()
    m[:3, 3] = np.asarray(pose[:3], float)
    return m


def _xyz_rpy(m):
    return {'xyz_m': [float(v) for v in m[:3, 3]],
            'rpy_deg': [float(v) for v in np.degrees(Rotation.from_matrix(m[:3, :3]).as_euler('xyz'))]}


def _scene_points(depth, camera):
    """Image centre and four points at 80 % towards the image corners, at `depth`."""
    if camera and camera.get('k') and camera.get('width') and camera.get('height'):
        k = np.asarray(camera['k'], float).reshape(3, 3)
        w, h = float(camera['width']), float(camera['height'])
        uv = [(k[0, 2], k[1, 2])] + [(k[0, 2] + sx * .4 * w, k[1, 2] + sy * .4 * h)
                                     for sx in (-1, 1) for sy in (-1, 1)]
        return [np.array([(u - k[0, 2]) / k[0, 0] * depth, (v - k[1, 2]) / k[1, 1] * depth, depth, 1.])
                for u, v in uv]
    return [np.array([0., 0., depth, 1.])]


def apply_preview(current, candidate, distance_m=None, camera=None, parent_frame='', child_frame=''):
    """current / candidate: 4x4 parent -> camera (or None when the model has no camera yet)."""
    out = {'parent_frame': parent_frame, 'child_frame': child_frame, 'candidate': _xyz_rpy(candidate),
           'current': None, 'distance_m': float(distance_m) if distance_m else None}
    if current is None:
        return out
    out['current'] = _xyz_rpy(current)
    out['delta_translation_m'] = [float(v) for v in candidate[:3, 3] - current[:3, 3]]
    rot = Rotation.from_matrix(candidate[:3, :3] @ current[:3, :3].T).as_rotvec()
    out['delta_rotation_deg'] = [float(v) for v in np.degrees(rot)]
    out['delta_translation_norm_m'] = float(np.linalg.norm(candidate[:3, 3] - current[:3, 3]))
    out['delta_rotation_norm_deg'] = float(np.degrees(np.linalg.norm(rot)))

    def shift(depth):
        return max(float(np.linalg.norm((candidate @ p - current @ p)[:3])) for p in _scene_points(depth, camera))
    out['scene_shift_m'] = [{'depth_m': d, 'shift_m': shift(d)} for d in SCENE_DEPTHS_M]
    if distance_m:
        out['scene_shift_at_distance_m'] = shift(float(distance_m))
    return out


def board_translation(observation):
    """Board position in the camera from one detector observation (solvePnP), or None."""
    camera = observation.get('camera') or {}
    if not camera.get('k') or len(observation.get('image_points') or []) < 4:
        return None
    k = np.asarray(camera['k'], float).reshape(3, 3)
    d = np.asarray(camera.get('d') or [], float)
    ok, _, tvec = cv2.solvePnP(np.asarray(observation['object_points'], float),
                                   np.asarray(observation['image_points'], float), k, d if d.size else None)
    return tvec.reshape(3) if ok else None


def board_noise(frames, min_frames=8):
    """frames: [(stamp_ns, translation[3], corners)] taken while the robot was still."""
    if len(frames) < min_frames:
        return None
    t = np.array([f[1] for f in frames], float)
    sigma = t.std(axis=0, ddof=1)
    norm = float(np.linalg.norm(sigma))
    corners = int(np.median([f[2] for f in frames]))
    distance = float(np.median(np.linalg.norm(t, axis=1)))
    return {'translation_sigma_m': [float(v) for v in sigma], 'sigma_m': norm, 'corners': corners,
            'distance_m': distance, 'frames': len(frames), 'limit_m': BOARD_NOISE_WARN_M,
            'ok': norm <= BOARD_NOISE_WARN_M}


def fit_residuals(report):
    """Mean / max residual over the views the fit kept: pixel error at the board for the
    pixel fit, solvePnP pose agreement for the pose fit; rotation from the pose agreement."""
    pose = report.get('pose_metrics') or {}
    pixel = report.get('reprojection_metrics')
    positions = (pixel or pose).get('per_view_position_m') or []
    rotations = pose.get('per_view_rotation_deg') or []
    if not positions:
        return None
    return {'mean_translation_m': float(np.mean(positions)), 'max_translation_m': float(np.max(positions)),
            'mean_rotation_deg': float(np.mean(rotations)) if rotations else None,
            'max_rotation_deg': float(np.max(rotations)) if rotations else None,
            'samples_used': len(positions), 'samples_rejected': len(report.get('rejected_views') or []),
            'source': 'reprojection' if pixel else 'pose'}


def thumbnail(png, width=240, quality=70):
    """data: URL of a small JPEG, or None."""
    if not png:
        return None
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    scale = width / float(image.shape[1])
    small = cv2.resize(image, (width, max(1, int(round(image.shape[0] * scale)))), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return 'data:image/jpeg;base64,' + base64.b64encode(data.tobytes()).decode() if ok else None


def median_distance(sample_metrics):
    values = [m.get('marker_distance_m') for m in sample_metrics if isinstance(m, dict)]
    values = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v) and v > 0]
    return float(np.median(values)) if values else None
