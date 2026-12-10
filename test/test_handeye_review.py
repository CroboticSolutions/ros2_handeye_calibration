"""handeye_review: Apply preview, board noise, fit residuals, thumbnails."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from hand_eye_calibration import handeye_review as review

CAMERA = {'k': [600., 0., 640., 0., 600., 360., 0., 0., 1.], 'd': [0.] * 5, 'width': 1280, 'height': 720}


def pose(xyz, rotvec_deg=(0, 0, 0)):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_rotvec(np.radians(rotvec_deg)).as_matrix()
    m[:3, 3] = xyz
    return m


def test_apply_preview_reports_per_axis_change_and_scene_shift():
    current = pose([.10, -.07, .03])
    candidate = pose([.103, -.074, .031], [.3, 0, 0])
    p = review.apply_preview(current, candidate, .75, CAMERA, 'flange', 'optical')
    np.testing.assert_allclose(p['delta_translation_m'], [.003, -.004, .001], atol=1e-12)
    np.testing.assert_allclose(p['delta_rotation_deg'], [.3, 0, 0], atol=1e-9)
    assert abs(p['delta_translation_norm_m'] - np.linalg.norm([.003, .004, .001])) < 1e-12
    # 0.3 deg about x at 0.75 m moves the image centre ~3.9 mm in y, on top of the translation.
    assert .004 < p['scene_shift_at_distance_m'] < .01
    shifts = [s['shift_m'] for s in p['scene_shift_m']]
    assert shifts == sorted(shifts)  # a rotation matters more the farther the point
    assert p['current']['xyz_m'] == [.10, -.07, .03] and p['parent_frame'] == 'flange'


def test_apply_preview_without_a_camera_in_the_model_shows_only_the_candidate():
    p = review.apply_preview(None, pose([.1, 0, 0]), None, None)
    assert p['current'] is None and 'delta_translation_m' not in p
    assert p['candidate']['xyz_m'] == [.1, 0., 0.]


def test_board_noise_flags_a_scattered_board_and_passes_a_steady_one():
    rng = np.random.default_rng(0)
    steady = [(i, np.array([0, 0, .42]) + rng.normal(0, .0001, 3), 35) for i in range(15)]
    noisy = [(i, np.array([0, 0, .75]) + rng.normal(0, .0008, 3), 15) for i in range(15)]
    a, b = review.board_noise(steady), review.board_noise(noisy)
    assert a['ok'] and a['corners'] == 35 and abs(a['distance_m'] - .42) < .01
    assert not b['ok'] and b['sigma_m'] > review.BOARD_NOISE_WARN_M and b['corners'] == 15
    assert review.board_noise(steady[:5]) is None


def test_board_translation_matches_the_true_board_position():
    obj = np.array([[x * .05, y * .05, 0] for y in range(4) for x in range(6)], float)
    k = np.array(CAMERA['k']).reshape(3, 3)
    tvec = np.array([-.1, -.05, .6])
    img, _ = cv2.projectPoints(obj, np.zeros(3), tvec, k, None)
    t = review.board_translation({'camera': CAMERA, 'object_points': obj.tolist(),
                                  'image_points': img.reshape(-1, 2).tolist(), 'ids': list(range(len(obj)))})
    np.testing.assert_allclose(t, tvec, atol=1e-6)


def test_fit_residuals_use_the_kept_views_of_the_pixel_fit():
    report = {'pose_metrics': {'per_view_position_m': [.01, .02], 'per_view_rotation_deg': [.2, .4]},
              'reprojection_metrics': {'per_view_position_m': [.001, .003]}, 'rejected_views': [5]}
    r = review.fit_residuals(report)
    assert r['source'] == 'reprojection' and r['max_translation_m'] == .003 and r['samples_rejected'] == 1
    assert abs(r['mean_rotation_deg'] - .3) < 1e-12
    del report['reprojection_metrics']
    assert review.fit_residuals(report)['max_translation_m'] == .02


def test_thumbnail_is_a_small_jpeg_data_url():
    _, png = cv2.imencode('.png', np.full((720, 1280, 3), 128, np.uint8))
    url = review.thumbnail(png.tobytes())
    assert url.startswith('data:image/jpeg;base64,') and len(url) < 20000
    assert review.thumbnail(None) is None and review.thumbnail(b'not an image') is None
