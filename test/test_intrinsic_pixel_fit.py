"""Stage 2 of intrinsic_solver: robust corner-pixel fit, outlier views, robot-error fallback."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from hand_eye_calibration import intrinsic_solver as solver
from test_reprojection_calibration import K, X_TRUE, make_samples

CAMERA = {'k': K, 'd': [0.] * 5, 'width': 1280, 'height': 720, 'distortion_model': 'plumb_bob'}


def args(samples):
    return [s['robot'] for s in samples], [s['tracking'] for s in samples]


def pnp_tracking(samples):
    """Board pose from solvePnP on the noisy corners of the first frame, as the detector does."""
    for s in samples:
        f = s['frames'][0]
        ok, rvec, tvec = cv2.solvePnP(np.array(f['object_points']), np.array(f['image_points']),
                                      np.array(K).reshape(3, 3), np.zeros(5))
        assert ok
        s['tracking'] = list(tvec.ravel()) + list(Rotation.from_rotvec(rvec.ravel()).as_quat())
    return samples


def x_error(report):
    d = np.linalg.inv(X_TRUE) @ solver.matrix(report['transform'])
    return np.linalg.norm(d[:3, 3]), np.degrees(Rotation.from_matrix(d[:3, :3]).magnitude())


def corrupt_robot(sample, metres=.012):
    """Robot pose recorded at the wrong moment: the image no longer matches it."""
    p = list(sample['robot'])
    p[0] += metres
    sample['robot'] = p


def test_pixel_fit_is_used_and_beats_the_pose_fit_under_corner_noise():
    samples = pnp_tracking(make_samples(n=20, noise_px=.3, seed=3, frames=1))
    robot, tracking = args(samples)
    pose = solver.solve(robot, tracking)
    pixel = solver.solve(robot, tracking, frames=[s['frames'] for s in samples], camera=CAMERA)
    assert pose['solver'] == 'intrinsic_pose' and pose['reprojection_skipped']
    assert pixel['solver'] == 'intrinsic_reprojection' and pixel['pixel_fit_check']['pixel_fit_used']
    assert pixel['rejected_views'] == [] and pixel['kept_views'] == list(range(20))
    assert x_error(pixel)[0] < x_error(pose)[0]
    assert x_error(pixel)[0] < 1e-3
    m = pixel['reprojection_metrics']
    assert m['reprojection_rms_px'] < .5 and m['position_rms_m'] < 5e-4
    assert solver.consistency_metrics(pixel) is m
    checks = {c['name']: c for c in solver.evaluate(pixel, min_samples=20)['checks']}
    assert checks['position_rms_m']['passed'] and checks['position_rms_m']['value'] == m['position_rms_m']


def test_a_view_whose_robot_pose_does_not_match_its_image_is_rejected():
    samples = make_samples(n=20, noise_px=.3, seed=4)
    corrupt_robot(samples[7])
    robot, tracking = args(samples)
    report = solver.solve(robot, tracking, frames=[s['frames'] for s in samples], camera=CAMERA)
    assert report['solver'] == 'intrinsic_reprojection'
    assert report['rejected_views'] == [7] and 7 not in report['kept_views']
    assert report['rejected_view_reprojection_px'][0] > 5
    assert report['captured_views'] == 20 and report['training_views'] == 19
    assert x_error(report)[0] < 1e-3
    # Rejection does not shrink the captured count the sample gate looks at.
    assert solver.evaluate(report, min_samples=20)['checks'][0]['passed']


def test_robot_error_above_detection_noise_keeps_the_pose_fit_without_rejected_views():
    samples = make_samples(n=20, noise_px=.3, robot_noise_m=.003, seed=5)
    corrupt_robot(samples[2], .05)
    robot, tracking = args(samples)
    report = solver.solve(robot, tracking, frames=[s['frames'] for s in samples], camera=CAMERA)
    check = report['pixel_fit_check']
    assert not check['pixel_fit_used'] and check['median_view_px'] > solver.PIXEL_FIT_MAX_MEDIAN_PX
    assert report['solver'] == 'intrinsic_pose' and 'robot pose error' in report['reprojection_skipped']
    assert 2 in report['rejected_views'] and 2 not in report['kept_views']
    assert report['pose_metrics']['views'] == len(report['kept_views'])
    assert 'reprojection_metrics' not in report


def test_bootstrap_and_validation_follow_the_kept_views_and_the_pixel_fit():
    samples = make_samples(n=23, noise_px=.3, seed=6)
    corrupt_robot(samples[4])
    train, held = samples[:20], samples[20:]
    robot, tracking = args(train)
    frames = [s['frames'] for s in train]
    report = solver.solve(robot, tracking, frames=frames, camera=CAMERA)
    sigma = solver.uncertainty(robot, tracking, report, 10, frames=frames, camera=CAMERA)
    assert sigma['method'] == 'bootstrap_reprojection' and sigma['worst_direction_sigma_m'] < 1e-3
    vr, vt = args(held)
    report['validation_views'] = solver.validation_metrics(report, vr, vt, [s['frames'] for s in held], CAMERA)
    assert report['validation_views']['reprojection']['position_max_m'] < 1e-3
    assert report['validation_views']['views'] == 3
    report['uncertainty'] = sigma
    assert solver.evaluate(report, min_samples=20, require_validation=True)['passed']


def test_views_without_corners_are_reported_and_too_few_fall_back_to_the_pose_fit():
    samples = make_samples(n=12, noise_px=.3, seed=7)
    robot, tracking = args(samples)
    frames = [s['frames'] for s in samples]
    frames[3] = []
    report = solver.solve(robot, tracking, frames=frames, camera=CAMERA)
    assert report['solver'] == 'intrinsic_reprojection' and report['views_without_corners'] == [3]
    assert 3 not in report['kept_views']
    report = solver.solve(robot, tracking, frames=[[]] * 12, camera=CAMERA)
    assert report['solver'] == 'intrinsic_pose' and 'pixel fit failed' in report['reprojection_skipped']
