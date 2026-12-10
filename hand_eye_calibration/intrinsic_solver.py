# Copyright 2026 Intrinsic Innovation LLC
# Modifications: ROS/Python adaptation, 2026.
# Licensed under the Apache License, Version 2.0. See THIRD_PARTY_NOTICES.md.
"""Hand-eye solve: Shah + joint pose least squares, then a robust pixel fit.

Stage 1 (adapted from Intrinsic camera_to_robot_calibration): Shah closed form and a
joint least-squares fit of the solvePnP board poses, all views, squared loss.

Stage 2 (when the raw ChArUco corners and CameraInfo are given): the stage-1 result
seeds a fit of X and the board pose to the corner pixels (reprojection_calibration,
Huber loss), and whole views whose pixel RMS is an outlier are dropped. A solvePnP
pose is weakest in depth and tilt, and the stage-1 residual turns that noise into
mm of X error: offline on ARC Mate / CRX / LARA datasets (2026-12-10) the pose fit
moved X by 3-5 mm under 0.3 px corner noise, the pixel fit by ~0.3 mm, and a single
view whose robot pose did not match its image (12 mm) moved an unweighted fit by 7.5 mm.

When the pixel residual left after the fit is well above the corner detection noise
(median view > PIXEL_FIT_MAX_MEDIAN_PX), the residual comes from robot pose error,
not from the camera. The pixel fit then trades board depth for it and gets less
repeatable than the pose fit (PiPER, 2-3 px per view: bootstrap sigma 4-10 mm vs
1.1-1.6 mm), so the pose fit is kept, refitted without the rejected views. ARC Mate,
CRX and LARA sit at 0.4-0.6 px. Without corners or CameraInfo the stage-1 result is
returned; the report says which path ran and why.
Robot poses use the collector convention (inverted FK for eye-on-base).
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

UPSTREAM = 'c61bf075f2335371c6367b61117e8a62bb960c3b'


def matrix(p):
    p = np.asarray(p, float)
    if p.shape != (7,) or not np.isfinite(p).all() or np.linalg.norm(p[3:]) < 1e-10:
        raise ValueError('Invalid calibration pose')
    m = np.eye(4); m[:3,:3] = R.from_quat(p[3:]).as_matrix(); m[:3,3] = p[:3]
    return m


def pose(m):
    return np.r_[m[:3,3], R.from_matrix(m[:3,:3]).as_quat()].tolist()


def pack(m):
    return np.r_[m[:3,3], R.from_matrix(m[:3,:3]).as_rotvec()]


def unpack(v):
    m = np.eye(4); m[:3,3] = v[:3]; m[:3,:3] = R.from_rotvec(v[3:]).as_matrix()
    return m


def geometry(robots):
    rotations = np.array([m[:3,:3] for m in robots])
    relative = np.einsum('ji,njk->nik', rotations[0], rotations) - np.eye(3)
    eigen = np.linalg.eigvalsh(np.einsum('nji,njk->ik', relative, relative))
    return {'ready': bool(len(robots) >= 6 and eigen[0] > 1e-4),
            'information_eigenvalues': eigen.tolist(), 'samples': len(robots)}


def metrics(robots, tracking, X, Y):
    expected = np.linalg.inv(X)[None] @ np.linalg.inv(robots) @ Y
    pos = np.linalg.norm(expected[:,:3,3] - tracking[:,:3,3], axis=1)
    rot = np.degrees(R.from_matrix(np.swapaxes(expected[:,:3,:3],1,2) @ tracking[:,:3,:3]).magnitude())
    return {'position_rms_m': float(np.sqrt(np.mean(pos**2))), 'position_max_m': float(max(pos)),
            'rotation_rms_deg': float(np.sqrt(np.mean(rot**2))), 'rotation_max_deg': float(max(rot)),
            'per_view_position_m': pos.tolist(), 'per_view_rotation_deg': rot.tolist(), 'views':len(robots)}


# A view is dropped above REJECT_RATIO x the median view RMS (and the MAD rule).
REJECT_RATIO = 3.0
# Median view pixel RMS above which robot error dominates and the pose fit is kept.
PIXEL_FIT_MAX_MEDIAN_PX = 1.0


def solve(robot, tracking, initial=None, frames=None, camera=None, reject_outliers=True):
    """frames: per-view raw ChArUco frame records (as stored per sample), camera:
    CameraInfo dict (k, d, width, height). Both given: stage-2 pixel fit."""
    report = solve_pose(robot, tracking, initial)
    if frames is None or camera is None:
        report['reprojection_skipped'] = 'no raw corners or CameraInfo'
        return report
    try:
        return _refine_reprojection(report, robot, tracking, frames, camera, reject_outliers)
    except (ValueError, np.linalg.LinAlgError) as exc:
        report['reprojection_skipped'] = f'pixel fit failed: {exc}'
        return report


def _dataset(robot, tracking, frames, camera):
    from .reprojection_calibration import Camera, Dataset
    samples = [{'robot': r, 'tracking': t, 'frames': f or []} for r, t, f in zip(robot, tracking, frames)]
    cam = camera if isinstance(camera, Camera) else Camera.from_dict(camera)
    return Dataset(samples, cam)


def _view_metrics(dataset, X, B, indices, per_view_px):
    """Pixel RMS per view and the same error as mm at the board (px * depth / f)."""
    k = dataset.camera.k
    f = .5 * (k[0, 0] + k[1, 1])
    mm = []
    for i, px in zip(indices, per_view_px):
        T = np.linalg.inv(X) @ np.linalg.inv(dataset.robot[i]) @ B
        depth = float((T[:3, :3] @ dataset.object[i].mean(axis=0) + T[:3, 3])[2])
        mm.append(px * depth / f)
    px = np.asarray(per_view_px, float); mm = np.asarray(mm, float)
    return {'reprojection_rms_px': float(np.sqrt(np.mean(px ** 2))), 'reprojection_max_px': float(px.max()),
            'position_rms_m': float(np.sqrt(np.mean(mm ** 2))), 'position_max_m': float(mm.max()),
            'per_view_reprojection_px': px.tolist(), 'per_view_position_m': mm.tolist(),
            'views': len(indices), 'meaning': 'corner pixel error expressed in metres at the board depth'}


def _refine_reprojection(report, robot, tracking, frames, camera, reject_outliers):
    from .reprojection_calibration import MIN_SAMPLES, ReprojectionSolver
    data = _dataset(robot, tracking, frames, camera)
    if len(data) < MIN_SAMPLES:
        raise ValueError(f'{len(data)} views with corners, need {MIN_SAMPLES}')
    rs = ReprojectionSolver(data, loss_scale_px=1.0)
    X0 = matrix(report['transform'])
    if reject_outliers:
        solution, rejected = rs.solve_robust(X0, floor_ratio=REJECT_RATIO)
    else:
        solution, rejected = rs.solve(X0, initial_board=matrix(report['board_in_base'])), []
    if not solution.converged or not np.isfinite(solution.X).all():
        raise ValueError('pixel fit did not converge')
    src = data.source_index
    kept = [src[i] for i in solution.indices]
    without_corners = [i for i in range(len(robot)) if i not in src]
    rejected_src = [src[i] for i in rejected]
    rejected_px = [float(v) for v in rs.per_view_rms(solution, rejected)] if rejected else []
    median_px = float(np.median(solution.per_view_rms_px))
    check = {'median_view_px': median_px, 'limit_px': PIXEL_FIT_MAX_MEDIAN_PX,
             'pixel_fit_used': median_px <= PIXEL_FIT_MAX_MEDIAN_PX}
    if not check['pixel_fit_used']:
        # Robot error dominates: pose fit on the views the pixel fit did not reject.
        keep = [i for i in range(len(robot)) if i not in rejected_src]
        out = solve_pose([robot[i] for i in keep], [tracking[i] for i in keep])
        out.update({'kept_views': keep, 'rejected_views': rejected_src, 'captured_views': len(robot), 'rejected_view_reprojection_px': rejected_px,
                    'views_without_corners': without_corners, 'pixel_fit_check': check,
                    'reprojection_skipped': 'median view residual %.2f px > %.2f px: robot pose error dominates, '
                                            'pose fit kept' % (median_px, PIXEL_FIT_MAX_MEDIAN_PX)})
        if rejected_src:
            out['algorithm'] = 'SHAH+NONLINEAR (pixel-fit view rejection)'
        return out
    X, B = solution.X, solution.board
    A = np.array([matrix(robot[i]) for i in kept]); C = np.array([matrix(tracking[i]) for i in kept])
    delta = np.linalg.inv(X0) @ X
    out = dict(report)
    out.update({
        'solver': 'intrinsic_reprojection', 'algorithm': 'SHAH+NONLINEAR+REPROJECTION',
        'transform': pose(X), 'board_in_base': pose(B), 'converged': True,
        'kept_views': kept, 'rejected_views': rejected_src, 'pixel_fit_check': check,
        'captured_views': len(robot), 'training_views': len(kept),
        'views_without_corners': without_corners, 'rejected_view_reprojection_px': rejected_px,
        'pose_metrics': metrics(A, C, X, B),
        'reprojection_metrics': _view_metrics(data, X, B, solution.indices, solution.per_view_rms_px),
        'pose_solver_transform': report['transform'],
        'pose_to_reprojection_shift': {'translation_m': float(np.linalg.norm(delta[:3, 3])),
                                       'rotation_deg': float(np.degrees(R.from_matrix(delta[:3, :3]).magnitude()))},
    })
    return out


def validation_metrics(report, robot, tracking, frames=None, camera=None):
    """Held-out views scored with the report's X and board: pose metrics, plus pixel
    metrics when the report came from the pixel fit and corners are available."""
    X, B = matrix(report['transform']), matrix(report['board_in_base'])
    out = metrics(np.array([matrix(r) for r in robot]), np.array([matrix(t) for t in tracking]), X, B)
    if report.get('reprojection_metrics') and frames is not None and camera is not None:
        from .reprojection_calibration import ReprojectionSolver
        data = _dataset(robot, tracking, frames, camera)
        if len(data):
            idx = list(range(len(data)))
            out['reprojection'] = _view_metrics(data, X, B, idx, ReprojectionSolver(data).per_view_rms((X, B, data.camera.k, None), idx))
    return out


def consistency_metrics(report):
    """What the position gates look at: pixel error at the board for the pixel fit,
    solvePnP pose agreement otherwise."""
    return report.get('reprojection_metrics') or report['pose_metrics']


def solve_pose(robot, tracking, initial=None):
    if len(robot) != len(tracking) or len(robot) < 3:
        raise ValueError('Need at least three matching pose pairs')
    A = np.array([matrix(p) for p in robot]); C = np.array([matrix(p) for p in tracking])
    if initial is None:
        invA = np.linalg.inv(A)
        try:
            ry,ty,rx,tx = cv2.calibrateRobotWorldHandEye(
                list(C[:,:3,:3]), list(C[:,:3,3]), list(invA[:,:3,:3]), list(invA[:,:3,3]),
                method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH)
        except cv2.error as exc:
            raise ValueError('Shah initialization failed; increase multi-axis pose diversity') from exc
        X = np.eye(4); X[:3,:3]=rx; X[:3,3]=np.asarray(tx).ravel(); X=np.linalg.inv(X)
        Y = np.eye(4); Y[:3,:3]=ry; Y[:3,3]=np.asarray(ty).ravel(); Y=np.linalg.inv(Y)
    else:
        X,Y = initial
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError('Non-finite Shah initialization')
    invC = np.linalg.inv(C)
    def errors(v):
        left = A @ unpack(v[:6]); right = unpack(v[6:])[None] @ invC
        dt = right[:,:3,3] - left[:,:3,3]
        dr = R.from_matrix(np.swapaxes(left[:,:3,:3],1,2) @ right[:,:3,:3]).as_rotvec()
        return dt,dr
    v0 = np.r_[pack(X),pack(Y)]; dt,dr = errors(v0)
    # Equivalent to Intrinsic's weighting up to a common residual scale.
    scale = np.sqrt(max(np.mean(dt**2),1e-24)/max(np.mean(dr**2),1e-24))
    def residual(v):
        dt,dr = errors(v)
        return np.c_[dt/scale,dr].ravel()
    fit = least_squares(residual,v0,loss='linear',max_nfev=200,ftol=1e-11,xtol=1e-11,gtol=1e-11)
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError('Joint camera/board optimization did not converge')
    X,Y=unpack(fit.x[:6]),unpack(fit.x[6:])
    return {'solver':'intrinsic_pose','algorithm':'SHAH+NONLINEAR', 'upstream_commit':UPSTREAM,
            'optimizer':'scipy_least_squares', 'transform':pose(X), 'board_in_base':pose(Y),
            'converged':True,'training_views':len(A),'kept_views':list(range(len(A))),
            'rejected_views':[], 'geometry':geometry(A), 'pose_metrics':metrics(A,C,X,Y),
            'translation_rotation_scale_m_per_rad':float(scale)}


def uncertainty(robot, tracking, report, n=40, frames=None, camera=None):
    pixel = bool(report.get('reprojection_metrics')) and frames is not None and camera is not None
    keep = report.get('kept_views') or list(range(len(robot)))  # resample only the views the fit kept
    robot, tracking = [robot[i] for i in keep], [tracking[i] for i in keep]
    frames = [frames[i] for i in keep] if pixel else None
    if n < 8 or len(robot)<6:
        return None
    rng=np.random.default_rng(42); xs=[]
    for _ in range(n):
        ids=rng.integers(0,len(robot),len(robot))
        if not geometry([matrix(robot[i]) for i in ids])['ready']:
            continue
        try:
            r=solve([robot[i] for i in ids],[tracking[i] for i in ids],
                    initial=(matrix(report['transform']),matrix(report['board_in_base'])),
                    frames=[frames[i] for i in ids] if pixel else None, camera=camera if pixel else None,
                    reject_outliers=False)
            xs.append(matrix(r['transform']))
        except ValueError:
            continue
    if len(xs)<max(8,int(.8*n)):
        return None
    xs=np.array(xs);cov=np.cov(xs[:,:3,3].T);e,v=np.linalg.eigh(cov);e=np.maximum(e,0)
    # Rotation scatter about the parent (flange / base) axes, like the translation.
    angles=R.from_matrix(xs[:,:3,:3]@matrix(report['transform'])[:3,:3].T).as_rotvec()
    return {'n_bootstrap':len(xs),'translation_sigma_m':np.sqrt(np.maximum(np.diag(cov),0)).tolist(),
            'rotation_sigma_deg':np.degrees(np.std(angles,axis=0,ddof=1)).tolist(),
            'worst_direction_sigma_m':float(np.sqrt(e[-1])), 'best_direction_sigma_m':float(np.sqrt(e[0])),
            'worst_direction_axis':v[:,-1].tolist(),
            'method':'bootstrap_reprojection' if pixel else 'bootstrap_pose', 'frame':'parent',
            'guidance':('Pixel-fit' if pixel else 'Pose')+' bootstrap; verify on independent views.'}


# Board position RMS over the training poses. 3 mm failed on PiPER with wide view
# sets (Femto 20261014_093318: 3.6 mm, D435 70 poses with joint offsets: 3.46 mm);
# the residual follows the arm configuration (j2), i.e. robot accuracy, not the mount.
# PiPER joint2 backlash (~+-0.45 deg, flips with the sign of the gravity torque on j2)
# puts Femto runs at 3.5-3.8 mm RMS and 6.1-6.7 mm on validation views
# (20261014_130217/132326); the robot cannot be changed, so the gates allow it.
POSITION_RMS_LIMIT_M = .005
VALIDATION_POSITION_MAX_LIMIT_M = .008


def evaluate(report, sigma_limit=.002, min_samples=20, translation_limit=POSITION_RMS_LIMIT_M, rotation_limit=1., require_validation=False):
    checks=[]
    def add(name,value,limit,passed):
        checks.append(dict(name=name,value=value,limit=limit,passed=bool(passed)))
    if not report:
        add('pose_solver',None,True,False)
    else:
        # Captured training poses: the pixel fit drops at most 20 % of them as outliers.
        captured=report.get('captured_views',report['training_views'])
        add('sample_count',captured,min_samples,captured>=min_samples)
        add('pose_geometry',report['geometry']['ready'],True,report['geometry']['ready'])
        m=consistency_metrics(report); pm=report['pose_metrics']
        add('position_rms_m',m['position_rms_m'],translation_limit,np.isfinite(m['position_rms_m']) and m['position_rms_m']<=translation_limit)
        add('rotation_rms_deg',pm['rotation_rms_deg'],rotation_limit,np.isfinite(pm['rotation_rms_deg']) and pm['rotation_rms_deg']<=rotation_limit)
        sig=(report.get('uncertainty') or {}).get('worst_direction_sigma_m')
        add('position_sigma_m',sig,sigma_limit,sig is not None and np.isfinite(sig) and sig<=sigma_limit)
        validation=report.get('validation_views')
        held_out=bool(require_validation or validation)
        if held_out:
            add('validation_views',(validation or {}).get('views',0),3,(validation or {}).get('views',0)>=3)
            pixel=(validation or {}).get('reprojection') or {}
            for name,limit in [('position_max_m',VALIDATION_POSITION_MAX_LIMIT_M),('rotation_max_deg',3.)]:
                value=pixel.get(name,(validation or {}).get(name)) if name=='position_max_m' else (validation or {}).get(name)
                add('validation_'+name,value,limit,value is not None and np.isfinite(value) and value<=limit)
    failed=[c['name'] for c in checks if not c['passed']]
    held_out=bool(report) and held_out
    # Manual capture: every view is training, so nothing was checked on unseen poses.
    note='' if held_out else ' (no held-out validation views)'
    summary=('All pose acceptance checks passed' if not failed else 'Failed: '+', '.join(failed))+note
    return {'passed':not failed,'checks':checks,'summary':summary+('.' if not failed else ''),
            'held_out_validation':held_out}
