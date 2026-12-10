"""Store hand-eye and welding-TCP results for a FANUC CRX (crx10ia_l / crx10ia) or the
UR10 welding cell (ur10, ur_weld_bringup: same `flange` convention, Femto and torch).
Camera mounts also for every other robot of robot_mounts.DEFAULTS_PACKAGE (ARC Mate
100iC, LARA 8): a camera is accepted when the robot's package has its
<camera>_handeye_default.yaml, whose parent_link / child_link are the mount's links.

Same scheme as welding_gun_apply_cli (PiPER): nothing is baked into a xacro. Each
Apply writes an immutable version in the robot's calibration store
(~/.ros/calibration/<robot>/<mount>/, calibration_store.py) and repoints
current.yaml; crx_description's crx_calibration_args.xacro (real robot,
fanuc_control) and seam_ros2_pkg's crx10ia_gz.urdf.xacro (Gazebo) load that file.

Both URDFs share the `flange` link (identical FK; link_6 vs J6_link differ by
160 mm), so calibrations are always relative to flange.

camera  femto_bolt:     flange -> camera_base_link (mount femto_bolt_handeye)
        realsense_d435: flange -> camera_bottom_screw_frame (mount realsense_d435_handeye)
        origin = T_cal * inv(camera root -> optical). Real Femto: that inner chain
        from the running driver's TF (publish_tf:=true); everything else (sim, and the
        D435, whose driver runs with publish_tf:=false) from the nominal xacro chain.
        --target real | nominal | both; the other origin is carried over.
tcp     flange -> TCP link (mount welding_tcp; UR10 --tool a360_22_400: welding_tcp_a360_22_400).
        real: crx_description `tcp`
        (fanuc_control MoveIt tip), sim: seam_ros2_pkg `welding_tcp`. Each target
        keeps its own axis convention (`wire_axis_tcp`): the new orientation is the
        smallest rotation of the active one that puts that axis on the calibrated
        tool +Z (wire). No limit on how far it may move (first calibration of an
        unknown tool). `tcp-offset --along-wire-mm` stores a manual shift.
        --torch '{"stickout": .., "nozzle_length": .., "nozzle_radius": .., "neck_radius": ..}'
        (metres) stores the torch dimensions with the version (crx_description's
        crx_torch_collision.xacro builds the torch collision from them); without it
        the active version's `torch` block is carried over.

Both refuse a YAML whose acceptance check failed unless --force. The caller pushes
the new robot_description and restarts MoveIt (GUI Apply does both).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import warnings

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from hand_eye_calibration import calibration_store, robot_mounts, tcp_compose
from hand_eye_calibration.welding_gun_apply_cli import (
    _delta,
    _fmt,
    _metrics,
    _origin,
    _origin_matrix,
    chain_from_urdf,
    load_calibration,
)

# Robots and the package whose config/calibration/*_default.yaml seeds each store:
# robot_mounts.DEFAULTS_PACKAGE (shared with the launch files and the GUI).
ROBOTS = tuple(robot_mounts.DEFAULTS_PACKAGE)
# TCP mounts live on `flange` (CRX, UR10). A camera mount's parent link (the robot's flange
# link, e.g. lara8_flange) and its root link come from the robot's
# <camera>_handeye_default.yaml: camera_links().
EFFECTOR = 'flange'
# Cameras whose real inner chain (root -> optical) comes from the running driver's TF.
LIVE_INNER_CHAIN = ('femto_bolt', 'gemini_336l')
# Gazebo keeps the old FANUC sim optical frame name as an identity alias.
OPTICAL_ALIASES = {'oak_rgb_camera_optical_frame': 'camera_color_optical_frame'}
TCP_TARGETS = ('real', 'sim')
# Alternative UR10 torches (ur_weld_bringup ur_weld_calibration.TORCHES): own TCP mount
# welding_tcp_<tool> and default welding_tcp_<tool>_default.yaml. None = welding_tcp.
TOOLS = {'ur10': ('a360_22_400',)}


def _package_share(package):
    """Installed share directory of ``package``. No source-tree fallback: a store seeded
    from src/ while the launch files read install/ would bake a different model."""
    try:
        from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
    except ImportError as exc:
        raise SystemExit('ament_index_python is unavailable: source the ROS overlay '
                         '(/root/arms_ws/install/setup.bash) before applying.') from exc
    try:
        return get_package_share_directory(package)
    except PackageNotFoundError as exc:
        raise SystemExit(f'Package {package!r} is not installed in the sourced overlay '
                         '(build it, then source /root/arms_ws/install/setup.bash).') from exc


def robot_share(robot='crx10ia_l'):
    _check_robot(robot)
    return _package_share(robot_mounts.DEFAULTS_PACKAGE[robot])


def camera_default(camera, robot='crx10ia_l'):
    return f'{robot_share(robot)}/config/calibration/{camera}_handeye_default.yaml'


def camera_mount(camera):
    return robot_mounts.camera_mount(camera)


def robot_cameras(robot):
    """Wrist cameras with a default mount on this robot."""
    robot_share(robot)  # SystemExit with the build/source hint when the package is missing
    return tuple(robot_mounts.camera_mounts(robot_mounts.DEFAULTS_PACKAGE[robot]))


def camera_links(robot, camera):
    """(parent_link, root link) of the camera mount on this robot, from its default YAML."""
    cameras = robot_cameras(robot)
    if camera not in cameras:
        raise SystemExit(f'Unsupported wrist camera {camera!r} on {robot}; expected one of {cameras} '
                         f'(a {camera}_handeye_default.yaml in {robot_mounts.DEFAULTS_PACKAGE[robot]}).')
    try:
        return robot_mounts.camera_links(robot_mounts.DEFAULTS_PACKAGE[robot], camera)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def tcp_mount(robot='crx10ia_l', tool=None):
    if tool is None:
        return calibration_store.CRX_WELDING_TCP
    if tool not in TOOLS.get(robot, ()):
        raise SystemExit(f'Unknown tool {tool!r} for {robot}; expected one of {TOOLS.get(robot, ())}.')
    return f'{calibration_store.CRX_WELDING_TCP}_{tool}'


def tcp_default(robot='crx10ia_l', tool=None):
    return f'{robot_share(robot)}/config/calibration/{tcp_mount(robot, tool)}_default.yaml'


def _check_robot(robot):
    if robot not in ROBOTS:
        raise SystemExit(f'Unknown robot {robot!r}; expected one of {ROBOTS}.')


def nominal_inner_chain(camera, optical_frame, root):
    """camera root -> optical from the shared wrist_camera macro (nominal extrinsics)."""
    with tempfile.TemporaryDirectory() as tmp:
        cal = os.path.join(tmp, 'zero.yaml')
        with open(cal, 'w') as f:
            yaml.safe_dump({'real': {'xyz': '0 0 0', 'rpy': '0 0 0'},
                            'nominal': {'xyz': '0 0 0', 'rpy': '0 0 0'}}, f)
        wrapper = os.path.join(tmp, 'w.xacro')
        with open(wrapper, 'w') as f:
            f.write('<?xml version="1.0"?><robot xmlns:xacro="http://ros.org/wiki/xacro" name="w">'
                    '<link name="p"/><xacro:include filename="$(find hand_eye_calibration)/urdf/'
                    'wrist_camera.xacro"/>'
                    f'<xacro:wrist_camera camera="{camera}" parent_link="p" '
                    f'calibration_file="{cal}" nominal="true"/></robot>')
        urdf = subprocess.run(['xacro', wrapper], check=True, capture_output=True, text=True,
                              timeout=30).stdout
    return chain_from_urdf(urdf, optical_frame, root)


def live_inner_chain(root, optical_frame, timeout_s=5.0):
    """camera root -> optical as the running system publishes it (Femto driver TF)."""
    import time

    import rclpy
    from rclpy.duration import Duration
    from tf2_ros import Buffer, TransformListener
    rclpy.init()
    node = rclpy.create_node('crx_apply_tf')
    buffer = Buffer()
    TransformListener(buffer, node)
    try:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
            try:
                t = buffer.lookup_transform(root, optical_frame, rclpy.time.Time(), Duration(seconds=0.1))
            except Exception:  # noqa: BLE001 - keep waiting for TF
                continue
            q, p = t.transform.rotation, t.transform.translation
            m = np.eye(4)
            m[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            m[:3, 3] = [p.x, p.y, p.z]
            return m
        raise SystemExit(f'TF {root} -> {optical_frame} not available; is the camera driver running?')
    finally:
        node.destroy_node()
        rclpy.shutdown()


def _camera_base(robot, camera):
    mount = camera_mount(camera)
    calibration_store.ensure_seeded(mount, camera_default(camera, robot), robot)
    base = calibration_store.active(mount, camera_default(camera, robot), robot)
    if base is None:
        raise SystemExit(f'No active {camera} calibration and no default at {camera_default(camera, robot)}.')
    return base


def apply_camera(robot, camera, calibration_yaml, target='real', inner_real=None, force=False,
                 label=None, activate=True):
    """Write (and by default activate) a camera mount version. Returns (calibration_id, record)."""
    _check_robot(robot)
    effector, root = camera_links(robot, camera)
    if target in ('nominal', 'both') and camera == 'gemini_336l':
        raise SystemExit('gemini_336l: only --target real (no nominal chain applied for it).')
    data, T = load_calibration(calibration_yaml, force)
    if data.get('robot_effector_frame') != effector or data.get('calibration_type') != 'eye-in-hand':
        raise SystemExit(f'Expected an eye-in-hand calibration relative to {effector!r} (the {robot} '
                         f'camera mount lives on it), got {data.get("robot_effector_frame")!r}.')
    optical = OPTICAL_ALIASES.get(data['tracking_base_frame'], data['tracking_base_frame'])
    inner = {}
    if target in ('real', 'both'):
        if inner_real is not None:
            inner['real'] = inner_real
        elif camera in LIVE_INNER_CHAIN:
            inner['real'] = live_inner_chain(root, optical)
        else:
            inner['real'] = nominal_inner_chain(camera, optical, root)
    if target in ('nominal', 'both'):
        inner['nominal'] = nominal_inner_chain(camera, optical, root)
    base = _camera_base(robot, camera)
    record = {
        'label': label,
        'kind': 'camera_mount',
        'camera': camera,
        'parent_link': effector,
        'child_link': root,
        'real': dict(base['real']),
        'nominal': dict(base['nominal']),
        'updated': [],
        'delta_from_previous': {},
    }
    for name, chain in inner.items():
        record[name] = _origin(T @ np.linalg.inv(chain))
        record['updated'].append(name)
        mm, deg = _delta(base[name], record[name])
        record['delta_from_previous'][name] = {'translation_mm': round(mm, 3), 'rotation_deg': round(deg, 4)}
        record[f'inner_chain_{name}'] = {'xyz': _fmt(chain[:3, 3]),
                                         'quat_xyzw': _fmt(Rotation.from_matrix(chain[:3, :3]).as_quat())}
    record['source'] = {
        'calibration_yaml': os.path.realpath(os.path.expanduser(calibration_yaml)),
        'sha256': calibration_store.sha256(calibration_yaml),
        'timestamp': data.get('timestamp'),
        'calibration_type': data.get('calibration_type'),
        'robot_effector_frame': data.get('robot_effector_frame'),
        'tracking_base_frame': data.get('tracking_base_frame'),
        'dataset_path': data.get('dataset_path'),
        'transform': data.get('transform'),
    }
    record['metrics'] = _metrics(data)
    mount = camera_mount(camera)
    calibration_id, _path, record = calibration_store.save_version(mount, record, robot=robot)
    if activate:
        calibration_store.activate(mount, calibration_id, robot)
    return calibration_id, record


def _tcp_base(robot, tool=None):
    mount = tcp_mount(robot, tool)
    if not os.path.isfile(tcp_default(robot, tool)):
        raise SystemExit(f'{robot} has no store TCP ({tcp_default(robot, tool)} does not exist): '
                         'its URDF takes the TCP from launch arguments, a store version would '
                         'change nothing.')
    calibration_store.ensure_seeded(mount, tcp_default(robot, tool), robot)
    base = calibration_store.active(mount, tcp_default(robot, tool), robot)
    if base is None:
        raise SystemExit(f'No active TCP calibration and no default at {tcp_default(robot, tool)}.')
    return base


def tcp_rotation(current_rpy, wire_axis_tcp, tool_z):
    """Smallest rotation of the current TCP orientation that puts its wire axis on tool_z."""
    current = Rotation.from_euler('xyz', current_rpy)
    wire = current.apply(np.asarray(wire_axis_tcp, float) / np.linalg.norm(wire_axis_tcp))
    target = np.asarray(tool_z, float) / np.linalg.norm(tool_z)
    axis = np.cross(wire, target)
    angle = np.arctan2(np.linalg.norm(axis), np.dot(wire, target))
    if np.linalg.norm(axis) < 1e-12:
        if angle < 1e-6:
            return current
        # Antiparallel: any axis perpendicular to the wire.
        axis = np.cross(wire, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(wire, [0.0, 1.0, 0.0])
    align = Rotation.from_rotvec(axis / np.linalg.norm(axis) * angle)
    return align * current


def _rpy(rotation):
    """URDF rpy; the real CRX tcp default (pitch 90 deg) is exactly at gimbal lock,
    where scipy warns but still returns an equivalent rotation."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return rotation.as_euler('xyz')


# Tool axis out of the crx_description `flange` (J6 axis).
FLANGE_AXIS = (1.0, 0.0, 0.0)
TORCH_KEYS = ('stickout', 'nozzle_length', 'nozzle_radius', 'neck_radius')


def parse_torch(value):
    """Torch dimensions (metres) from a JSON object or dict; only TORCH_KEYS, each > 0 and < 1 m."""
    data = json.loads(value) if isinstance(value, str) else dict(value)
    unknown = sorted(set(data) - set(TORCH_KEYS))
    if unknown:
        raise SystemExit(f'Unknown torch keys {unknown}; expected {list(TORCH_KEYS)}.')
    torch = {}
    for key, v in data.items():
        v = float(v)
        if not 0.0 < v < 1.0:
            raise SystemExit(f'torch {key} = {v} m is outside (0, 1) m.')
        torch[key] = round(v, 6)
    return torch


def _tcp_version(robot, base, target, origin, label, extra, tool=None):
    record = {
        'label': label,
        'kind': 'tool_tcp',
        'parent_link': EFFECTOR,
        'child_link': base.get('child_link', 'tcp'),
        'real': dict(base['real']),
        'sim': dict(base['sim']),
        'updated': [target],
    }
    if base.get('torch'):
        record['torch'] = dict(base['torch'])
    record[target] = {**base[target], **origin}
    a, b = _origin_matrix(base[target]), _origin_matrix(record[target])
    w = np.asarray(base[target]['wire_axis_tcp'], float)
    cos = np.clip(np.dot(a[:3, :3] @ w, b[:3, :3] @ w) / np.dot(w, w), -1.0, 1.0)
    record['delta_from_previous'] = {target: {
        'translation_mm': round(float(np.linalg.norm(b[:3, 3] - a[:3, 3]) * 1000.0), 3),
        'wire_axis_deg': round(float(np.degrees(np.arccos(cos))), 4)}}
    record.update(extra)
    return calibration_store.save_version(tcp_mount(robot, tool), record, robot=robot)


def apply_tcp(robot, calibration_yaml, target='real', force=False, label=None, activate=True,
              torch=None, tool=None, position=None, orientation=None, position_mm=None):
    """New TCP store version whose position and orientation each come from the saved
    YAML (pivot/touch-off, flange -> tool, +Z = wire), the active version, a manual
    entry (position, mm in `flange`) or the tool model default (orientation); see
    tcp_compose. Unset sources: what the YAML measured, the active TCP for the rest."""
    _check_robot(robot)
    position, orientation = tcp_compose.resolve_sources(
        position, orientation, position_mm, tcp_compose.peek_components(calibration_yaml))
    base = _tcp_base(robot, tool)
    current = base[target]
    data = T = None
    parent = None
    if tcp_compose.needs_yaml(position, orientation):
        tcp_compose.require_yaml(calibration_yaml, position, orientation)
        data, T = load_calibration(calibration_yaml, force)
        tcp_compose.resolve_sources(position, orientation, position_mm,
                                    tcp_compose.yaml_components(data))
        parent = data.get('parent_frame') or data.get('robot_flange_frame')
        if parent not in (None, EFFECTOR):
            raise SystemExit(f'Expected a TCP relative to {EFFECTOR!r}, got {parent!r}.')
    # Neck-angle orientations are built around the flange axis given to the collector;
    # on the CRX `flange` that is +X (link6 Z would put the wire sideways).
    axis = (data or {}).get('flange_axis')
    if orientation == 'calibration' and data.get('calibration_mode') == 'nominal' and not force and (
            axis is None or not np.allclose(np.asarray(axis, float) / np.linalg.norm(axis), FLANGE_AXIS)):
        raise SystemExit(f'{data.get("calibration_mode")!r} TCP was saved with flange_axis {axis}; the CRX '
                         f'flange axis is {list(FLANGE_AXIS)} (tool_tcp_calibration flange_axis:=1,0,0). '
                         'Recalibrate, or --force.')
    origin = {}
    if position == 'calibration':
        origin['xyz'] = _fmt(T[:3, 3])
    elif position == 'manual':
        origin['xyz'] = _fmt(np.asarray(position_mm, float) / 1000.0)
    if orientation == 'calibration':
        rotation = tcp_rotation(np.fromstring(current['rpy'], sep=' '), current['wire_axis_tcp'], T[:3, 2])
        origin['rpy'] = _fmt(_rpy(rotation))
    elif orientation == 'default':
        default_path = tcp_default(robot, tool)
        default = calibration_store.load(default_path)[target]
        origin['rpy'] = default['rpy']
        origin['wire_axis_tcp'] = list(default['wire_axis_tcp'])
    extra = {'composition': tcp_compose.composition_record(
        position, orientation, position_mm, base.get('calibration_id'),
        tcp_default(robot, tool) if orientation == 'default' else None)}
    if data is not None:
        extra['source'] = {
            'calibration_yaml': os.path.realpath(os.path.expanduser(calibration_yaml)),
            'sha256': calibration_store.sha256(calibration_yaml),
            'timestamp': data.get('timestamp'),
            'calibration_mode': data.get('calibration_mode'),
            'parent_frame': parent,
            'transform': data.get('transform'),
            'source_note': data.get('source'),
        }
        extra['metrics'] = {
            'acceptance_passed': (data.get('acceptance') or {}).get('passed'),
            'acceptance_summary': (data.get('acceptance') or {}).get('summary'),
            'sample_count': data.get('sample_count'),
            'validation_status': data.get('validation_status'),
            'rms_m': data.get('rms_m') or (data.get('quality') or {}).get('rms_m'),
        }
    if torch:
        extra['torch'] = {**(base.get('torch') or {}), **parse_torch(torch)}
    label = label or f'position {position}, orientation {orientation}'
    calibration_id, _path, record = _tcp_version(robot, base, target, origin, label, extra, tool)
    if activate:
        calibration_store.activate(tcp_mount(robot, tool), calibration_id, robot)
    return calibration_id, record


def offset_tcp(robot, along_wire_mm, target='real', label=None, activate=True, tool=None):
    """Manual shift of the active TCP along its wire axis as a new version."""
    _check_robot(robot)
    base = _tcp_base(robot, tool)
    T = _origin_matrix(base[target])
    w = np.asarray(base[target]['wire_axis_tcp'], float)
    T[:3, 3] += T[:3, :3] @ (w / np.linalg.norm(w)) * (along_wire_mm / 1000.0)
    origin = {'xyz': _fmt(T[:3, 3]), 'rpy': base[target]['rpy']}
    label = label or f'{along_wire_mm:+.2f} mm along the wire from {base.get("calibration_id")}'
    calibration_id, _path, record = _tcp_version(
        robot, base, target, origin, label,
        {'manual_offset': {'along_wire_mm': along_wire_mm, 'from_id': base.get('calibration_id')}},
        tool)
    if activate:
        calibration_store.activate(tcp_mount(robot, tool), calibration_id, robot)
    return calibration_id, record


def mount_name(kind, camera=None, robot='crx10ia_l', tool=None):
    if kind == 'tcp':
        return tcp_mount(robot, tool)
    if not camera:
        raise SystemExit(f'--camera is required for camera mounts ({"|".join(robot_cameras(robot))}).')
    camera_links(robot, camera)
    return camera_mount(camera)


def _print_version(robot, calibration_id, record, mount, activated):
    print(f'Calibration {calibration_id} ({", ".join(record["updated"]) or "-"}) written to '
          f'{calibration_store.mount_dir(mount, robot)}' + (' and activated' if activated else ''))
    for name, d in record.get('delta_from_previous', {}).items():
        change = ', '.join(f'{k} {v}' for k, v in d.items())
        child = record[name].get('child_link', record['child_link'])
        print(f'  {name}: {record["parent_link"]} -> {child} xyz {record[name]["xyz"]} '
              f'rpy {record[name]["rpy"]} (change {change})')


def _parse_inner(text):
    v = [float(x) for x in text.split()]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(v[3:]).as_matrix()
    m[:3, 3] = v[:3]
    return m


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--robot', choices=ROBOTS, default='crx10ia_l')
    parser.add_argument('--tool', choices=sorted({t for v in TOOLS.values() for t in v}),
                        help='alternative torch (TCP mount welding_tcp_<tool>); default: welding_tcp')
    sub = parser.add_subparsers(dest='kind', required=True)
    cam = sub.add_parser('camera')
    cam.add_argument('calibration_yaml', nargs='?', default='~/.ros/hand_eye_calibration.yaml')
    cam.add_argument('--camera', required=True,
                     help='wrist camera with a <camera>_handeye_default.yaml on the robot')
    cam.add_argument('--target', choices=('real', 'nominal', 'both'), default='real',
                     help='origin to recompute: real (robot) or nominal (simulation)')
    cam.add_argument('--inner-real', help='camera root->optical as "x y z qx qy qz qw" (default: '
                                          'live driver TF for the Femto, nominal for the D435)')
    tcp = sub.add_parser('tcp')
    tcp.add_argument('calibration_yaml', nargs='?', default='~/.ros/tool_tcp_calibration.yaml')
    tcp.add_argument('--target', choices=TCP_TARGETS, default='real')
    tcp.add_argument('--torch', help='torch dimensions JSON in metres (keys: ' + ', '.join(TORCH_KEYS) +
                     '); default: carried over from the active version')
    tcp_compose.add_arguments(tcp)
    off = sub.add_parser('tcp-offset', help='shift the active TCP along the wire (new version)')
    off.add_argument('--along-wire-mm', type=float, required=True)
    off.add_argument('--target', choices=TCP_TARGETS, default='real')
    for p in (cam, tcp, off):
        p.add_argument('--label', help='free-text label stored with the version')
        p.add_argument('--no-activate', action='store_true', help='only write the version')
    for p in (cam, tcp):
        p.add_argument('--force', action='store_true')
    lst = sub.add_parser('list', help='list calibration versions')
    act = sub.add_parser('activate', help='point current.yaml at an existing version (rollback)')
    act.add_argument('calibration_id')
    for p in (lst, act):
        p.add_argument('--mount', choices=('camera', 'tcp'), default='camera')
        p.add_argument('--camera')
    args = parser.parse_args(argv)
    robot = args.robot

    if args.kind == 'camera':
        inner = _parse_inner(args.inner_real) if args.inner_real else None
        calibration_id, record = apply_camera(robot, args.camera, args.calibration_yaml, args.target,
                                              inner, args.force, args.label, not args.no_activate)
        _print_version(robot, calibration_id, record, camera_mount(args.camera), not args.no_activate)
        return 0
    if args.kind == 'tcp':
        calibration_id, record = apply_tcp(robot, args.calibration_yaml, args.target, args.force,
                                           args.label, not args.no_activate, args.torch, args.tool,
                                           args.position, args.orientation, args.position_mm)
        _print_version(robot, calibration_id, record, tcp_mount(robot, args.tool), not args.no_activate)
        return 0
    if args.kind == 'tcp-offset':
        calibration_id, record = offset_tcp(robot, args.along_wire_mm, args.target, args.label,
                                            not args.no_activate, args.tool)
        _print_version(robot, calibration_id, record, tcp_mount(robot, args.tool), not args.no_activate)
        return 0
    mount = mount_name(args.mount, args.camera, robot, args.tool)
    if args.kind == 'list':
        for v in calibration_store.versions(mount, robot):
            print(f'{"*" if v["active"] else " "} {v["calibrationId"]}  {v["createdUtc"]}  '
                  f'{",".join(v["updated"] or [])}  {v["label"] or ""}')
        return 0
    path = calibration_store.activate(mount, args.calibration_id, robot)
    print(f'Activated {args.calibration_id} ({path})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
