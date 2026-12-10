"""Store a hand-eye or tool-TCP result of any robot in its calibration store.

One Apply for every robot. Nothing is baked into a xacro: each Apply writes an
immutable version in the robot's calibration store
(~/.ros/calibration/<robot>/<mount>/, calibration_store.py) and repoints current.yaml;
the robot's launch files load that file (robot_mounts.calibration_file). `list` and
`activate <id>` show and roll back versions.

What differs between robots is data, given on the command line (the GUI builds it
from hardware_registry.RobotSpec), never a table in this file:

  --robot           calibration store robot id (piper, crx10ia_l, ur10, ...)
  --package         package with the robot's config/calibration/*_default.yaml: the
                    store's seeds, the launch files' fallbacks
  --flange          link a TCP calibration is relative to (default: the TCP default's
                    parent_link)
  --flange-axis     tool axis out of that link; a neck-angle (nominal) TCP saved with
                    another axis is refused unless --force
  --camera-parent   link the camera may be mounted on, repeatable (default: the parent_link
                    of the camera's default YAML)
  --tcp-mount       store mount of the TCP (default welding_tcp); --tool T uses
                    <tcp-mount>_<T>, whose <tcp-mount>_<T>_default.yaml must exist
  --optical-alias   FROM=TO: calibration optical frame -> camera model frame (a Gazebo
                    that publishes the optical frame under another name)

camera  A camera is supported on a robot when its package has
        <camera>_handeye_default.yaml (parent_link = default mount link, child_link =
        camera root). origin = T_cal * inv(camera root -> optical). Real: the inner
        chain from the running driver's TF for cameras whose driver publishes it
        (LIVE_INNER_CHAIN), else from the nominal model; nominal (simulation): from the
        shared wrist_camera.xacro. --target real | nominal | both; the other origin is
        carried over. Moving the camera to another link recomputes both origins and
        needs a real-robot calibration (sim and real share the store).

tcp     Position and orientation each come from the saved YAML (flange -> tool, +Z =
        wire), the active version, a manual entry (position, mm in the flange) or the
        repo default (orientation); see tcp_compose. Each target keeps its axis
        convention (`wire_axis_tcp`, the wire in the TCP frame): the new orientation is
        the smallest rotation of the active one that puts that axis on the calibrated
        tool +Z. No limit on how far it may move (first calibration of an unknown
        tool). `tcp-offset --along-wire-mm` stores a manual shift along the wire.
        --torch '{"stickout": .., ...}' (metres) stores torch dimensions with the
        version; without it the active version's are carried over.

Both refuse a YAML whose acceptance check failed or is missing (apply_gate.py) unless
--force. The caller pushes the new robot_description and restarts MoveIt (GUI Apply
does both).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from hand_eye_calibration import calibration_store, robot_mounts, tcp_compose
from hand_eye_calibration.apply_gate import require_acceptance

# Camera models (robot-independent, like urdf/wrist_camera.xacro):
# real inner chain (root -> optical) from the running driver's TF;
LIVE_INNER_CHAIN = ('femto_bolt', 'gemini_336l')
# root is the driver's <prefix>_link of the optical frame's prefix (gemini_link on a real
# robot); the simulated camera uses the prefix SIM_PREFIX.
PREFIXED_ROOT = ('gemini_336l',)
SIM_PREFIX = 'camera'
_OPTICAL_SUFFIXES = ('_color_optical_frame', '_depth_optical_frame',
                     '_left_ir_optical_frame', '_right_ir_optical_frame')
TCP_TARGETS = ('real', 'sim')
TORCH_KEYS = ('stickout', 'nozzle_length', 'nozzle_radius', 'neck_radius')


@dataclass(frozen=True)
class Robot:
    """The robot-specific data of an Apply (see the module docstring)."""

    store: str
    package: str
    flange: str | None = None
    flange_axis: tuple[float, ...] | None = None
    camera_parents: tuple[str, ...] = ()
    tcp_mount: str = calibration_store.CRX_WELDING_TCP
    optical_aliases: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if not self.store or not self.package:
            raise SystemExit('A calibration Apply needs the robot (--robot) and its defaults '
                             'package (--package).')

    def default(self, name):
        """Installed <package>/config/calibration/<name> (what the launch files load)."""
        try:
            return robot_mounts.default_file(self.package, name)
        except ImportError as exc:
            raise SystemExit('ament_index_python is unavailable: source the ROS overlay '
                             '(/root/arms_ws/install/setup.bash) before applying.') from exc
        except Exception as exc:  # noqa: BLE001 - PackageNotFoundError
            raise SystemExit(f'Package {self.package!r} is not installed in the sourced overlay '
                             '(build it, then source /root/arms_ws/install/setup.bash).') from exc


# --- shared math ------------------------------------------------------------------

def _matrix(xyz, rpy):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
    m[:3, 3] = xyz
    return m


def _fmt(values):
    return ' '.join(f'{v:.12f}' for v in values)


def _origin(T):
    return {'xyz': _fmt(T[:3, 3]), 'rpy': _fmt(_rpy(Rotation.from_matrix(T[:3, :3])))}


def _origin_matrix(origin):
    return _matrix(np.fromstring(origin['xyz'], sep=' '), np.fromstring(origin['rpy'], sep=' '))


def _rpy(rotation):
    """URDF rpy; a TCP at pitch +-90 deg is exactly at gimbal lock, where scipy warns but
    still returns an equivalent rotation."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return rotation.as_euler('xyz')


def _delta(old, new):
    """(translation mm, rotation deg) between two origins."""
    a, b = _origin_matrix(old), _origin_matrix(new)
    rot = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
    return float(np.linalg.norm(b[:3, 3] - a[:3, 3]) * 1000.0), float(np.degrees(rot))


def _parse_inner(text):
    v = [float(x) for x in text.split()]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(v[3:]).as_matrix()
    m[:3, 3] = v[:3]
    return m


def load_calibration(path, force=False):
    with open(os.path.expanduser(path)) as f:
        data = yaml.safe_load(f)
    require_acceptance(data, path, force)
    t = data['transform']
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([t['qx'], t['qy'], t['qz'], t['qw']]).as_matrix()
    m[:3, 3] = [t['tx'], t['ty'], t['tz']]
    return data, m


def chain_from_urdf(urdf_text, child, parent):
    joints = {j.find('child').attrib['link']: j for j in ET.fromstring(urdf_text).findall('joint')}
    out = np.eye(4)
    link = child
    while link != parent:
        if link not in joints:
            raise ValueError(f'No fixed chain {parent} -> {child} in URDF.')
        j = joints[link]
        if j.attrib['type'] != 'fixed':
            raise ValueError(f'Joint {j.attrib["name"]} is not fixed.')
        o = j.find('origin')
        o = {} if o is None else o.attrib
        out = _matrix(np.fromstring(o.get('xyz', '0 0 0'), sep=' '),
                      np.fromstring(o.get('rpy', '0 0 0'), sep=' ')) @ out
        link = j.find('parent').attrib['link']
    return out


def _metrics(data):
    pose = (data.get('pose_calibration') or {})
    acceptance = data.get('acceptance') or {}
    return {
        'acceptance_passed': acceptance.get('passed'),
        'acceptance_summary': acceptance.get('summary'),
        'checks': {c['name']: c.get('value') for c in acceptance.get('checks', []) if 'name' in c},
        'sample_count': data.get('sample_count'),
        'position_rms_m': (pose.get('pose_metrics') or {}).get('position_rms_m'),
        'validation_position_max_m': (pose.get('validation_views') or {}).get('position_max_m'),
        'algorithm': data.get('algorithm_used'),
    }


def _source(data, calibration_yaml, **fields):
    return {
        'calibration_yaml': os.path.realpath(os.path.expanduser(calibration_yaml)),
        'sha256': calibration_store.sha256(calibration_yaml),
        'timestamp': data.get('timestamp'),
        **fields,
        'transform': data.get('transform'),
    }


# --- camera -----------------------------------------------------------------------

def camera_mount(camera):
    return robot_mounts.camera_mount(camera)


def camera_default(robot, camera):
    return robot.default(f'{camera}{robot_mounts.HANDEYE_DEFAULT_SUFFIX}')


def robot_cameras(robot):
    """Wrist cameras with a default mount on this robot."""
    robot.default('')  # SystemExit with the build/source hint when the package is missing
    return tuple(robot_mounts.camera_mounts(robot.package))


def camera_links(robot, camera):
    """(default parent link, root link) of the camera mount on this robot (its default YAML)."""
    cameras = robot_cameras(robot)
    if camera not in cameras:
        raise SystemExit(f'Unsupported wrist camera {camera!r} on {robot.store}; expected one of '
                         f'{cameras} (a {camera}{robot_mounts.HANDEYE_DEFAULT_SUFFIX} in {robot.package}).')
    try:
        return robot_mounts.camera_links(robot.package, camera)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def camera_root(camera, optical_frame, default_root):
    """Frame the mount origin ends on: the default YAML's child_link, or for a camera whose
    driver prefixes its frames (PREFIXED_ROOT) <prefix>_link of the optical frame."""
    if camera not in PREFIXED_ROOT:
        return default_root
    for suffix in _OPTICAL_SUFFIXES:
        if optical_frame.endswith(suffix):
            return optical_frame[:-len(suffix)] + '_link'
    raise SystemExit(f'Cannot derive the {camera} root frame from optical frame {optical_frame!r}.')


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
                    f'<xacro:wrist_camera camera="{camera}" parent_link="p" calibration_file="{cal}" '
                    f'nominal="true" gemini_prefix="{SIM_PREFIX}"/></robot>')
        urdf = subprocess.run(['xacro', wrapper], check=True, capture_output=True, text=True,
                              timeout=30).stdout
    return chain_from_urdf(urdf, optical_frame, root)


def live_inner_chain(root, optical_frame, timeout_s=5.0):
    """camera root -> optical as the running camera driver publishes it."""
    import time

    import rclpy
    from rclpy.duration import Duration
    from tf2_ros import Buffer, TransformListener
    rclpy.init()
    node = rclpy.create_node('calibration_apply_tf')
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


def _seeded(mount, default_path, robot):
    calibration_store.ensure_seeded(mount, default_path, robot.store)
    base = calibration_store.active(mount, default_path, robot.store)
    if base is None:
        raise SystemExit(f'No active {mount} calibration and no default at {default_path}.')
    return base


def apply_camera(robot, camera, calibration_yaml, target='real', inner_real=None, force=False,
                 label=None, activate=True):
    """Write (and by default activate) a camera mount version. Returns (calibration_id, record)."""
    default_parent, default_root = camera_links(robot, camera)
    parents = robot.camera_parents or (default_parent,)
    data, T = load_calibration(calibration_yaml, force)
    parent = data.get('robot_effector_frame')
    if parent not in parents or data.get('calibration_type') != 'eye-in-hand':
        raise SystemExit(f'Expected an eye-in-hand calibration relative to one of {parents} (the '
                         f'{camera} mount links of {robot.store}), got {parent!r}.')
    optical = robot.optical_aliases.get(data['tracking_base_frame'], data['tracking_base_frame'])
    root = camera_root(camera, optical, default_root)
    mount = camera_mount(camera)
    base = _seeded(mount, camera_default(robot, camera), robot)
    previous_parent = base.get('parent_link') or default_parent
    moved = previous_parent != parent
    inner = {}
    if target in ('real', 'both'):
        if inner_real is not None:
            inner['real'] = inner_real
        elif camera in LIVE_INNER_CHAIN:
            inner['real'] = live_inner_chain(root, optical)
        else:
            inner['real'] = nominal_inner_chain(camera, optical, root)
    elif moved:
        # Sim and real share the store: a sim calibration must not move the real camera.
        raise SystemExit(f'The active calibration mounts the camera on {previous_parent}, this one '
                         f'is on {parent}. Changing the mount link needs a calibration on the real robot.')
    if target in ('nominal', 'both') or moved:
        nominal_optical, nominal_root = optical, root
        if camera in PREFIXED_ROOT:
            # The simulated camera uses the SIM_PREFIX, the real one the driver's.
            nominal_optical = SIM_PREFIX + optical[len(root) - len('_link'):]
            nominal_root = f'{SIM_PREFIX}_link'
        inner['nominal'] = nominal_inner_chain(camera, nominal_optical, nominal_root)
    record = {
        'label': label,
        'kind': 'camera_mount',
        'camera': camera,
        'parent_link': parent,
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
    if moved:
        record['previous_parent_link'] = previous_parent
    record['source'] = _source(data, calibration_yaml,
                               calibration_type=data.get('calibration_type'),
                               robot_effector_frame=parent,
                               tracking_base_frame=data.get('tracking_base_frame'),
                               dataset_path=data.get('dataset_path'))
    record['metrics'] = _metrics(data)
    calibration_id, _path, record = calibration_store.save_version(mount, record, robot=robot.store)
    if activate:
        calibration_store.activate(mount, calibration_id, robot.store)
    return calibration_id, record


# --- TCP --------------------------------------------------------------------------

def tcp_mount(robot, tool=None):
    """Store mount of the robot's TCP; an alternative tool has <tcp_mount>_<tool>."""
    if tool is None:
        return robot.tcp_mount
    mount = f'{robot.tcp_mount}_{tool}'
    if not os.path.isfile(robot.default(f'{mount}_default.yaml')):
        raise SystemExit(f'Unknown tool {tool!r} for {robot.store}: {robot.package} has no '
                         f'{mount}_default.yaml.')
    return mount


def tcp_default(robot, tool=None):
    return robot.default(f'{tcp_mount(robot, tool)}_default.yaml')


def tcp_base(robot, tool=None):
    """Active TCP version (seeded from the repo default)."""
    default = tcp_default(robot, tool)
    if not os.path.isfile(default):
        raise SystemExit(f'{robot.store} has no store TCP ({default} does not exist): its URDF takes '
                         'the TCP from launch arguments, a store version would change nothing.')
    return _seeded(tcp_mount(robot, tool), default, robot)


def wire_axis(robot, base, target, tool=None):
    """The wire direction in the TCP frame of ``target``: the active version's, else the
    repo default's."""
    axis = base[target].get('wire_axis_tcp')
    if axis is None:
        axis = (calibration_store.load(tcp_default(robot, tool))[target] or {}).get('wire_axis_tcp')
    if axis is None:
        raise SystemExit(f'{tcp_default(robot, tool)} has no {target}.wire_axis_tcp (the wire '
                         'direction in the TCP frame).')
    return [float(v) for v in axis]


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
    w = wire_axis(robot, base, target, tool)
    record = {
        'label': label,
        'kind': 'tool_tcp',
        'parent_link': base.get('parent_link') or robot.flange,
        'child_link': base.get('child_link'),
        'real': dict(base['real']),
        'sim': dict(base['sim']),
        'updated': [target],
    }
    if not record['parent_link'] or not record['child_link']:
        raise SystemExit(f'{tcp_default(robot, tool)} needs parent_link and child_link.')
    if base.get('torch'):
        record['torch'] = dict(base['torch'])
    record[target] = {**base[target], 'wire_axis_tcp': w, **origin}
    a, b = _origin_matrix(base[target]), _origin_matrix(record[target])
    w_new = np.asarray(record[target]['wire_axis_tcp'], float)
    cos = np.clip(np.dot(a[:3, :3] @ w, b[:3, :3] @ w_new) / (np.linalg.norm(w) * np.linalg.norm(w_new)),
                  -1.0, 1.0)
    record['delta_from_previous'] = {target: {
        'translation_mm': round(float(np.linalg.norm(b[:3, 3] - a[:3, 3]) * 1000.0), 3),
        'wire_axis_deg': round(float(np.degrees(np.arccos(cos))), 4)}}
    record.update(extra)
    return calibration_store.save_version(tcp_mount(robot, tool), record, robot=robot.store)


def apply_tcp(robot, calibration_yaml, target='real', force=False, label=None, activate=True,
              torch=None, tool=None, position=None, orientation=None, position_mm=None):
    """New TCP store version (activated by default); see the module docstring.
    Unset sources: what the YAML measured, the active TCP for the rest."""
    position, orientation = tcp_compose.resolve_sources(
        position, orientation, position_mm, tcp_compose.peek_components(calibration_yaml))
    base = tcp_base(robot, tool)
    flange = robot.flange or base.get('parent_link')
    current = base[target]
    data = T = None
    parent = None
    if tcp_compose.needs_yaml(position, orientation):
        tcp_compose.require_yaml(calibration_yaml, position, orientation)
        data, T = load_calibration(calibration_yaml, force)
        tcp_compose.resolve_sources(position, orientation, position_mm,
                                    tcp_compose.yaml_components(data))
        parent = data.get('parent_frame') or data.get('robot_flange_frame')
        if parent not in (None, flange):
            raise SystemExit(f'Expected a TCP relative to {flange!r}, got {parent!r}.')
    # Neck-angle orientations are built around the flange axis given to the collector.
    axis = (data or {}).get('flange_axis')
    if (robot.flange_axis is not None and orientation == 'calibration'
            and data.get('calibration_mode') == 'nominal' and not force
            and (axis is None or not np.allclose(np.asarray(axis, float) / np.linalg.norm(axis),
                                                 np.asarray(robot.flange_axis, float)
                                                 / np.linalg.norm(robot.flange_axis)))):
        raise SystemExit(f'{data.get("calibration_mode")!r} TCP was saved with flange_axis {axis}; the '
                         f'{robot.store} flange axis is {list(robot.flange_axis)}. Recalibrate, or --force.')
    origin = {}
    if position == 'calibration':
        origin['xyz'] = _fmt(T[:3, 3])
    elif position == 'manual':
        origin['xyz'] = _fmt(np.asarray(position_mm, float) / 1000.0)
    if orientation == 'calibration':
        rotation = tcp_rotation(np.fromstring(current['rpy'], sep=' '),
                                wire_axis(robot, base, target, tool), T[:3, 2])
        origin['rpy'] = _fmt(_rpy(rotation))
    elif orientation == 'default':
        default = calibration_store.load(tcp_default(robot, tool))[target]
        origin['rpy'] = default['rpy']
        if default.get('wire_axis_tcp') is not None:
            origin['wire_axis_tcp'] = [float(v) for v in default['wire_axis_tcp']]
    extra = {'composition': tcp_compose.composition_record(
        position, orientation, position_mm, base.get('calibration_id'),
        tcp_default(robot, tool) if orientation == 'default' else None)}
    if data is not None:
        extra['source'] = _source(data, calibration_yaml,
                                  calibration_mode=data.get('calibration_mode'),
                                  parent_frame=parent, source_note=data.get('source'))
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
        calibration_store.activate(tcp_mount(robot, tool), calibration_id, robot.store)
    return calibration_id, record


def offset_tcp(robot, along_wire_mm, target='real', label=None, activate=True, tool=None):
    """Manual shift of the active TCP along its wire axis as a new version."""
    base = tcp_base(robot, tool)
    T = _origin_matrix(base[target])
    w = np.asarray(wire_axis(robot, base, target, tool), float)
    T[:3, 3] += T[:3, :3] @ (w / np.linalg.norm(w)) * (along_wire_mm / 1000.0)
    origin = {'xyz': _fmt(T[:3, 3]), 'rpy': base[target]['rpy']}
    label = label or f'{along_wire_mm:+.2f} mm along the wire from {base.get("calibration_id")}'
    calibration_id, _path, record = _tcp_version(
        robot, base, target, origin, label,
        {'manual_offset': {'along_wire_mm': along_wire_mm, 'from_id': base.get('calibration_id')}},
        tool)
    if activate:
        calibration_store.activate(tcp_mount(robot, tool), calibration_id, robot.store)
    return calibration_id, record


# --- CLI --------------------------------------------------------------------------

def mount_name(robot, kind, camera=None, tool=None):
    if kind == 'tcp':
        return tcp_mount(robot, tool)
    if not camera:
        raise SystemExit(f'--camera is required for camera mounts ({"|".join(robot_cameras(robot))}).')
    camera_links(robot, camera)
    return camera_mount(camera)


def _print_version(robot, calibration_id, record, mount, activated):
    print(f'Calibration {calibration_id} ({", ".join(record["updated"]) or "-"}) written to '
          f'{calibration_store.mount_dir(mount, robot.store)}' + (' and activated' if activated else ''))
    for name, d in record.get('delta_from_previous', {}).items():
        change = ', '.join(f'{k} {v}' for k, v in d.items())
        child = record[name].get('child_link', record['child_link'])
        print(f'  {name}: {record["parent_link"]} -> {child} xyz {record[name]["xyz"]} '
              f'rpy {record[name]["rpy"]} (change {change})')


def _axis(text):
    values = tuple(float(v) for v in text.replace(',', ' ').split())
    if len(values) != 3 or not np.linalg.norm(values) > 0:
        raise argparse.ArgumentTypeError(f'expected a non-zero axis "x,y,z", got {text!r}')
    return values


def _alias(text):
    source, sep, target = text.partition('=')
    if not sep or not source or not target:
        raise argparse.ArgumentTypeError(f'expected FROM=TO, got {text!r}')
    return source, target


def robot_from_args(args):
    return Robot(store=args.robot, package=args.package, flange=args.flange,
                 flange_axis=args.flange_axis, camera_parents=tuple(args.camera_parent or ()),
                 tcp_mount=args.tcp_mount, optical_aliases=dict(args.optical_alias or ()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--robot', required=True, help='calibration store robot id')
    parser.add_argument('--package', required=True,
                        help='package with the robot\'s config/calibration/*_default.yaml')
    parser.add_argument('--flange', help='link a TCP calibration is relative to')
    parser.add_argument('--flange-axis', type=_axis, help='tool axis out of the flange, "x,y,z"')
    parser.add_argument('--camera-parent', action='append', help='camera mount link (repeatable)')
    parser.add_argument('--tcp-mount', default=calibration_store.CRX_WELDING_TCP,
                        help='store mount of the TCP (default %(default)s)')
    parser.add_argument('--tool', help='alternative torch: TCP mount <tcp-mount>_<tool>')
    parser.add_argument('--optical-alias', action='append', type=_alias,
                        help='FROM=TO calibration optical frame -> camera model frame (repeatable)')
    sub = parser.add_subparsers(dest='kind', required=True)
    cam = sub.add_parser('camera')
    cam.add_argument('calibration_yaml', nargs='?', default='~/.ros/hand_eye_calibration.yaml')
    cam.add_argument('--camera', required=True,
                     help='wrist camera with a <camera>_handeye_default.yaml in the package')
    cam.add_argument('--target', choices=('real', 'nominal', 'both'), default='real',
                     help='origin to recompute: real (robot) or nominal (simulation)')
    cam.add_argument('--inner-real', help='camera root->optical as "x y z qx qy qz qw" (default: '
                                          'live driver TF where the driver publishes it, else nominal)')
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
    robot = robot_from_args(args)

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
    mount = mount_name(robot, args.mount, args.camera, args.tool)
    if args.kind == 'list':
        for v in calibration_store.versions(mount, robot.store):
            print(f'{"*" if v["active"] else " "} {v["calibrationId"]}  {v["createdUtc"]}  '
                  f'{",".join(v["updated"] or [])}  {v["label"] or ""}')
        return 0
    path = calibration_store.activate(mount, args.calibration_id, robot.store)
    print(f'Activated {args.calibration_id} ({path})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
