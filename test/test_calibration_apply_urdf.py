import os
import subprocess

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from hand_eye_calibration import calibration_apply as cli
from hand_eye_calibration.calibration_apply import chain_from_urdf

pytestmark = pytest.mark.skipif(
    subprocess.run(['ros2', 'pkg', 'prefix', 'crx_description'], capture_output=True).returncode != 0,
    reason='needs the crx_description overlay (xacro)')

# The robots as the GUI describes them (hardware_registry RobotSpec -> handeye_apply args).
CRX_L = cli.Robot(store='crx10ia_l', package='crx_description', flange='flange', flange_axis=(1, 0, 0),
                  optical_aliases={'oak_rgb_camera_optical_frame': 'camera_color_optical_frame'})
CRX = cli.Robot(store='crx10ia', package='crx_description', flange='flange', flange_axis=(1, 0, 0))
UR10 = cli.Robot(store='ur10', package='ur_weld_bringup', flange='flange', flange_axis=(1, 0, 0))

# A plausible flange -> optical pose: 12 cm forward, 9 cm up, looking along the tool.
OPTICAL = np.eye(4)
OPTICAL[:3, :3] = Rotation.from_euler('xyz', [-1.4, 0.1, -1.6]).as_matrix()
OPTICAL[:3, 3] = [0.12, -0.01, 0.09]


def _transform(T):
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    return {'tx': float(T[0, 3]), 'ty': float(T[1, 3]), 'tz': float(T[2, 3]),
            'qx': float(q[0]), 'qy': float(q[1]), 'qz': float(q[2]), 'qw': float(q[3])}


def write(tmp_path, name, data):
    """Calibration YAML; a passing verdict unless ``data`` sets 'acceptance' (None = missing)."""
    path = tmp_path / name
    path.write_text(yaml.safe_dump({'acceptance': {'passed': True, 'summary': 'ok', 'checks': []}, **data}))
    return str(path)


def handeye(tmp_path, optical='camera_color_optical_frame', effector='flange'):
    return write(tmp_path, 'he.yaml', {
        'calibration_type': 'eye-in-hand', 'robot_effector_frame': effector,
        'tracking_base_frame': optical, 'transform': _transform(OPTICAL),
        'acceptance': {'passed': True, 'summary': 'ok', 'checks': []}})


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv('ARMS_CALIBRATION_DIR', str(tmp_path / 'store'))
    monkeypatch.delenv('ARMS_ROBOT_ID', raising=False)
    return tmp_path


def _xacro(path, *args):
    return subprocess.run(['xacro', path, *args], check=True, capture_output=True, text=True).stdout


def _share(pkg):
    prefix = subprocess.run(['ros2', 'pkg', 'prefix', pkg], check=True, capture_output=True, text=True)
    return os.path.join(prefix.stdout.strip(), 'share', pkg)


def _sim_urdf(camera, cal='', tcp=''):
    return _xacro(f'{_share("seam_ros2_pkg")}/urdf/crx10ia_gz.urdf.xacro', 'model:=crx10ia_l',
                  f'wrist_camera:={camera}', f'camera_calibration:={cal}', f'tcp_calibration:={tcp}')


def _real_urdf(camera, cal='', tcp=''):
    return _xacro(f'{_share("crx_description")}/urdf/crx10ia_l/crx10ia_l.xacro', f'wrist_camera:={camera}',
                  f'camera_calibration:={cal}', f'tcp_calibration:={tcp}')


@pytest.mark.parametrize('camera,gz', [('femto_bolt', 'femto_bolt'), ('realsense_d435', 'gazebo_realsense')])
def test_nominal_camera_version_reproduces_the_calibration_in_gazebo(store, camera, gz):
    # Gazebo reports its optical frame under the old FANUC alias.
    path = handeye(store, optical='oak_rgb_camera_optical_frame')
    _, record = cli.apply_camera(CRX_L, camera, path, target='nominal')
    assert record['updated'] == ['nominal'] and record['parent_link'] == 'flange'
    current = cli.calibration_store.current_path(cli.camera_mount(camera), 'crx10ia_l')
    urdf = _sim_urdf(gz, cal=current)
    T = chain_from_urdf(urdf, 'oak_rgb_camera_optical_frame', 'flange')
    np.testing.assert_allclose(T, OPTICAL, atol=1e-9)


def test_real_d435_version_reproduces_the_calibration_on_the_robot_urdf(store):
    _, record = cli.apply_camera(CRX_L, 'realsense_d435', handeye(store), target='real')
    assert record['child_link'] == 'camera_bottom_screw_frame'
    current = cli.calibration_store.current_path(cli.calibration_store.CRX_D435_HANDEYE, 'crx10ia_l')
    T = chain_from_urdf(_real_urdf('realsense_d435', cal=current), 'camera_color_optical_frame', 'flange')
    np.testing.assert_allclose(T, OPTICAL, atol=1e-9)


def test_real_femto_uses_the_driver_inner_chain(store):
    inner = np.eye(4)
    inner[:3, 3] = [0.01, 0.02, 0.03]
    inner[:3, :3] = Rotation.from_euler('xyz', [-np.pi / 2, 0, -np.pi / 2]).as_matrix()
    _, record = cli.apply_camera(CRX_L, 'femto_bolt', handeye(store), target='real', inner_real=inner)
    mount = cli._origin_matrix(record['real'])
    np.testing.assert_allclose(mount @ inner, OPTICAL, atol=1e-9)
    # Store default carried over for the simulation origin.
    assert record['nominal'] == yaml.safe_load(open(cli.camera_default(CRX_L, 'femto_bolt')))['nominal']


def test_camera_calibration_must_be_relative_to_the_flange(store):
    with pytest.raises(SystemExit, match="'flange'"):
        cli.apply_camera(CRX_L, 'femto_bolt', handeye(store, effector='J6_link'), target='nominal')


def test_robots_have_separate_stores(store):
    cli.apply_camera(CRX, 'realsense_d435', handeye(store), target='nominal')
    mount = cli.calibration_store.CRX_D435_HANDEYE
    assert cli.calibration_store.active(mount, robot='crx10ia') is not None
    assert cli.calibration_store.active(mount, robot='crx10ia_l') is None
    assert '/crx10ia/' in cli.calibration_store.current_path(mount, 'crx10ia')


def _tool(z_axis, xyz):
    z = np.asarray(z_axis, float) / np.linalg.norm(z_axis)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = xyz
    return T


@pytest.mark.parametrize('target,link,urdf', [('real', 'tcp', _real_urdf), ('sim', 'welding_tcp', _sim_urdf)])
def test_tcp_puts_the_target_wire_axis_on_the_calibrated_tool_z(store, target, link, urdf):
    tool = _tool([0.9, 0.05, -0.4], [0.41, 0.003, -0.02])
    path = write(store, 'tcp.yaml', {'transform': _transform(tool), 'parent_frame': 'flange'})
    _, record = cli.apply_tcp(CRX_L, path, target=target)
    current = cli.calibration_store.current_path(cli.calibration_store.CRX_WELDING_TCP, 'crx10ia_l')
    T = chain_from_urdf(urdf('femto_bolt', tcp=current), link, 'flange')
    np.testing.assert_allclose(T[:3, 3], tool[:3, 3], atol=1e-9)
    wire = np.asarray(record[target]['wire_axis_tcp'], float)
    np.testing.assert_allclose(T[:3, :3] @ (wire / np.linalg.norm(wire)), tool[:3, 2], atol=1e-9)
    other = 'sim' if target == 'real' else 'real'
    assert record[other] == yaml.safe_load(open(cli.tcp_default(CRX_L)))[other]


def test_tcp_any_change_is_accepted_for_a_first_calibration(store):
    tool = _tool([-1, 0, 0], [0.0, 0.3, 0.2])
    _, record = cli.apply_tcp(CRX_L, write(store, 'tcp.yaml', {'transform': _transform(tool)}), 'real')
    assert record['delta_from_previous']['real']['wire_axis_deg'] > 170


def test_tcp_offset_moves_along_the_wire_and_rolls_back(store):
    mount = cli.calibration_store.CRX_WELDING_TCP
    first, before = cli.apply_tcp(CRX_L, write(store, 'tcp.yaml', {
        'transform': _transform(_tool([1, 0, 0], [0.4, 0, 0]))}), 'sim')
    _, record = cli.offset_tcp(CRX_L, 5.0, 'sim')
    delta = cli._origin_matrix(record['sim'])[:3, 3] - cli._origin_matrix(before['sim'])[:3, 3]
    np.testing.assert_allclose(delta, [0.005, 0, 0], atol=1e-9)
    cli.main(['--robot', 'crx10ia_l', '--package', 'crx_description', 'activate', '--mount', 'tcp', first])
    assert cli.calibration_store.active(mount, robot='crx10ia_l')['calibration_id'] == first


def test_failed_acceptance_is_refused_without_force(store):
    path = write(store, 'tcp.yaml', {'transform': _transform(np.eye(4)),
                                     'acceptance': {'passed': False, 'summary': 'rms'}})
    with pytest.raises(SystemExit, match='acceptance failed'):
        cli.apply_tcp(CRX_L, path)
    cli.apply_tcp(CRX_L, path, force=True)


def test_tcp_torch_dimensions_are_stored_carried_over_and_build_the_collision(store):
    path = write(store, 'tcp.yaml', {'transform': _transform(_tool([0.7, 0, -0.7], [0.39, 0, -0.09])),
                                     'parent_frame': 'flange'})
    torch = '{"stickout": 0.012, "nozzle_length": 0.09, "nozzle_radius": 0.009, "neck_radius": 0.02}'
    _, record = cli.apply_tcp(CRX_L, path, 'real', torch=torch)
    assert record['torch'] == {'stickout': 0.012, 'nozzle_length': 0.09, 'nozzle_radius': 0.009,
                               'neck_radius': 0.02}
    _, again = cli.apply_tcp(CRX_L, path, 'real')
    _, shifted = cli.offset_tcp(CRX_L, 2.0, 'real')
    assert again['torch'] == shifted['torch'] == record['torch']
    current = cli.calibration_store.current_path(cli.calibration_store.CRX_WELDING_TCP, 'crx10ia_l')
    urdf = _real_urdf('femto_bolt', tcp=current)
    assert 'radius="0.009"' in urdf and 'radius="0.02"' in urdf
    T = chain_from_urdf(urdf, 'torch_nozzle', 'flange')
    tip = cli._origin_matrix(shifted['real'])
    wire = tip[:3, :3] @ [0, 0, 1]
    # Nozzle centre: 0.012 + 0.09 / 2 behind the wire tip, on the wire axis.
    np.testing.assert_allclose(T[:3, 3], tip[:3, 3] - (0.012 + 0.045) * wire, atol=1e-9)


@pytest.mark.parametrize('torch', ['{"neck_angle": 0.1}', '{"stickout": 15}', '{"nozzle_radius": -0.01}'])
def test_tcp_torch_dimensions_are_validated(store, torch):
    path = write(store, 'tcp.yaml', {'transform': _transform(_tool([1, 0, 0], [0.4, 0, 0]))})
    with pytest.raises(SystemExit):
        cli.apply_tcp(CRX_L, path, 'real', torch=torch)


def test_tcp_orientation_from_another_flange_axis_is_refused(store):
    T = _transform(_tool([1, 0, 0], [0.4, 0, 0]))
    old = write(store, 'old.yaml', {'transform': T, 'calibration_mode': 'nominal'})
    piper = write(store, 'piper.yaml', {'transform': T, 'calibration_mode': 'nominal', 'flange_axis': [0, 0, 1]})
    for path in (old, piper):
        with pytest.raises(SystemExit, match='flange_axis'):
            cli.apply_tcp(CRX_L, path, 'real')
    cli.apply_tcp(CRX_L, write(store, 'crx.yaml', {'transform': T, 'calibration_mode': 'nominal',
                                                        'flange_axis': [1.0, 0.0, 0.0]}), 'real')
    cli.apply_tcp(CRX_L, old, 'real', force=True)


def test_position_only_pivot_keeps_the_active_orientation(store):
    """A pivot without an axis measures no orientation: Apply keeps the active one
    (it used to replace it with the flange axis)."""
    T = _transform(_tool([0, 0, 1], [0.41, 0.01, 0.02]))
    active = cli.tcp_base(CRX_L)['real']
    _, record = cli.apply_tcp(CRX_L, write(store, 'pos.yaml', {
        'transform': T, 'calibration_mode': 'position', 'flange_axis': [0, 0, 1]}), 'real')
    assert record['real']['rpy'] == active['rpy']
    np.testing.assert_allclose(np.fromstring(record['real']['xyz'], sep=' '), [0.41, 0.01, 0.02])
    assert record['composition'] == {'position': 'calibration', 'orientation': 'active',
                                     'active_from_id': record['previous_id']}


def test_manual_position_with_measured_axis_only(store):
    """Typed-in position + orientation from an axis-only (spike alignment) YAML."""
    wire = np.array([0.7, 0.05, 0.7])
    wire /= np.linalg.norm(wire)
    axis_only = write(store, 'axis.yaml', {
        'transform': _transform(_tool(wire, [0, 0, 0])), 'calibration_mode': 'orientation',
        'tcp_components': ['orientation'], 'parent_frame': 'flange'})
    _, record = cli.apply_tcp(CRX_L, axis_only, 'real', position_mm=[376.8, -3.5, 8.1])
    np.testing.assert_allclose(np.fromstring(record['real']['xyz'], sep=' '), [0.3768, -0.0035, 0.0081])
    R = Rotation.from_euler('xyz', np.fromstring(record['real']['rpy'], sep=' ')).as_matrix()
    w = np.asarray(record['real']['wire_axis_tcp'], float)
    np.testing.assert_allclose(R @ (w / np.linalg.norm(w)), wire, atol=1e-9)
    assert record['composition']['position'] == 'manual'
    assert record['composition']['orientation'] == 'calibration'
    # The axis-only YAML has no position to take.
    with pytest.raises(SystemExit, match='no measured position'):
        cli.apply_tcp(CRX_L, axis_only, 'real', position='calibration')


def test_manual_position_with_default_orientation_needs_no_yaml(store, tmp_path):
    default = yaml.safe_load(open(cli.tcp_default(CRX_L)))['real']
    _, record = cli.apply_tcp(CRX_L, str(tmp_path / 'missing.yaml'), 'real',
                              position_mm=[1.0, 2.0, 300.0], orientation='default')
    assert record['real']['rpy'] == default['rpy']
    assert list(record['real']['wire_axis_tcp']) == list(default['wire_axis_tcp'])
    assert 'source' not in record
    with pytest.raises(SystemExit, match='nothing to apply'):
        cli.apply_tcp(CRX_L, str(tmp_path / 'missing.yaml'), 'real', position='active')


def test_failed_acceptance_blocks_only_when_the_yaml_is_used(store):
    T = _transform(_tool([1, 0, 0], [0.4, 0, 0]))
    bad = write(store, 'bad.yaml', {'transform': T, 'acceptance': {'passed': False, 'summary': 'x'}})
    with pytest.raises(SystemExit, match='acceptance'):
        cli.apply_tcp(CRX_L, bad, 'real', position_mm=[400, 0, 0])
    cli.apply_tcp(CRX_L, bad, 'real', position_mm=[400, 0, 0], orientation='default')


def _ur10_urdf(cal='', tcp=''):
    return _xacro(f'{_share("ur_weld_bringup")}/urdf/ur10_weld_gz.urdf.xacro', 'wrist_camera:=femto_bolt',
                  f'camera_calibration:={cal}', f'tcp_calibration:={tcp}')


@pytest.mark.skipif(subprocess.run(['ros2', 'pkg', 'prefix', 'ur_weld_bringup'],
                                   capture_output=True).returncode != 0, reason='needs ur_weld_bringup')
def test_ur10_versions_reproduce_the_calibration_in_its_urdf(store):
    _, record = cli.apply_camera(UR10, 'femto_bolt', handeye(store), target='nominal')
    assert record['real'] == yaml.safe_load(open(cli.camera_default(UR10, 'femto_bolt')))['real']
    tool = _tool([0.9, 0.05, 0.4], [0.41, 0.0, 0.03])
    cli.apply_tcp(UR10, write(store, 'tcp.yaml', {'transform': _transform(tool), 'parent_frame': 'flange'}),
                  target='sim')
    camera = cli.calibration_store.current_path(cli.calibration_store.CRX_FEMTO_HANDEYE, 'ur10')
    tcp = cli.calibration_store.current_path(cli.calibration_store.CRX_WELDING_TCP, 'ur10')
    assert '/ur10/' in camera and cli.calibration_store.active(cli.calibration_store.CRX_FEMTO_HANDEYE,
                                                              robot='crx10ia_l') is None
    urdf = _ur10_urdf(cal=camera, tcp=tcp)
    np.testing.assert_allclose(chain_from_urdf(urdf, 'camera_color_optical_frame', 'flange'), OPTICAL, atol=1e-9)
    np.testing.assert_allclose(chain_from_urdf(urdf, 'welding_tcp', 'flange')[:3, 3], tool[:3, 3], atol=1e-9)


@pytest.mark.skipif(subprocess.run(['ros2', 'pkg', 'prefix', 'ur_weld_bringup'],
                                   capture_output=True).returncode != 0, reason='needs ur_weld_bringup')
def test_ur10_alternative_torch_has_its_own_tcp_store(store):
    assert cli.tcp_mount(UR10, 'a360_22_400') == 'welding_tcp_a360_22_400'
    with pytest.raises(SystemExit, match='no welding_tcp_a360_22_400_default.yaml'):
        cli.tcp_mount(CRX_L, 'a360_22_400')
    tool = _tool([0.7, -0.05, 0.7], [0.40, 0.0, 0.002])
    cli.apply_tcp(UR10, write(store, 'tcp.yaml', {'transform': _transform(tool), 'parent_frame': 'flange'}),
                  target='sim', tool='a360_22_400')
    assert cli.calibration_store.active(cli.calibration_store.CRX_WELDING_TCP, robot='ur10') is None
    tcp = cli.calibration_store.current_path('welding_tcp_a360_22_400', 'ur10')
    urdf = _xacro(f'{_share("ur_weld_bringup")}/urdf/ur10_weld_gz.urdf.xacro', 'wrist_camera:=femto_bolt',
                  'torch:=a360_22_400', f'tcp_calibration:={tcp}')
    T = chain_from_urdf(urdf, 'welding_tcp', 'flange')
    np.testing.assert_allclose(T[:3, 3], tool[:3, 3], atol=1e-9)
    wire = np.asarray(cli.calibration_store.active('welding_tcp_a360_22_400', robot='ur10')['sim']['wire_axis_tcp'])
    np.testing.assert_allclose(T[:3, :3] @ wire / np.linalg.norm(wire), tool[:3, 2], atol=1e-6)
