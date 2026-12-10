import shutil
import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from hand_eye_calibration import calibration_apply as cli

# TCP-v1 (2026-09-23) and the arm_tcp_joint origin that was baked by hand from it.
TCP_V1 = {'tx': 0.05971650727739351, 'ty': -0.002810430193906347, 'tz': 0.19015803585545335,
          'qx': 0.3245431126388426, 'qy': 0.008110963748323693, 'qz': 0.9458320329677071,
          'qw': 0.002783112994304413}
TCP_V1_RPY = [-0.027929237913, -0.909524738174, 0.022044250167]


def write(tmp_path, name, data):
    """Calibration YAML; a passing verdict unless ``data`` sets 'acceptance' (None = missing)."""
    path = tmp_path / name
    path.write_text(yaml.safe_dump({'acceptance': {'passed': True, 'summary': 'ok', 'checks': []}, **data}))
    return str(path)


TCP_BASE = {'calibration_id': 'repo-default-tcp', 'parent_link': 'piper_welding_gun', 'child_link': 'arm_tcp',
            'real': {'xyz': '0 0 0', 'rpy': '-0.03 -0.9 0.02', 'wire_axis_tcp': [1.0, 0.0, 0.0]},
            'sim': {'xyz': '0.05360585785 0 0.2085160675', 'rpy': '0 -0.9599310886 0',
                    'wire_axis_tcp': [1.0, 0.0, 0.0]}}


# A PiPER-like robot: TCP on a gun link (wire = TCP +X), camera on link5 or link6.
GUN = cli.Robot(store='test_robot', package='gun_description', flange='link6', flange_axis=(0, 0, 1),
                camera_parents=('link5', 'link6'), tcp_mount='welding_gun_tcp')
TCP_MOUNT = 'welding_gun_tcp'


@pytest.fixture
def package(tmp_path, monkeypatch):
    """gun_description share with config/calibration/ (the robot's repo defaults)."""
    calibration = tmp_path / 'share' / 'config' / 'calibration'
    calibration.mkdir(parents=True)
    import ament_index_python.packages as packages
    monkeypatch.setattr(packages, 'get_package_share_directory', lambda _package: str(tmp_path / 'share'))
    monkeypatch.setenv('ARMS_CALIBRATION_DIR', str(tmp_path / 'store'))
    monkeypatch.delenv('ARMS_ROBOT_ID', raising=False)
    return calibration


@pytest.fixture
def tcp_store(tmp_path, package):
    (package / 'welding_gun_tcp_default.yaml').write_text(yaml.safe_dump(TCP_BASE))
    return tmp_path


def test_tcp_real_origin_reproduces_hand_baked_origin(tcp_store):
    """The wire axis exactly; the roll about it within 0.25 deg of the 2026-09-23 hand bake
    (that used the measured roll, Apply now keeps the active one: smallest rotation)."""
    path = write(tcp_store, 'tcp.yaml', {'transform': TCP_V1, 'parent_frame': 'link6'})
    calibration_id, record = cli.apply_tcp(GUN, path)
    xyz = np.fromstring(record['real']['xyz'], sep=' ')
    rpy = np.fromstring(record['real']['rpy'], sep=' ')
    roll = (Rotation.from_euler('xyz', TCP_V1_RPY).inv() * Rotation.from_euler('xyz', rpy)).magnitude()
    assert np.degrees(roll) < 0.25
    np.testing.assert_allclose(xyz, [TCP_V1['tx'], TCP_V1['ty'], TCP_V1['tz']])
    assert record['sim'] == TCP_BASE['sim']  # simulation branch untouched
    assert record['parent_link'] == 'piper_welding_gun' and record['child_link'] == 'arm_tcp'
    # arm_tcp +X is the calibrated tool +Z.
    _, T = cli.load_calibration(path)
    tcp_x = Rotation.from_euler('xyz', rpy).as_matrix() @ [1, 0, 0]
    np.testing.assert_allclose(tcp_x, T[:3, :3] @ [0, 0, 1], atol=1e-9)
    assert cli.calibration_store.active(TCP_MOUNT, robot='test_robot')['calibration_id'] == calibration_id
    assert record['previous_id'] == cli.calibration_store.versions(TCP_MOUNT, 'test_robot')[-1]['calibrationId']


def test_tcp_any_change_is_accepted_for_a_first_calibration(tcp_store):
    """Unknown tool, first calibration: no limit on how far the TCP or wire axis moves."""
    flipped = {'tx': 0.2, 'ty': 0.1, 'tz': -0.05, 'qx': 0.0, 'qy': 0.0, 'qz': 0.0, 'qw': 1.0}
    _, record = cli.apply_tcp(GUN, write(tcp_store, 'tcp.yaml', {'transform': flipped}))
    assert record['delta_from_previous']['real']['translation_mm'] > 200
    assert record['delta_from_previous']['real']['wire_axis_deg'] > 30


def test_tcp_offset_along_wire_is_a_new_version_and_rolls_back(tcp_store):
    mount = TCP_MOUNT
    first, _ = cli.apply_tcp(GUN, write(tcp_store, 'tcp.yaml', {'transform': TCP_V1}))
    second, record = cli.offset_tcp(GUN, -8.0)
    first_record = cli.calibration_store.load(cli.calibration_store._version_file(mount, first, 'test_robot'))
    before, after = cli._origin_matrix(first_record['real']), cli._origin_matrix(record['real'])
    np.testing.assert_allclose(after[:3, 3] - before[:3, 3], before[:3, 0] * -0.008, atol=1e-12)
    assert record['real']['rpy'] == first_record['real']['rpy']
    assert record['manual_offset'] == {'along_wire_mm': -8.0, 'from_id': first}
    cli.main([*GUN_ARGS, 'activate', '--mount', 'tcp', first])
    assert cli.calibration_store.active(mount, robot='test_robot')['calibration_id'] == first


GUN_ARGS = ['--robot', 'test_robot', '--package', 'gun_description', '--flange', 'link6',
            '--flange-axis', '0,0,1', '--camera-parent', 'link5', '--camera-parent', 'link6',
            '--tcp-mount', 'welding_gun_tcp']
BASE = {'calibration_id': 'repo-default', 'parent_link': 'link5', 'child_link': 'camera_base_link',
        'real': {'xyz': '4 5 6', 'rpy': '0 0 0'}, 'nominal': {'xyz': '1 2 3', 'rpy': '0 0 0'}}
CAM = {'calibration_type': 'eye-in-hand', 'robot_effector_frame': 'link5',
       'tracking_base_frame': 'camera_color_optical_frame',
       'acceptance': {'passed': True, 'summary': 'ok', 'checks': [{'name': 'sample_count', 'value': 28}]}}


FEMTO = 'femto_bolt_handeye'


@pytest.fixture
def store(tmp_path, package):
    (package / 'femto_bolt_handeye_default.yaml').write_text(yaml.safe_dump(BASE))
    return tmp_path


def _active(mount):
    return cli.calibration_store.active(mount, robot='test_robot')


def _versions(mount):
    return cli.calibration_store.versions(mount, 'test_robot')


def _cam_yaml(tmp_path, T, name='cal.yaml'):
    q = Rotation.from_matrix(T[:3, :3]).as_quat()
    transform = dict(zip(('tx', 'ty', 'tz'), T[:3, 3].tolist())) | dict(zip(('qx', 'qy', 'qz', 'qw'), q.tolist()))
    return write(tmp_path, name, CAM | {'transform': transform})


def test_camera_real_origin_is_calibration_times_inverse_inner_chain(store):
    T = cli._matrix([-.11, -.03, .01], [.3, -.2, 1.5])
    inner = cli._matrix([.01, .02, .03], [-1.57, 0, -1.57])
    calibration_id, record = cli.apply_camera(GUN, 'femto_bolt', _cam_yaml(store, T), 'real', inner)
    np.testing.assert_allclose(cli._origin_matrix(record['real']) @ inner, T, atol=1e-9)
    assert record['nominal'] == BASE['nominal']  # nominal carried over
    seeded = _versions(FEMTO)[-1]
    assert record['updated'] == ['real'] and record['previous_id'] == seeded['calibrationId']
    assert seeded['label'].startswith('imported from')
    assert record['metrics']['checks'] == {'sample_count': 28}
    assert _active(FEMTO)['calibration_id'] == calibration_id


def test_versions_are_immutable_and_rollback_repoints_current(store):
    mount = FEMTO
    inner = np.eye(4)
    first, _ = cli.apply_camera(GUN, 'femto_bolt', _cam_yaml(store, cli._matrix([.1, 0, 0], [0, 0, 0])),
                                'real', inner)
    second, rec = cli.apply_camera(GUN, 'femto_bolt', _cam_yaml(store, cli._matrix([.1, .005, 0], [0, 0, 0]),
                                                                'b.yaml'), 'real', inner)
    assert rec['previous_id'] == first
    assert rec['delta_from_previous']['real']['translation_mm'] == pytest.approx(5.0)
    assert [v['calibrationId'] for v in _versions(mount)][:2] == [second, first]
    cli.calibration_store.activate(mount, first, 'test_robot')
    assert _active(mount)['calibration_id'] == first
    assert [v['active'] for v in _versions(mount)] == [False, True, False]
    with pytest.raises(ValueError):
        cli.calibration_store.activate(mount, '../../etc', 'test_robot')


def test_camera_on_unknown_link_is_refused(store):
    path = write(store, 'x.yaml', CAM | {'robot_effector_frame': 'link4', 'transform': TCP_V1})
    with pytest.raises(SystemExit, match='link5'):
        cli.apply_camera(GUN, 'femto_bolt', path, 'real', np.eye(4))


def test_camera_moved_to_link6_recomputes_both_origins(store, monkeypatch):
    nominal_inner = cli._matrix([.02, 0, 0], [0, 0, .1])
    monkeypatch.setattr(cli, 'nominal_inner_chain', lambda *_a: nominal_inner)
    T = cli._matrix([.0, -.05, .04], [.2, .1, -1.2])
    inner = cli._matrix([.01, .02, .03], [-1.57, 0, -1.57])
    path = write(store, 'l6.yaml', yaml.safe_load(open(_cam_yaml(store, T))) | {'robot_effector_frame': 'link6'})
    _id, record = cli.apply_camera(GUN, 'femto_bolt', path, 'real', inner)
    assert record['parent_link'] == 'link6' and record['previous_parent_link'] == 'link5'
    assert sorted(record['updated']) == ['nominal', 'real']
    np.testing.assert_allclose(cli._origin_matrix(record['real']) @ inner, T, atol=1e-9)
    np.testing.assert_allclose(cli._origin_matrix(record['nominal']) @ nominal_inner, T, atol=1e-9)
    assert _active(FEMTO)['parent_link'] == 'link6'


def test_sim_calibration_cannot_move_the_camera(store, monkeypatch):
    monkeypatch.setattr(cli, 'nominal_inner_chain', lambda *_a: np.eye(4))
    path = write(store, 'l6.yaml', CAM | {'robot_effector_frame': 'link6', 'transform': TCP_V1})
    with pytest.raises(SystemExit, match='real robot'):
        cli.apply_camera(GUN, 'femto_bolt', path, 'nominal')
    assert _active(FEMTO)['parent_link'] == 'link5'


def test_failed_acceptance_is_refused(tmp_path):
    path = write(tmp_path, 'cal.yaml', {'transform': TCP_V1, 'acceptance': {'passed': False, 'summary': 'x'}})
    with pytest.raises(SystemExit):
        cli.load_calibration(path)
    cli.load_calibration(path, force=True)


def test_missing_acceptance_is_refused_unless_forced_or_manual(tmp_path):
    """No verdict (hand-edited / offline YAML) used to be applied silently."""
    path = write(tmp_path, 'cal.yaml', {'transform': TCP_V1, 'acceptance': None})
    with pytest.raises(SystemExit, match='no acceptance verdict'):
        cli.load_calibration(path)
    cli.load_calibration(path, force=True)
    # Operator-typed values (UR pendant TCP): nothing measured to judge.
    manual = write(tmp_path, 'manual.yaml', {'transform': TCP_V1, 'acceptance': None, 'calibration_mode': 'manual'})
    cli.load_calibration(manual)


def test_tcp_position_and_orientation_sources_are_independent(tcp_store):
    path = write(tcp_store, 'tcp.yaml', {'transform': TCP_V1, 'parent_frame': 'link6'})
    _, measured = cli.apply_tcp(GUN, path)
    # Manual position, orientation still measured.
    _, record = cli.apply_tcp(GUN, path, position_mm=[34.0, -0.3, 105.8])
    np.testing.assert_allclose(np.fromstring(record['real']['xyz'], sep=' '), [0.034, -0.0003, 0.1058])
    assert record['real']['rpy'] == measured['real']['rpy']
    # Measured position, repo-default orientation.
    _, record = cli.apply_tcp(GUN, path, orientation='default')
    assert record['real']['rpy'] == TCP_BASE['real']['rpy']
    assert record['real']['xyz'] == measured['real']['xyz']
    assert record['composition'] == {'position': 'calibration', 'orientation': 'default',
                                     'default_yaml': cli.tcp_default(GUN)}


def test_position_only_yaml_keeps_the_active_orientation(tcp_store):
    path = write(tcp_store, 'tcp.yaml', {'transform': TCP_V1, 'calibration_mode': 'position'})
    _, record = cli.apply_tcp(GUN, path)
    assert record['real']['rpy'] == TCP_BASE['real']['rpy']
    np.testing.assert_allclose(np.fromstring(record['real']['xyz'], sep=' '),
                               [TCP_V1['tx'], TCP_V1['ty'], TCP_V1['tz']])


def test_tcp_cli_position_mm_flag(tcp_store, capsys):
    assert cli.main([*GUN_ARGS, 'tcp', str(tcp_store / 'missing.yaml'), '--position-mm', '30', '0', '110',
                     '--orientation', 'active']) == 0
    record = _active(TCP_MOUNT)
    np.testing.assert_allclose(np.fromstring(record['real']['xyz'], sep=' '), [0.03, 0, 0.11])
    assert record['composition']['position'] == 'manual'


GEMINI_CAM = CAM | {'tracking_base_frame': 'gemini_color_optical_frame'}


@pytest.fixture
def gemini_store(store, package):
    (package / 'gemini_336l_handeye_default.yaml').write_text(yaml.safe_dump(
        BASE | {'calibration_id': 'gemini-default', 'child_link': 'gemini_link'}))
    return store


def test_gemini_real_apply_uses_own_mount_and_driver_root(gemini_store):
    T = cli._matrix([-.06, -.1, -.01], [1.7, 0, -1.56])
    inner = cli._matrix([0, -.024, 0], [-1.5708, 0, -1.5708])
    path = write(gemini_store, 'g.yaml', GEMINI_CAM | {'transform': dict(zip(
        ('tx', 'ty', 'tz', 'qx', 'qy', 'qz', 'qw'),
        [*T[:3, 3].tolist(), *Rotation.from_matrix(T[:3, :3]).as_quat().tolist()]))})
    calibration_id, record = cli.apply_camera(GUN, 'gemini_336l', path, 'real', inner)
    assert record['child_link'] == 'gemini_link' and record['camera'] == 'gemini_336l'
    np.testing.assert_allclose(cli._origin_matrix(record['real']) @ inner, T, atol=1e-9)
    assert _active('gemini_336l_handeye')['calibration_id'] == calibration_id
    # The Femto store is untouched.
    assert _versions(FEMTO) == []


def test_gemini_root_from_optical_prefix():
    assert cli.camera_root('gemini_336l', 'gemini_color_optical_frame', 'gemini_link') == 'gemini_link'
    assert cli.camera_root('gemini_336l', 'camera_color_optical_frame', 'gemini_link') == 'camera_link'
    assert cli.camera_root('femto_bolt', 'camera_color_optical_frame', 'camera_base_link') == 'camera_base_link'
    with pytest.raises(SystemExit):
        cli.camera_root('gemini_336l', 'oak_rgb_camera_frame', 'gemini_link')


@pytest.mark.skipif(shutil.which('xacro') is None, reason='xacro not on PATH')
def test_gemini_nominal_chain_matches_vendor_colour_offset():
    m = cli.nominal_inner_chain('gemini_336l', 'camera_color_optical_frame', 'camera_link')
    np.testing.assert_allclose(m[:3, 3], [0, -0.02375, 0], atol=1e-9)
    # Optical z (viewing direction) = camera_link +X.
    np.testing.assert_allclose(m[:3, 2], [1, 0, 0], atol=1e-3)
