"""robot_mounts: one list of a robot's wrist cameras and mount links for the launch files,
calibration_apply and the GUI."""
import pytest

from hand_eye_calibration import calibration_apply as cli
from hand_eye_calibration import robot_mounts

ROBOT = cli.Robot(store='lara8', package='any_bringup')


@pytest.fixture
def package(tmp_path, monkeypatch):
    calibration = tmp_path / 'config' / 'calibration'
    calibration.mkdir(parents=True)
    (calibration / 'gemini_336l_handeye_default.yaml').write_text(
        'parent_link: my_flange\nchild_link: gemini_link\nreal: {xyz: "0 0 0", rpy: "0 0 0"}\n')
    (calibration / 'welding_tcp_default.yaml').write_text('real: {}\n')
    import ament_index_python.packages as packages
    monkeypatch.setattr(packages, 'get_package_share_directory', lambda _package: str(tmp_path))
    monkeypatch.setenv('ARMS_CALIBRATION_DIR', str(tmp_path / 'store'))
    return tmp_path


def test_cameras_and_links_come_from_the_default_yamls(package):
    assert robot_mounts.camera_mounts('any_bringup') == {'gemini_336l': 'gemini_336l_handeye'}
    assert robot_mounts.camera_links('any_bringup', 'gemini_336l') == ('my_flange', 'gemini_link')


def test_resolve_camera_prefers_the_store_and_rejects_unknown_cameras(package):
    default = str(package / 'config' / 'calibration' / 'gemini_336l_handeye_default.yaml')
    assert robot_mounts.resolve_camera('any_bringup', 'robo', 'gemini_336l') == default
    assert robot_mounts.resolve_camera('any_bringup', 'robo', 'none') == ''
    assert robot_mounts.resolve_camera('any_bringup', 'robo', 'gemini_336l', '/x.yaml') == '/x.yaml'
    current = package / 'store' / 'robo' / 'gemini_336l_handeye' / 'current.yaml'
    current.parent.mkdir(parents=True)
    current.write_text('real: {}\n')
    assert robot_mounts.resolve_camera('any_bringup', 'robo', 'gemini_336l') == str(current)
    with pytest.raises(RuntimeError, match='unsupported wrist_camera'):
        robot_mounts.resolve_camera('any_bringup', 'robo', 'realsense_d435')


def test_default_without_links_is_an_error(package):
    (package / 'config' / 'calibration' / 'femto_bolt_handeye_default.yaml').write_text('real: {}\n')
    with pytest.raises(ValueError, match='parent_link'):
        robot_mounts.camera_links('any_bringup', 'femto_bolt')


def test_cli_takes_the_camera_links_of_the_robot(package):
    assert cli.camera_links(ROBOT, 'gemini_336l') == ('my_flange', 'gemini_link')
    with pytest.raises(SystemExit, match='Unsupported wrist camera'):
        cli.camera_links(ROBOT, 'realsense_d435')
    with pytest.raises(SystemExit, match='--package'):
        cli.Robot(store='lara8', package='')


def test_cli_refuses_a_tcp_for_a_robot_without_a_store_tcp(package):
    (package / 'config' / 'calibration' / 'welding_tcp_default.yaml').unlink()
    with pytest.raises(SystemExit, match='no store TCP'):
        cli.offset_tcp(ROBOT, 1.0)


def test_store_robot_is_never_guessed(monkeypatch):
    """No robot and no $ARMS_ROBOT_ID: an error, not the PiPER store."""
    import pytest
    from hand_eye_calibration import calibration_store

    monkeypatch.delenv('ARMS_ROBOT_ID', raising=False)
    with pytest.raises(ValueError, match='ARMS_ROBOT_ID'):
        calibration_store.robot_id()
    assert calibration_store.robot_id('lara8') == 'lara8'
    assert calibration_store.robot_or_env('piper') == 'piper'
    monkeypatch.setenv('ARMS_ROBOT_ID', 'piper_2')
    assert calibration_store.robot_id() == 'piper_2'
    assert calibration_store.robot_or_env('piper') == 'piper_2'


def test_calibration_file_needs_the_robot(package):
    """No robot -> package table any more: the launch passes its store robot."""
    with pytest.raises(ValueError, match='No calibration store robot'):
        robot_mounts.calibration_file('any_bringup', None, 'gemini_336l_handeye',
                                      'gemini_336l_handeye_default.yaml')
