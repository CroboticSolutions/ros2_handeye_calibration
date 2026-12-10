"""The shared wrist-camera macro (urdf/wrist_camera.xacro) on every robot that uses it:
each camera with a <camera>_handeye_default.yaml in the robot's package mounts on that
robot's flange."""
import glob
import os
import subprocess
import xml.etree.ElementTree as ET

import pytest

from hand_eye_calibration import robot_mounts

# robot: (package, real-robot xacro, extra xacro args, SRDF package, SRDF file)
ROBOTS = {
    'lara8': ('lara8_weld_bringup', 'urdf/lara8_weld.urdf.xacro', ('runtime:=real', 'torch:=mtb500i'),
              'lara8_weld_bringup', 'srdf/lara8_weld_real.srdf'),
    'arcmate100ic': ('arcmate100ic_weld_bringup', 'urdf/arcmate100ic_weld_real.urdf.xacro', (),
                     'arcmate100ic_weld_bringup', 'srdf/arcmate100ic_weld_real.srdf'),
    'ur10': ('ur_weld_bringup', 'urdf/ur10_weld_real.urdf.xacro', (),
             'ur_weld_bringup', 'srdf/ur10_weld.srdf'),
    'crx10ia_l': ('crx_description', 'urdf/crx10ia_l/crx10ia_l.xacro', (),
                  'crx10ia_l_moveit_config', 'config/crx10ia_l.srdf'),
}


def _share(package):
    result = subprocess.run(['ros2', 'pkg', 'prefix', package], capture_output=True, text=True)
    return os.path.join(result.stdout.strip(), 'share', package) if result.returncode == 0 else None


def _cases():
    for robot, (package, *_rest) in ROBOTS.items():
        share = _share(package)
        if share is None:
            continue
        for path in sorted(glob.glob(f'{share}/config/calibration/*_handeye_default.yaml')):
            yield robot, os.path.basename(path)[:-len('_handeye_default.yaml')]


CASES = list(_cases())
pytestmark = pytest.mark.skipif(not CASES, reason='needs the robot description overlays (xacro)')


def _urdf(robot, camera, monkeypatch):
    monkeypatch.setenv('ARMS_CALIBRATION_DIR', '/nonexistent')
    package, xacro_file, args, *_srdf = ROBOTS[robot]
    return subprocess.run(['xacro', f'{_share(package)}/{xacro_file}', *args, f'wrist_camera:={camera}'],
                          capture_output=True, text=True)


def _tree(urdf):
    root = ET.fromstring(urdf)
    parents = {j.find('child').get('link'): (j.find('parent').get('link'), j.get('type'))
               for j in root.findall('joint')}
    colliding = {link.get('name') for link in root.findall('link') if link.find('collision') is not None}
    return parents, colliding


@pytest.mark.parametrize('robot,camera', CASES)
def test_camera_with_a_default_mounts_on_the_robot_flange(robot, camera, monkeypatch):
    result = _urdf(robot, camera, monkeypatch)
    assert result.returncode == 0, result.stderr
    parents, _colliding = _tree(result.stdout)
    flange, camera_root = robot_mounts.camera_links(ROBOTS[robot][0], camera)
    assert parents[camera_root][0] == flange


@pytest.mark.parametrize('robot,camera', CASES)
def test_srdf_allows_the_camera_against_everything_rigid_on_the_flange(robot, camera, monkeypatch):
    """The camera cannot move relative to the torch or the last arm link, so every such pair
    must be disabled in the SRDF: a calibrated mount close to the torch would otherwise put
    the start state in collision."""
    srdf_share = _share(ROBOTS[robot][3])
    if srdf_share is None:
        pytest.skip(f'{ROBOTS[robot][3]} is not built')
    result = _urdf(robot, camera, monkeypatch)
    assert result.returncode == 0, result.stderr
    parents, colliding = _tree(result.stdout)
    flange, camera_root = robot_mounts.camera_links(ROBOTS[robot][0], camera)

    def rigid_ancestors(link):
        """link, then its ancestors up to and including the first one behind a moving joint."""
        chain = [link]
        while chain[-1] in parents and parents[chain[-1]][1] == 'fixed':
            chain.append(parents[chain[-1]][0])
        return chain

    body = rigid_ancestors(flange)[-1]  # the arm link that carries the flange
    rigid = {link for link in colliding if body in rigid_ancestors(link)}
    camera_links = {link for link in rigid if camera_root in rigid_ancestors(link)}
    assert camera_links, f'no collision link under {camera_root}'
    disabled = {frozenset((d.get('link1'), d.get('link2')))
                for d in ET.parse(f'{srdf_share}/{ROBOTS[robot][4]}').getroot().findall('disable_collisions')}
    missing = sorted(f'{cam} <-> {other}' for cam in camera_links for other in rigid - camera_links
                     if frozenset((cam, other)) not in disabled)
    assert not missing, f'{ROBOTS[robot][4]} lacks disable_collisions for: {missing}'


def test_every_robot_takes_the_gemini_and_the_d435():
    for robot in ROBOTS:
        if _share(ROBOTS[robot][0]) is not None:
            assert {'gemini_336l', 'realsense_d435'} <= {c for r, c in CASES if r == robot}


def test_unknown_camera_is_an_error_not_a_bare_flange(monkeypatch):
    robot = CASES[0][0]
    result = _urdf(robot, 'no_such_camera', monkeypatch)
    assert result.returncode != 0 and 'unsupported camera' in result.stderr
