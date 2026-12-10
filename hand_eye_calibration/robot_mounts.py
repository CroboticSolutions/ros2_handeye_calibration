"""Repo-default mount YAMLs of each robot, and the file a launch should load for a mount.

One place for what the launch files (robot packages), calibration_apply and the GUI all
need to agree on. Every function takes the package that holds the robot's
``config/calibration/*_default.yaml``: the robot's own launch files know it, the GUI has it
in its hardware registry. Nothing here maps a robot to its package.

  * which wrist cameras a robot has: every ``<camera>_handeye_default.yaml`` in that
    directory (the placeholder mount on that robot's flange). The camera models
    themselves are robot-independent (urdf/wrist_camera.xacro);
  * the mount's links: ``parent_link`` (the robot's flange link) and ``child_link`` (the
    camera root) of that default YAML;
  * the file to load: the store's active version
    (~/.ros/calibration/<robot>/<mount>/current.yaml, calibration_store.py), else the
    repo default.

To add a robot: its default YAMLs. To add a camera to a robot: its
``<camera>_handeye_default.yaml``.
"""
import os

import yaml

from hand_eye_calibration import calibration_store

HANDEYE_DEFAULT_SUFFIX = '_handeye_default.yaml'



def defaults_dir(package):
    """Installed ``<package>/config/calibration``. No source-tree fallback: the launch
    files read install/, so a default taken from src/ could describe a different model."""
    from ament_index_python.packages import get_package_share_directory

    return os.path.join(get_package_share_directory(package), 'config', 'calibration')


def default_file(package, name):
    return os.path.join(defaults_dir(package), name)


def camera_mounts(package):
    """Real-robot wrist cameras of the robot in ``package``: {camera: store mount}."""
    return {name[:-len(HANDEYE_DEFAULT_SUFFIX)]: name[:-len('_default.yaml')]
            for name in sorted(os.listdir(defaults_dir(package)))
            if name.endswith(HANDEYE_DEFAULT_SUFFIX)}


def camera_mount(camera):
    return f'{camera}_handeye'


def camera_default(package, camera):
    return default_file(package, f'{camera}{HANDEYE_DEFAULT_SUFFIX}')


def camera_links(package, camera):
    """(parent_link, child_link) of the camera mount on this robot, from its default YAML."""
    path = camera_default(package, camera)
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    missing = [key for key in ('parent_link', 'child_link') if not data.get(key)]
    if missing:
        raise ValueError(f'{path} has no {" / ".join(missing)}')
    return data['parent_link'], data['child_link']


def calibration_file(package, robot, mount, default_name):
    """Active store version of ``mount`` for ``robot`` (store robot id; a launch of one of
    several arms of a model passes calibration_store.robot_or_env(model)), else the
    package's repo default."""
    if not robot:
        raise ValueError(f'No calibration store robot given for {mount} of {package}.')
    return calibration_store.resolve(mount, default_file(package, default_name), robot)


def check_camera(wrist_camera, cameras, what='wrist_camera'):
    """Raise unless ``wrist_camera`` is one of ``cameras`` or ``none``."""
    if wrist_camera not in (*cameras, 'none'):
        raise RuntimeError(f'unsupported {what}={wrist_camera!r}; expected '
                           f'{" | ".join((*cameras, "none"))}')


def resolve_camera(package, robot, wrist_camera, camera_calibration=''):
    """Camera mount YAML for a launch: an explicit file wins, else store/default
    ('' without a camera). An unknown camera is an error, not a bare flange."""
    mounts = camera_mounts(package)
    check_camera(wrist_camera, mounts)
    if not camera_calibration and wrist_camera in mounts:
        camera_calibration = calibration_file(
            package, robot, mounts[wrist_camera], f'{wrist_camera}{HANDEYE_DEFAULT_SUFFIX}')
    return camera_calibration
