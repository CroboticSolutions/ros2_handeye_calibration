import os

from glob import glob
from setuptools import setup

package_name = 'hand_eye_calibration'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/hand_eye_calibration', ['THIRD_PARTY_NOTICES.md', 'LICENSE.intrinsic']),
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Install under share/<pkg>/launch/ only so `ros2 launch` does not find duplicates
        # (flat install + launch/ subfolder both matched calibration.launch.py).
        (
            os.path.join('share', package_name, 'launch'),
            glob(os.path.join('launch', '*launch.[pxy][yma]*')),
        ),
        # Shared wrist-camera xacro: $(find hand_eye_calibration)/urdf/wrist_camera.xacro.
        (os.path.join('share', package_name, 'urdf'), glob(os.path.join('urdf', '*.xacro'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='TODO',
    maintainer_email='todo@todo.todo',
    description='Minimal ROS2 hand-eye calibration package',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'hand_eye_calibration = hand_eye_calibration.node:main',
            'charuco_detector = hand_eye_calibration.charuco_detector:main',
            'hand_eye_calibration_publisher = hand_eye_calibration.publish_node:main',
            'handeye_depthai_mount_args = hand_eye_calibration.depthai_mount_cli:main',
            'handeye_realsense_mount_args = hand_eye_calibration.realsense_mount_cli:main',
            'tool_tcp_calibration = hand_eye_calibration.pivot_calibration_node:main',
            'tool_tcp_calibration_publisher = hand_eye_calibration.pivot_publish_node:main',
            'handeye_intrinsic_solve = hand_eye_calibration.intrinsic_offline_cli:main',
            'handeye_offline_solve = hand_eye_calibration.offline_solve_cli:main',
            'handeye_welding_gun_apply = hand_eye_calibration.welding_gun_apply_cli:main',
            'handeye_crx_apply = hand_eye_calibration.crx_apply_cli:main',
            'active_calibration_publisher = hand_eye_calibration.active_calibration_node:main',
            'tcp_offline_solve = hand_eye_calibration.tcp_offline_solve_cli:main',
        ],
    },
)
