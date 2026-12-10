import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import Node


def _launch_calibration_setup(context, *_args, **_kwargs):
    lc = context.launch_configurations
    use_sim_str = lc.get('use_sim_time', 'false').lower()
    piper_sim = lc['image_topic'].startswith('/piper/camera/')
    use_sim_time = piper_sim or use_sim_str in ('true', '1', 'yes')

    # ChArUco board detector: detects the printed board, publishes its pose as
    # TF (tracking_base_frame -> tracking_marker_frame) plus a chessboard_visible
    # Bool for the GUI. Replaces the external single-ArUco-marker detector.
    charuco_detector = Node(
        package='hand_eye_calibration',
        executable='charuco_detector',
        name='charuco_detector',
        output='screen',
        parameters=[
            {'use_sim_time': use_sim_time},
            {'image_topic': lc['image_topic']},
            {'camera_info_topic': lc['camera_info_topic']},
            {'board_frame': lc['tracking_marker_frame']},
            {'camera_optical_frame': lc['tracking_base_frame']},
            {'squares_x': int(lc['squares_x'])},
            {'squares_y': int(lc['squares_y'])},
            {'square_length_m': float(lc['square_length_m'])},
            {'marker_length_m': float(lc['marker_length_m'])},
            {'aruco_dictionary': lc['aruco_dictionary']},
        ],
    )

    # Collector: looks up robot + board TF on capture_point, runs hand-eye solve,
    # saves YAML on save_calibration.
    calibration_node = Node(
        package='hand_eye_calibration',
        executable='hand_eye_calibration',
        name='hand_eye_calibration',
        output='screen',
        parameters=[
            {'use_sim_time': use_sim_time},
            {'tracking_base_frame': lc['tracking_base_frame']},
            {'tracking_marker_frame': lc['tracking_marker_frame']},
            {'robot_base_frame': lc['robot_base_frame']},
            {'robot_effector_frame': lc['robot_effector_frame']},
            {'robot_motion_tip_frame': lc['robot_motion_tip_frame']},
            {'touchoff_tcp_frame': lc['touchoff_tcp_frame']},
            {'calibration_type': lc['calibration_type']},
            {'calibration_file': lc['calibration_file']},
            {'auto_enabled': lc.get('auto_enabled', 'auto').lower() == 'true' or (lc.get('auto_enabled', 'auto') == 'auto' and piper_sim)},
            {'auto_check_collisions': lc['auto_check_collisions'].lower() == 'true'},
            {'auto_group': lc['auto_group']},
            {'auto_controller': lc['auto_controller']},
            {'auto_max_position_sigma_m': float(lc['auto_max_position_sigma_m'])},
            {'auto_min_training_samples': int(lc['auto_min_training_samples'])},
            {'auto_max_training_samples': int(lc['auto_max_training_samples'])},
            {'auto_validation_views': int(lc['auto_validation_views'])},
            {'intrinsic_return_to_base': lc['intrinsic_return_to_base'].lower() == 'true'},
            {'auto_heartbeat_timeout_s': float(lc['auto_heartbeat_timeout_s'])},
            {'auto_max_camera_excursion_m': float(lc['auto_max_camera_excursion_m'])},
            {'auto_max_view_tilt_deg': float(lc['auto_max_view_tilt_deg'])},
            {'auto_max_view_roll_deg': float(lc['auto_max_view_roll_deg'])},
            {'auto_max_arm_joint_change_deg': float(lc['auto_max_arm_joint_change_deg'])},
            {'auto_max_wrist_joint_change_deg': float(lc['auto_max_wrist_joint_change_deg'])},
            {'auto_view_motion_tolerance': float(lc['auto_view_motion_tolerance'])},
            {'ik_backend': lc['ik_backend']},
            {'camera_latency_s': float(lc['camera_latency_s'])},
            {'solver': lc['solver']},
            {'acceptance_mode': lc['acceptance_mode']},
            {'dataset_dir': os.path.expanduser(lc['dataset_dir'])},
            {'pointcloud_topic': lc['pointcloud_topic']},
            {'image_topic': lc['image_topic']},
            {'depth_topic': lc['depth_topic']},
            {'depth_info_topic': lc['depth_info_topic']},
            {'camera_info_topic': lc['camera_info_topic']},
            {'marker_size': float(lc['square_length_m'])},
            {'squares_x': int(lc['squares_x'])},
            {'squares_y': int(lc['squares_y'])},
            {'square_length_m': float(lc['square_length_m'])},
        ],
    )
    return [charuco_detector, calibration_node]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                'calibration_file',
                default_value=os.path.expanduser('~/.ros/hand_eye_calibration.yaml'),
                description='Path to save/load hand-eye calibration YAML',
            ),
            DeclareLaunchArgument(
                'tracking_base_frame',
                default_value='',
                description=(
                    'Camera optical frame in TF (must exist); the GUI passes the active '
                    "camera's (CameraTopicProfile). Verify with: ros2 run tf2_ros tf2_monitor"
                ),
            ),
            DeclareLaunchArgument(
                'tracking_marker_frame',
                default_value='charuco_board',
                description='Frame the ChArUco detector broadcasts for the board pose',
            ),
            DeclareLaunchArgument(
                'robot_base_frame',
                default_value='',
                description='Robot base frame (required; the GUI passes RobotFrames.base)',
            ),
            DeclareLaunchArgument(
                'robot_effector_frame',
                default_value='',
                description='Robot link the camera is mounted on, required (the GUI passes the '
                            "robot's camera mount link)",
            ),
            DeclareLaunchArgument(
                'robot_motion_tip_frame',
                default_value='',
                description='End of the moved joint chain; empty uses robot_effector_frame '
                            '(set link6 when the camera is mounted on link5)',
            ),
            DeclareLaunchArgument(
                'touchoff_tcp_frame',
                default_value='',
                description="The robot's TCP link that touch-off validation reads "
                            '(the GUI passes hardware_registry.tcp_link); empty = touch-off refuses',
            ),
            DeclareLaunchArgument(
                'calibration_type',
                default_value='eye-in-hand',
                description='Options are eye-in-hand or eye-on-base',
            ),
            DeclareLaunchArgument(
                'image_topic',
                default_value='/oak/rgb/image_raw',
                description='RGB image topic the ChArUco detector subscribes to',
            ),
            DeclareLaunchArgument(
                'camera_info_topic',
                default_value='/oak/rgb/camera_info',
                description='CameraInfo topic providing intrinsics for board pose',
            ),
            DeclareLaunchArgument(
                'squares_x',
                default_value='13',
                description='ChArUco squares in X (printed board is 13 wide x 9 high; X/Y are not swappable)',
            ),
            DeclareLaunchArgument(
                'squares_y',
                default_value='9',
                description='ChArUco squares in Y (printed board is 13 wide x 9 high; X/Y are not swappable)',
            ),
            DeclareLaunchArgument(
                'square_length_m',
                default_value='0.015',
                description='ChArUco square length in meters (15 mm board)',
            ),
            DeclareLaunchArgument(
                'marker_length_m',
                default_value='0.011',
                description='ChArUco marker length in meters (11 mm)',
            ),
            DeclareLaunchArgument(
                'aruco_dictionary',
                default_value='DICT_4X4_100',
                description=(
                    'ArUco dictionary of the printed board. A 13x9 board needs 58 markers, '
                    'so DICT_4X4_50 is too small; default DICT_4X4_100. Change to match your print.'
                ),
            ),
            DeclareLaunchArgument(
                'use_sim_time',
                default_value='false',
                description='true only when using Gazebo/sim and /clock is published; false for real robots',
            ),
            DeclareLaunchArgument('ik_backend', default_value='ssik',
                                  description="Analytic IK of the six-joint view pool (arm_ik): eaik (UR), ssik (CRX), "
                                              "closed_form (PiPER); 'service' = no analytic pool (local sampler)"),
            DeclareLaunchArgument('auto_group', default_value='', description='MoveIt group; empty discovers the group matching the robot chain'),
            DeclareLaunchArgument('auto_controller', default_value='', description='FollowJointTrajectory action; empty discovers the active chain controller'),
            DeclareLaunchArgument('auto_enabled', default_value='auto', description='Enable automatic eye-in-hand calibration'),
            DeclareLaunchArgument('auto_check_collisions', default_value='true', description='Check joint paths against the MoveIt scene before motion'),
            DeclareLaunchArgument('pointcloud_topic', default_value='', description='Optional cloud topic for preflight diagnostics'),
            DeclareLaunchArgument('depth_topic', default_value='', description='Depth image for the depth calibration sweep (colour-aligned, or native with depth_info_topic)'),
            DeclareLaunchArgument('depth_info_topic', default_value='', description='CameraInfo of a native (not colour-aligned) depth_topic'),
            DeclareLaunchArgument('auto_max_position_sigma_m', default_value='0.002', description='Maximum bootstrap position uncertainty (1 sigma, metres) for automatic saving'),
            DeclareLaunchArgument('intrinsic_return_to_base', default_value='false', description='Return along a planned path to the reference pose between captures (Intrinsic dress-pack option; doubles motion)'),
            DeclareLaunchArgument('auto_validation_views', default_value='3', description='Held-out poses collected after training; never used in the solve'),
            DeclareLaunchArgument('auto_heartbeat_timeout_s', default_value='0.0', description='>0: stop automatic motion when the GUI heartbeat is silent this long (GUI passes 3)'),
            DeclareLaunchArgument('auto_max_camera_excursion_m', default_value='0.30', description='Maximum camera displacement of targeted views from the starting view'),
            DeclareLaunchArgument('auto_max_view_tilt_deg', default_value='35.0', description='Maximum optical-axis tilt of main views from the starting view (deg)'),
            DeclareLaunchArgument('auto_max_view_roll_deg', default_value='45.0', description='Maximum roll about the optical axis of main views from the starting view (deg)'),
            DeclareLaunchArgument('auto_max_arm_joint_change_deg', default_value='45.0', description='Maximum change of the first three joints from the starting pose (deg)'),
            DeclareLaunchArgument('auto_max_wrist_joint_change_deg', default_value='60.0', description='Maximum change of the wrist joints from the starting pose (deg)'),
            DeclareLaunchArgument('auto_view_motion_tolerance', default_value='0.0', description='Views within this fraction of the best observability gain: the smallest joint move wins'),
            DeclareLaunchArgument('camera_latency_s', default_value='-1.0', description='<0 measures camera latency from image stamps; >=0 fixes it'),
            DeclareLaunchArgument('solver', default_value='intrinsic_reprojection', description='intrinsic_reprojection (Shah + joint pose fit, then robust corner-pixel fit with outlier-view rejection) or intrinsic_pose (pose fit only)'),
            DeclareLaunchArgument('acceptance_mode', default_value='enforce', description='enforce: failing results go to <file>.rejected.yaml; warn: saved with a warning'),
            DeclareLaunchArgument('dataset_dir', default_value='~/.ros/hand_eye_calibration_runs', description='Raw dataset of every save/failed run'),
            DeclareLaunchArgument('auto_min_training_samples', default_value='12', description='Intrinsic: main poses after eight initial poses; legacy: minimum training poses'),
            DeclareLaunchArgument('auto_max_training_samples', default_value='30', description='Maximum training poses; continue until quality passes, then collect held-out views'),
            OpaqueFunction(function=_launch_calibration_setup),
        ]
    )
