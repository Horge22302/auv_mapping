import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    namespace = LaunchConfiguration("namespace")
    world_name = LaunchConfiguration("world_name")
    x = LaunchConfiguration("x")
    y = LaunchConfiguration("y")
    z = LaunchConfiguration("z")
    paused = LaunchConfiguration("paused")
    use_rviz = LaunchConfiguration("use_rviz")
    use_emulator = LaunchConfiguration("use_emulator")
    use_mapper = LaunchConfiguration("use_mapper")
    use_kinematic_controller = LaunchConfiguration("use_kinematic_controller")

    dave_demos_share = get_package_share_directory("dave_demos")
    dave_robot_launch = os.path.join(
        dave_demos_share,
        "launch",
        "dave_robot.launch.py"
    )

    delayed_nodes = TimerAction(
        period=6.0,
        actions=[
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="base_to_mechanical_sonar_tf",
                arguments=[
                    "--x", "0",
                    "--y", "0",
                    "--z", "0.13",
                    "--roll", "0",
                    "--pitch", "0",
                    "--yaw", "1.5708",
                    "--frame-id", "base_link",
                    "--child-frame-id", "mechanical_sonar_link",
                ],
                output="screen"
            ),

            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="world_to_raw_sonar_tf",
                arguments=[
                    "--x", "0",
                    "--y", "0",
                    "--z", "0",
                    "--roll", "0",
                    "--pitch", "0",
                    "--yaw", "0",
                    "--frame-id", "world",
                    "--child-frame-id",
                    "glider_slocum_mechanical_sonar/mechanical_sonar_link/mechanical_sonar_raw_360",
                ],
                output="screen"
            ),

            Node(
                package="auv_mapping",
                executable="kinematic_glider_controller",
                name="kinematic_glider_controller",
                output="screen",
                parameters=[{
                    "world_name": "oceans_waves",
                    "model_name": "glider_slocum_mechanical_sonar",

                    "odom_topic": "/model/glider_slocum_mechanical_sonar/odometry_fixed",
                    "point_goal_topic": "/selected_frontier_goal",
                    "pose_goal_topic": "/goal_pose",

                    "frame_id": "world",
                    "child_frame_id": "base_link",

                    "update_rate_hz": 2.0,

                    "initial_x": 4.0,
                    "initial_y": 0.0,
                    "initial_z": -1.5,
                    "initial_yaw": 0.0,

                    "motion_mode": "demo_waypoints",

                    "goal_tolerance": 0.45,
                    "slowdown_distance": 1.5,

                    "max_forward_speed": 0.15,
                    "min_forward_speed": 0.05,
                    "forward_kp": 0.35,

                    "max_yaw_rate": 0.35,
                    "yaw_kp": 1.0,
                    "max_yaw_error_for_forward_motion": 0.25,

                    "forward_axis_offset_rad": 1.57079632679,
                }],
                condition=IfCondition(use_kinematic_controller)
            ),

            Node(
                package="auv_mapping",
                executable="mechanical_scan_emulator",
                name="mechanical_scan_emulator",
                output="screen",
                parameters=[{
                    "input_scan_topic": "/model/glider_slocum_mechanical_sonar/mechanical_sonar_raw_360",
                    "output_scan_topic": "/model/glider_slocum_mechanical_sonar/scanning_sonar",
                    "frame_id": "mechanical_sonar_link",

                    "sweep_rate_deg_s": 30.0,
                    "beam_width_deg": 6.0,
                    "output_samples": 7,
                    "publish_rate_hz": 10.0,

                    "scan_min_angle_deg": -180.0,
                    "scan_max_angle_deg": 180.0,
                }],
                condition=IfCondition(use_emulator)
            ),

            Node(
                package="auv_mapping",
                executable="fixed_odometry_publisher",
                name="fixed_odometry_publisher",
                output="screen",
                parameters=[{
                    "odom_topic": "/model/glider_slocum_mechanical_sonar/odometry_fixed",
                    "frame_id": "world",
                    "child_frame_id": "base_link",
                    "x": 4.0,
                    "y": 0.0,
                    "z": -1.5,
                    "yaw": 0.0,
                    "publish_rate_hz": 20.0,
                }]
            ),

            Node(
                package="auv_mapping",
                executable="laserscan_mapper",
                name="laserscan_mapper",
                output="screen",
                parameters=[{
                    "map_frame": "world",
                    "pose_topic": "/model/glider_slocum_mechanical_sonar/odometry_fixed",
                    "scan_topic": "/model/glider_slocum_mechanical_sonar/scanning_sonar",
                    "map_topic": "/map",

                    "grid_size": 400,
                    "resolution": 0.5,

                    "max_mapping_range": 12.0,
                    "min_valid_hit_range": 0.3,
                    "beam_step": 1,

                    "logodds_free": -0.35,
                    "logodds_occ": 0.85,
                    "logodds_min": -4.0,
                    "logodds_max": 4.0,

                    "free_threshold": -0.4,
                    "occupied_threshold": 0.7,

                    "use_inf_as_free": True,
                    "mark_hits_as_occupied": True,
                    "ignore_near_hits": False,
                }],
                condition=IfCondition(use_mapper)
            ),

            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="screen",
                condition=IfCondition(use_rviz)
            ),
        ]
    )

    return LaunchDescription([
        SetEnvironmentVariable("QT_X11_NO_MITSHM", "1"),
        SetEnvironmentVariable("XDG_RUNTIME_DIR", "/tmp/runtime-root"),
        SetEnvironmentVariable("LIBGL_ALWAYS_SOFTWARE", "1"),

        SetEnvironmentVariable(
            "GZ_SIM_RESOURCE_PATH",
            "/root/dave_ros2_ws/src/dave/models/dave_robot_models:"
            "/root/dave_ros2_ws/src/dave/models/dave_sensor_models:"
            "/root/dave_ros2_ws/src/dave/models/dave_worlds:"
            "/root/dave_ros2_ws/install/dave_robot_models/share/dave_robot_models:"
            "/root/dave_ros2_ws/install/dave_worlds/share/dave_worlds"
        ),

        SetEnvironmentVariable(
            "GZ_SIM_SYSTEM_PLUGIN_PATH",
            "/root/dave_ros2_ws/install/dave_gz_sensor_plugins/lib/dave_gz_sensor_plugins:"
            "/root/dave_ros2_ws/install/dave_gz_model_plugins/lib/dave_gz_model_plugins:"
            "/root/dave_ros2_ws/install/dave_gz_world_plugins/lib"
        ),

        DeclareLaunchArgument("namespace", default_value="glider_slocum_mechanical_sonar"),
        DeclareLaunchArgument("world_name", default_value="dave_ocean_waves"),
        DeclareLaunchArgument("x", default_value="4.0"),
        DeclareLaunchArgument("y", default_value="0.0"),
        DeclareLaunchArgument("z", default_value="-1.5"),
        DeclareLaunchArgument("paused", default_value="false"),

        DeclareLaunchArgument("use_rviz", default_value="true"),
        DeclareLaunchArgument("use_emulator", default_value="true"),
        DeclareLaunchArgument("use_mapper", default_value="true"),
        DeclareLaunchArgument("use_kinematic_controller", default_value="false"),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(dave_robot_launch),
            launch_arguments={
                "namespace": namespace,
                "world_name": world_name,
                "x": x,
                "y": y,
                "z": z,
                "paused": paused,
            }.items()
        ),

        delayed_nodes,
    ])
