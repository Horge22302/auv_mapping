from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction, ExecuteProcess, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    target_z     = LaunchConfiguration("target_z")
    vert_sign    = LaunchConfiguration("vertical_sign")
    model_file   = LaunchConfiguration("model_file")
    world_file   = LaunchConfiguration("world_file")
    use_gui      = LaunchConfiguration("use_gui")
    spawn_x      = LaunchConfiguration("spawn_x")
    spawn_y      = LaunchConfiguration("spawn_y")
    spawn_z      = LaunchConfiguration("spawn_z")

    return LaunchDescription([
        DeclareLaunchArgument("target_z",       default_value="-90.0"),
        DeclareLaunchArgument("vertical_sign",  default_value="-1.0"),
        DeclareLaunchArgument("use_gui",        default_value="true"),
        DeclareLaunchArgument("spawn_x",        default_value="17.62"),
        DeclareLaunchArgument("spawn_y",        default_value="-4.82"),
        DeclareLaunchArgument("spawn_z",        default_value="-90.0"),
        DeclareLaunchArgument(
            "model_file",
            default_value="/root/ros2_auv_ws/models/bluerov2_heavy_mech_sonar/model.sdf"),
        DeclareLaunchArgument(
            "world_file",
            default_value="/root/dave_ros2_ws/install/dave_worlds/share/dave_worlds/worlds/dave_ocean_waves.world"),

        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH",
            "/root/dave_ros2_ws/src/dave/models/dave_robot_models:"
            "/root/dave_ros2_ws/src/dave/models/dave_sensor_models:"
            "/root/dave_ros2_ws/src/dave/models/dave_worlds:"
            "/root/dave_ros2_ws/install/dave_robot_models/share/dave_robot_models:"
            "/root/dave_ros2_ws/install/dave_worlds/share/dave_worlds"),
        SetEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH",
            "/root/dave_ros2_ws/install/dave_gz_sensor_plugins/lib/dave_gz_sensor_plugins:"
            "/root/dave_ros2_ws/install/dave_gz_model_plugins/lib/dave_gz_model_plugins:"
            "/root/dave_ros2_ws/install/dave_gz_world_plugins/lib"),

        # ── 1. Gazebo ─────────────────────────────────────
        ExecuteProcess(
            cmd=["gz", "sim", world_file, "-r", "--force-version", "8"],
            output="screen"),

        # ── 2. BlueROV2 spawnen (t=3s) ────────────────────
        TimerAction(period=3.0, actions=[
            Node(
                package="ros_gz_sim", executable="create",
                name="spawn_bluerov2",
                arguments=["-name","bluerov2_heavy","-file",model_file,
                            "-x",spawn_x,"-y",spawn_y,"-z",spawn_z],
                output="screen"),
        ]),

        # ── 3. Bridge + Controller (t=6s) ─────────────────
        TimerAction(period=6.0, actions=[
            Node(
                package="ros_gz_bridge", executable="parameter_bridge",
                name="bluerov_bridge",
                arguments=[
                    "/model/bluerov2_heavy/odometry@nav_msgs/msg/Odometry@gz.msgs.Odometry",
                    "/model/bluerov2_heavy/imu@sensor_msgs/msg/Imu@gz.msgs.IMU",
                    "/model/bluerov2_heavy/mechanical_sonar_raw_360@sensor_msgs/msg/LaserScan@gz.msgs.LaserScan",
                    "/model/bluerov2_heavy/joint/thruster1_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                    "/model/bluerov2_heavy/joint/thruster2_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                    "/model/bluerov2_heavy/joint/thruster3_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                    "/model/bluerov2_heavy/joint/thruster4_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                    "/model/bluerov2_heavy/joint/thruster5_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                    "/model/bluerov2_heavy/joint/thruster6_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                    "/model/bluerov2_heavy/joint/thruster7_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                    "/model/bluerov2_heavy/joint/thruster8_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                ],
                output="screen"),

            Node(
                package="auv_mapping", executable="cmd_vel_to_bluerov_thrusters",
                name="thruster_controller",
                parameters=[{
                    "namespace":       "bluerov2_heavy",
                    "cmd_vel_topic":   "/model/bluerov2_heavy/cmd_vel",
                    "odom_topic":      "/model/bluerov2_heavy/odometry",
                    "depth_hold":      True,
                    "target_z":        target_z,
                    "vertical_sign":   vert_sign,
                    "max_horizontal_thrust": 25.0,
                    "max_vertical_thrust":   35.0,
                    "kp_z":            8.0,
                }],
                output="screen"),
        ]),

        # ── 4. Sonar Mapper (t=8s) ────────────────────────
        TimerAction(period=8.0, actions=[
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="base_to_mechanical_sonar_tf",
                arguments=[
                    "--x", "0.25",
                    "--y", "0",
                    "--z", "-0.10",
                    "--roll", "0",
                    "--pitch", "0",
                    "--yaw", "0",
                    "--frame-id", "base_link",
                    "--child-frame-id", "mechanical_sonar_link",
                ],
                output="screen"),

            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="world_to_map_tf",
                arguments=[
                    "--x", "0",
                    "--y", "0",
                    "--z", "0",
                    "--roll", "0",
                    "--pitch", "0",
                    "--yaw", "0",
                    "--frame-id", "world",
                    "--child-frame-id", "map",
                ],
                output="screen"),

            Node(
                package="auv_mapping",
                executable="odom_to_tf",
                name="odom_to_tf",
                parameters=[{
                    "odom_topic": "/model/bluerov2_heavy/odometry",
                    "parent_frame": "map",
                    "child_frame": "base_link",
                    "use_current_time": True,
                }],
                output="screen"),

            Node(
                package="auv_mapping", executable="mechanical_scan_emulator",
                name="mechanical_scan_emulator",
                parameters=[{
                    "input_scan_topic": "/model/bluerov2_heavy/mechanical_sonar_raw_360",
                    "output_scan_topic": "/model/bluerov2_heavy/scanning_sonar",
                    "frame_id": "mechanical_sonar_link",

                    "sweep_rate_deg_s": 30.0,
                    "beam_width_deg": 6.0,
                    "output_samples": 7,
                    "publish_rate_hz": 10.0,

                    "scan_min_angle_deg": -180.0,
                    "scan_max_angle_deg": 180.0,
                }],
                output="screen"),

            Node(
                package="auv_mapping", executable="laserscan_mapper",
                name="laserscan_mapper",
                parameters=[{
                    "pose_topic": "/model/bluerov2_heavy/odometry",
                    "scan_topic": "/model/bluerov2_heavy/scanning_sonar",
                    "map_topic":  "/map",
                    "map_frame":  "map",
                }],
                output="screen"),
        ]),

        # ── 5. Navigation Stack (t=10s) ───────────────────
        TimerAction(period=10.0, actions=[
            Node(
                package="auv_mapping", executable="frontier_coordinator",
                name="frontier_coordinator",
                parameters=[{
                    "map_topic":   "/map",
                    "pose_topic":  "/model/bluerov2_heavy/odometry",
                    "goal_topic":  "/selected_frontier_goal",
                    "target_z":    target_z,

                    "update_rate_hz":          0.5,
                    "min_frontier_size":        8,
                    "min_frontier_dist":        5.0,
                    "max_frontier_dist":       70.0,
                    "candidates_per_cluster":   5,
                    "goal_stability_distance":  3.0,
                    "max_goal_jump":           15.0,
                    "debug_goal_selection":    True,
                }],
                output="screen"),

            Node(
                package="auv_mapping", executable="path_planner_astar",
                name="path_planner_astar",
                parameters=[{
                    "map_topic":   "/map",
                    "pose_topic":  "/model/bluerov2_heavy/odometry",
                    "goal_topic":  "/selected_frontier_goal",
                    "treat_unknown_as_obstacle": False,
                    "obstacle_inflation_cells":  1,
                    "lookahead_distance":        6.0,
                    "waypoint_stability_dist":   1.0,
                }],
                output="screen"),

            Node(
                package="auv_mapping", executable="waypoint_controller",
                name="waypoint_controller",
                parameters=[{
                    "pose_topic":          "/model/bluerov2_heavy/odometry",
                    "goal_topic":          "/next_waypoint",
                    "cmd_vel_topic":       "/model/bluerov2_heavy/cmd_vel",
                    "default_target_depth": target_z,
                    "goal_timeout":        25.0,
                    "goal_tolerance":       1.5,
                    "slowdown_distance":    3.0,
                    "max_yaw_error_for_forward_motion": 0.60,
                    "min_forward_speed":    0.10,
                    "max_forward_speed":    0.18,
                    "forward_kp":           0.18,
                }],
                output="screen"),

            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                arguments=[
                    "-d",
                    PathJoinSubstitution([
                        FindPackageShare("auv_mapping"),
                        "rviz",
                        "auv_mapping.rviz",
                    ]),
                ],
                output="screen",
            ),
        ]),
    ])
