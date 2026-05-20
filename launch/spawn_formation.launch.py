"""
spawn_formation.launch.py
=========================
Startet Gazebo mit zwei BlueROV2-Instanzen für Multi-AUV Formation-RL.

Modelle:
  Leader:   bluerov2_leader   → /model/bluerov2_leader/...
  Follower: bluerov2_follower → /model/bluerov2_follower/...

Nicht enthalten (durch RL-Agenten ersetzt):
  - frontier_coordinator, path_planner_astar, waypoint_controller
  - laserscan_mapper

Starten:
  ros2 launch auv_mapping spawn_formation.launch.py
  ros2 launch auv_mapping spawn_formation.launch.py use_rviz:=true
"""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    TimerAction,
    ExecuteProcess,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


# ── Modellpfade (absolut, im Container) ────────────────────────────────────────
_LEADER_SDF   = "/root/ros2_auv_ws/models/bluerov2_leader/model.sdf"
_FOLLOWER_SDF = "/root/ros2_auv_ws/models/bluerov2_follower/model.sdf"
_WORLD_FILE   = "/root/dave_ros2_ws/install/dave_worlds/share/dave_worlds/worlds/dave_ocean_waves.world"


def _thruster_bridge_args(ns: str) -> list[str]:
    """Erzeugt die Bridge-Argumente für einen Namespace (8 Thruster + odom + imu + sonar)."""
    args = [
        f"/model/{ns}/odometry@nav_msgs/msg/Odometry@gz.msgs.Odometry",
        f"/model/{ns}/imu@sensor_msgs/msg/Imu@gz.msgs.IMU",
        f"/model/{ns}/mechanical_sonar_raw_360@sensor_msgs/msg/LaserScan@gz.msgs.LaserScan",
    ]
    for i in range(1, 9):
        args.append(
            f"/model/{ns}/joint/thruster{i}_joint/cmd_thrust"
            f"@std_msgs/msg/Float64@gz.msgs.Double"
        )
    return args


def generate_launch_description():
    world_file = LaunchConfiguration("world_file")
    use_rviz   = LaunchConfiguration("use_rviz")

    
    world_to_map_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="world_to_map_tf",
        arguments=["0", "0", "0", "0", "0", "0", "world", "map"],
        output="screen",
    )

    return LaunchDescription([
        world_to_map_tf,
        # ── Parameter ─────────────────────────────────────────────────────────
        DeclareLaunchArgument("world_file",  default_value=_WORLD_FILE),
        DeclareLaunchArgument("use_rviz",    default_value="true"),

        # ── Gazebo Ressourcenpfade ─────────────────────────────────────────────
        # Neue Modellverzeichnisse vorne anfügen, alle bestehenden behalten
        SetEnvironmentVariable("GZ_SIM_RESOURCE_PATH",
            "/root/ros2_auv_ws/models/bluerov2_leader:"
            "/root/ros2_auv_ws/models/bluerov2_follower:"
            "/root/ros2_auv_ws/models/bluerov2_heavy_mech_sonar:"
            "/root/dave_ros2_ws/src/dave/models/dave_robot_models:"
            "/root/dave_ros2_ws/src/dave/models/dave_sensor_models:"
            "/root/dave_ros2_ws/src/dave/models/dave_worlds:"
            "/root/dave_ros2_ws/install/dave_robot_models/share/dave_robot_models:"
            "/root/dave_ros2_ws/install/dave_worlds/share/dave_worlds"),

        SetEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH",
            "/root/dave_ros2_ws/install/dave_gz_sensor_plugins/lib/dave_gz_sensor_plugins:"
            "/root/dave_ros2_ws/install/dave_gz_model_plugins/lib/dave_gz_model_plugins:"
            "/root/dave_ros2_ws/install/dave_gz_world_plugins/lib"),

        # ── 1. Gazebo ─────────────────────────────────────────────────────────
        ExecuteProcess(
            cmd=["gz", "sim", world_file, "-r", "--force-version", "8"],
            output="screen"),

        # ── 2. Spawn Leader (t=3s) ────────────────────────────────────────────
        TimerAction(period=3.0, actions=[
            Node(
                package="ros_gz_sim", executable="create",
                name="spawn_leader",
                arguments=[
                    "-name", "bluerov2_leader",
                    "-file", _LEADER_SDF,
                    "-x", "6.27", "-y", "0.60", "-z", "-90.0",
                    # No -Y flag: BlueROV2 bow is already at +x in body frame.
                    # -Y 3.14159 would rotate bow to -x and reverse all motion.
                ],
                output="screen"),
        ]),

        # ── 3. Spawn Follower (t=4s) ──────────────────────────────────────────
        TimerAction(period=4.0, actions=[
            Node(
                package="ros_gz_sim", executable="create",
                name="spawn_follower",
                arguments=[
                    "-name", "bluerov2_follower",
                    "-file", _FOLLOWER_SDF,
                    "-x", "6.23", "-y", "3.60", "-z", "-90.0",
                    # No -Y flag: same reason as leader.
                ],
                output="screen"),
        ]),

        # ── 4. ROS2-Gazebo-Bridges (t=7s) ────────────────────────────────────
        TimerAction(period=7.0, actions=[
            # Bridge für den Leader
            Node(
                package="ros_gz_bridge", executable="parameter_bridge",
                name="bridge_leader",
                arguments=_thruster_bridge_args("bluerov2_leader"),
                output="screen"),

            # Bridge für den Follower
            Node(
                package="ros_gz_bridge", executable="parameter_bridge",
                name="bridge_follower",
                arguments=_thruster_bridge_args("bluerov2_follower"),
                output="screen"),
        ]),

        # ── 5. Thruster-Controller (t=9s) ─────────────────────────────────────
        TimerAction(period=9.0, actions=[
            # Leader — Tiefenregler hält -90 m
            Node(
                package="auv_mapping",
                executable="cmd_vel_to_bluerov_thrusters",
                name="thruster_ctrl_leader",
                parameters=[{
                    "namespace":              "bluerov2_leader",
                    "cmd_vel_topic":          "/model/bluerov2_leader/cmd_vel",
                    "odom_topic":             "/model/bluerov2_leader/odometry",
                    "depth_hold":             True,
                    "target_z":               -90.0,
                    "vertical_sign":          -1.0,
                    "max_horizontal_thrust":  25.0,
                    "max_vertical_thrust":    35.0,
                    "kp_z":                   8.0,
                    "ki_z":                   0.5,
                    "surge_sign": -1.0,
                }],
                output="screen"),

            # Follower — identische Parameter, anderer Namespace
            Node(
                package="auv_mapping",
                executable="cmd_vel_to_bluerov_thrusters",
                name="thruster_ctrl_follower",
                parameters=[{
                    "namespace":              "bluerov2_follower",
                    "cmd_vel_topic":          "/model/bluerov2_follower/cmd_vel",
                    "odom_topic":             "/model/bluerov2_follower/odometry",
                    "depth_hold":             True,
                    "target_z":               -90.0,
                    "vertical_sign":          -1.0,
                    "max_horizontal_thrust":  25.0,
                    "max_vertical_thrust":    35.0,
                    "kp_z":                   8.0,
                    "ki_z":                   0.5,
                    "surge_sign": -1.0,
                }],
                output="screen"),
        ]),

        # ── 6. Sonar-Emulatoren + TF-Frames (t=11s) ──────────────────────────
        TimerAction(period=11.0, actions=[

            # ── Mechanischer Sonar-Emulator — Leader ──────────────────────────
            Node(
                package="auv_mapping",
                executable="mechanical_scan_emulator",
                name="sonar_emulator_leader",
                parameters=[{
                    "input_scan_topic":  "/model/bluerov2_leader/mechanical_sonar_raw_360",
                    "output_scan_topic": "/model/bluerov2_leader/scanning_sonar",
                    "frame_id":          "mechanical_sonar_link_leader",
                    "sweep_rate_deg_s":  30.0,
                    "beam_width_deg":    6.0,
                    "output_samples":    7,
                    "publish_rate_hz":   10.0,
                    "scan_min_angle_deg": -180.0,
                    "scan_max_angle_deg":  180.0,
                }],
                output="screen"),

            # ── Mechanischer Sonar-Emulator — Follower ────────────────────────
            Node(
                package="auv_mapping",
                executable="mechanical_scan_emulator",
                name="sonar_emulator_follower",
                parameters=[{
                    "input_scan_topic":  "/model/bluerov2_follower/mechanical_sonar_raw_360",
                    "output_scan_topic": "/model/bluerov2_follower/scanning_sonar",
                    "frame_id":          "mechanical_sonar_link_follower",
                    "sweep_rate_deg_s":  30.0,
                    "beam_width_deg":    6.0,
                    "output_samples":    7,
                    "publish_rate_hz":   10.0,
                    "scan_min_angle_deg": -180.0,
                    "scan_max_angle_deg":  180.0,
                }],
                output="screen"),

            # ── TF: base_link_leader → mechanical_sonar_link_leader ───────────
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="sonar_tf_leader",
                arguments=[
                    "--x", "0.25", "--y", "0", "--z", "-0.10",
                    "--roll", "0", "--pitch", "0", "--yaw", "0",
                    "--frame-id",       "base_link_leader",
                    "--child-frame-id", "mechanical_sonar_link_leader",
                ],
                output="screen"),

            # ── TF: base_link_follower → mechanical_sonar_link_follower ───────
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="sonar_tf_follower",
                arguments=[
                    "--x", "0.25", "--y", "0", "--z", "-0.10",
                    "--roll", "0", "--pitch", "0", "--yaw", "0",
                    "--frame-id",       "base_link_follower",
                    "--child-frame-id", "mechanical_sonar_link_follower",
                ],
                output="screen"),

            # ── odom → TF für Leader (world → base_link_leader) ──────────────
            Node(
                package="auv_mapping",
                executable="odom_to_tf",
                name="odom_to_tf_leader",
                parameters=[{
                    "odom_topic":        "/model/bluerov2_leader/odometry",
                    "parent_frame":      "world",
                    "child_frame":       "base_link_leader",
                    "use_current_time":  True,
                }],
                output="screen"),

            # ── odom → TF für Follower (world → base_link_follower) ───────────
            Node(
                package="auv_mapping",
                executable="odom_to_tf",
                name="odom_to_tf_follower",
                parameters=[{
                    "odom_topic":        "/model/bluerov2_follower/odometry",
                    "parent_frame":      "world",
                    "child_frame":       "base_link_follower",
                    "use_current_time":  True,
                }],
                output="screen"),

            # ── RViz (optional, use_rviz:=true) ──────────────────────────────
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                condition=IfCondition(use_rviz),
                arguments=["-d", PathJoinSubstitution([
                    FindPackageShare("auv_mapping"), "rviz", "formation.rviz"])],
                output="screen"),
        ]),
    ])
