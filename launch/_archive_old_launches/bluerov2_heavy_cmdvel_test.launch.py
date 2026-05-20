import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def bridge_arg(topic, ros_type, gz_type):
    return f"{topic}@{ros_type}@{gz_type}"


def generate_launch_description():
    use_demo = LaunchConfiguration("use_demo")
    use_rviz = LaunchConfiguration("use_rviz")

    world_file = "/root/dave_ros2_ws/install/dave_worlds/share/dave_worlds/worlds/dave_ocean_waves.world"
    model_file = "/root/ros2_auv_ws/models/bluerov2_heavy_direct/model.sdf"

    thruster_bridge_args = []
    for i in range(1, 9):
        thruster_bridge_args.append(
            bridge_arg(
                f"/model/bluerov2_heavy/joint/thruster{i}_joint/cmd_thrust",
                "std_msgs/msg/Float64",
                "gz.msgs.Double"
            )
        )

    sensor_bridge_args = [
        bridge_arg(
            "/model/bluerov2_heavy/odometry",
            "nav_msgs/msg/Odometry",
            "gz.msgs.Odometry"
        ),
        bridge_arg(
            "/model/bluerov2_heavy/odometry_with_covariance",
            "nav_msgs/msg/Odometry",
            "gz.msgs.OdometryWithCovariance"
        ),
        bridge_arg(
            "/model/bluerov2_heavy/imu",
            "sensor_msgs/msg/Imu",
            "gz.msgs.IMU"
        ),
    ]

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

        DeclareLaunchArgument("use_demo", default_value="true"),
        DeclareLaunchArgument("use_rviz", default_value="false"),

        ExecuteProcess(
            cmd=["gz", "sim", world_file, "-r", "--force-version", "8"],
            output="screen"
        ),

        TimerAction(
            period=3.0,
            actions=[
                Node(
                    package="ros_gz_sim",
                    executable="create",
                    name="spawn_bluerov2_heavy",
                    output="screen",
                    arguments=[
                        "-name", "bluerov2_heavy",
                        "-file", model_file,
                        "-x", "0.0",
                        "-y", "0.0",
                        "-z", "-0.5",
                    ],
                ),
            ],
        ),

        TimerAction(
            period=6.0,
            actions=[
                Node(
                    package="ros_gz_bridge",
                    executable="parameter_bridge",
                    name="bluerov_bridge",
                    output="screen",
                    arguments=thruster_bridge_args + sensor_bridge_args,
                ),

                Node(
                    package="auv_mapping",
                    executable="cmd_vel_to_bluerov_thrusters",
                    name="cmd_vel_to_bluerov_thrusters",
                    output="screen",
                    parameters=[{
                        "namespace": "bluerov2_heavy",
                        "cmd_vel_topic": "/model/bluerov2_heavy/cmd_vel",
                        "odom_topic": "/model/bluerov2_heavy/odometry",

                        "publish_rate_hz": 20.0,
                        "cmd_timeout_s": 0.5,

                        "surge_gain": 40.0,
                        "sway_gain": 25.0,
                        "yaw_gain": 30.0,
                        "heave_gain": 35.0,
                        "max_thrust": 80.0,

                        "surge_sign": 1.0,
                        "sway_sign": 1.0,
                        "yaw_sign": 1.0,
                        "heave_sign": 1.0,

                        "depth_hold_enabled": True,
                        "target_z": -0.5,
                        "depth_kp": 18.0,
                        "max_depth_correction": 70.0,
                    }],
                ),

                Node(
                    package="auv_mapping",
                    executable="bluerov_demo_commander",
                    name="bluerov_demo_commander",
                    output="screen",
                    parameters=[{
                        "cmd_vel_topic": "/model/bluerov2_heavy/cmd_vel",
                        "rate_hz": 10.0,
                    }],
                    condition=IfCondition(use_demo),
                ),

                Node(
                    package="rviz2",
                    executable="rviz2",
                    name="rviz2",
                    output="screen",
                    condition=IfCondition(use_rviz),
                ),
            ],
        ),
    ])
