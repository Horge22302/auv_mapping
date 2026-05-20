import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def bridge_arg(topic, ros_type, gz_type):
    return f"{topic}@{ros_type}@{gz_type}"


def generate_launch_description():
    use_gui = LaunchConfiguration("use_gui")

    world_file = "/root/dave_ros2_ws/install/dave_worlds/share/dave_worlds/worlds/dave_ocean_waves.world"
    model_file = "/root/ros2_auv_ws/models/bluerov2_heavy_direct/model.sdf"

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

        DeclareLaunchArgument("use_gui", default_value="false"),

        # Server-only by default. This avoids the OpenGL/GLX crash.
        ExecuteProcess(
            cmd=["gz", "sim", "-s", world_file, "-r", "--force-version", "8"],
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
                        "-z", "-1.5",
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
                    name="bluerov_odom_bridge",
                    output="screen",
                    arguments=[
                        bridge_arg(
                            "/model/bluerov2_heavy/odometry",
                            "nav_msgs/msg/Odometry",
                            "gz.msgs.Odometry"
                        ),
                        bridge_arg(
                            "/model/bluerov2_heavy/imu",
                            "sensor_msgs/msg/Imu",
                            "gz.msgs.IMU"
                        ),
                    ],
                ),
            ],
        ),
    ])
