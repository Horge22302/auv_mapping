from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def bridge_arg(topic, ros_type, gz_type):
    return f"{topic}@{ros_type}@{gz_type}"


def generate_launch_description():
    target_z = LaunchConfiguration("target_z")
    vertical_sign = LaunchConfiguration("vertical_sign")
    surge_cmd = LaunchConfiguration("surge_cmd")
    sway_cmd = LaunchConfiguration("sway_cmd")

    world_file = "/root/dave_ros2_ws/install/dave_worlds/share/dave_worlds/worlds/dave_ocean_waves.world"
    model_file = "/root/ros2_auv_ws/models/bluerov2_heavy_direct/model.sdf"

    model_name = "bluerov2_heavy"

    bridge_args = [
        bridge_arg(
            f"/model/{model_name}/odometry",
            "nav_msgs/msg/Odometry",
            "gz.msgs.Odometry"
        ),
        bridge_arg(
            f"/model/{model_name}/imu",
            "sensor_msgs/msg/Imu",
            "gz.msgs.IMU"
        ),
    ]

    for i in range(1, 9):
        bridge_args.append(
            bridge_arg(
                f"/model/{model_name}/joint/thruster{i}_joint/cmd_thrust",
                "std_msgs/msg/Float64",
                "gz.msgs.Double"
            )
        )

    return LaunchDescription([
        DeclareLaunchArgument("target_z", default_value="-10.0"),
        DeclareLaunchArgument("vertical_sign", default_value="-1.0"),
        DeclareLaunchArgument("surge_cmd", default_value="45.0"),
        DeclareLaunchArgument("sway_cmd", default_value="45.0"),

        SetEnvironmentVariable("QT_X11_NO_MITSHM", "1"),
        SetEnvironmentVariable("XDG_RUNTIME_DIR", "/tmp/runtime-root"),
        SetEnvironmentVariable("LIBGL_ALWAYS_SOFTWARE", "1"),

        SetEnvironmentVariable(
            "GZ_SIM_RESOURCE_PATH",
            "/root/dave_ros2_ws/src/dave/models/dave_robot_models:"
            "/root/dave_ros2_ws/src/dave/models/dave_sensor_models:"
            "/root/dave_ros2_ws/src/dave/models/dave_worlds:"
            "/root/dave_ros2_ws/install/dave_robot_models/share/dave_robot_models:"
            "/root/dave_ros2_ws/install/dave_worlds/share/dave_worlds:"
            "/root/ros2_auv_ws/models"
        ),

        SetEnvironmentVariable(
            "GZ_SIM_SYSTEM_PLUGIN_PATH",
            "/root/dave_ros2_ws/install/dave_gz_sensor_plugins/lib/dave_gz_sensor_plugins:"
            "/root/dave_ros2_ws/install/dave_gz_model_plugins/lib/dave_gz_model_plugins:"
            "/root/dave_ros2_ws/install/dave_gz_world_plugins/lib"
        ),

        # Gazebo with GUI, not server-only.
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
                        "-name", model_name,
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
                    name="bluerov_bridge",
                    output="screen",
                    arguments=bridge_args,
                ),
            ],
        ),

        TimerAction(
            period=8.0,
            actions=[
                Node(
                    package="auv_mapping",
                    executable="bluerov_behavior_demo",
                    name="bluerov_behavior_demo",
                    output="screen",
                    parameters=[{
                        "model_name": model_name,
                        "target_z": target_z,
                        "vertical_sign": vertical_sign,
                        "surge_cmd": surge_cmd,
                        "sway_cmd": sway_cmd,
                        "depth_kp": 8.0,
                        "max_vertical_cmd": 35.0,
                        "dive_timeout": 45.0,
                        "hold_duration": 5.0,
                        "forward_duration": 12.0,
                        "sway_duration": 12.0,
                    }],
                ),
            ],
        ),
    ])
