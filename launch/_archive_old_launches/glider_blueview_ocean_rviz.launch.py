import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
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

    dave_demos_share = get_package_share_directory("dave_demos")

    dave_robot_launch = os.path.join(
        dave_demos_share,
        "launch",
        "dave_robot.launch.py"
    )

    return LaunchDescription([
        # -----------------------------
        # Docker / GUI / NVIDIA settings
        # -----------------------------
        SetEnvironmentVariable(
            "QT_X11_NO_MITSHM",
            "1"
        ),

        SetEnvironmentVariable(
            "__NV_PRIME_RENDER_OFFLOAD",
            "1"
        ),

        SetEnvironmentVariable(
            "__GLX_VENDOR_LIBRARY_NAME",
            "nvidia"
        ),

        SetEnvironmentVariable(
            "NVIDIA_VISIBLE_DEVICES",
            "all"
        ),

        SetEnvironmentVariable(
            "NVIDIA_DRIVER_CAPABILITIES",
            "all"
        ),

        SetEnvironmentVariable(
            "XDG_RUNTIME_DIR",
            "/tmp/runtime-root"
        ),

        # -----------------------------
        # Gazebo plugin paths
        # -----------------------------
        SetEnvironmentVariable(
            "GZ_SIM_SYSTEM_PLUGIN_PATH",
            "/root/dave_ros2_ws/install/multibeam_sonar_system/lib:"
            "/root/dave_ros2_ws/install/multibeam_sonar/lib:"
            "/root/dave_ros2_ws/install/dave_gz_sensor_plugins/lib/dave_gz_sensor_plugins:"
            "/root/dave_ros2_ws/install/dave_gz_model_plugins/lib/dave_gz_model_plugins:"
            "/root/dave_ros2_ws/install/dave_gz_world_plugins/lib"
        ),

        # -----------------------------
        # Gazebo model / mesh paths
        # Important:
        # Use the parent folders that contain the 'meshes' folders.
        # Do not point directly to .../meshes.
        # -----------------------------
        SetEnvironmentVariable(
            "GZ_SIM_RESOURCE_PATH",
            "/root/dave_ros2_ws/src/dave/models/dave_robot_models:"
            "/root/dave_ros2_ws/src/dave/models/dave_sensor_models:"
            "/root/dave_ros2_ws/src/dave/models/dave_worlds:"
            "/root/dave_ros2_ws/install/dave_robot_models/share/dave_robot_models:"
            "/root/dave_ros2_ws/install/dave_worlds/share/dave_worlds"
        ),

        # -----------------------------
        # Launch arguments
        # -----------------------------
        DeclareLaunchArgument(
            "namespace",
            default_value="glider_slocum_blueview",
            description="Robot namespace and model name"
        ),

        DeclareLaunchArgument(
            "world_name",
            default_value="dave_ocean_waves",
            description="DAVE world name"
        ),

        DeclareLaunchArgument(
            "x",
            default_value="4.0",
            description="Initial x position"
        ),

        DeclareLaunchArgument(
            "y",
            default_value="0.0",
            description="Initial y position"
        ),

        DeclareLaunchArgument(
            "z",
            default_value="-1.5",
            description="Initial z position"
        ),

        DeclareLaunchArgument(
            "paused",
            default_value="false",
            description="Start Gazebo paused or running"
        ),

        DeclareLaunchArgument(
            "use_rviz",
            default_value="true",
            description="Start RViz2"
        ),

        # -----------------------------
        # Start DAVE / Gazebo / Glider
        # -----------------------------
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

        # -----------------------------
        # Start RViz2
        # -----------------------------
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            condition=IfCondition(use_rviz)
        ),
    ])