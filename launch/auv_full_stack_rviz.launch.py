from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([

        # GUI/X11 settings for RViz/Gazebo in Docker
        SetEnvironmentVariable("DISPLAY", ":0"),
        SetEnvironmentVariable("QT_X11_NO_MITSHM", "1"),
        SetEnvironmentVariable("XDG_RUNTIME_DIR", "/tmp/runtime-root"),
        SetEnvironmentVariable("LIBGL_ALWAYS_SOFTWARE", "1"),

        # Start the existing full AUV stack including Gazebo, bridge, mapper, planner, controller
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                "/root/ros2_auv_ws/src/auv_mapping/launch/auv_full_stack.launch.py"
            )
        ),

        # Static transform so RViz knows the global frames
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
            output="screen",
        ),

        # Start RViz with the prepared configuration
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2_auv_mapping",
            arguments=[
                "-d",
                "/root/ros2_auv_ws/src/auv_mapping/rviz/auv_mapping.rviz"
            ],
            output="screen",
        ),
    ])
