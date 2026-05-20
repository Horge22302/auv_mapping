from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    use_gui = LaunchConfiguration("use_gui")
    target_z = LaunchConfiguration("target_z")
    vertical_sign = LaunchConfiguration("vertical_sign")
    model_file = LaunchConfiguration("model_file")
    world_file = LaunchConfiguration("world_file")

    return LaunchDescription([
        DeclareLaunchArgument("use_gui", default_value="true"),
        DeclareLaunchArgument("target_z", default_value="-10.0"),
        DeclareLaunchArgument("vertical_sign", default_value="1.0"),
        DeclareLaunchArgument(
            "model_file",
            default_value="/root/ros2_auv_ws/models/bluerov2_heavy_direct/model.sdf",
        ),
        DeclareLaunchArgument(
            "world_file",
            default_value="/root/dave_ros2_ws/install/dave_worlds/share/dave_worlds/worlds/dave_ocean_waves.world",
        ),

        ExecuteProcess(
            cmd=[
                "bash", "-lc",
                "if [ \"$USE_GUI\" = \"true\" ]; then "
                "gz sim \"$WORLD_FILE\" -r --force-version 8; "
                "else "
                "gz sim \"$WORLD_FILE\" -r -s --force-version 8; "
                "fi"
            ],
            additional_env={
                "USE_GUI": use_gui,
                "WORLD_FILE": world_file,
            },
            output="screen",
        ),

        TimerAction(
            period=2.5,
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
            period=5.0,
            actions=[
                Node(
                    package="ros_gz_bridge",
                    executable="parameter_bridge",
                    name="bluerov_bridge",
                    output="screen",
                    arguments=[
                        "/model/bluerov2_heavy/odometry@nav_msgs/msg/Odometry@gz.msgs.Odometry",
                        "/model/bluerov2_heavy/imu@sensor_msgs/msg/Imu@gz.msgs.IMU",

                        "/model/bluerov2_heavy/joint/thruster1_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                        "/model/bluerov2_heavy/joint/thruster2_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                        "/model/bluerov2_heavy/joint/thruster3_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                        "/model/bluerov2_heavy/joint/thruster4_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                        "/model/bluerov2_heavy/joint/thruster5_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                        "/model/bluerov2_heavy/joint/thruster6_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                        "/model/bluerov2_heavy/joint/thruster7_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                        "/model/bluerov2_heavy/joint/thruster8_joint/cmd_thrust@std_msgs/msg/Float64@gz.msgs.Double",
                    ],
                ),
            ],
        ),

        TimerAction(
            period=7.0,
            actions=[
                Node(
                    package="auv_mapping",
                    executable="cmd_vel_to_bluerov_thrusters",
                    name="cmd_vel_to_bluerov_thrusters",
                    output="screen",
                    parameters=[{
                        "namespace": "bluerov2_heavy",
                        "cmd_vel_topic": "/model/bluerov2_heavy/cmd_vel",
                        "odom_topic": "/model/bluerov2_heavy/odometry",
                        "depth_hold": True,
                        "target_z": target_z,
                        "vertical_sign": vertical_sign,
                        "max_horizontal_thrust": 25.0,
                        "max_vertical_thrust": 35.0,
                        "kp_z": 8.0,
                    }],
                ),
            ],
        ),
    ])
