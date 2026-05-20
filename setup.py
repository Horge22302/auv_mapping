from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'auv_mapping'
setup(
    name=package_name, version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*.launch.py'))),
        (os.path.join('share', package_name, 'rviz'),   glob(os.path.join('rviz',   '*.rviz'))),
        (os.path.join('share', package_name, 'config'), glob(os.path.join('config', '*.yaml'))),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='georg', maintainer_email='georg@example.com',
    description='AUV mapping and control utilities for ROS 2 / Gazebo',
    license='TODO', tests_require=['pytest'],
    entry_points={'console_scripts': [
        'cmd_vel_to_bluerov_thrusters = auv_mapping.cmd_vel_to_bluerov_thrusters:main',
        'laserscan_mapper             = auv_mapping.laserscan_mapper:main',
        'odom_to_tf = auv_mapping.odom_to_tf:main',
        'mechanical_scan_emulator = auv_mapping.mechanical_scan_emulator:main',
        'path_planner_astar           = auv_mapping.path_planner_astar:main',
        'waypoint_controller          = auv_mapping.waypoint_controller:main',
        'frontier_coordinator         = auv_mapping.frontier_coordinator:main',
    ]},
)
