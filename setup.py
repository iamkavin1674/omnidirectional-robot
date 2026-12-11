from glob import glob
import os
from setuptools import find_packages, setup

package_name = "welcoming_robot"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    py_modules=["config"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml") + glob("config/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Kavinash VB",
    maintainer_email="iamkavin16@gmail.com",
    description="ROS 2 Lyrical Luth omnidirectional autonomous welcoming robot package.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "camera_node = nodes.camera_node:main",
            "cmd_vel_mux_node = nodes.cmd_vel_mux_node:main",
            "llm_node = nodes.llm_node:main",
            "navigation_node = nodes.navigation_node:main",
            "receptionist_node = nodes.receptionist_node:main",
            "recovery_node = nodes.recovery_node:main",
            "rviz_sim_node = nodes.rviz_sim_node:main",
            "sensor_fusion_node = nodes.sensor_fusion_node:main",
            "stt_node = nodes.stt_node:main",
            "tts_node = nodes.tts_node:main",
        ],
    },
)
