from setuptools import find_packages, setup

package_name = "aura_simulation"
setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": ["mujoco_ros2_bridge = aura_simulation.mujoco_ros2_bridge:main"]},
)
