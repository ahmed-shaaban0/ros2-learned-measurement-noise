from glob import glob

from setuptools import setup

NODES = ("simulator", "detector", "localizer", "evaluator")

setup(
    name="markerloc_ros",
    version="0.1.0",
    # markerloc is a link to the library at the root of the repository.
    packages=["markerloc_ros", "markerloc"],
    package_data={"markerloc": ["models.json"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/markerloc_ros"]),
        ("share/markerloc_ros", ["package.xml"]),
        ("share/markerloc_ros/launch", glob("launch/*.py")),
        ("share/markerloc_ros/rviz", glob("rviz/*.rviz")),
    ],
    entry_points={
        "console_scripts": [f"{n} = markerloc_ros.{n}:main" for n in NODES],
    },
)
