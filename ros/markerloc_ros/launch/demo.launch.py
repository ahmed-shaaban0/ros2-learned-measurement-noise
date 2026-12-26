"""Simulator, detector, localizer and evaluator, and RViz if asked for."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

ARGUMENTS = (
    ("seed", "20000", "seed of the room, route and noise"),
    ("duration", "60.0", "length of the run in seconds"),
    ("condition", "mix", "same, blur, dark, occlusion, focal or mix"),
    ("noise_model", "learned", "fixed, fixed_likelihood, analytic or learned"),
    ("gate", "0.0", "largest squared Mahalanobis distance, 0 for no gate"),
    ("rate", "1.0", "speed of the simulation, 1 is real time"),
    ("output", "metrics.json", "file the evaluator writes"),
    ("rviz", "false", "start RViz"),
)


def value(name, kind):
    return ParameterValue(LaunchConfiguration(name), value_type=kind)


def node(name, **parameters):
    return Node(
        package="markerloc_ros",
        executable=name,
        parameters=[parameters],
        output="screen",
    )


def generate_launch_description():
    seed, duration = value("seed", int), value("duration", float)
    layout = PathJoinSubstitution(
        [FindPackageShare("markerloc_ros"), "rviz", "demo.rviz"]
    )
    return LaunchDescription(
        [
            DeclareLaunchArgument(n, default_value=v, description=d)
            for n, v, d in ARGUMENTS
        ]
        + [
            node(
                "simulator",
                seed=seed,
                duration=duration,
                condition=value("condition", str),
                rate=value("rate", float),
            ),
            node("detector", noise_model=value("noise_model", str)),
            node("localizer", seed=seed, duration=duration, gate=value("gate", float)),
            node("evaluator", duration=duration, output=value("output", str)),
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=["-d", layout],
                parameters=[{"use_sim_time": True}],
                condition=IfCondition(LaunchConfiguration("rviz")),
            ),
        ]
    )
