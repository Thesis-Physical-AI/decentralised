"""Nav2 (+ map server or slam_toolbox), RViz and rosbag for one namespaced PuppyPi.

    ros2 launch ros/puppy_nav/launch/nav.launch.py namespace:=puppypi_1 map:=/path/map.yaml
    ros2 launch ros/puppy_nav/launch/nav.launch.py namespace:=puppypi_1 slam:=true rviz:=false bag:=/run/bag

Arguments:
    namespace  robot namespace (topics, actions and TF live under /<namespace>)
    map        map yaml for the world-file mode (ignored with slam:=true)
    slam       true: slam_toolbox maps from scratch and publishes map -> odom
    rviz       true: open RViz with the saved layout
    bag        directory to record every topic into (empty: no recording)
"""
import os
import tempfile

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(os.path.dirname(HERE), "config")
NAV_NODES = ["controller_server", "planner_server", "behavior_server", "bt_navigator"]
TF_REMAP = [("/tf", "tf"), ("/tf_static", "tf_static")]


def params_for(namespace, map_yaml):
    """nav2_params.yaml with <ns> filled in and the map yaml set, written to a temp file."""
    with open(os.path.join(CONFIG, "nav2_params.yaml"), encoding="utf-8") as f:
        text = f.read().replace("<ns>", namespace)
    text = text.replace('yaml_filename: ""', f'yaml_filename: "{map_yaml}"')
    # Parameter-file keys must match the node's full name (/<ns>/<node>), so nest everything under the namespace.
    body = "\n".join(("  " + line) if line.strip() and not line.lstrip().startswith("#") else line
                     for line in text.splitlines())
    text = f"{namespace}:\n{body}\n"
    handle, path = tempfile.mkstemp(prefix=f"nav2_{namespace}_", suffix=".yaml")
    with os.fdopen(handle, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def setup(context):
    ns = context.launch_configurations["namespace"]
    slam = context.launch_configurations["slam"].lower() == "true"
    rviz = context.launch_configurations["rviz"].lower() == "true"
    bag = context.launch_configurations["bag"]
    map_yaml = context.launch_configurations["map"]
    if not slam and not map_yaml:
        raise RuntimeError("map:=<yaml> is required unless slam:=true")
    params = params_for(ns, map_yaml)
    common = {"use_sim_time": True}
    actions = []
    lifecycle = list(NAV_NODES)
    if slam:
        # slam_toolbox is a lifecycle node in Jazzy: the lifecycle manager configures and activates it first,
        # so map -> odom and /map exist before the costmaps come up.
        actions.append(Node(package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox",
                            namespace=ns, output="screen",
                            parameters=[params, common, {"use_lifecycle_manager": True}], remappings=TF_REMAP))
        lifecycle.insert(0, "slam_toolbox")
    else:
        actions.append(Node(package="nav2_map_server", executable="map_server", name="map_server",
                            namespace=ns, output="screen", parameters=[params, common], remappings=TF_REMAP))
        lifecycle.insert(0, "map_server")
    for name, package in [("controller_server", "nav2_controller"), ("planner_server", "nav2_planner"),
                          ("behavior_server", "nav2_behaviors"), ("bt_navigator", "nav2_bt_navigator")]:
        actions.append(Node(package=package, executable=name, name=name, namespace=ns, output="screen",
                            parameters=[params, common], remappings=TF_REMAP))
    actions.append(Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
                        name="lifecycle_manager_navigation", namespace=ns, output="screen",
                        parameters=[{**common, "autostart": True, "node_names": lifecycle}]))
    if rviz:
        actions.append(Node(package="rviz2", executable="rviz2", name="rviz2", namespace=ns, output="log",
                            arguments=["-d", rviz_config(ns)], parameters=[common], remappings=TF_REMAP))
    if bag:
        actions.append(ExecuteProcess(cmd=["ros2", "bag", "record", "-a", "--use-sim-time", "-o", bag],
                                      output="log"))
    return actions


def rviz_config(namespace):
    with open(os.path.join(CONFIG, "puppy_nav.rviz"), encoding="utf-8") as f:
        text = f.read().replace("<ns>", namespace)
    handle, path = tempfile.mkstemp(prefix=f"rviz_{namespace}_", suffix=".rviz")
    with os.fdopen(handle, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("namespace", default_value="puppypi_1"),
        DeclareLaunchArgument("map", default_value=""),
        DeclareLaunchArgument("slam", default_value="false"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("bag", default_value=""),
        OpaqueFunction(function=setup),
    ])
