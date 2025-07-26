import rclpy
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})
from rclpy.node import Node
from geometry_msgs.msg import Twist
import numpy as np
from omni.isaac.core import World
from hybriped import Hybriped

class HybripedTeleopNode(Node):
    def __init__(self):
        super().__init__('hybriped_teleop_node')

        # Subscribe to cmd_vel
        self.subscription = self.create_subscription(
            Twist,
            '/cmd_vel',
            self.cmd_vel_callback,
            10)
        self._base_command = np.zeros(3)

        # Connect to running simulation
        self._world = World.instance()
        self._hybriped = Hybriped(prim_path="/World/Hybriped", name="Hybriped")  # Assumes already spawned

        self.first_step = True
        self._world.add_physics_callback("teleop_step", self.on_physics_step)
        self.get_logger().info("Hybriped teleop node started and subscribed to /cmd_vel")

    def cmd_vel_callback(self, msg: Twist):
        self._base_command = np.array([msg.linear.x, msg.linear.y, msg.angular.z])

    def on_physics_step(self, dt):
        if self.first_step:
            self._hybriped.initialize()
            self.first_step = False
        self._hybriped.advance(dt, self._base_command)


def main(args=None):
    rclpy.init(args=args)
    node = HybripedTeleopNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
