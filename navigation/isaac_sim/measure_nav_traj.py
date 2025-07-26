#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped, Quaternion
from builtin_interfaces.msg import Time
from action_msgs.msg import GoalStatus

import math, time, csv, os
import argparse
from typing import Optional, Tuple, List

def yaw_to_quat(yaw: float) -> Quaternion:
    q = Quaternion()
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q

def make_pose(frame_id: str, x: float, y: float, yaw: float) -> PoseStamped:
    now = Time()
    pose = PoseStamped()
    pose.header.frame_id = frame_id
    pose.header.stamp = now
    pose.pose.position.x = x
    pose.pose.position.y = y
    pose.pose.position.z = 0.0
    pose.pose.orientation = yaw_to_quat(yaw)
    return pose

class ABTrials(Node):
    def __init__(self, args):
        super().__init__('nav2_ab_trials')
        self.declare_parameter('frame_id', args.frame_id)
        self.declare_parameter('trials', args.trials)
        self.declare_parameter('csv_path', args.csv)

        self.paths_dir = args.paths_dir  # directory for per-segment xy CSVs (can be '')

        # Goals A and B
        self.pose_a = make_pose(args.frame_id, args.ax, args.ay, args.ayaw)
        self.pose_b = make_pose(args.frame_id, args.bx, args.by, args.byaw)

        # Nav2 action client
        self.client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

        # ---- Path subscription (/visual_slam/tracking/slam_path) ----
        self._latest_path: Optional[Path] = None
        self.collecting: bool = False
        # Each entry: (sec:int, nsec:int, x:float, y:float)
        self.xy_buffer: List[Tuple[int, int, float, float]] = []

        qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.path_sub = self.create_subscription(
            Path,
            '/visual_slam/tracking/slam_path',
            self._path_cb,
            qos
        )

    # ---------------- Path helpers ----------------
    def _path_cb(self, msg: Path):
        self._latest_path = msg
        if not self.collecting:
            return
        if not msg.poses:
            return
        # Take only the latest pose (constant subscription, minimal data)
        ps = msg.poses[-1]
        x = ps.pose.position.x
        y = ps.pose.position.y
        sec = getattr(ps.header.stamp, 'sec', 0)
        nsec = getattr(ps.header.stamp, 'nanosec', 0)
        self.xy_buffer.append((sec, nsec, x, y))

    def _start_segment_capture_xy(self):
        """Start buffering latest (x,y) from Path until goal completes."""
        self.xy_buffer.clear()
        self.collecting = True

    def _finish_segment_capture_xy(self, trial_idx: int, segment: str):
        """Stop buffering and dump CSV with only (x,y)."""
        self.collecting = False
        if not self.paths_dir or not self.xy_buffer:
            if not self.paths_dir:
                self.get_logger().debug("paths_dir vacío; no se guardan trayectorias xy.")
            else:
                self.get_logger().warn("No se recibieron posiciones (x,y) durante el segmento.")
            return

        os.makedirs(self.paths_dir, exist_ok=True)
        fname = os.path.join(self.paths_dir, f"trial_{trial_idx:02d}_{segment}.csv")
        with open(fname, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(["idx", "stamp_sec", "stamp_nsec", "x", "y"])
            for i, (sec, nsec, x, y) in enumerate(self.xy_buffer):
                w.writerow([i, sec, nsec, f"{x:.6f}", f"{y:.6f}"])
        self.get_logger().info(f"XY del segmento guardado: {fname}")

    # ---------------- Nav2 client ----------------
    def wait_for_server(self, timeout_sec=10.0) -> bool:
        self.get_logger().info('Esperando action server navigate_to_pose...')
        ok = self.client.wait_for_server(timeout_sec=timeout_sec)
        if not ok:
            self.get_logger().error('No se encontró el action server de Nav2.')
        return ok

    def send_and_wait(self, pose: PoseStamped) -> Tuple[bool, float, str]:
        goal_msg = NavigateToPose.Goal()
        pose.header.stamp = self.get_clock().now().to_msg()
        goal_msg.pose = pose

        start = time.monotonic()
        send_future = self.client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()

        if goal_handle is None:
            elapsed = time.monotonic() - start
            return False, elapsed, 'goal_handle_none'

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result()

        elapsed = time.monotonic() - start
        status = result.status if result is not None else None
        succeeded = (status == GoalStatus.STATUS_SUCCEEDED)

        status_str = {
            GoalStatus.STATUS_UNKNOWN: 'UNKNOWN',
            GoalStatus.STATUS_ACCEPTED: 'ACCEPTED',
            GoalStatus.STATUS_EXECUTING: 'EXECUTING',
            GoalStatus.STATUS_CANCELING: 'CANCELING',
            GoalStatus.STATUS_SUCCEEDED: 'SUCCEEDED',
            GoalStatus.STATUS_CANCELED: 'CANCELED',
            GoalStatus.STATUS_ABORTED: 'ABORTED',
        }.get(status, 'NONE')

        return succeeded, elapsed, status_str

    def run_trials(self):
        trials = int(self.get_parameter('trials').value)
        csv_path = self.get_parameter('csv_path').value

        if not self.wait_for_server():
            return 0

        rows = []
        successes = 0
        for t in range(1, trials + 1):
            self.get_logger().info(f'=== Trial {t}/{trials}: A → B ===')

            # ------ Segment A: collect XY until goal completes ------
            self._start_segment_capture_xy()
            ok_a, dt_a, status_a = self.send_and_wait(self.pose_a)
            self._finish_segment_capture_xy(t, 'A')
            self.get_logger().info(f'A: status={status_a}, time={dt_a:.2f}s')

            if not ok_a:
                self.get_logger().error(f'Fallo hacia A en trial {t}. Deteniendo.')
                rows.append({'trial': t, 'segment': 'A', 'status': status_a, 'time_s': f'{dt_a:.3f}'})
                break

            # ------ Segment B: collect XY until goal completes ------
            self._start_segment_capture_xy()
            ok_b, dt_b, status_b = self.send_and_wait(self.pose_b)
            self._finish_segment_capture_xy(t, 'B')
            self.get_logger().info(f'B: status={status_b}, time={dt_b:.2f}s')

            rows.append({'trial': t, 'segment': 'A', 'status': status_a, 'time_s': f'{dt_a:.3f}'})
            rows.append({'trial': t, 'segment': 'B', 'status': status_b, 'time_s': f'{dt_b:.3f}'})

            if not ok_b:
                self.get_logger().error(f'Fallo hacia B en trial {t}. Deteniendo.')
                break

            successes += 1

            # Save summary CSV if requested
            if csv_path:
                os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
                with open(csv_path, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=['trial', 'segment', 'status', 'time_s'])
                    writer.writeheader()
                    writer.writerows(rows)
                self.get_logger().info(f'Resultados guardados en: {csv_path}')

        self.get_logger().info(f'Trials exitosos: {successes} de {trials}')
        return successes

def parse_args():
    p = argparse.ArgumentParser(description='AB trials con Nav2: envía A→B repetidamente.')
    p.add_argument('--frame-id', default='map', help='Frame de las metas (default: map)')
    p.add_argument('--trials', type=int, default=20, help='Número de trials (A→B) a ejecutar (default: 20)')

    p.add_argument('--ax', type=float, required=True, help='A.x')
    p.add_argument('--ay', type=float, required=True, help='A.y')
    p.add_argument('--ayaw', type=float, default=0.0, help='A.yaw en rad (default: 0)')

    p.add_argument('--bx', type=float, required=True, help='B.x')
    p.add_argument('--by', type=float, required=True, help='B.y')
    p.add_argument('--byaw', type=float, default=0.0, help='B.yaw en rad (default: 0)')

    p.add_argument('--csv', default='', help='Ruta para guardar CSV de resultados (opcional)')
    p.add_argument('--paths-dir', default='',
                   help='Directorio para guardar (x,y) por segmento desde /visual_slam/tracking/slam_path (opcional).')
    return p.parse_args()

def main():
    args = parse_args()
    rclpy.init()
    node = ABTrials(args)
    try:
        successes = node.run_trials()
        exit_code = 0 if successes > 0 else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()
    exit(exit_code)

if __name__ == '__main__':
    main()
