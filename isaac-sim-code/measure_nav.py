#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
from geometry_msgs.msg import PoseStamped, Quaternion
from builtin_interfaces.msg import Time
from action_msgs.msg import GoalStatus
import math, time, csv, os
import argparse

def yaw_to_quat(yaw: float) -> Quaternion:
    q = Quaternion()
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q

def make_pose(frame_id: str, x: float, y: float, yaw: float) -> PoseStamped:
    now = Time()  # nav2 no requiere stamp estricto aquí; se setea al enviar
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

        # Metas A y B
        self.pose_a = make_pose(args.frame_id, args.ax, args.ay, args.ayaw)
        self.pose_b = make_pose(args.frame_id, args.bx, args.by, args.byaw)

        self.client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

    def wait_for_server(self, timeout_sec=10.0) -> bool:
        self.get_logger().info('Esperando action server navigate_to_pose...')
        ok = self.client.wait_for_server(timeout_sec=timeout_sec)
        if not ok:
            self.get_logger().error('No se encontró el action server de Nav2.')
        return ok

    def send_and_wait(self, pose: PoseStamped):
        goal_msg = NavigateToPose.Goal()
        # refrescar el time stamp justo antes de enviar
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

        # En rclpy, result.status contiene el código final (GoalStatus)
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

            ok_a, dt_a, status_a = self.send_and_wait(self.pose_a)
            self.get_logger().info(f'A: status={status_a}, time={dt_a:.2f}s')

            if not ok_a:
                self.get_logger().error(f'Fallo hacia A en trial {t}. Deteniendo.')
                rows.append({'trial': t, 'segment': 'A', 'status': status_a, 'time_s': f'{dt_a:.3f}'})
                break

            ok_b, dt_b, status_b = self.send_and_wait(self.pose_b)
            self.get_logger().info(f'B: status={status_b}, time={dt_b:.2f}s')

            rows.append({'trial': t, 'segment': 'A', 'status': status_a, 'time_s': f'{dt_a:.3f}'})
            rows.append({'trial': t, 'segment': 'B', 'status': status_b, 'time_s': f'{dt_b:.3f}'})

            if not ok_b:
                self.get_logger().error(f'Fallo hacia B en trial {t}. Deteniendo.')
                break

            successes += 1  # Trial completo A→B exitoso

            # Guardar CSV si se pidió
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

    p.add_argument('--csv', default='', help='Ruta para guardar CSV (opcional)')
    return p.parse_args()

def main():
    args = parse_args()
    rclpy.init()
    node = ABTrials(args)
    try:
        successes = node.run_trials()
        # Código de salida útil: 0 si hubo al menos un éxito; 1 si falló el primero.
        exit_code = 0 if successes > 0 else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()
    exit(exit_code)

if __name__ == '__main__':
    main()
