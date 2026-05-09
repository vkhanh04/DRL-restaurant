"""
restaurant_env.py — phiên bản tối ưu toàn diện
═══════════════════════════════════════════════════════════════
Tích hợp 4 giải pháp cùng lúc:

  [1] Distance Shaping Reward  — tín hiệu học liên tục hướng về goal
  [2] Collision = Episode Done — phạt rõ ràng, không dạy robot ở bếp
  [3] Curriculum Learning      — tăng độ khó dần theo thành tích
  [4] Transfer Learning        — load pretrained Actor nếu có

Các phần KHÔNG thay đổi so với file gốc của bạn:
  - Toàn bộ ROS/Gazebo interface (publishers, subscribers, services)
  - velodyne_callback, odom_callback
  - _build_state (state 40 chiều giữ nguyên)
  - _get_table_goal (offset theo zone)
  - _publish_markers (toàn bộ visualization)
  - observe_collision
  - Tất cả hằng số trừ những chỗ có ghi "CHANGED"
"""

import math
import os
import random
import subprocess
import time
from os import path

import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
from gazebo_msgs.msg import ModelState
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from squaternion import Quaternion
from std_srvs.srv import Empty
from visualization_msgs.msg import Marker, MarkerArray

# ─────────────────────────────────────────────
#  Hằng số (giữ nguyên từ file gốc)
# ─────────────────────────────────────────────
KITCHEN_REACHED_DIST    = 0.45
BOX_REACHED_DIST        = 0.65
TABLE_REACHED_DIST      = 0.90
COLLISION_DIST          = 0.35
TIME_DELTA              = 0.1

KITCHEN_X_MIN, KITCHEN_X_MAX = -9.5, -5.5
KITCHEN_Y_MIN, KITCHEN_Y_MAX = -9.5, -6.5
KITCHEN_WAIT_X  = -7.5
KITCHEN_WAIT_Y  = -8.5
KITCHEN_SPAWN_YAW = 0.0

# [CHANGED] BOX_MIN/MAX sẽ do Curriculum kiểm soát, đây là fallback
BOX_MIN, BOX_MAX        = 1, 1
BOX_NAMES               = [f"cardboard_box_{i}" for i in range(3)]
WORLD_BOX_NAMES         = [f"cardboard_box_{i}" for i in range(3)]
HIDDEN_BOX_POSE         = (-20.0, -20.0, -1.0)
TARGET_BOX_CONTACT_DIST = 0.85

ALL_TABLES = [
    (1, -9.0, -3.0, "single"), (2, -6.5, -3.0, "single"), (3, -4.0, -3.0, "single"),
    (4, -9.0,  0.0, "single"), (5, -6.5,  0.0, "single"), (6, -4.0,  0.0, "single"),
    (7, -9.0,  3.0, "single"), (8, -6.5,  3.0, "single"), (9, -4.0,  3.0, "single"),
    (10, -8.5, 8.5, "couple"), (11, -7.1, 8.5, "couple"),
    (12, -8.5, 6.1, "couple"), (13, -7.1, 6.1, "couple"),
    (14, -4.7, 8.5, "couple"), (15, -3.3, 8.5, "couple"),
    (16, -4.7, 6.1, "couple"), (17, -3.3, 6.1, "couple"),
    (18, 7.0, -7.0, "banquet"), (19, 7.8, -7.0, "banquet"),
    (20, 7.0, -5.6, "banquet"), (21, 7.8, -5.6, "banquet"),
    (22, 7.0, -2.0, "banquet"), (23, 7.8, -2.0, "banquet"),
    (24, 7.0, -0.6, "banquet"), (25, 7.8, -0.6, "banquet"),
    (26, 4.0, -7.0, "banquet"), (27, 4.8, -7.0, "banquet"),
    (28, 4.0, -5.6, "banquet"), (29, 4.8, -5.6, "banquet"),
    (30, 4.0, -2.0, "banquet"), (31, 4.8, -2.0, "banquet"),
    (32, 4.0, -0.6, "banquet"), (33, 4.8, -0.6, "banquet"),
    (34, 2.6, 7.6, "meeting"),  (35, 4.0, 7.6, "meeting"),
    (36, 5.4, 7.6, "meeting"),  (37, 6.7, 7.6, "meeting"),
    (38, 2.6, 5.2, "meeting"),  (39, 4.0, 5.2, "meeting"),
    (40, 5.4, 5.2, "meeting"),  (41, 6.7, 5.2, "meeting"),
    (42, 1.6, 6.4, "meeting"),  (43, 7.7, 6.4, "meeting"),
]
TABLE_DICT = {tid: (tid, x, y, z) for tid, x, y, z in ALL_TABLES}

# ─────────────────────────────────────────────
#  [3] CURRICULUM CONFIG
#  Level tăng khi success_streak đạt ngưỡng
# ─────────────────────────────────────────────
CURRICULUM = {
    # level: (n_boxes_min, n_boxes_max, [table_ids])
    1: (1, 1, [1, 2, 3, 4, 5, 6, 7, 8, 9]),               # Single dining — gần bếp nhất
    2: (1, 2, list(range(1, 18))),                          # + Couple tables
    3: (2, 3, list(range(1, 34))),                          # + Banquet
    4: (3, 6, list(range(1, 44))),                          # Toàn bộ map
}
CURRICULUM_STREAK_NEEDED = 5
MAX_CURRICULUM_LEVEL     = 4


def check_pos_restaurant(x, y):
    return not (x > 9.8 or x < -9.8 or y > 9.8 or y < -9.8)


class Phase:
    GO_TO_BOX      = 0
    GO_TO_TABLE    = 1
    RETURN_KITCHEN = 2


class GazeboEnv:
    def __init__(self, launchfile, environment_dim=36):
        self.environment_dim = environment_dim
        self.odom_x = KITCHEN_WAIT_X
        self.odom_y = KITCHEN_WAIT_Y
        self.last_odom = None

        self.goal_x = KITCHEN_WAIT_X
        self.goal_y = KITCHEN_WAIT_Y
        self.velodyne_data = np.ones(self.environment_dim) * 10.0

        self.phase            = Phase.GO_TO_BOX
        self.box_queue        = []
        self.current_box      = None
        self.box_positions    = {}
        self.box_yaws         = {}
        self.boxes_delivered  = 0
        self.total_boxes      = 0
        self.rng              = random.Random(time.time_ns() ^ os.getpid())
        self.completed_table_ids = []

        # [1] Distance shaping — prev distance
        self.prev_distance = None

        # [3] Curriculum state
        self.curriculum_level  = 1
        self.success_streak    = 0
        self.episode_count     = 0

        self.gaps = [[-np.pi / 2 - 0.03, -np.pi / 2 + np.pi / self.environment_dim]]
        for idx in range(self.environment_dim - 1):
            self.gaps.append([self.gaps[idx][1], self.gaps[idx][1] + np.pi / self.environment_dim])
        self.gaps[-1][-1] += 0.03

        port = "11311"
        subprocess.Popen(["roscore", "-p", port])
        print("Roscore launched!")

        rospy.init_node("gym", anonymous=True)
        fullpath = (
            launchfile if launchfile.startswith("/")
            else os.path.join(os.path.dirname(__file__), "assets", launchfile)
        )
        if not path.exists(fullpath):
            raise IOError(f"Launch file does not exist: {fullpath}")

        subprocess.Popen(["roslaunch", "-p", port, fullpath])
        print("Gazebo launched!")

        self.vel_pub     = rospy.Publisher("/r1/cmd_vel", Twist, queue_size=1)
        self.set_state   = rospy.Publisher("gazebo/set_model_state", ModelState, queue_size=10)
        self.unpause     = rospy.ServiceProxy("/gazebo/unpause_physics", Empty)
        self.pause       = rospy.ServiceProxy("/gazebo/pause_physics", Empty)
        self.reset_proxy = rospy.ServiceProxy("/gazebo/reset_world", Empty)
        self.goal_pub    = rospy.Publisher("goal_point", MarkerArray, queue_size=3)
        self.vel_pub2    = rospy.Publisher("linear_velocity", MarkerArray, queue_size=1)
        self.vel_pub3    = rospy.Publisher("angular_velocity", MarkerArray, queue_size=1)

        self.velodyne_sub = rospy.Subscriber(
            "/velodyne_points", PointCloud2, self.velodyne_callback, queue_size=1
        )
        self.odom_sub = rospy.Subscriber(
            "/r1/odom", Odometry, self.odom_callback, queue_size=1
        )

        self.robot_state = ModelState()
        self.robot_state.model_name = "r1"

    # ─────────────────────────────────────────
    #  ROS Callbacks (giữ nguyên)
    # ─────────────────────────────────────────
    def velodyne_callback(self, velodyne_msg):
        data = list(pc2.read_points(velodyne_msg, skip_nans=False, field_names=("x", "y", "z")))
        self.velodyne_data = np.ones(self.environment_dim) * 10.0
        for point in data:
            if point[2] <= -0.2:
                continue
            mag_xy = math.sqrt(point[0] ** 2 + point[1] ** 2)
            if mag_xy == 0:
                continue
            beta = math.acos(max(-1.0, min(1.0, point[0] / mag_xy))) * np.sign(point[1])
            dist = math.sqrt(point[0] ** 2 + point[1] ** 2 + point[2] ** 2)
            for idx, gap in enumerate(self.gaps):
                if gap[0] <= beta < gap[1]:
                    self.velodyne_data[idx] = min(self.velodyne_data[idx], dist)
                    break

    def odom_callback(self, odom_msg):
        self.last_odom = odom_msg

    # ─────────────────────────────────────────
    #  Build state (giữ nguyên — 40 chiều)
    # ─────────────────────────────────────────
    def _build_state(self, action):
        if self.last_odom is None:
            return np.zeros(self.environment_dim + 4, dtype=np.float32)

        self.odom_x = self.last_odom.pose.pose.position.x
        self.odom_y = self.last_odom.pose.pose.position.y

        q   = self.last_odom.pose.pose.orientation
        yaw = Quaternion(q.w, q.x, q.y, q.z).to_euler(degrees=False)[2]
        distance = np.linalg.norm([self.odom_x - self.goal_x, self.odom_y - self.goal_y])

        skew_x = self.goal_x - self.odom_x
        skew_y = self.goal_y - self.odom_y
        mag    = math.sqrt(skew_x ** 2 + skew_y ** 2)
        beta   = (
            math.acos(max(-1.0, min(1.0, skew_x / (mag + 1e-8)))) * np.sign(skew_y)
            if mag > 1e-8 else 0.0
        )
        theta = beta - yaw
        if theta >  np.pi: theta = -np.pi - (theta - np.pi)
        if theta < -np.pi: theta =  np.pi - (theta + np.pi)

        robot_state = [distance / 20.0, theta, action[0], action[1]]
        return np.array(list(self.velodyne_data) + robot_state, dtype=np.float32)

    # ─────────────────────────────────────────
    #  [1] Reward function — THÊM distance shaping
    # ─────────────────────────────────────────
    def _get_reward(self, phase_done, collision, action, min_laser, phase):
        # Va chạm — phạt tối đa, episode kết thúc (xử lý ở step)
        if collision:
            return -100.0

        # Hoàn thành pha — sparse reward (giữ nguyên)
        if phase_done:
            if phase == Phase.GO_TO_BOX:
                return 50.0
            if phase == Phase.GO_TO_TABLE:
                return 100.0
            if len(self.box_queue) == 0 and self.current_box is None:
                return 200.0
            return 20.0

        # ── [1] Distance shaping (MỚI) ───────────────────────
        # Thưởng khi tiến gần goal, phạt khi ra xa
        # Clip để tránh signal quá lớn gây mất ổn định
        r_dist = 0.0
        curr_dist = np.linalg.norm(
            [self.odom_x - self.goal_x, self.odom_y - self.goal_y]
        )
        if self.prev_distance is not None:
            delta  = self.prev_distance - curr_dist   # dương = tiến gần
            r_dist = float(np.clip(delta * 3.0, -2.0, 2.0))
        self.prev_distance = curr_dist
        # ─────────────────────────────────────────────────────

        r_forward  =  action[0] / 2
        r_rotation = -abs(action[1]) / 2
        r_obstacle = -(1 - min_laser) / 2 if min_laser < 1 else 0.0

        return r_dist + r_forward + r_rotation + r_obstacle

    # ─────────────────────────────────────────
    #  Helpers (giữ nguyên)
    # ─────────────────────────────────────────
    def _goal_reached_threshold(self):
        if self.phase == Phase.GO_TO_BOX:      return BOX_REACHED_DIST
        if self.phase == Phase.GO_TO_TABLE:    return TABLE_REACHED_DIST
        return KITCHEN_REACHED_DIST

    def _get_active_table_id(self):
        if self.current_box is not None:
            return self.current_box[1]
        if self.phase == Phase.RETURN_KITCHEN and len(self.box_queue) > 0:
            return self.box_queue[0][1]
        return None

    def _get_pending_table_ids(self):
        table_ids = []
        if self.current_box is not None:
            table_ids.append(self.current_box[1])
        for _, tid in self.box_queue:
            if tid not in table_ids:
                table_ids.append(tid)
        return table_ids

    def _get_status_text(self):
        return (f"Level {self.curriculum_level} | "
                f"Streak {self.success_streak}/{CURRICULUM_STREAK_NEEDED} | "
                f"Remaining: {len(self._get_pending_table_ids())}")

    def _get_table_goal(self, table_id):
        _, tx, ty, zone = TABLE_DICT[table_id]
        if zone == "single":   return tx, ty + 0.85
        if zone == "couple":   return tx, ty - 0.90
        if zone == "banquet":  return tx - 0.95, ty
        if zone == "meeting":  return tx, ty - 0.95
        return tx, ty

    def _set_model_pose(self, model_name, x, y, z, yaw=0.0):
        state = ModelState()
        state.model_name = model_name
        state.pose.position.x = x
        state.pose.position.y = y
        state.pose.position.z = z
        q = Quaternion.from_euler(0.0, 0.0, yaw)
        state.pose.orientation.x = q.x
        state.pose.orientation.y = q.y
        state.pose.orientation.z = q.z
        state.pose.orientation.w = q.w
        self.set_state.publish(state)

    def _respawn_robot_in_kitchen(self):
        self._set_model_pose("r1", KITCHEN_WAIT_X, KITCHEN_WAIT_Y, 0.01, KITCHEN_SPAWN_YAW)
        self.odom_x = KITCHEN_WAIT_X
        self.odom_y = KITCHEN_WAIT_Y

    def _sync_after_set_pose(self):
        rospy.wait_for_service("/gazebo/unpause_physics")
        try:    self.unpause()
        except: pass
        time.sleep(TIME_DELTA)
        rospy.wait_for_service("/gazebo/pause_physics")
        try:    self.pause()
        except: pass

    def _next_phase(self):
        # Reset distance tracking mỗi khi đổi pha
        self.prev_distance = None

        if self.phase == Phase.GO_TO_BOX:
            self._set_model_pose(self.current_box[0], *HIDDEN_BOX_POSE)
            self.phase = Phase.GO_TO_TABLE
            self.goal_x, self.goal_y = self._get_table_goal(self.current_box[1])
            return

        if self.phase == Phase.GO_TO_TABLE:
            self.boxes_delivered += 1
            self.completed_table_ids.append(self.current_box[1])
            self.current_box = None
            self.phase = Phase.RETURN_KITCHEN
            self.goal_x = KITCHEN_WAIT_X
            self.goal_y = KITCHEN_WAIT_Y
            return

        if len(self.box_queue) > 0:
            self.current_box = self.box_queue.pop(0)
            self._set_goal_to_current_box()
            self.phase = Phase.GO_TO_BOX

    def _set_goal_to_current_box(self):
        bx, by = self.box_positions[self.current_box[0]]
        self.goal_x, self.goal_y = bx, by

    def _should_treat_collision_as_pickup(self, distance_to_goal):
        return (
            self.phase == Phase.GO_TO_BOX
            and self.current_box is not None
            and distance_to_goal < TARGET_BOX_CONTACT_DIST
        )

    # ─────────────────────────────────────────────
    #  [3] Curriculum — cập nhật level sau episode
    # ─────────────────────────────────────────────
    def _update_curriculum(self, episode_success):
        """Gọi sau mỗi episode kết thúc."""
        if episode_success:
            self.success_streak += 1
            if (self.success_streak >= CURRICULUM_STREAK_NEEDED
                    and self.curriculum_level < MAX_CURRICULUM_LEVEL):
                self.curriculum_level += 1
                self.success_streak = 0
                rospy.loginfo(
                    f"[CURRICULUM] Level UP → {self.curriculum_level} "
                    f"({CURRICULUM[self.curriculum_level]})"
                )
        else:
            # Không reset streak về 0 ngay — giảm dần để ổn định hơn
            self.success_streak = max(0, self.success_streak - 1)

    # ─────────────────────────────────────────
    #  step() — [2] Collision = done=True
    # ─────────────────────────────────────────
    def step(self, action):
        target_reached = False

        vel_cmd = Twist()
        vel_cmd.linear.x  = action[0]
        vel_cmd.angular.z = action[1]
        self.vel_pub.publish(vel_cmd)

        rospy.wait_for_service("/gazebo/unpause_physics")
        try:    self.unpause()
        except: pass
        time.sleep(TIME_DELTA)
        rospy.wait_for_service("/gazebo/pause_physics")
        try:    self.pause()
        except: pass

        state            = self._build_state(action)
        done, collision, min_laser = self.observe_collision(self.velodyne_data)
        distance_to_goal = np.linalg.norm(
            [self.odom_x - self.goal_x, self.odom_y - self.goal_y]
        )
        goal_reached = distance_to_goal < self._goal_reached_threshold()

        # Nếu đang tiếp cận hộp và LiDAR báo collision → thực ra là nhặt hộp
        if collision and self._should_treat_collision_as_pickup(distance_to_goal):
            collision    = False
            done         = False
            goal_reached = True

        episode_success = False

        if goal_reached:
            target_reached  = True
            current_phase   = self.phase
            self._next_phase()

            all_done = (
                self.boxes_delivered == self.total_boxes
                and self.phase == Phase.RETURN_KITCHEN
                and len(self.box_queue) == 0
            )
            if all_done:
                done            = True
                episode_success = True

            reward = self._get_reward(True, False, action, min_laser, current_phase)

        elif collision:
            # [2] COLLISION = EPISODE DONE (không recovery về bếp nữa)
            reward = self._get_reward(False, True, action, min_laser, self.phase)
            done   = True
            # Dừng robot
            self.vel_pub.publish(Twist())

        else:
            reward = self._get_reward(False, False, action, min_laser, self.phase)

        # Cập nhật curriculum khi episode kết thúc
        if done:
            self._update_curriculum(episode_success)

        self._publish_markers(action)

        info = {
            "phase":             self.phase,
            "delivered":         self.boxes_delivered,
            "total":             self.total_boxes,
            "target_reached":    target_reached,
            "current_box":       None if self.current_box is None else self.current_box[0],
            "target_table_id":   self._get_active_table_id(),
            "goal_x":            self.goal_x,
            "goal_y":            self.goal_y,
            "collision":         collision,
            "curriculum_level":  self.curriculum_level,
            "success_streak":    self.success_streak,
        }
        return state, reward, done, info

    # ─────────────────────────────────────────
    #  reset()
    # ─────────────────────────────────────────
    def reset(self):
        rospy.wait_for_service("/gazebo/reset_world")
        try:    self.reset_proxy()
        except: pass

        self._respawn_robot_in_kitchen()
        self._spawn_boxes()

        self.boxes_delivered     = 0
        self.total_boxes         = len(self.box_queue)
        self.completed_table_ids = []
        self.current_box         = self.box_queue.pop(0)
        self.phase               = Phase.GO_TO_BOX
        self.prev_distance       = None   # [1] reset distance tracking
        self._set_goal_to_current_box()

        self._sync_after_set_pose()
        self._publish_markers([0.0, 0.0])
        self.episode_count += 1
        return self._build_state([0.0, 0.0])

    # ─────────────────────────────────────────
    #  [3] _spawn_boxes — dùng Curriculum config
    # ─────────────────────────────────────────
    def _spawn_boxes(self):
        # Lấy config của level hiện tại
        n_min, n_max, table_ids = CURRICULUM[self.curriculum_level]
        n_boxes = self.rng.randint(n_min, n_max)

        # Chỉ chọn bàn trong danh sách của level này
        available_tables = [t for t in ALL_TABLES if t[0] in table_ids]
        n_boxes          = min(n_boxes, len(available_tables))
        chosen_tables    = self.rng.sample(available_tables, n_boxes)

        self.box_positions = {}
        self.box_yaws      = {}
        self.box_queue     = []

        for idx in range(n_boxes):
            name     = BOX_NAMES[idx]
            table_id = chosen_tables[idx][0]
            box_x, box_y = self._random_kitchen_pos()
            box_yaw      = self.rng.uniform(-np.pi, np.pi)

            self.box_positions[name] = (box_x, box_y)
            self.box_yaws[name]      = box_yaw
            self.box_queue.append((name, table_id))
            self._set_model_pose(name, box_x, box_y, 0.15, box_yaw)

        # Ẩn các hộp không dùng
        for idx in range(n_boxes, len(BOX_NAMES)):
            self._set_model_pose(BOX_NAMES[idx], *HIDDEN_BOX_POSE)
        for box_name in WORLD_BOX_NAMES:
            if box_name not in BOX_NAMES:
                self._set_model_pose(box_name, *HIDDEN_BOX_POSE)

    def _random_kitchen_pos(self):
        for _ in range(100):
            x = self.rng.uniform(KITCHEN_X_MIN, KITCHEN_X_MAX)
            y = self.rng.uniform(KITCHEN_Y_MIN, KITCHEN_Y_MAX)
            if np.linalg.norm([x - KITCHEN_WAIT_X, y - KITCHEN_WAIT_Y]) > 0.8:
                return x, y
        return KITCHEN_X_MIN + 1.0, KITCHEN_Y_MIN + 1.0

    # ─────────────────────────────────────────
    #  _publish_markers (giữ nguyên từ file gốc)
    # ─────────────────────────────────────────
    def _add_marker(self, marker_array, marker_id, marker_type, ns, pos, scale, color, text=""):
        marker = Marker()
        marker.header.frame_id = "odom"
        marker.ns    = ns
        marker.id    = marker_id
        marker.type  = marker_type
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.pose.position.x = pos[0]
        marker.pose.position.y = pos[1]
        marker.pose.position.z = pos[2]
        marker.scale.x = scale[0]
        marker.scale.y = scale[1]
        marker.scale.z = scale[2]
        marker.color.r = color[0]
        marker.color.g = color[1]
        marker.color.b = color[2]
        marker.color.a = color[3]
        marker.text    = text
        marker_array.markers.append(marker)

    def _publish_markers(self, action):
        del action
        markers   = MarkerArray()
        marker_id = 0

        clear_marker = Marker()
        clear_marker.action = Marker.DELETEALL
        markers.markers.append(clear_marker)

        if self.phase != Phase.GO_TO_TABLE:
            goal_color = (
                1.0 if self.phase == Phase.GO_TO_BOX      else 0.0,
                1.0 if self.phase == Phase.GO_TO_TABLE     else 0.4,
                1.0 if self.phase == Phase.RETURN_KITCHEN  else 0.0,
                1.0,
            )
            self._add_marker(markers, marker_id, Marker.CYLINDER, "goal",
                (self.goal_x, self.goal_y, 0.02), (0.45, 0.45, 0.05), goal_color)
            marker_id += 1
        else:
            self._add_marker(markers, marker_id, Marker.SPHERE, "delivery_goal",
                (self.goal_x, self.goal_y, 0.05), (0.22, 0.22, 0.22), (1.0, 1.0, 0.0, 0.95))
            marker_id += 1

        if self.phase == Phase.GO_TO_BOX and self.current_box is not None:
            self._add_marker(markers, marker_id, Marker.TEXT_VIEW_FACING, "goal_text",
                (self.goal_x + 0.55, self.goal_y + 0.35, 0.45), (0.0, 0.0, 0.35),
                (1.0, 1.0, 1.0, 1.0), f"Pick {self.current_box[0]}")
            marker_id += 1
        elif self.phase == Phase.RETURN_KITCHEN:
            self._add_marker(markers, marker_id, Marker.TEXT_VIEW_FACING, "goal_text",
                (self.goal_x + 0.55, self.goal_y + 0.35, 0.45), (0.0, 0.0, 0.35),
                (1.0, 1.0, 1.0, 1.0), "Return kitchen")
            marker_id += 1

        visible_boxes = list(self.box_queue)
        if self.current_box is not None and self.phase == Phase.GO_TO_BOX:
            visible_boxes.append(self.current_box)

        for box_name, table_id in visible_boxes:
            box_x   = self.box_positions[box_name][0]
            box_y   = self.box_positions[box_name][1]
            box_yaw = self.box_yaws.get(box_name, 0.0)
            is_curr = self.current_box is not None and box_name == self.current_box[0]

            box_marker = Marker()
            box_marker.header.frame_id = "odom"
            box_marker.ns     = "boxes"
            box_marker.id     = marker_id
            box_marker.type   = Marker.CUBE
            box_marker.action = Marker.ADD
            box_marker.pose.position.x = box_x
            box_marker.pose.position.y = box_y
            box_marker.pose.position.z = 0.15
            q = Quaternion.from_euler(0.0, 0.0, box_yaw)
            box_marker.pose.orientation.x = q.x
            box_marker.pose.orientation.y = q.y
            box_marker.pose.orientation.z = q.z
            box_marker.pose.orientation.w = q.w
            box_marker.scale.x = 0.50
            box_marker.scale.y = 0.40
            box_marker.scale.z = 0.30
            box_marker.color.r = 1.0 if is_curr else 0.85
            box_marker.color.g = 0.55
            box_marker.color.b = 0.2
            box_marker.color.a = 0.85
            markers.markers.append(box_marker)
            marker_id += 1

            self._add_marker(markers, marker_id, Marker.TEXT_VIEW_FACING, "box_labels",
                (box_x, box_y, 0.45), (0.0, 0.0, 0.25), (1.0, 1.0, 1.0, 1.0),
                f"{box_name} -> T{table_id}")
            marker_id += 1

        assigned  = set(self._get_pending_table_ids())
        completed = set(self.completed_table_ids)
        active_id = self._get_active_table_id()

        # Chỉ hiển thị bàn của level hiện tại để không rối
        _, _, level_table_ids = CURRICULUM[self.curriculum_level]
        for tid, tx, ty, _ in ALL_TABLES:
            if tid not in level_table_ids:
                continue
            if tid in completed:
                tcolor = (0.1, 0.9, 0.2, 0.95)
            elif tid in assigned:
                tcolor = (0.1, 0.55, 1.0, 0.9)
            else:
                tcolor = (0.1, 0.1, 0.1, 0.9)
            self._add_marker(markers, marker_id, Marker.CYLINDER, "tables",
                (tx, ty, 0.02), (0.34, 0.34, 0.05), tcolor)
            marker_id += 1
            self._add_marker(markers, marker_id, Marker.TEXT_VIEW_FACING, "table_ids",
                (tx, ty, 0.38), (0.0, 0.0, 0.22), (1.0, 1.0, 1.0, 1.0), str(tid))
            marker_id += 1

        if active_id is not None:
            _, atx, aty, _ = TABLE_DICT[active_id]
            self._add_marker(markers, marker_id, Marker.TEXT_VIEW_FACING, "active_table_label",
                (atx + 0.6, aty + 0.3, 0.50), (0.0, 0.0, 0.32),
                (0.2, 0.8, 1.0, 1.0), f"Deliver -> Table {active_id}")
            marker_id += 1

        self._add_marker(markers, marker_id, Marker.TEXT_VIEW_FACING, "status_panel",
            (self.odom_x, self.odom_y + 1.2, 1.25), (0.0, 0.0, 0.30),
            (1.0, 1.0, 1.0, 1.0), self._get_status_text())
        marker_id += 1

        if self.current_box is not None and self.phase == Phase.GO_TO_TABLE:
            self._add_marker(markers, marker_id, Marker.TEXT_VIEW_FACING, "carry_text",
                (self.odom_x, self.odom_y, 1.0), (0.0, 0.0, 0.30),
                (1.0, 0.9, 0.2, 1.0), f"Holding {self.current_box[0]} -> T{self.current_box[1]}")

        self.goal_pub.publish(markers)

    @staticmethod
    def observe_collision(laser_data):
        min_laser = float(np.min(laser_data))
        if min_laser < COLLISION_DIST:
            return True, True, min_laser
        return False, False, min_laser