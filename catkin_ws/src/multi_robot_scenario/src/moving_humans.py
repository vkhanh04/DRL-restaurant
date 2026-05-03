#!/usr/bin/env python3

"""
moving_humans.py
────────────────
ROS node điều khiển 3 nhân vật di chuyển trong nhà hàng.

Cách chạy (terminal riêng sau khi Gazebo đã up):
    rosrun multi_robot_scenario moving_humans.py
hoặc thêm vào launch file:
    <node pkg="multi_robot_scenario" type="moving_humans.py"
          name="moving_humans" output="screen"/>

Quỹ đạo:
  Person 1 — đi lên/xuống dọc trục Y, từ tâm (0,0) đến y=-9
  Person 2 — đi vòng quanh khu meeting  (x: 1~8.5, y: 4.5~9)
  Person 3 — đi vòng quanh khu banquet  (x: 3~9,   y: -8~0.5)
"""

import math
import time

import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import GetModelState
from squaternion import Quaternion


# ─────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────

def yaw_between(x1, y1, x2, y2):
    """Góc quay (yaw) từ điểm 1 nhìn về điểm 2."""
    return math.atan2(y2 - y1, x2 - x1)


def make_model_state(name, x, y, yaw):
    ms = ModelState()
    ms.model_name = name
    ms.pose.position.x = x
    ms.pose.position.y = y
    ms.pose.position.z = 0.0
    q = Quaternion.from_euler(0.0, 0.0, yaw)
    ms.pose.orientation.x = q.x
    ms.pose.orientation.y = q.y
    ms.pose.orientation.z = q.z
    ms.pose.orientation.w = q.w
    ms.reference_frame = "world"
    return ms


# ─────────────────────────────────────────────────────────────
#  Lớp chuyển động theo waypoint
# ─────────────────────────────────────────────────────────────

class WaypointWalker:
    """
    Di chuyển model Gazebo dọc theo danh sách waypoint (vòng lặp).
    speed : m/s
    """

    def __init__(self, model_name: str, waypoints: list, speed: float = 0.8):
        self.name      = model_name
        self.waypoints = waypoints          # [(x, y), ...]
        self.speed     = speed
        self.idx       = 0                  # waypoint đang hướng tới
        # vị trí hiện tại = waypoint xuất phát
        self.cx, self.cy = waypoints[0]

    def step(self, dt: float):
        """Tiến một bước dt giây, trả về ModelState mới."""
        tx, ty = self.waypoints[self.idx]
        dx, dy = tx - self.cx, ty - self.cy
        dist   = math.hypot(dx, dy)

        if dist < 0.05:                     # đến waypoint → chuyển tiếp
            self.idx = (self.idx + 1) % len(self.waypoints)
            tx, ty   = self.waypoints[self.idx]
            dx, dy   = tx - self.cx, ty - self.cy
            dist     = math.hypot(dx, dy) + 1e-9

        move  = min(self.speed * dt, dist)
        self.cx += dx / dist * move
        self.cy += dy / dist * move

        yaw = yaw_between(self.cx - dx / dist * move,
                          self.cy - dy / dist * move,
                          self.cx, self.cy)
        return make_model_state(self.name, self.cx, self.cy, yaw)


# ─────────────────────────────────────────────────────────────
#  Định nghĩa quỹ đạo
# ─────────────────────────────────────────────────────────────

#  Person 1: lên-xuống dọc trục Y giữa map
#  (0, 0) → (0, -9) → (0, 0)  — tránh khỏi khu bếp (x<-5)
WAYPOINTS_P1 = [
    (0.0,  0.0),
    (0.0, -4.5),
    (0.0, -9.0),
    (0.0, -4.5),
    (0.0,  0.0),
]

#  Person 2: vòng quanh khu meeting room
#  Meeting tables nằm ở x∈[1.6, 7.7], y∈[5.2, 7.6]
#  → đi bên ngoài với margin ~0.8 m
WAYPOINTS_P2 = [
    (0.8,  4.4),   # góc dưới-trái
    (3.5,  4.4),   # đoạn dưới
    (6.0,  4.4),
    (8.5,  4.4),   # góc dưới-phải
    (8.5,  6.4),   # cạnh phải
    (8.5,  8.8),   # góc trên-phải
    (5.5,  8.8),   # đoạn trên
    (2.5,  8.8),
    (0.8,  8.8),   # góc trên-trái
    (0.8,  6.4),   # cạnh trái
    (0.8,  4.4),   # về lại
]

#  Person 3: vòng quanh khu banquet
#  Banquet tables nằm ở x∈[4.0, 7.8], y∈[-7.0, -0.6]
#  → đi bên ngoài với margin ~0.8 m
WAYPOINTS_P3 = [
    (3.0, -8.0),   # góc dưới-trái
    (5.5, -8.0),   # đoạn dưới
    (8.8, -8.0),   # góc dưới-phải
    (8.8, -4.0),   # cạnh phải
    (8.8,  0.5),   # góc trên-phải
    (6.0,  0.5),   # đoạn trên
    (3.0,  0.5),   # góc trên-trái
    (3.0, -3.5),   # cạnh trái
    (3.0, -8.0),   # về lại
]


# ─────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────

def main():
    rospy.init_node("moving_humans", anonymous=False)
    pub = rospy.Publisher("gazebo/set_model_state", ModelState, queue_size=10)

    # Đợi Gazebo sẵn sàng
    rospy.wait_for_service("/gazebo/get_model_state")
    time.sleep(2.0)
    rospy.loginfo("[moving_humans] Node started — 3 actors active.")

    walkers = [
        WaypointWalker("person_1", WAYPOINTS_P1, speed=0.7),
        WaypointWalker("person_2", WAYPOINTS_P2, speed=0.9),
        WaypointWalker("person_3", WAYPOINTS_P3, speed=0.9),
    ]

    rate    = rospy.Rate(20)        # 20 Hz
    dt      = 1.0 / 20.0
    prev_t  = rospy.get_time()

    while not rospy.is_shutdown():
        now = rospy.get_time()
        dt  = now - prev_t if now - prev_t > 0 else 1.0 / 20.0
        prev_t = now

        for walker in walkers:
            msg = walker.step(dt)
            pub.publish(msg)

        rate.sleep()


if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass
