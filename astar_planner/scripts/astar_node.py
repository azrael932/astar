#!/usr/bin/env python3
import rospy
from nav_msgs.msg import Path, OccupancyGrid, MapMetaData
from geometry_msgs.msg import PoseStamped
import math
import heapq

# --------------------------
# Simple example grid
# 0 = free, 1 = obstacle
# --------------------------
grid = [
    [0, 0, 0, 0, 0],
    [1, 1, 0, 1, 0],
    [0, 0, 0, 1, 0],
    [0, 1, 0, 0, 0],
    [0, 0, 0, 1, 0]
]

start = (0, 0)
goal = (4, 4)

# --------------------------
# A* Algorithm
# --------------------------
def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def astar(grid, start, goal):
    neighbors = [(0,1), (0,-1), (1,0), (-1,0)]
    close_set = set()
    came_from = {}
    gscore = {start: 0}
    fscore = {start: heuristic(start, goal)}
    oheap = []
    heapq.heappush(oheap, (fscore[start], start))

    while oheap:
        current = heapq.heappop(oheap)[1]

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]  # reverse path

        close_set.add(current)
        for i, j in neighbors:
            neighbor = (current[0] + i, current[1] + j)
            if 0 <= neighbor[0] < len(grid) and 0 <= neighbor[1] < len(grid[0]):
                if grid[neighbor[0]][neighbor[1]] == 1:
                    continue
            else:
                continue

            tentative_g_score = gscore[current] + 1
            if neighbor in close_set and tentative_g_score >= gscore.get(neighbor, float('inf')):
                continue

            if tentative_g_score < gscore.get(neighbor, float('inf')) or neighbor not in [i[1] for i in oheap]:
                came_from[neighbor] = current
                gscore[neighbor] = tentative_g_score
                fscore[neighbor] = tentative_g_score + heuristic(neighbor, goal)
                heapq.heappush(oheap, (fscore[neighbor], neighbor))

    return []  # no path found

# --------------------------
# Publish OccupancyGrid (Map)
# --------------------------
def publish_map(grid):
    map_pub = rospy.Publisher('/map', OccupancyGrid, queue_size=1, latch=True)
    rospy.sleep(1.0)

    map_msg = OccupancyGrid()
    map_msg.header.frame_id = "map"

    # Map info
    info = MapMetaData()
    info.resolution = 1.0               # 1 meter per cell
    info.width = len(grid[0])           # columns
    info.height = len(grid)             # rows
    info.origin.position.x = 0.0
    info.origin.position.y = 0.0
    map_msg.info = info

    # Flatten grid
    flat_data = []
    for row in grid:
        for cell in row:
            if cell == 1:
                flat_data.append(100)   # obstacle
            else:
                flat_data.append(0)     # free

    map_msg.data = flat_data

    rospy.loginfo("Publishing map...")
    map_pub.publish(map_msg)

# --------------------------
# Publish Path
# --------------------------
def publish_path(path):
    path_pub = rospy.Publisher('/astar_path', Path, queue_size=1)
    rate = rospy.Rate(1)
    rospy.sleep(1.0)

    path_msg = Path()
    path_msg.header.frame_id = "map"

    for (x, y) in path:
        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.orientation.w = 1.0
        path_msg.poses.append(pose)

    rospy.loginfo("Publishing A* path...")

    while not rospy.is_shutdown():
        path_msg.header.stamp = rospy.Time.now()
        path_pub.publish(path_msg)
        rate.sleep()

# --------------------------
# Main
# --------------------------
if __name__ == '__main__':
    rospy.init_node('astar_node')

    rospy.loginfo("Running A* Path Planning...")
    path = astar(grid, start, goal)
    rospy.loginfo(f"A* Path found: {path}")

    publish_map(grid)
    publish_path(path)

