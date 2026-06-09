"""

A* grid planning

author: Atsushi Sakai(@Atsushi_twi)
        Nikos Kanargias (nkana@tee.gr)

See Wikipedia article (https://en.wikipedia.org/wiki/A*_search_algorithm)

"""

import math

import matplotlib.pyplot as plt

show_animation = True


class AStarPlanner:

    def __init__(self, ox, oy, resolution, rr):
        """
        Initialize grid map for a star planning

        ox: x position list of Obstacles [m]
        oy: y position list of Obstacles [m]
        resolution: grid resolution [m]
        rr: robot radius[m]
        """

        # 栅格地图的分辨率。连续坐标会按该间隔离散成整数栅格索引。
        self.resolution = resolution
        # 机器人半径。构建障碍物地图时，会把距离障碍点小于等于 rr 的栅格视为不可通行，
        # 相当于给障碍物做了一次按机器人尺寸膨胀的碰撞检测。
        self.rr = rr
        # 地图边界，后续会根据障碍物坐标 ox/oy 自动计算。
        self.min_x, self.min_y = 0, 0
        self.max_x, self.max_y = 0, 0
        # 二维布尔栅格地图：True 表示该格与障碍物/机器人半径冲突，不可通行。
        self.obstacle_map = None
        # 栅格地图在 x/y 方向上的格子数量。
        self.x_width, self.y_width = 0, 0
        # 运动模型定义了搜索时可以从当前栅格扩展到哪些相邻栅格，以及对应代价。
        self.motion = self.get_motion_model()
        # 根据输入障碍物点生成可用于快速碰撞查询的栅格地图。
        self.calc_obstacle_map(ox, oy)

    class Node:
        def __init__(self, x, y, cost, parent_index):
            # x/y 是离散后的栅格索引，不是连续世界坐标。
            self.x = x  # index of grid
            self.y = y  # index of grid
            # cost 是从起点走到当前节点的累计代价，也就是 A* 中的 g(n)。
            self.cost = cost
            # parent_index 保存父节点在 open/closed set 中使用的一维栅格编号，
            # 最后通过不断回溯父节点恢复完整路径。
            self.parent_index = parent_index

        def __str__(self):
            return str(self.x) + "," + str(self.y) + "," + str(
                self.cost) + "," + str(self.parent_index)

    def planning(self, sx, sy, gx, gy):
        """
        A star path search

        input:
            s_x: start x position [m]
            s_y: start y position [m]
            gx: goal x position [m]
            gy: goal y position [m]

        output:
            rx: x position list of the final path
            ry: y position list of the final path
        """

        # 把起点/终点的连续坐标转换成栅格索引。A* 搜索在栅格索引空间中进行。
        start_node = self.Node(self.calc_xy_index(sx, self.min_x),
                               self.calc_xy_index(sy, self.min_y), 0.0, -1)
        goal_node = self.Node(self.calc_xy_index(gx, self.min_x),
                              self.calc_xy_index(gy, self.min_y), 0.0, -1)

        # open_set：已经发现但还未最终确认最短路径的候选节点。
        # closed_set：已经扩展过的节点，认为当前最优代价已确定。
        # 两者都用 calc_grid_index(node) 生成的一维编号作为 key，便于 O(1) 查询。
        open_set, closed_set = dict(), dict()
        open_set[self.calc_grid_index(start_node)] = start_node

        while True:
            # 如果 open_set 为空，说明所有可达区域都搜索完了，仍未找到目标。
            if len(open_set) == 0:
                print("Open set is empty..")
                break

            # 从 open_set 中选出 f(n)=g(n)+h(n) 最小的节点：
            #   g(n): open_set[o].cost，从起点到该节点的实际累计代价
            #   h(n): calc_heuristic(...)，该节点到目标的欧式距离估计
            # 这一步是 A* 区别于 Dijkstra 的关键：启发函数会引导搜索朝目标方向展开。
            c_id = min(
                open_set,
                key=lambda o: open_set[o].cost + self.calc_heuristic(goal_node,
                                                                     open_set[
                                                                         o]))
            current = open_set[c_id]

            # show graph
            if show_animation:  # pragma: no cover
                # 动态显示当前被选中的搜索节点，青色 x 表示已被 A* 取出准备扩展。
                plt.plot(self.calc_grid_position(current.x, self.min_x),
                         self.calc_grid_position(current.y, self.min_y), "xc")
                # for stopping simulation with the esc key.
                plt.gcf().canvas.mpl_connect('key_release_event',
                                             lambda event: [exit(
                                                 0) if event.key == 'escape' else None])
                if len(closed_set.keys()) % 10 == 0:
                    plt.pause(0.001)

            # 如果当前节点已经到达目标栅格，搜索结束。
            # 注意这里用的是栅格索引相等，不要求连续坐标完全相等。
            if current.x == goal_node.x and current.y == goal_node.y:
                print("Find goal")
                # 将终点节点接到当前路径末端，便于后续从 goal_node 开始回溯。
                goal_node.parent_index = current.parent_index
                goal_node.cost = current.cost
                break

            # Remove the item from the open set
            # 当前节点即将被扩展，先从候选集中移除。
            del open_set[c_id]

            # Add it to the closed set
            # 放入已扩展集合，避免之后重复扩展同一栅格。
            closed_set[c_id] = current

            # expand_grid search grid based on motion model
            # 按 8 邻域运动模型扩展当前节点的所有相邻栅格。
            for i, _ in enumerate(self.motion):
                node = self.Node(current.x + self.motion[i][0],
                                 current.y + self.motion[i][1],
                                 current.cost + self.motion[i][2], c_id)
                n_id = self.calc_grid_index(node)

                # If the node is not safe, do nothing
                # 越界或碰撞的节点直接丢弃。
                if not self.verify_node(node):
                    continue

                # 已经扩展过的节点不再处理。
                if n_id in closed_set:
                    continue

                if n_id not in open_set:
                    # 第一次发现该节点，加入 open_set 等待后续竞争。
                    open_set[n_id] = node  # discovered a new node
                else:
                    # 如果新路径到该节点的 g(n) 更小，就用新父节点和新代价更新它。
                    # 这一步保证同一个栅格会保留目前已知的最低代价路径。
                    if open_set[n_id].cost > node.cost:
                        # This path is the best until now. record it
                        open_set[n_id] = node

        # 从目标节点沿 parent_index 回溯，得到从终点到起点的路径坐标序列。
        rx, ry = self.calc_final_path(goal_node, closed_set)

        return rx, ry

    def calc_final_path(self, goal_node, closed_set):
        # generate final course
        # 路径先从终点开始记录，因此返回的 rx/ry 默认是“目标 -> 起点”的顺序。
        rx, ry = [self.calc_grid_position(goal_node.x, self.min_x)], [
            self.calc_grid_position(goal_node.y, self.min_y)]
        parent_index = goal_node.parent_index
        # 通过每个节点保存的 parent_index 不断回溯，直到起点 parent_index=-1。
        while parent_index != -1:
            n = closed_set[parent_index]
            rx.append(self.calc_grid_position(n.x, self.min_x))
            ry.append(self.calc_grid_position(n.y, self.min_y))
            parent_index = n.parent_index

        return rx, ry

    @staticmethod
    def calc_heuristic(n1, n2):
        # 启发函数 h(n)：当前节点到目标节点的欧式距离。
        # w=1.0 时，在 8 邻域且代价设置合理的情况下通常保持较稳妥的 A* 行为；
        # 如果增大 w，搜索会更贪心，速度可能更快，但最优性风险也会提高。
        w = 1.0  # weight of heuristic
        d = w * math.hypot(n1.x - n2.x, n1.y - n2.y)
        return d

    def calc_grid_position(self, index, min_position):
        """
        calc grid position

        :param index:
        :param min_position:
        :return:
        """
        # 将栅格索引还原为连续坐标：世界坐标 = 地图最小边界 + 索引 * 分辨率。
        pos = index * self.resolution + min_position
        return pos

    def calc_xy_index(self, position, min_pos):
        # 将连续坐标转换成栅格索引。round 会把坐标映射到最近的栅格。
        return round((position - min_pos) / self.resolution)

    def calc_grid_index(self, node):
        # 将二维栅格索引压平成一维编号，用作 dict 的 key。
        # y 方向偏移决定“第几行”，x 方向偏移决定“行内第几列”。
        return (node.y - self.min_y) * self.x_width + (node.x - self.min_x)

    def verify_node(self, node):
        # 先把节点索引转回连续坐标，用于地图边界判断。
        px = self.calc_grid_position(node.x, self.min_x)
        py = self.calc_grid_position(node.y, self.min_y)

        # 边界检查：不允许搜索到障碍物地图范围之外。
        if px < self.min_x:
            return False
        elif py < self.min_y:
            return False
        elif px >= self.max_x:
            return False
        elif py >= self.max_y:
            return False

        # collision check
        # 碰撞检查：如果该栅格在 obstacle_map 中标记为 True，则不可通行。
        if self.obstacle_map[node.x][node.y]:
            return False

        return True

    def calc_obstacle_map(self, ox, oy):

        # 根据所有障碍点的最小/最大坐标确定栅格地图边界。
        self.min_x = round(min(ox))
        self.min_y = round(min(oy))
        self.max_x = round(max(ox))
        self.max_y = round(max(oy))
        print("min_x:", self.min_x)
        print("min_y:", self.min_y)
        print("max_x:", self.max_x)
        print("max_y:", self.max_y)

        # 根据地图尺寸和分辨率计算 x/y 方向的栅格数量。
        self.x_width = round((self.max_x - self.min_x) / self.resolution)
        self.y_width = round((self.max_y - self.min_y) / self.resolution)
        print("x_width:", self.x_width)
        print("y_width:", self.y_width)

        # obstacle map generation
        # 初始化二维障碍物地图，默认所有栅格都可通行。
        self.obstacle_map = [[False for _ in range(self.y_width)]
                             for _ in range(self.x_width)]
        for ix in range(self.x_width):
            x = self.calc_grid_position(ix, self.min_x)
            for iy in range(self.y_width):
                y = self.calc_grid_position(iy, self.min_y)
                for iox, ioy in zip(ox, oy):
                    # 计算当前栅格中心到每个障碍点的距离。
                    d = math.hypot(iox - x, ioy - y)
                    # 如果距离小于等于机器人半径，则机器人中心位于该栅格时会发生碰撞，
                    # 因此把该栅格标记为障碍。
                    if d <= self.rr:
                        self.obstacle_map[ix][iy] = True
                        break

    @staticmethod
    def get_motion_model():
        # dx, dy, cost
        # 8 邻域运动模型：
        # 上下左右移动代价为 1，对角移动代价为 sqrt(2)，对应单位栅格中的欧式距离。
        motion = [[1, 0, 1],
                  [0, 1, 1],
                  [-1, 0, 1],
                  [0, -1, 1],
                  [-1, -1, math.sqrt(2)],
                  [-1, 1, math.sqrt(2)],
                  [1, -1, math.sqrt(2)],
                  [1, 1, math.sqrt(2)]]

        return motion


def main():
    print(__file__ + " start!!")

    # start and goal position
    # 设置起点、终点、栅格分辨率和机器人半径，单位均为米。
    sx = 10.0  # [m]
    sy = 10.0  # [m]
    gx = 50.0  # [m]
    gy = 50.0  # [m]
    grid_size = 2.0  # [m]
    robot_radius = 1.0  # [m]

    # set obstacle positions
    # 构造示例障碍物：
    # 前四段组成地图外边界，后两段是在地图内部增加的竖向障碍墙。
    ox, oy = [], []
    for i in range(-10, 60):
        ox.append(i)
        oy.append(-10.0)
    for i in range(-10, 60):
        ox.append(60.0)
        oy.append(i)
    for i in range(-10, 61):
        ox.append(i)
        oy.append(60.0)
    for i in range(-10, 61):
        ox.append(-10.0)
        oy.append(i)
    for i in range(-10, 40):
        ox.append(20.0)
        oy.append(i)
    for i in range(0, 40):
        ox.append(40.0)
        oy.append(60.0 - i)

    if show_animation:  # pragma: no cover
        # 绘制障碍物、起点和终点。
        plt.plot(ox, oy, ".k")
        plt.plot(sx, sy, "og")
        plt.plot(gx, gy, "xb")
        plt.grid(True)
        plt.axis("equal")

    # 创建 A* 规划器并执行路径搜索。
    a_star = AStarPlanner(ox, oy, grid_size, robot_radius)
    rx, ry = a_star.planning(sx, sy, gx, gy)

    if show_animation:  # pragma: no cover
        # 搜索完成后绘制最终路径。
        plt.plot(rx, ry, "-r")
        plt.pause(0.001)
        plt.show()


if __name__ == '__main__':
    main()
