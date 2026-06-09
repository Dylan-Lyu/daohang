"""
基于栅格地图的 Bug 路径规划算法示例。

Bug 算法是一类只依赖局部感知的经典机器人路径规划算法。机器人并不预先搜索整张
地图，而是在以下两种运动模式之间切换：

1. ``normal``：直接朝目标移动；
2. ``obs``：直接运动被障碍阻挡后，沿障碍物边界移动。

不同版本的核心区别是“何时离开障碍物边界”：

* Bug0：只要下一步又能直接朝目标走，就立刻离开边界；
* Bug1：完整绕障碍一周，找到边界上离目标最近的点，再回到该点离开；
* Bug2：预先构造起点到终点的离散直线路径（类似理论中的 M-line），绕障时
  再次到达该直线与障碍边界的后续交点便离开。

本实现是教学用的离散化版本：

* 障碍物由整数坐标栅格 ``(obs_x[i], obs_y[i])`` 表示；
* 直接趋近目标时允许 x、y 同时变化，因此相当于 8 邻域运动；
* 沿障碍边界时只尝试上、下、左、右，因此相当于 4 邻域运动；
* 机器人被当作一个质点，没有显式半径和动力学约束；
* ``out_x/out_y`` 不是障碍本身，而是障碍栅格周围可供机器人绕行的外边界点。

author: Sarim Mehdi(muhammadsarim.mehdi@studio.unibo.it)
Source: https://web.archive.org/web/20201103052224/https://sites.google.com/site/ece452bugalgorithms/
"""

import numpy as np
import matplotlib.pyplot as plt

# 设为 False 可关闭 Matplotlib 动画，便于无图形界面运行或测试。
show_animation = True


class BugPlanner:
    """在二维整数栅格上执行 Bug0、Bug1 或 Bug2 路径规划。"""

    def __init__(self, start_x, start_y, goal_x, goal_y, obs_x, obs_y):
        """
        保存规划问题，并从障碍物栅格生成可绕行的外边界。

        Parameters
        ----------
        start_x, start_y : float
            机器人起点坐标。示例虽然使用浮点数，但每次移动量都是 -1、0 或 1。
        goal_x, goal_y : float
            目标点坐标。
        obs_x, obs_y : list
            障碍物栅格的 x、y 坐标；相同下标的两个值组成一个障碍点。
        """
        self.goal_x = goal_x
        self.goal_y = goal_y
        self.obs_x = obs_x
        self.obs_y = obs_y

        # r_x/r_y 保存机器人已经走过的完整轨迹。列表末尾始终是当前位置。
        self.r_x = [start_x]
        self.r_y = [start_y]

        # out_x/out_y 保存障碍物周围“不是障碍物”的 8 邻域点。
        # 这些点共同构成机器人检测和跟随的离散障碍边界。
        self.out_x = []
        self.out_y = []

        # 对每个障碍栅格检查其 8 个邻居：
        #
        #   (-1,+1) (0,+1) (+1,+1)
        #   (-1, 0)  障碍点  (+1, 0)
        #   (-1,-1) (0,-1) (+1,-1)
        #
        # 若邻居本身不属于障碍物，就把它加入外边界集合。
        # 注意：相邻障碍可能产生相同边界点；这里没有去重，但后续仅做坐标匹配，
        # 因而重复点只会增加少量遍历开销，不改变规划结果。
        for o_x, o_y in zip(obs_x, obs_y):
            for add_x, add_y in zip([1, 0, -1, -1, -1, 0, 1, 1],
                                    [1, 1, 1, 0, -1, -1, -1, 0]):
                cand_x, cand_y = o_x + add_x, o_y + add_y
                valid_point = True
                for _x, _y in zip(obs_x, obs_y):
                    if cand_x == _x and cand_y == _y:
                        valid_point = False
                        break
                if valid_point:
                    self.out_x.append(cand_x), self.out_y.append(cand_y)

    def mov_normal(self):
        """
        计算直接趋近目标时的下一步，但不修改机器人轨迹。

        ``np.sign(goal-current)`` 只会返回 -1、0 或 1：

        * 目标坐标更大时，该轴前进一步；
        * 目标坐标更小时，该轴后退一步；
        * 该轴已经对齐时保持不动。

        x 和 y 可在同一步中同时改变，所以机器人能够沿对角线移动。该策略实际
        上每一步都在减小当前位置到目标的切比雪夫距离。
        """
        return self.r_x[-1] + np.sign(self.goal_x - self.r_x[-1]), \
               self.r_y[-1] + np.sign(self.goal_y - self.r_y[-1])

    def mov_to_next_obs(self, visited_x, visited_y):
        """
        在外边界上选择一个尚未访问的 4 邻域点。

        搜索方向固定为右、上、左、下。因此在有多个候选边界点时，这个固定顺序
        决定绕障方向。``visited_x/visited_y`` 记录本轮绕障已访问的点，用于避免
        立即折返，并帮助判断是否已经绕回起始接触点。

        Returns
        -------
        c_x, c_y : float
            找到的下一个边界点；若没有可用点，则返回当前位置。
        back_to_start : bool
            没有未访问边界邻居时为 True。对本实现而言，这通常意味着已沿当前
            障碍边界走完一圈。
        """
        # 边界跟随只允许四连通移动，并按“右、上、左、下”的顺序选第一个可用点。
        for add_x, add_y in zip([1, 0, -1, 0], [0, 1, 0, -1]):
            c_x, c_y = self.r_x[-1] + add_x, self.r_y[-1] + add_y
            for _x, _y in zip(self.out_x, self.out_y):
                use_pt = True
                if c_x == _x and c_y == _y:
                    for v_x, v_y in zip(visited_x, visited_y):
                        if c_x == v_x and c_y == v_y:
                            use_pt = False
                            break
                    if use_pt:
                        return c_x, c_y, False
                if not use_pt:
                    break

        # 四个方向都找不到未访问的边界点，保持原地并报告已闭合。
        return self.r_x[-1], self.r_y[-1], True

    def bug0(self):
        """
        执行 Bug0：能朝目标走就走，受阻时沿边界移动。

        Bug0 的离障规则最激进：处于 ``obs`` 模式时，只要从当前位置执行一次
        ``mov_normal()`` 不会落入障碍物，就立即切回 ``normal``。它通常路径较短，
        但没有完整记录障碍轮廓，在复杂障碍布局中可能反复接触同一障碍。
        """
        # mov_dir 是算法的状态：
        # normal = 朝目标贪心移动；obs = 沿障碍物外边界移动。
        mov_dir = 'normal'

        # 候选下一位置。负无穷只是初始化哨兵值，第一次循环就会被实际坐标覆盖。
        cand_x, cand_y = -np.inf, -np.inf

        if show_animation:
            # 黑点：障碍；绿圆：起点；蓝叉：目标；默认色点：可行走外边界。
            plt.plot(self.obs_x, self.obs_y, ".k")
            plt.plot(self.r_x[-1], self.r_y[-1], "og")
            plt.plot(self.goal_x, self.goal_y, "xb")
            plt.plot(self.out_x, self.out_y, ".")
            plt.grid(True)
            plt.title('BUG 0')

        # 如果起点恰好就在某个外边界点上，则直接进入沿障碍运动状态。
        for x_ob, y_ob in zip(self.out_x, self.out_y):
            if self.r_x[-1] == x_ob and self.r_y[-1] == y_ob:
                mov_dir = 'obs'
                break

        # 仅记录当前这一次绕障过程中访问过的边界点。
        visited_x, visited_y = [], []
        while True:
            # 到达目标后结束。坐标均按整数步更新，所以可以直接比较相等。
            if self.r_x[-1] == self.goal_x and \
                    self.r_y[-1] == self.goal_y:
                break

            # 先依据当前状态生成候选下一步。
            if mov_dir == 'normal':
                cand_x, cand_y = self.mov_normal()
            if mov_dir == 'obs':
                cand_x, cand_y, _ = self.mov_to_next_obs(visited_x, visited_y)

            if mov_dir == 'normal':
                found_boundary = False

                # 直接运动的候选点若属于外边界，说明机器人已经接触障碍附近。
                # 将该接触点写入轨迹，并从下一轮开始沿边界绕行。
                for x_ob, y_ob in zip(self.out_x, self.out_y):
                    if cand_x == x_ob and cand_y == y_ob:
                        self.r_x.append(cand_x), self.r_y.append(cand_y)

                        # 开始一次新的绕障，旧障碍的访问记录不再需要。
                        visited_x[:], visited_y[:] = [], []
                        visited_x.append(cand_x), visited_y.append(cand_y)
                        mov_dir = 'obs'
                        found_boundary = True
                        break

                # 没碰到外边界，正常接受贪心候选点。
                if not found_boundary:
                    self.r_x.append(cand_x), self.r_y.append(cand_y)
            elif mov_dir == 'obs':
                # 检查“从当前位置朝目标走一步”是否会直接进入障碍物内部。
                can_go_normal = True
                for x_ob, y_ob in zip(self.obs_x, self.obs_y):
                    if self.mov_normal()[0] == x_ob and \
                            self.mov_normal()[1] == y_ob:
                        can_go_normal = False
                        break

                if can_go_normal:
                    # Bug0 的离障条件：下一步不撞障碍就立即恢复直接运动。
                    # 本轮不写入 cand_x/cand_y；下一轮会重新计算朝目标的一步。
                    mov_dir = 'normal'
                else:
                    # 仍被障碍挡住，接受边界跟随产生的候选点。
                    self.r_x.append(cand_x), self.r_y.append(cand_y)
                    visited_x.append(cand_x), visited_y.append(cand_y)

            if show_animation:
                # 反复绘制当前完整轨迹，形成规划过程动画。
                plt.plot(self.r_x, self.r_y, "-r")
                plt.pause(0.001)
        if show_animation:
            plt.show()

    def bug1(self):
        """
        执行 Bug1：完整探测障碍边界，再从离目标最近的边界点离开。

        每次接触障碍后分两轮：

        1. 第一轮完整绕障，计算每个候选边界点到目标的欧氏距离，保存最小者；
        2. 回到接触点后开始第二轮，再沿同一边界走到保存的最近点；
        3. 从最近点切回直接趋近目标的模式。

        第一轮主要用于探测，不应成为最终路径的一部分，因此探测完成后会从
        ``r_x/r_y`` 中删除这一圈轨迹，再记录第二轮真正采用的路径。
        """
        mov_dir = 'normal'
        cand_x, cand_y = -np.inf, -np.inf

        # exit_x/exit_y：当前障碍边界上已发现的最佳离障点。
        exit_x, exit_y = -np.inf, -np.inf

        # dist：最佳离障点到目标的最小欧氏距离。
        dist = np.inf

        # back_to_start：第一轮是否已走完一圈；second_round：是否正在第二轮。
        back_to_start = False
        second_round = False

        if show_animation:
            plt.plot(self.obs_x, self.obs_y, ".k")
            plt.plot(self.r_x[-1], self.r_y[-1], "og")
            plt.plot(self.goal_x, self.goal_y, "xb")
            plt.plot(self.out_x, self.out_y, ".")
            plt.grid(True)
            plt.title('BUG 1')

        # 起点位于障碍外边界时，直接开始绕障。
        for xob, yob in zip(self.out_x, self.out_y):
            if self.r_x[-1] == xob and self.r_y[-1] == yob:
                mov_dir = 'obs'
                break

        visited_x, visited_y = [], []
        while True:
            if self.r_x[-1] == self.goal_x and \
                    self.r_y[-1] == self.goal_y:
                break

            # 根据状态计算候选点。边界函数还会报告是否已无未访问邻居。
            if mov_dir == 'normal':
                cand_x, cand_y = self.mov_normal()
            if mov_dir == 'obs':
                cand_x, cand_y, back_to_start = \
                    self.mov_to_next_obs(visited_x, visited_y)
            if mov_dir == 'normal':
                found_boundary = False
                for x_ob, y_ob in zip(self.out_x, self.out_y):
                    if cand_x == x_ob and cand_y == y_ob:
                        # 记录本次障碍的首次接触点，并初始化一次新的两轮绕障。
                        self.r_x.append(cand_x), self.r_y.append(cand_y)
                        visited_x[:], visited_y[:] = [], []
                        visited_x.append(cand_x), visited_y.append(cand_y)
                        mov_dir = 'obs'
                        dist = np.inf
                        back_to_start = False
                        second_round = False
                        found_boundary = True
                        break
                if not found_boundary:
                    self.r_x.append(cand_x), self.r_y.append(cand_y)
            elif mov_dir == 'obs':
                # 计算候选边界点到目标的欧氏距离。
                d = np.linalg.norm(np.array([cand_x, cand_y] -
                                            np.array([self.goal_x,
                                                      self.goal_y])))

                # 第一轮不断更新离目标最近的边界点；第二轮不再修改它。
                if d < dist and not second_round:
                    exit_x, exit_y = cand_x, cand_y
                    dist = d

                if back_to_start and not second_round:
                    # 第一轮已闭合。转入第二轮，并删除第一轮“仅用于探测”的轨迹。
                    second_round = True
                    del self.r_x[-len(visited_x):]
                    del self.r_y[-len(visited_y):]
                    visited_x[:], visited_y[:] = [], []

                # 无论处于哪一轮，都接受当前边界候选点并更新访问记录。
                self.r_x.append(cand_x), self.r_y.append(cand_y)
                visited_x.append(cand_x), visited_y.append(cand_y)

                # 第二轮到达最近点后，下一轮开始重新朝目标直行。
                if cand_x == exit_x and \
                        cand_y == exit_y and \
                        second_round:
                    mov_dir = 'normal'
            if show_animation:
                plt.plot(self.r_x, self.r_y, "-r")
                plt.pause(0.001)
        if show_animation:
            plt.show()

    def bug2(self):
        """
        执行本示例中的 Bug2：在目标方向直线的后续边界交点离障。

        标准 Bug2 使用连接起点与终点的 M-line：机器人碰到障碍后沿边界走，直到
        再次到达 M-line 上一个比接触点更接近目标的位置。本离散实现先用与
        ``mov_normal`` 相同的规则生成整条离散直线路径，并收集该路径与
        ``out_x/out_y`` 的所有交点 ``hit_x/hit_y``。

        每次沿边界移动到列表中的下一个交点时，就切回直接运动。交点按起点到
        终点的顺序依次删除，因此后续绕障只会使用尚未经过的直线交点。
        """
        mov_dir = 'normal'
        cand_x, cand_y = -np.inf, -np.inf
        if show_animation:
            plt.plot(self.obs_x, self.obs_y, ".k")
            plt.plot(self.r_x[-1], self.r_y[-1], "og")
            plt.plot(self.goal_x, self.goal_y, "xb")
            plt.plot(self.out_x, self.out_y, ".")

        # straight_x/straight_y：从当前起点到目标的离散 M-line。
        # hit_x/hit_y：该直线与障碍外边界的交点，顺序与前进方向一致。
        straight_x, straight_y = [self.r_x[-1]], [self.r_y[-1]]
        hit_x, hit_y = [], []

        # 沿“直接趋近目标”的规则离线生成整条直线路径。
        while True:
            if straight_x[-1] == self.goal_x and \
                    straight_y[-1] == self.goal_y:
                break
            c_x = straight_x[-1] + np.sign(self.goal_x - straight_x[-1])
            c_y = straight_y[-1] + np.sign(self.goal_y - straight_y[-1])

            # 当前直线点若落在外边界上，就记为潜在的接触/离障点。
            for x_ob, y_ob in zip(self.out_x, self.out_y):
                if c_x == x_ob and c_y == y_ob:
                    hit_x.append(c_x), hit_y.append(c_y)
                    break
            straight_x.append(c_x), straight_y.append(c_y)

        if show_animation:
            # 逗号标记离散直线，菱形标记它与障碍外边界的交点。
            plt.plot(straight_x, straight_y, ",")
            plt.plot(hit_x, hit_y, "d")
            plt.grid(True)
            plt.title('BUG 2')

        # 与前两个算法相同：起点在边界时直接切换到绕障模式。
        for x_ob, y_ob in zip(self.out_x, self.out_y):
            if self.r_x[-1] == x_ob and self.r_y[-1] == y_ob:
                mov_dir = 'obs'
                break

        visited_x, visited_y = [], []
        while True:
            if self.r_x[-1] == self.goal_x \
                    and self.r_y[-1] == self.goal_y:
                break
            if mov_dir == 'normal':
                cand_x, cand_y = self.mov_normal()
            if mov_dir == 'obs':
                cand_x, cand_y, _ = self.mov_to_next_obs(visited_x, visited_y)
            if mov_dir == 'normal':
                found_boundary = False
                for x_ob, y_ob in zip(self.out_x, self.out_y):
                    if cand_x == x_ob and cand_y == y_ob:
                        # 到达当前直线上的第一个边界交点，即障碍接触点。
                        self.r_x.append(cand_x), self.r_y.append(cand_y)
                        visited_x[:], visited_y[:] = [], []
                        visited_x.append(cand_x), visited_y.append(cand_y)

                        # 删掉当前接触点，列表首项随即成为沿直线前进方向上的
                        # 下一个边界交点，也就是本次绕障要寻找的离障候选点。
                        del hit_x[0]
                        del hit_y[0]
                        mov_dir = 'obs'
                        found_boundary = True
                        break
                if not found_boundary:
                    self.r_x.append(cand_x), self.r_y.append(cand_y)
            elif mov_dir == 'obs':
                # 接受边界跟随步骤。
                self.r_x.append(cand_x), self.r_y.append(cand_y)
                visited_x.append(cand_x), visited_y.append(cand_y)

                # 若重新到达离散 M-line 的某个后续交点，则消费该交点并离障。
                for i_x, i_y in zip(range(len(hit_x)), range(len(hit_y))):
                    if cand_x == hit_x[i_x] and cand_y == hit_y[i_y]:
                        del hit_x[i_x]
                        del hit_y[i_y]
                        mov_dir = 'normal'
                        break
            if show_animation:
                plt.plot(self.r_x, self.r_y, "-r")
                plt.pause(0.001)
        if show_animation:
            plt.show()


def main(bug_0, bug_1, bug_2):
    """构造示例栅格地图，并运行选中的 Bug 算法。"""

    # 障碍坐标使用两个平行列表保存，o_x[k] 与 o_y[k] 组成第 k 个障碍点。
    o_x, o_y = [], []

    # 起点和目标。虽然写成浮点数，整个示例仍在整数栅格上运动。
    s_x = 0.0
    s_y = 0.0
    g_x = 167.0
    g_y = 50.0

    # 以下每个双重循环都填充一个轴对齐的实心矩形障碍。
    # 矩形 1：x 属于 [20, 39]，y 属于 [20, 39]。
    for i in range(20, 40):
        for j in range(20, 40):
            o_x.append(i)
            o_y.append(j)

    # 矩形 2：x 属于 [60, 99]，y 属于 [40, 79]。
    for i in range(60, 100):
        for j in range(40, 80):
            o_x.append(i)
            o_y.append(j)

    # 矩形 3：x 属于 [120, 139]，y 属于 [80, 99]。
    for i in range(120, 140):
        for j in range(80, 100):
            o_x.append(i)
            o_y.append(j)

    # 矩形 4：x 属于 [80, 139]，y 属于 [0, 19]。
    for i in range(80, 140):
        for j in range(0, 20):
            o_x.append(i)
            o_y.append(j)

    # 矩形 5：x 属于 [0, 19]，y 属于 [60, 99]。
    for i in range(0, 20):
        for j in range(60, 100):
            o_x.append(i)
            o_y.append(j)

    # 矩形 6：x 属于 [20, 39]，y 属于 [80, 99]。
    for i in range(20, 40):
        for j in range(80, 100):
            o_x.append(i)
            o_y.append(j)

    # 矩形 7：x 属于 [120, 159]，y 属于 [40, 59]。
    for i in range(120, 160):
        for j in range(40, 60):
            o_x.append(i)
            o_y.append(j)

    # 每种算法使用新的规划器实例，避免上一种算法留下的轨迹影响下一种。
    if bug_0:
        my_Bug = BugPlanner(s_x, s_y, g_x, g_y, o_x, o_y)
        my_Bug.bug0()
    if bug_1:
        my_Bug = BugPlanner(s_x, s_y, g_x, g_y, o_x, o_y)
        my_Bug.bug1()
    if bug_2:
        my_Bug = BugPlanner(s_x, s_y, g_x, g_y, o_x, o_y)
        my_Bug.bug2()


if __name__ == '__main__':
    # 默认只演示 Bug0。可将对应参数改为 True 来观察 Bug1 或 Bug2。
    main(bug_0=True, bug_1=False, bug_2=False)
