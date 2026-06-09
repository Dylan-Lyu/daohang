"""
LQR 速度与转向联合控制路径跟踪示例

这个脚本演示一个车辆模型如何沿着给定参考路径行驶，并同时控制：

1. 横向位置误差：车辆不要偏离路径；
2. 航向角误差：车辆朝向要贴合路径切线方向；
3. 速度误差：车辆速度要跟随目标速度曲线。

核心方法是离散时间 LQR（Linear Quadratic Regulator，线性二次型调节器）。

整体流程：

1. 用三次样条 cubic_spline_planner 根据路点生成平滑参考路径；
2. 参考路径提供：
   - cx, cy：路径点坐标；
   - cyaw：路径切线方向；
   - ck：路径曲率；
   - s：路径累计长度；
3. 根据路径方向生成目标速度 profile；
4. 在仿真循环中：
   - 找到车辆当前位置最近的路径点；
   - 计算横向误差 e、航向误差 th_e、速度误差 delta_v；
   - 构造离散线性误差模型 x[k+1] = A x[k] + B u[k]；
   - 解离散代数 Riccati 方程，得到 LQR 增益 K；
   - 计算反馈控制 u = -Kx；
   - 叠加曲率前馈转角，得到最终转向角；
   - 用车辆运动学模型更新状态。

控制输入：

- delta：前轮转角 steering angle，用于横向路径跟踪；
- accel：加速度 acceleration，用于速度跟踪。

状态误差向量：

    x = [e, dot_e, th_e, dot_th_e, delta_v]

其中：

- e：车辆到参考路径的有符号横向距离；
- dot_e：横向误差变化率；
- th_e：车辆航向角与参考路径航向角之差；
- dot_th_e：航向误差变化率；
- delta_v：当前速度与目标速度之差。

理论上，LQR 最小化下面的代价函数：

    J = sum( x[k].T Q x[k] + u[k].T R u[k] )

Q 越大，控制器越努力减小状态误差；
R 越大，控制器越克制控制输入，动作更平滑但误差可能更大。

author Atsushi Sakai (@Atsushi_twi)
中文注释补充：用于解释 LQR 路径跟踪的代码架构、控制理论和实现细节。
"""

import math
import sys
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as la
import pathlib

# 将项目根目录加入 sys.path。
# 这样即使直接运行本文件，也能导入项目里的 utils 和 PathPlanning 模块。
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))

from utils.angle import angle_mod
from PathPlanning.CubicSpline import cubic_spline_planner

# === Parameters =====

# LQR 权重矩阵。
#
# lqr_Q：状态误差权重，shape = (5, 5)。
#        对应状态误差 x = [e, dot_e, th_e, dot_th_e, delta_v]。
#        当前使用单位矩阵，表示五个误差项权重相同。
#
# lqr_R：控制输入权重，shape = (2, 2)。
#        对应输入 u = [delta_feedback, accel]。
#        当前使用单位矩阵，表示转向反馈和加速度控制权重相同。
lqr_Q = np.eye(5)
lqr_R = np.eye(2)

dt = 0.1  # 仿真时间步长 [s]
L = 0.5  # 车辆轴距，即前后轮之间距离 [m]
max_steer = np.deg2rad(45.0)  # 最大前轮转角 [rad]

# 是否显示 matplotlib 动画。
# 单元测试或只想快速验证算法时，可以设为 False。
show_animation = True


class State:
    """车辆状态。

    这里使用简化单车模型（bicycle model）的状态：

    - x：车辆后轴中心或车辆参考点的世界坐标 x；
    - y：车辆后轴中心或车辆参考点的世界坐标 y；
    - yaw：车辆航向角；
    - v：车辆纵向速度。
    """

    def __init__(self, x=0.0, y=0.0, yaw=0.0, v=0.0):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.v = v


def update(state, a, delta):
    """根据车辆运动学模型更新状态。

    参数：
        state: 当前车辆状态
        a: 加速度控制输入 [m/s^2]
        delta: 前轮转角控制输入 [rad]

    使用的离散单车模型：

        x[k+1]   = x[k] + v * cos(yaw) * dt
        y[k+1]   = y[k] + v * sin(yaw) * dt
        yaw[k+1] = yaw[k] + v / L * tan(delta) * dt
        v[k+1]   = v[k] + a * dt

    注意：
        这里没有复杂轮胎模型、侧偏角模型或动力学约束，
        属于低速/中低速路径跟踪常用的运动学近似。
    """

    # 限制前轮转角，避免输入超过车辆物理极限。
    if delta >= max_steer:
        delta = max_steer
    if delta <= - max_steer:
        delta = - max_steer

    # 使用当前速度和航向角推进位置。
    state.x = state.x + state.v * math.cos(state.yaw) * dt
    state.y = state.y + state.v * math.sin(state.yaw) * dt

    # 单车模型航向角更新。
    # 转角越大、速度越高、轴距越短，yaw 变化越快。
    state.yaw = state.yaw + state.v / L * math.tan(delta) * dt

    # 速度由加速度积分得到。
    state.v = state.v + a * dt

    return state


def pi_2_pi(angle):
    """把角度规范到 [-pi, pi] 区间。"""
    return angle_mod(angle)


def solve_dare(A, B, Q, R):
    """
    求解离散代数 Riccati 方程（DARE）。

    离散线性系统：

        x[k+1] = A x[k] + B u[k]

    LQR 代价函数：

        J = sum( x[k].T Q x[k] + u[k].T R u[k] )

    无限时域离散 LQR 的最优反馈增益 K 需要通过 Riccati 方程得到矩阵 X：

        X = A.T X A - A.T X B (R + B.T X B)^-1 B.T X A + Q

    这个函数使用迭代法求解 X。

    参数：
        A: 状态转移矩阵
        B: 输入矩阵
        Q: 状态误差权重矩阵
        R: 控制输入权重矩阵

    返回：
        x_next: 近似收敛后的 Riccati 解 X
    """
    # 初始解使用 Q。
    x = Q
    x_next = Q

    # 最大迭代次数和收敛阈值。
    max_iter = 150
    eps = 0.01

    for i in range(max_iter):
        # DARE 迭代公式。
        x_next = A.T @ x @ A - A.T @ x @ B @ \
                 la.inv(R + B.T @ x @ B) @ B.T @ x @ A + Q

        # 如果相邻两次迭代变化很小，则认为收敛。
        if (abs(x_next - x)).max() < eps:
            break
        x = x_next

    return x_next


def dlqr(A, B, Q, R):
    """求解离散时间 LQR 控制器。

    系统模型：

        x[k+1] = A x[k] + B u[k]

    优化目标：

        cost = sum x[k].T * Q * x[k] + u[k].T * R * u[k]

    最优控制律：

        u[k] = -K x[k]

    其中：

        K = (B.T X B + R)^-1 B.T X A

    X 来自离散代数 Riccati 方程。

    # ref Bertsekas, p.151
    """

    # 先求 Riccati 方程的解 X。
    X = solve_dare(A, B, Q, R)

    # 根据 X 计算 LQR 反馈增益 K。
    K = la.inv(B.T @ X @ B + R) @ (B.T @ X @ A)

    # 闭环系统矩阵为 A - B K。
    # 其特征值可以用于判断闭环系统稳定性。
    eig_result = la.eig(A - B @ K)

    return K, X, eig_result[0]


def lqr_speed_steering_control(state, cx, cy, cyaw, ck, pe, pth_e, sp, Q, R):
    """计算当前时刻的 LQR 转向角和加速度。

    参数：
        state: 当前车辆状态
        cx, cy: 参考路径点坐标
        cyaw: 参考路径每个点的航向角
        ck: 参考路径每个点的曲率 curvature
        pe: 上一时刻横向误差 previous e
        pth_e: 上一时刻航向角误差 previous theta error
        sp: 目标速度序列 speed profile
        Q: LQR 状态误差权重
        R: LQR 控制输入权重

    返回：
        delta: 最终前轮转角
        ind: 当前跟踪的最近路径点索引
        e: 当前横向误差
        th_e: 当前航向角误差
        accel: 当前加速度控制输入

    控制结构：

        delta = feedforward + feedback

    - feedforward：由路径曲率直接给出的几何转角；
    - feedback：LQR 根据误差状态算出的修正转角。

    加速度 accel 直接由 LQR 反馈输出，用于减小速度误差。
    """
    # 找到车辆当前位置到参考路径最近的点，同时得到有符号横向误差 e。
    ind, e = calc_nearest_index(state, cx, cy, cyaw)

    # 最近路径点对应的目标速度。
    tv = sp[ind]

    # 最近路径点对应曲率。
    k = ck[ind]

    # 当前车辆速度。
    v = state.v

    # 航向角误差：当前车辆 yaw - 路径切线 yaw。
    th_e = pi_2_pi(state.yaw - cyaw[ind])

    # 线性误差模型的状态矩阵 A。
    #
    # 状态向量：
    #     x = [e, dot_e, th_e, dot_th_e, delta_v]
    #
    # 直观理解：
    #
    # - e[k+1] 约等于 e[k] + dot_e[k] * dt
    # - dot_e 与航向误差 th_e 和速度 v 有关
    # - th_e[k+1] 约等于 th_e[k] + dot_th_e[k] * dt
    # - dot_th_e 由转向控制影响，因此本行在 A 中为 0，在 B 中体现
    # - delta_v[k+1] 保留 delta_v[k]，并由加速度输入修正
    #
    # A = [1.0, dt, 0.0, 0.0, 0.0
    #      0.0, 0.0, v, 0.0, 0.0]
    #      0.0, 0.0, 1.0, dt, 0.0]
    #      0.0, 0.0, 0.0, 0.0, 0.0]
    #      0.0, 0.0, 0.0, 0.0, 1.0]
    A = np.zeros((5, 5))
    A[0, 0] = 1.0
    A[0, 1] = dt
    A[1, 2] = v
    A[2, 2] = 1.0
    A[2, 3] = dt
    A[4, 4] = 1.0

    # 输入矩阵 B。
    #
    # 输入向量：
    #     u = [delta_feedback, accel]
    #
    # - 转向角主要影响航向误差变化率 dot_th_e；
    # - 加速度主要影响速度误差 delta_v；
    # - 对于单车模型，yaw_rate 近似为 v / L * delta。
    #
    # B = [0.0, 0.0
    #     0.0, 0.0
    #     0.0, 0.0
    #     v/L, 0.0
    #     0.0, dt]
    B = np.zeros((5, 2))
    B[3, 0] = v / L
    B[4, 1] = dt

    # 根据当前速度线性化得到的 A/B，求 LQR 增益 K。
    # 这里每个控制周期都会重新计算 K，因此属于局部线性化的反馈控制。
    K, _, _ = dlqr(A, B, Q, R)

    # state vector
    # x = [e, dot_e, th_e, dot_th_e, delta_v]
    # e: lateral distance to the path
    # dot_e: derivative of e
    # th_e: angle difference to the path
    # dot_th_e: derivative of th_e
    # delta_v: difference between current speed and target speed
    x = np.zeros((5, 1))
    x[0, 0] = e
    x[1, 0] = (e - pe) / dt
    x[2, 0] = th_e
    x[3, 0] = (th_e - pth_e) / dt
    x[4, 0] = v - tv

    # input vector
    # u = [delta, accel]
    # delta: steering angle
    # accel: acceleration
    #
    # LQR 反馈控制律：u* = -Kx。
    # 当误差为 0 时，反馈项为 0；
    # 当误差偏离参考路径时，反馈项会把车辆拉回参考轨迹。
    ustar = -K @ x

    # 计算前馈转角。
    #
    # 对于单车模型，稳定跟踪曲率 k 的路径时，几何关系近似：
    #     tan(delta) / L = k
    # 因此：
    #     delta = atan(L * k)
    #
    # 这部分不依赖当前误差，只由参考路径曲率决定。
    ff = math.atan2(L * k, 1)  # feedforward steering angle

    # LQR 反馈转角，用于修正横向误差和航向误差。
    fb = pi_2_pi(ustar[0, 0])  # feedback steering angle

    # 最终转角 = 曲率前馈 + LQR 反馈。
    delta = ff + fb

    # LQR 输出的第二个输入是加速度，用于控制速度误差。
    accel = ustar[1, 0]

    return delta, ind, e, th_e, accel


def calc_nearest_index(state, cx, cy, cyaw):
    """寻找车辆当前位置在参考路径上的最近点。

    参数：
        state: 当前车辆状态
        cx, cy: 参考路径点坐标
        cyaw: 参考路径航向角

    返回：
        ind: 最近路径点索引
        mind: 有符号横向距离误差

    有符号误差的意义：

    - 绝对值表示车辆离路径有多远；
    - 正负号表示车辆在路径左侧还是右侧。

    代码通过比较“路径朝向”和“车辆到路径点方向”的夹角来决定正负号。
    """
    # 计算车辆到每个路径点的 x/y 差。
    dx = [state.x - icx for icx in cx]
    dy = [state.y - icy for icy in cy]

    # 使用平方距离寻找最近路径点，避免不必要的 sqrt。
    d = [idx ** 2 + idy ** 2 for (idx, idy) in zip(dx, dy)]

    mind = min(d)

    ind = d.index(mind)

    # 最近距离。
    mind = math.sqrt(mind)

    # 从车辆指向最近路径点的向量。
    dxl = cx[ind] - state.x
    dyl = cy[ind] - state.y

    # 根据路径航向和车辆到路径点方向的相对角度决定横向误差符号。
    angle = pi_2_pi(cyaw[ind] - math.atan2(dyl, dxl))
    if angle < 0:
        mind *= -1

    return ind, mind


def do_simulation(cx, cy, cyaw, ck, speed_profile, goal):
    """执行完整路径跟踪仿真。

    参数：
        cx, cy: 参考路径坐标
        cyaw: 参考路径航向角
        ck: 参考路径曲率
        speed_profile: 目标速度序列
        goal: 目标点 [x, y]

    返回：
        t, x, y, yaw, v: 仿真历史数据，用于绘图和分析
    """
    T = 500.0  # 最大仿真时间 [s]，防止无法到达目标时无限循环
    goal_dis = 0.3  # 距离目标小于该值即认为到达 [m]
    stop_speed = 0.05  # 低于该速度认为车辆近似停止 [m/s]

    # 初始车辆状态。
    state = State(x=-0.0, y=-0.0, yaw=0.0, v=0.0)

    # 历史数据。
    time = 0.0
    x = [state.x]
    y = [state.y]
    yaw = [state.yaw]
    v = [state.v]
    t = [0.0]

    # 上一时刻横向误差和航向误差。
    # 用于差分计算 dot_e 和 dot_th_e。
    e, e_th = 0.0, 0.0

    while T >= time:
        # 计算 LQR 控制输入：
        # dl: steering delta
        # ai: acceleration
        dl, target_ind, e, e_th, ai = lqr_speed_steering_control(
            state, cx, cy, cyaw, ck, e, e_th, speed_profile, lqr_Q, lqr_R)

        # 使用车辆模型推进状态。
        state = update(state, ai, dl)

        # 如果速度接近 0，向前推进目标点索引，避免停在同一个点附近。
        if abs(state.v) <= stop_speed:
            target_ind += 1

        time = time + dt

        # 检查是否到达目标点。
        dx = state.x - goal[0]
        dy = state.y - goal[1]
        if math.hypot(dx, dy) <= goal_dis:
            print("Goal")
            break

        # 保存历史。
        x.append(state.x)
        y.append(state.y)
        yaw.append(state.yaw)
        v.append(state.v)
        t.append(time)

        if target_ind % 1 == 0 and show_animation:
            plt.cla()
            # 允许按 Esc 退出动画窗口。
            plt.gcf().canvas.mpl_connect(
                'key_release_event',
                lambda event: [exit(0) if event.key == 'escape' else None])

            # 红线：参考路径。
            plt.plot(cx, cy, "-r", label="course")
            # 蓝点：车辆实际轨迹。
            plt.plot(x, y, "ob", label="trajectory")
            # 绿叉：当前最近/目标路径点。
            plt.plot(cx[target_ind], cy[target_ind], "xg", label="target")
            plt.axis("equal")
            plt.grid(True)
            plt.title("speed[km/h]:" + str(round(state.v * 3.6, 2))
                      + ",target index:" + str(target_ind))
            plt.pause(0.0001)

    return t, x, y, yaw, v


def calc_speed_profile(cyaw, target_speed):
    """根据路径航向角生成目标速度曲线。

    参数：
        cyaw: 参考路径每个点的航向角
        target_speed: 基准目标速度 [m/s]

    返回：
        speed_profile: 与路径点一一对应的目标速度列表

    这个函数的作用：

    - 默认整条路径使用 target_speed；
    - 如果路径航向角出现较大跳变，认为车辆需要倒车/换向；
    - 换向点速度设为 0；
    - 接近路径终点时逐渐降速。

    对于一般平滑路径，速度大多保持为正的 target_speed。
    """
    speed_profile = [target_speed] * len(cyaw)

    # direction = 1 表示前进，direction = -1 表示倒车。
    direction = 1.0

    # Set stop point
    for i in range(len(cyaw) - 1):
        # 相邻路径点航向角变化。
        dyaw = abs(cyaw[i + 1] - cyaw[i])

        # 如果航向角跳变在 [45 deg, 90 deg) 之间，
        # 这里把它视作换向点。
        switch = math.pi / 4.0 <= dyaw < math.pi / 2.0

        if switch:
            direction *= -1

        if direction != 1.0:
            speed_profile[i] = - target_speed
        else:
            speed_profile[i] = target_speed

        # 换向点速度设为 0，让车辆有停止再反向的效果。
        if switch:
            speed_profile[i] = 0.0

    # speed down
    # 终点前 40 个路径点逐渐降速，避免高速冲过目标点。
    for i in range(40):
        speed_profile[-i] = target_speed / (50 - i)
        if speed_profile[-i] <= 1.0 / 3.6:
            speed_profile[-i] = 1.0 / 3.6

    return speed_profile


def main():
    """构造参考路径并运行 LQR 速度/转向路径跟踪仿真。"""
    print("LQR steering control tracking start!!")

    # 手工给定稀疏路点。
    ax = [0.0, 6.0, 12.5, 10.0, 17.5, 20.0, 25.0]
    ay = [0.0, -3.0, -5.0, 6.5, 3.0, 0.0, 0.0]
    goal = [ax[-1], ay[-1]]

    # 使用三次样条把稀疏路点平滑成连续参考路径。
    #
    # cx, cy: 采样后的路径点
    # cyaw: 每个路径点处的航向角
    # ck: 每个路径点处的曲率
    # s: 路径累计长度
    cx, cy, cyaw, ck, s = cubic_spline_planner.calc_spline_course(
        ax, ay, ds=0.1)

    # 目标速度：10 km/h 转换为 m/s。
    target_speed = 10.0 / 3.6  # simulation parameter km/h -> m/s

    # 为每个路径点生成目标速度。
    sp = calc_speed_profile(cyaw, target_speed)

    # 执行仿真。
    t, x, y, yaw, v = do_simulation(cx, cy, cyaw, ck, sp, goal)

    if show_animation:  # pragma: no cover
        plt.close()

        # 图 1：路径跟踪结果。
        plt.subplots(1)
        plt.plot(ax, ay, "xb", label="waypoints")
        plt.plot(cx, cy, "-r", label="target course")
        plt.plot(x, y, "-g", label="tracking")
        plt.grid(True)
        plt.axis("equal")
        plt.xlabel("x[m]")
        plt.ylabel("y[m]")
        plt.legend()

        # 图 2：速度随时间变化。
        plt.subplots(1)
        plt.plot(t, np.array(v)*3.6, label="speed")
        plt.grid(True)
        plt.xlabel("Time [sec]")
        plt.ylabel("Speed [m/s]")
        plt.legend()

        # 图 3：参考路径航向角随路径长度变化。
        plt.subplots(1)
        plt.plot(s, [np.rad2deg(iyaw) for iyaw in cyaw], "-r", label="yaw")
        plt.grid(True)
        plt.legend()
        plt.xlabel("line length[m]")
        plt.ylabel("yaw angle[deg]")

        # 图 4：参考路径曲率随路径长度变化。
        plt.subplots(1)
        plt.plot(s, ck, "-r", label="curvature")
        plt.grid(True)
        plt.legend()
        plt.xlabel("line length[m]")
        plt.ylabel("curvature [1/m]")

        plt.show()


if __name__ == '__main__':
    main()
