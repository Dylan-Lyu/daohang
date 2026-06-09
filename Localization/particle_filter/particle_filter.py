"""
粒子滤波定位（Particle Filter Localization）示例程序

这个文件演示的是“已知地图下的机器人定位”，不是 SLAM。

已知信息：

- 环境里有若干固定 RF_ID/RFID 地标，它们的世界坐标是已知的；
- 机器人可以测量自己到可见地标的距离；
- 机器人可以读取带噪声的控制输入/里程计输入。

需要估计：

- 机器人当前状态 x = [x, y, yaw, v]。

粒子滤波的核心思想：

- 用很多个粒子表示机器人可能的位置假设；
- 每个粒子是一种可能状态 [x, y, yaw, v]；
- 根据运动模型预测粒子位置；
- 根据传感器观测计算每个粒子的权重；
- 高权重粒子代表“更符合观测”的状态假设；
- 当有效粒子数过低时重采样，淘汰低权重粒子，复制高权重粒子。

本示例中：

- 蓝线是真实轨迹；
- 黑线是 dead reckoning 轨迹，即只靠带噪声输入积分的轨迹；
- 红线是粒子滤波估计轨迹；
- 红点是粒子；
- 红色虚线椭圆是估计协方差在 x-y 平面上的可视化。

author: Atsushi Sakai (@Atsushi_twi)
中文注释补充：用于解释粒子滤波定位的代码架构和算法流程。
"""

import sys
import pathlib

# 将项目根目录加入 sys.path。
# 这样直接运行本文件时，也能导入根目录下的 utils 包。
#
# 如果从项目根目录用模块方式运行：
#     python -m Localization.particle_filter.particle_filter
# 这段通常不是必须的；但如果直接运行：
#     python Localization\particle_filter\particle_filter.py
# 它可以避免找不到 utils 的问题。
sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))

import math

import matplotlib.pyplot as plt
import numpy as np

from utils.angle import rot_mat_2d

# 粒子滤波估计时使用的噪声参数。
#
# Q：距离观测误差协方差。
#    本示例的观测只有“到地标的距离”，所以 Q 是 1x1。
#    标准差为 0.2 m，协方差为 0.2^2。
#
# R：控制输入误差协方差。
#    控制输入 u = [v, yaw_rate]：
#    - v 是线速度 [m/s]
#    - yaw_rate 是角速度 [rad/s]
#    标准差分别为 2.0 m/s 和 40 deg/s。
Q = np.diag([0.2]) ** 2  # range error
R = np.diag([2.0, np.deg2rad(40.0)]) ** 2  # input error

# 仿真中真实传感器/真实控制输入使用的噪声参数。
#
# Q_sim 和 R_sim 用来生成模拟数据；
# Q 和 R 用来让粒子滤波器进行估计。
# 两组参数分开写，是为了区分“真实世界产生噪声”和“算法认为噪声有多大”。
Q_sim = np.diag([0.2]) ** 2
R_sim = np.diag([1.0, np.deg2rad(30.0)]) ** 2

DT = 0.1  # 仿真时间步长 [s]
SIM_TIME = 50.0  # 总仿真时间 [s]
MAX_RANGE = 20.0  # 最大观测距离；超过这个距离的地标不可见

# 粒子滤波参数。
NP = 100  # 粒子数量；越多越稳定，但计算量越大
NTh = NP / 2.0  # 重采样阈值；有效粒子数低于它时触发重采样

# 是否显示 matplotlib 动画。
# 单元测试或只想快速验证算法时可以设为 False。
show_animation = True


def calc_input():
    """生成理想控制输入。

    本示例中机器人始终以固定速度运动：

    - 线速度 v = 1.0 m/s
    - 角速度 yaw_rate = 0.1 rad/s

    返回：
        u: shape = (2, 1)，列向量 [v, yaw_rate]
    """
    v = 1.0  # [m/s]
    yaw_rate = 0.1  # [rad/s]
    u = np.array([[v, yaw_rate]]).T
    return u


def observation(x_true, xd, u, rf_id):
    """生成一次仿真观测。

    这个函数扮演“真实世界 + 传感器”的角色：

    1. 用理想控制输入 u 推进真实状态 x_true；
    2. 根据真实状态和已知地标 rf_id 生成带噪声距离观测 z；
    3. 给控制输入 u 添加噪声，得到粒子滤波器实际使用的 ud；
    4. 用 ud 推进 dead reckoning 状态 xd。

    参数：
        x_true: 机器人真实状态，shape = (4, 1)
        xd: dead reckoning 状态，shape = (4, 1)
        u: 理想控制输入，shape = (2, 1)
        rf_id: 地标真实坐标，shape = (N, 2)，每行是 [x, y]

    返回：
        x_true: 更新后的真实状态
        z: 当前可见地标的距离观测，shape = (M, 3)
           每行是 [distance, landmark_x, landmark_y]
        xd: 更新后的 dead reckoning 状态
        ud: 带噪声控制输入，粒子滤波器会使用它
    """
    # 使用无噪声控制输入推进真实状态。
    x_true = motion_model(x_true, u)

    # 初始化观测矩阵。
    # 每一行代表一个可见地标：
    #     [带噪声距离, 地标 x 坐标, 地标 y 坐标]
    z = np.zeros((0, 3))

    for i in range(len(rf_id[:, 0])):

        # 计算机器人真实位置到第 i 个地标的真实距离。
        dx = x_true[0, 0] - rf_id[i, 0]
        dy = x_true[1, 0] - rf_id[i, 1]
        d = math.hypot(dx, dy)

        # 只有地标在最大观测距离内，机器人才能观测到它。
        if d <= MAX_RANGE:
            # 给距离观测添加高斯噪声。
            dn = d + np.random.randn() * Q_sim[0, 0] ** 0.5  # add noise

            # 这里没有观测方位角，只保存：
            #     距离观测 + 地标世界坐标
            # 粒子滤波器会用“粒子到该地标的预测距离”和 dn 做比较。
            zi = np.array([[dn, rf_id[i, 0], rf_id[i, 1]]])
            z = np.vstack((z, zi))

    # 给控制输入添加噪声，模拟里程计/控制估计误差。
    ud1 = u[0, 0] + np.random.randn() * R_sim[0, 0] ** 0.5
    ud2 = u[1, 0] + np.random.randn() * R_sim[1, 1] ** 0.5
    ud = np.array([[ud1, ud2]]).T

    # dead reckoning：只用带噪声控制输入积分，不使用观测修正。
    # 它通常会随着时间逐渐偏离真实轨迹。
    xd = motion_model(xd, ud)

    return x_true, z, xd, ud


def motion_model(x, u):
    """机器人运动模型。

    状态向量：
        x = [px, py, yaw, v]

    控制输入：
        u = [v, yaw_rate]

    离散时间更新近似为：
        px  = px + v * cos(yaw) * DT
        py  = py + v * sin(yaw) * DT
        yaw = yaw + yaw_rate * DT
        v   = v

    注意：
        第 4 个状态 v 不是通过上一时刻 v 积分出来的，
        而是直接由输入 u[0] 写入，因此 F 的最后一行是全 0，
        B 的最后一行是 [1, 0]。
    """
    # F 保留上一时刻的位置和航向角。
    # 最后一行全 0，表示速度状态不从旧状态继承，而由输入提供。
    F = np.array([[1.0, 0, 0, 0],
                  [0, 1.0, 0, 0],
                  [0, 0, 1.0, 0],
                  [0, 0, 0, 0]])

    # B 把控制输入 [v, yaw_rate] 映射成状态增量。
    B = np.array([[DT * math.cos(x[2, 0]), 0],
                  [DT * math.sin(x[2, 0]), 0],
                  [0.0, DT],
                  [1.0, 0.0]])

    x = F.dot(x) + B.dot(u)

    return x


def gauss_likelihood(x, sigma):
    """计算一维高斯分布概率密度。

    参数：
        x: 残差，例如“预测距离 - 实际观测距离”
        sigma: 标准差

    返回：
        p: 残差 x 在 N(0, sigma^2) 下的概率密度

    在粒子滤波中，这个值用来更新粒子权重：

    - 残差越小，概率密度越高，粒子权重越大；
    - 残差越大，概率密度越低，粒子权重越小。
    """
    p = 1.0 / math.sqrt(2.0 * math.pi * sigma ** 2) * \
        math.exp(-x ** 2 / (2 * sigma ** 2))

    return p


def calc_covariance(x_est, px, pw):
    """
    根据粒子集合和权重计算状态估计协方差矩阵。

    参数：
        x_est: 当前加权平均状态估计，shape = (4, 1)
        px: 所有粒子的状态矩阵，shape = (4, NP)
            第 i 列是第 i 个粒子的状态 [x, y, yaw, v]
        pw: 所有粒子的权重，shape = (1, NP)

    返回：
        cov: 4x4 协方差矩阵

    协方差描述粒子分布的离散程度：

    - 粒子越集中，协方差越小，表示定位更确定；
    - 粒子越分散，协方差越大，表示定位不确定性更高。

    分母中的 1 - pw @ pw.T 是加权协方差的修正项。
    see ipynb doc
    """
    cov = np.zeros((4, 4))
    n_particle = px.shape[1]
    for i in range(n_particle):
        # dx 是第 i 个粒子状态与估计均值之间的偏差。
        dx = (px[:, i:i + 1] - x_est)

        # 按粒子权重累加外积 dx @ dx.T。
        cov += pw[0, i] * dx @ dx.T

    # 加权协方差修正。
    cov *= 1.0 / (1.0 - pw @ pw.T)

    return cov


def pf_localization(px, pw, z, u):
    """
    使用粒子滤波执行一次定位更新。

    参数：
        px: 粒子状态矩阵，shape = (4, NP)
        pw: 粒子权重矩阵，shape = (1, NP)
        z: 当前传感器观测，shape = (M, 3)
        u: 带噪声控制输入，shape = (2, 1)

    返回：
        x_est: 当前状态估计，即粒子状态加权平均
        p_est: 当前状态估计协方差
        px: 更新后的粒子状态
        pw: 更新后的粒子权重

    一次粒子滤波更新分为：

    1. 预测：每个粒子根据运动模型前进一步；
    2. 加权：比较粒子预测观测和真实观测，更新粒子权重；
    3. 归一化：让所有权重和为 1；
    4. 估计：用加权平均得到最终状态估计；
    5. 重采样：必要时复制高权重粒子，淘汰低权重粒子。
    """

    for ip in range(NP):
        # 取出第 ip 个粒子。
        # px[:, ip] 是一维数组，这里转成 shape = (4, 1) 的列向量。
        x = np.array([px[:, ip]]).T
        w = pw[0, ip]

        # Predict with random input sampling
        #
        # 对每个粒子，都给控制输入添加一份随机噪声。
        # 这一步让粒子云扩散，用来表达运动过程的不确定性。
        ud1 = u[0, 0] + np.random.randn() * R[0, 0] ** 0.5
        ud2 = u[1, 0] + np.random.randn() * R[1, 1] ** 0.5
        ud = np.array([[ud1, ud2]]).T
        x = motion_model(x, ud)

        # Calc Importance Weight
        #
        # 对当前时刻看到的每个地标，计算：
        #     粒子预测的距离 pre_z
        #     实际观测距离 z[i, 0]
        #     残差 dz = pre_z - z[i, 0]
        #
        # 残差越小，该粒子越符合观测，权重越大。
        for i in range(len(z[:, 0])):
            dx = x[0, 0] - z[i, 1]
            dy = x[1, 0] - z[i, 2]
            pre_z = math.hypot(dx, dy)
            dz = pre_z - z[i, 0]
            w = w * gauss_likelihood(dz, math.sqrt(Q[0, 0]))

        # 将预测后的粒子状态和更新后的权重写回矩阵。
        px[:, ip] = x[:, 0]
        pw[0, ip] = w

    # 权重归一化，使 sum(pw) = 1。
    # 归一化后，权重可以被解释为离散概率分布。
    pw = pw / pw.sum()  # normalize

    # 用所有粒子的加权平均作为最终状态估计。
    x_est = px.dot(pw.T)

    # 根据粒子分布估计状态协方差。
    p_est = calc_covariance(x_est, px, pw)

    # 有效粒子数：
    #     N_eff = 1 / sum(w_i^2)
    #
    # 当权重接近均匀分布时，N_eff 接近 NP；
    # 当只有少数粒子权重大时，N_eff 会明显下降，说明粒子退化。
    N_eff = 1.0 / (pw.dot(pw.T))[0, 0]  # Effective particle number
    if N_eff < NTh:
        px, pw = re_sampling(px, pw)
    return x_est, p_est, px, pw


def re_sampling(px, pw):
    """
    低方差重采样（low variance re-sampling）。

    重采样的目的：

    - 高权重粒子被复制更多次；
    - 低权重粒子被淘汰；
    - 重采样后所有粒子权重重新设为均匀分布。

    这里使用系统重采样/systematic resampling：

    1. 构造权重累积分布 w_cum；
    2. 在 [0, 1/NP) 中随机选一个起点；
    3. 以 1/NP 为间隔生成 NP 个采样点；
    4. 采样点落在哪个权重区间，就复制哪个粒子。

    这种方法比完全独立随机抽样方差更低，因此叫 low variance re-sampling。
    """

    # 权重累积分布，例如 [0.1, 0.4, 1.0]。
    w_cum = np.cumsum(pw)

    # 等间隔采样基准点：[0, 1/NP, 2/NP, ...]。
    base = np.arange(0.0, 1.0, 1 / NP)

    # 给所有采样点加同一个随机偏移。
    re_sample_id = base + np.random.uniform(0, 1 / NP)

    indexes = []
    ind = 0
    for ip in range(NP):
        # 找到第 ip 个采样点落在累积分布的哪个区间。
        while re_sample_id[ip] > w_cum[ind]:
            ind += 1
        indexes.append(ind)

    # 根据 indexes 复制粒子列。
    px = px[:, indexes]

    # 重采样后，所有粒子重新赋予相同权重。
    pw = np.zeros((1, NP)) + 1.0 / NP  # init weight

    return px, pw


def plot_covariance_ellipse(x_est, p_est):  # pragma: no cover
    """绘制 x-y 平面上的协方差椭圆。

    p_est 是 4x4 状态协方差，这里只取左上角 2x2 的位置协方差：

        p_xy = [[var_x, cov_xy],
                [cov_yx, var_y]]

    通过特征值和特征向量可以得到椭圆的长短轴和方向：

    - 特征值决定椭圆轴长；
    - 特征向量决定椭圆旋转角度。

    这个函数只用于动画可视化，不影响粒子滤波算法本身。
    """
    # 只取位置 x-y 的协方差，不绘制 yaw 和速度的不确定性。
    p_xy = p_est[0:2, 0:2]

    # 对 2x2 协方差矩阵做特征分解。
    eig_val, eig_vec = np.linalg.eig(p_xy)

    # 找出较大的特征值，作为椭圆长轴方向。
    if eig_val[0] >= eig_val[1]:
        big_ind = 0
        small_ind = 1
    else:
        big_ind = 1
        small_ind = 0

    # 椭圆参数方程的角度采样。
    t = np.arange(0, 2 * math.pi + 0.1, 0.1)

    # eig_val[big_ind] or eiq_val[small_ind] were occasionally negative
    # numbers extremely close to 0 (~10^-20), catch these cases and set the
    # respective variable to 0
    try:
        a = math.sqrt(eig_val[big_ind])
    except ValueError:
        a = 0

    try:
        b = math.sqrt(eig_val[small_ind])
    except ValueError:
        b = 0

    # 在局部坐标系中生成未旋转的椭圆点。
    x = [a * math.cos(it) for it in t]
    y = [b * math.sin(it) for it in t]

    # 椭圆长轴方向由最大特征值对应的特征向量决定。
    angle = math.atan2(eig_vec[1, big_ind], eig_vec[0, big_ind])

    # 将局部椭圆旋转到世界坐标系。
    fx = rot_mat_2d(angle) @ np.array([[x, y]])

    # 平移到当前估计位置 x_est。
    px = np.array(fx[:, 0] + x_est[0, 0]).flatten()
    py = np.array(fx[:, 1] + x_est[1, 0]).flatten()
    plt.plot(px, py, "--r")


def main():
    """运行粒子滤波定位仿真。"""
    print(__file__ + " start!!")

    time = 0.0

    # RF_ID 地标的真实位置 [x, y]。
    # 本示例假设地图已知，因此这些坐标会被用于生成观测和计算预测距离。
    rf_id = np.array([[10.0, 0.0],
                      [10.0, 10.0],
                      [0.0, 15.0],
                      [-5.0, 20.0]])

    # 状态向量 [x, y, yaw, v]。
    x_est = np.zeros((4, 1))  # 粒子滤波估计状态
    x_true = np.zeros((4, 1))  # 真实状态

    # px：粒子状态矩阵，shape = (4, NP)。
    #     每一列是一个粒子，每个粒子状态为 [x, y, yaw, v]。
    #
    # pw：粒子权重矩阵，shape = (1, NP)。
    #     初始时所有粒子权重相同，表示没有偏向任何状态假设。
    px = np.zeros((4, NP))  # Particle store
    pw = np.zeros((1, NP)) + 1.0 / NP  # Particle weight

    # dead reckoning 状态。
    # 它只靠带噪声控制输入积分，不使用地标观测修正。
    x_dr = np.zeros((4, 1))  # Dead reckoning

    # 历史轨迹，用于动画绘图。
    h_x_est = x_est
    h_x_true = x_true
    h_x_dr = x_true

    while SIM_TIME >= time:
        time += DT

        # 生成理想控制输入。
        u = calc_input()

        # 模拟真实运动、距离观测和带噪声输入。
        x_true, z, x_dr, ud = observation(x_true, x_dr, u, rf_id)

        # 粒子滤波定位：
        # 输入当前粒子、权重、观测和带噪声控制；
        # 输出当前估计状态、协方差、更新后的粒子和权重。
        x_est, PEst, px, pw = pf_localization(px, pw, z, ud)

        # 保存轨迹历史。
        h_x_est = np.hstack((h_x_est, x_est))
        h_x_dr = np.hstack((h_x_dr, x_dr))
        h_x_true = np.hstack((h_x_true, x_true))

        if show_animation:
            plt.cla()

            # 允许按 Esc 退出动画窗口。
            plt.gcf().canvas.mpl_connect(
                'key_release_event',
                lambda event: [exit(0) if event.key == 'escape' else None])

            # 黑色连线：真实机器人位置到当前可见地标的距离观测。
            for i in range(len(z[:, 0])):
                plt.plot([x_true[0, 0], z[i, 1]], [x_true[1, 0], z[i, 2]], "-k")

            # 黑色星号：已知 RF_ID 地标。
            plt.plot(rf_id[:, 0], rf_id[:, 1], "*k")

            # 红点：当前所有粒子的位置。
            plt.plot(px[0, :], px[1, :], ".r")

            # 蓝线：真实轨迹。
            plt.plot(np.array(h_x_true[0, :]).flatten(),
                     np.array(h_x_true[1, :]).flatten(), "-b")

            # 黑线：dead reckoning 轨迹。
            plt.plot(np.array(h_x_dr[0, :]).flatten(),
                     np.array(h_x_dr[1, :]).flatten(), "-k")

            # 红线：粒子滤波估计轨迹。
            plt.plot(np.array(h_x_est[0, :]).flatten(),
                     np.array(h_x_est[1, :]).flatten(), "-r")

            # 红色虚线椭圆：估计位置的不确定性。
            plot_covariance_ellipse(x_est, PEst)
            plt.axis("equal")
            plt.grid(True)
            plt.pause(0.001)


if __name__ == '__main__':
    main()
