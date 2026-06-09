"""
FastSLAM 1.0 示例程序

这个文件演示了一个二维移动机器人如何使用 FastSLAM 1.0 同时完成：

1. 定位：估计机器人自身位姿 x = [x, y, yaw]
2. 建图：估计环境中各个地标 landmark 的位置

FastSLAM 的核心思想：

- 用粒子滤波表示机器人路径的不确定性；
- 每个粒子内部维护一份自己的地图；
- 地图中的每个地标用一个小的 EKF（均值 + 协方差）维护；
- 根据观测似然更新粒子权重；
- 当有效粒子数过低时进行重采样。

本示例中的观测是“机器人到 RFID 地标的距离和方位角”，控制输入是
“线速度 v 和角速度 yaw_rate”。

author: Atsushi Sakai (@Atsushi_twi)
中文注释补充：用于帮助理解 FastSLAM 1.0 的仿真流程和代码结构。
"""

import math

import matplotlib.pyplot as plt
import numpy as np
from utils.angle import angle_mod

# FastSLAM 使用的噪声协方差矩阵。
#
# Q：观测噪声协方差，观测量 z = [range, bearing, landmark_id]。
#    这里只对 range 和 bearing 建模：
#    - range 标准差约为 3.0 m
#    - bearing 标准差约为 10 deg
#
# R：控制输入噪声协方差，输入 u = [v, yaw_rate]。
#    - v 标准差约为 1.0 m/s
#    - yaw_rate 标准差约为 20 deg/s
Q = np.diag([3.0, np.deg2rad(10.0)]) ** 2
R = np.diag([1.0, np.deg2rad(20.0)]) ** 2

# 仿真中“真实传感器/真实控制”的噪声。
#
# Q_SIM 和 R_SIM 用来生成带噪声的模拟数据；
# Q 和 R 用来给 FastSLAM 算法做估计。
# 这样可以模拟“真实世界有噪声，算法只能根据噪声模型去估计”的情况。
Q_SIM = np.diag([0.3, np.deg2rad(2.0)]) ** 2
R_SIM = np.diag([0.5, np.deg2rad(10.0)]) ** 2

# 给角速度额外加一个固定偏置，模拟里程计/陀螺仪存在系统性误差。
OFFSET_YAW_RATE_NOISE = 0.01

DT = 0.1  # 仿真时间步长 [s]
SIM_TIME = 50.0  # 总仿真时间 [s]
MAX_RANGE = 20.0  # 机器人最大观测距离，超过该距离的地标不可见
M_DIST_TH = 2.0  # 马氏距离阈值，通常用于数据关联；本示例已知地标 id，未实际使用
STATE_SIZE = 3  # 机器人状态维度：[x, y, yaw]
LM_SIZE = 2  # 单个地标状态维度：[x, y]
N_PARTICLE = 100  # 粒子数量，越大越稳定但计算越慢
NTH = N_PARTICLE / 1.5  # 重采样阈值；有效粒子数低于该值时触发重采样

# 是否显示 matplotlib 动画。
# 在单元测试或只想验证算法时，可以设为 False 来加快运行。
show_animation = True


class Particle:
    """FastSLAM 中的单个粒子。

    一个粒子不是只表示一个机器人位姿，而是表示：

    - 该粒子假设下的机器人位姿；
    - 该粒子自己的地标地图；
    - 该粒子的权重，也就是“这个假设有多可信”。

    FastSLAM 的重要特点是：每个粒子都携带一份地图。
    因此不同粒子可以对机器人轨迹和地图有不同假设。
    """

    def __init__(self, n_landmark):
        # 粒子初始权重相等，所有粒子总权重为 1。
        self.w = 1.0 / N_PARTICLE

        # 当前粒子中的机器人位姿估计。
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

        # 地标位置均值表。
        # shape = (地标数量, 2)，每行是一个地标的 [x, y]。
        self.lm = np.zeros((n_landmark, LM_SIZE))

        # 地标位置协方差表。
        # 每个地标有一个 2x2 协方差矩阵，这里按块存储：
        # 第 lm_id 个地标的协方差位于
        # self.lmP[2 * lm_id:2 * lm_id + 2, :]
        self.lmP = np.zeros((n_landmark * LM_SIZE, LM_SIZE))


def fast_slam1(particles, u, z):
    """执行一次 FastSLAM 1.0 更新。

    参数：
        particles: 当前所有粒子
        u: 带噪声的控制输入 [v, yaw_rate]
        z: 当前时刻观测到的地标集合，每列为 [range, bearing, landmark_id]

    一次 FastSLAM 的标准流程：
        1. predict_particles：根据控制输入预测每个粒子的机器人位姿；
        2. update_with_observation：用观测更新粒子权重和每个粒子的地图；
        3. resampling：必要时重采样，保留高权重粒子，淘汰低权重粒子。
    """
    particles = predict_particles(particles, u)

    particles = update_with_observation(particles, z)

    particles = resampling(particles)

    return particles


def normalize_weight(particles):
    """归一化粒子权重，使所有粒子的权重和为 1。"""
    sum_w = sum([p.w for p in particles])

    try:
        for i in range(N_PARTICLE):
            particles[i].w /= sum_w
    except ZeroDivisionError:
        # 极端情况下，所有粒子的权重都可能变成 0。
        # 例如观测似然过小导致数值下溢。
        # 此时无法区分粒子好坏，只能重新赋予均匀权重。
        for i in range(N_PARTICLE):
            particles[i].w = 1.0 / N_PARTICLE

        return particles

    return particles


def calc_final_state(particles):
    """根据所有粒子的加权平均值计算最终机器人位姿估计。"""
    x_est = np.zeros((STATE_SIZE, 1))

    # 先确保权重和为 1，否则加权平均没有意义。
    particles = normalize_weight(particles)

    for i in range(N_PARTICLE):
        # 对每个粒子的位姿按权重求和。
        # 权重越大，说明该粒子越符合当前观测，对最终估计贡献越大。
        x_est[0, 0] += particles[i].w * particles[i].x
        x_est[1, 0] += particles[i].w * particles[i].y
        x_est[2, 0] += particles[i].w * particles[i].yaw

    # yaw 是角度，必须规范到 [-pi, pi]，否则可能出现 179 deg 和 -179 deg
    # 被当成相差很大的角度的情况。
    x_est[2, 0] = pi_2_pi(x_est[2, 0])

    return x_est


def predict_particles(particles, u):
    """根据运动模型预测所有粒子的机器人位姿。

    粒子预测步骤对应粒子滤波中的 sampling/motion update。
    对同一个控制输入 u，每个粒子都会加入一份随机控制噪声，
    因而粒子会向不同方向扩散，用来表达运动不确定性。
    """
    for i in range(N_PARTICLE):
        # 将粒子里的标量位姿组装成列向量，方便矩阵计算。
        px = np.zeros((STATE_SIZE, 1))
        px[0, 0] = particles[i].x
        px[1, 0] = particles[i].y
        px[2, 0] = particles[i].yaw

        # 给控制输入添加随机噪声。
        # R 是控制噪声协方差；R ** 0.5 在这里等价于对角线标准差。
        ud = u + (np.random.randn(1, 2) @ R ** 0.5).T  # add noise

        # 用运动模型推进机器人状态。
        px = motion_model(px, ud)

        # 把预测后的位姿写回粒子。
        particles[i].x = px[0, 0]
        particles[i].y = px[1, 0]
        particles[i].yaw = px[2, 0]

    return particles


def add_new_landmark(particle, z, Q_cov):
    """当某个粒子第一次看到某个地标时，初始化该地标的位置和协方差。

    z = [r, b, lm_id]
        r: range，机器人到地标的距离
        b: bearing，地标相对机器人朝向的方位角
        lm_id: 地标编号

    已知机器人位姿 (x, y, yaw) 和相对观测 (r, b)，
    可以把地标从机器人坐标系转换到世界坐标系：

        lm_x = robot_x + r * cos(robot_yaw + bearing)
        lm_y = robot_y + r * sin(robot_yaw + bearing)
    """
    r = z[0]
    b = z[1]
    lm_id = int(z[2])

    # 地标在世界坐标系中的方向角。
    s = math.sin(pi_2_pi(particle.yaw + b))
    c = math.cos(pi_2_pi(particle.yaw + b))

    # 用距离和方位角初始化地标坐标。
    particle.lm[lm_id, 0] = particle.x + r * c
    particle.lm[lm_id, 1] = particle.y + r * s

    # 初始化地标协方差。
    # 观测噪声 Q_cov 是在 [range, bearing] 空间中的不确定性；
    # 这里通过雅可比矩阵 Gz 把它转换到 [x, y] 地标坐标空间。
    dx = r * c
    dy = r * s
    d2 = dx**2 + dy**2
    d = math.sqrt(d2)
    Gz = np.array([[dx / d, dy / d],
                   [-dy / d2, dx / d2]])
    particle.lmP[2 * lm_id:2 * lm_id + 2] = np.linalg.inv(
        Gz) @ Q_cov @ np.linalg.inv(Gz.T)

    return particle


def compute_jacobians(particle, xf, Pf, Q_cov):
    """计算 EKF 更新地标时需要的预测观测、雅可比矩阵和创新协方差。

    参数：
        particle: 当前粒子，提供机器人位姿
        xf: 当前地标位置均值，shape = (2, 1)
        Pf: 当前地标位置协方差，shape = (2, 2)
        Q_cov: 观测噪声协方差

    返回：
        zp: 根据当前粒子和地标估计预测出来的观测 [range, bearing]
        Hv: 观测模型对机器人位姿的雅可比，本示例中主要用于公式完整性
        Hf: 观测模型对地标位置的雅可比，EKF 更新地标会用到
        Sf: 创新协方差，用于计算卡尔曼增益和观测似然
    """
    # 地标相对机器人位置。
    dx = xf[0, 0] - particle.x
    dy = xf[1, 0] - particle.y
    d2 = dx ** 2 + dy ** 2
    d = math.sqrt(d2)

    # 根据当前地图估计，预测机器人应该观测到的 range 和 bearing。
    zp = np.array(
        [d, pi_2_pi(math.atan2(dy, dx) - particle.yaw)]).reshape(2, 1)

    # 观测模型 h(robot_pose, landmark) 对机器人位姿的偏导。
    Hv = np.array([[-dx / d, -dy / d, 0.0],
                   [dy / d2, -dx / d2, -1.0]])

    # 观测模型 h(robot_pose, landmark) 对地标位置的偏导。
    Hf = np.array([[dx / d, dy / d],
                   [-dy / d2, dx / d2]])

    # 创新协方差 S = Hf * Pf * Hf.T + Q。
    # 它描述“预测观测”的不确定性。
    Sf = Hf @ Pf @ Hf.T + Q_cov

    return zp, Hv, Hf, Sf


def update_kf_with_cholesky(xf, Pf, v, Q_cov, Hf):
    """使用 Cholesky 分解形式执行一次 Kalman Filter 更新。

    常规 EKF 更新公式：

        S = H P H^T + Q
        K = P H^T S^-1
        x = x + K v
        P = P - K H P

    这里没有直接求 K = PHt @ inv(S)，而是对 S 做 Cholesky 分解。
    这样通常数值稳定性更好，也能减少协方差矩阵非对称问题。
    """
    PHt = Pf @ Hf.T
    S = Hf @ PHt + Q_cov

    # 由于浮点误差，S 可能出现非常小的非对称项；
    # 强制对称化可以让 Cholesky 分解更稳定。
    S = (S + S.T) * 0.5

    # S = L L.T。这里取转置形式，后续用两个三角矩阵逆完成 S^-1 的效果。
    s_chol = np.linalg.cholesky(S).T
    s_chol_inv = np.linalg.inv(s_chol)

    # W 等价于 Kalman gain K。
    W1 = PHt @ s_chol_inv
    W = W1 @ s_chol_inv.T

    # 用创新 v 修正地标均值，并收缩地标协方差。
    x = xf + W @ v
    P = Pf - W1 @ W1.T

    return x, P


def update_landmark(particle, z, Q_cov):
    """对一个已知地标执行 EKF 更新。"""
    lm_id = int(z[2])

    # 取出该粒子地图中对应地标的均值和协方差。
    xf = np.array(particle.lm[lm_id, :]).reshape(2, 1)
    Pf = np.array(particle.lmP[2 * lm_id:2 * lm_id + 2, :])

    # 计算预测观测和雅可比矩阵。
    zp, Hv, Hf, Sf = compute_jacobians(particle, xf, Pf, Q)

    # innovation / residual：
    # 实际观测 z 减去预测观测 zp。
    dz = z[0:2].reshape(2, 1) - zp

    # 方位角残差必须归一化，否则跨越 pi/-pi 时会出现巨大假误差。
    dz[1, 0] = pi_2_pi(dz[1, 0])

    # 用观测残差更新地标的均值和协方差。
    xf, Pf = update_kf_with_cholesky(xf, Pf, dz, Q_cov, Hf)

    # 写回粒子自己的地图。
    particle.lm[lm_id, :] = xf.T
    particle.lmP[2 * lm_id:2 * lm_id + 2, :] = Pf

    return particle


def compute_weight(particle, z, Q_cov):
    """计算粒子权重的观测似然。

    如果一个粒子假设的机器人位姿和地图是正确的，那么它预测出来的观测 zp
    应该和真实观测 z 很接近，似然值就高；反之似然值低。

    这里使用二维高斯分布概率密度：

        p(z | particle) = N(z - zp; 0, Sf)

    这个值会乘到粒子的权重上。
    """
    lm_id = int(z[2])
    xf = np.array(particle.lm[lm_id, :]).reshape(2, 1)
    Pf = np.array(particle.lmP[2 * lm_id:2 * lm_id + 2])
    zp, Hv, Hf, Sf = compute_jacobians(particle, xf, Pf, Q_cov)

    # 观测残差。
    dx = z[0:2].reshape(2, 1) - zp
    dx[1, 0] = pi_2_pi(dx[1, 0])

    try:
        # 计算创新协方差的逆，用于马氏距离和高斯似然。
        invS = np.linalg.inv(Sf)
    except np.linalg.linalg.LinAlgError:
        # 如果协方差矩阵奇异，无法计算可靠似然；
        # 这里返回 1.0，等于不改变该粒子的权重。
        print("singular")
        return 1.0

    # 二维高斯分布概率密度的分子和分母。
    # num 越大表示残差越小；den 与不确定性规模有关。
    num = np.exp(-0.5 * (dx.T @ invS @ dx))[0, 0]
    den = 2.0 * math.pi * math.sqrt(np.linalg.det(Sf))

    w = num / den

    return w


def update_with_observation(particles, z):
    """用当前所有观测更新所有粒子。

    z 的 shape 是 (3, N)，N 是当前时刻看到的地标数量。
    每一列是一个观测：

        [range, bearing, landmark_id]

    对每个观测、每个粒子：
        - 如果该粒子还没有初始化这个地标，就添加新地标；
        - 如果该粒子已经有这个地标，就计算观测似然更新权重，
          并用 EKF 更新该粒子里的地标估计。
    """
    for iz in range(len(z[0, :])):

        landmark_id = int(z[2, iz])

        for ip in range(N_PARTICLE):
            # 新地标：
            # 这里用 x 坐标接近 0 判断“是否未初始化”。
            # 本示例的初始地图全为 0，因此第一次观测到某个 landmark_id 时会进入这里。
            if abs(particles[ip].lm[landmark_id, 0]) <= 0.01:
                particles[ip] = add_new_landmark(particles[ip], z[:, iz], Q)
            # 已知地标：
            # 先根据观测误差计算该粒子的可信度，再更新该粒子内部地图。
            else:
                w = compute_weight(particles[ip], z[:, iz], Q)
                particles[ip].w *= w
                particles[ip] = update_landmark(particles[ip], z[:, iz], Q)

    return particles


def resampling(particles):
    """
    低方差重采样（low variance re-sampling）。

    重采样的目的：

    - 高权重粒子被复制更多次；
    - 低权重粒子逐渐被淘汰；
    - 防止大量粒子权重接近 0，导致粒子退化。

    有效粒子数 n_eff = 1 / sum(w_i^2)。
    当所有粒子权重均匀时，n_eff 接近 N_PARTICLE；
    当只有少数粒子权重大时，n_eff 会明显下降。
    """

    particles = normalize_weight(particles)

    # 收集所有粒子的权重，形成一维数组。
    pw = []
    for i in range(N_PARTICLE):
        pw.append(particles[i].w)

    pw = np.array(pw)

    n_eff = 1.0 / (pw @ pw.T)  # Effective particle number

    if n_eff < NTH:  # resampling
        # 累积分布函数 CDF，用于按权重抽样。
        w_cum = np.cumsum(pw)

        # 低方差采样的等间距基准点。
        base = np.cumsum(pw * 0.0 + 1 / N_PARTICLE) - 1 / N_PARTICLE

        # 在每个等间距区间里加入一个随机偏移。
        resample_id = base + np.random.rand(base.shape[0]) / N_PARTICLE

        indexes = []
        index = 0
        for ip in range(N_PARTICLE):
            # 在累积分布里寻找当前采样点落在哪个粒子的权重区间。
            while (index < w_cum.shape[0] - 1) \
                    and (resample_id[ip] > w_cum[index]):
                index += 1
            indexes.append(index)

        # 根据抽样得到的 indexes 复制粒子。
        tmp_particles = particles[:]
        for i in range(len(indexes)):
            particles[i].x = tmp_particles[indexes[i]].x
            particles[i].y = tmp_particles[indexes[i]].y
            particles[i].yaw = tmp_particles[indexes[i]].yaw
            particles[i].lm = tmp_particles[indexes[i]].lm[:, :]
            particles[i].lmP = tmp_particles[indexes[i]].lmP[:, :]
            # 重采样后重新赋予均匀权重。
            particles[i].w = 1.0 / N_PARTICLE

    return particles


def calc_input(time):
    """生成理想控制输入。

    前 3 秒机器人静止，之后以固定线速度和角速度运动。
    返回 u = [v, yaw_rate]，shape = (2, 1)。
    """
    if time <= 3.0:  # wait at first
        v = 0.0
        yaw_rate = 0.0
    else:
        v = 1.0  # [m/s]
        yaw_rate = 0.1  # [rad/s]

    u = np.array([v, yaw_rate]).reshape(2, 1)

    return u


def observation(x_true, xd, u, rfid):
    """生成当前时刻的模拟观测和带噪声里程计。

    参数：
        x_true: 真实机器人状态
        xd: dead reckoning 状态，即只靠带噪声控制输入积分出来的位姿
        u: 理想控制输入
        rfid: 所有地标的真实世界坐标

    返回：
        x_true: 更新后的真实状态
        z: 当前可见地标的带噪声观测
        xd: 更新后的 dead reckoning 状态
        ud: 带噪声控制输入，算法实际拿到的是它而不是理想 u
    """
    # 用理想控制输入推进真实状态。
    x_true = motion_model(x_true, u)

    # 生成带噪声观测。
    # z 初始为 3 行 0 列，后面每看到一个地标就 hstack 追加一列。
    z = np.zeros((3, 0))
    for i in range(len(rfid[:, 0])):

        # 计算地标相对机器人真实位置的距离和方位。
        dx = rfid[i, 0] - x_true[0, 0]
        dy = rfid[i, 1] - x_true[1, 0]
        d = math.hypot(dx, dy)
        angle = pi_2_pi(math.atan2(dy, dx) - x_true[2, 0])

        # 只有距离不超过 MAX_RANGE 的地标才会被观测到。
        if d <= MAX_RANGE:
            dn = d + np.random.randn() * Q_SIM[0, 0] ** 0.5  # add noise
            angle_with_noize = angle + np.random.randn() * Q_SIM[
                1, 1] ** 0.5  # add noise

            # 每列观测包含：带噪声距离、带噪声方位角、地标 id。
            zi = np.array([dn, pi_2_pi(angle_with_noize), i]).reshape(3, 1)
            z = np.hstack((z, zi))

    # 生成带噪声控制输入，模拟里程计读数。
    # FastSLAM 算法拿到的是 ud，而不是真实输入 u。
    ud1 = u[0, 0] + np.random.randn() * R_SIM[0, 0] ** 0.5
    ud2 = u[1, 0] + np.random.randn() * R_SIM[
        1, 1] ** 0.5 + OFFSET_YAW_RATE_NOISE
    ud = np.array([ud1, ud2]).reshape(2, 1)

    # dead reckoning：只用带噪声输入积分，不使用观测修正。
    # 它通常会逐渐偏离真实轨迹，用来和 SLAM 估计结果对比。
    xd = motion_model(xd, ud)

    return x_true, z, xd, ud


def motion_model(x, u):
    """二维差速/单车简化运动模型。

    状态：
        x = [px, py, yaw]

    输入：
        u = [v, yaw_rate]

    离散时间更新：
        px  += v * cos(yaw) * DT
        py  += v * sin(yaw) * DT
        yaw += yaw_rate * DT
    """
    # F 是状态转移中的恒等部分。
    F = np.array([[1.0, 0, 0],
                  [0, 1.0, 0],
                  [0, 0, 1.0]])

    # B 把控制输入映射到状态增量。
    B = np.array([[DT * math.cos(x[2, 0]), 0],
                  [DT * math.sin(x[2, 0]), 0],
                  [0.0, DT]])

    # 状态更新。
    x = F @ x + B @ u

    # 角度归一化到 [-pi, pi]。
    x[2, 0] = pi_2_pi(x[2, 0])

    return x


def pi_2_pi(angle):
    """把角度规范到 [-pi, pi] 区间。"""
    return angle_mod(angle)


def main():
    """运行 FastSLAM1 仿真并绘制结果。"""
    print(__file__ + " start!!")

    time = 0.0

    # RFID 地标的真实位置 [x, y]。
    # 在本示例中，数据关联是已知的：观测里直接带 landmark_id。
    rfid = np.array([[10.0, -2.0],
                     [15.0, 10.0],
                     [15.0, 15.0],
                     [10.0, 20.0],
                     [3.0, 15.0],
                     [-5.0, 20.0],
                     [-5.0, 5.0],
                     [-10.0, 15.0]
                     ])
    n_landmark = rfid.shape[0]

    # 状态向量 [x, y, yaw]。
    # 注：原英文注释里写过 [x y yaw v]'，但此处 STATE_SIZE = 3，
    # 实际并不把速度 v 放入状态，v 是控制输入的一部分。
    x_est = np.zeros((STATE_SIZE, 1))  # SLAM estimation
    x_true = np.zeros((STATE_SIZE, 1))  # True state
    x_dr = np.zeros((STATE_SIZE, 1))  # Dead reckoning

    # 轨迹历史，用于动画绘图。
    hist_x_est = x_est
    hist_x_true = x_true
    hist_x_dr = x_dr

    # 初始化粒子集合。
    # 每个粒子都有自己的机器人位姿和地标地图。
    particles = [Particle(n_landmark) for _ in range(N_PARTICLE)]

    while SIM_TIME >= time:
        time += DT

        # 生成理想控制输入。
        u = calc_input(time)

        # 根据真实运动和传感器模型生成：
        # - x_true: 真实轨迹
        # - z: 带噪声观测
        # - x_dr: 纯里程计轨迹
        # - ud: 带噪声控制输入
        x_true, z, x_dr, ud = observation(x_true, x_dr, u, rfid)

        # FastSLAM 算法更新粒子集合。
        particles = fast_slam1(particles, ud, z)

        # 从粒子集合中计算最终机器人状态估计。
        x_est = calc_final_state(particles)

        x_state = x_est[0: STATE_SIZE]

        # 保存轨迹历史，方便在图里画出完整路径。
        hist_x_est = np.hstack((hist_x_est, x_state))
        hist_x_dr = np.hstack((hist_x_dr, x_dr))
        hist_x_true = np.hstack((hist_x_true, x_true))

        if show_animation:  # pragma: no cover
            plt.cla()
            # 允许按 Esc 退出动画窗口。
            plt.gcf().canvas.mpl_connect(
                'key_release_event', lambda event:
                [exit(0) if event.key == 'escape' else None])

            # 黑色星号：真实 RFID 地标位置。
            plt.plot(rfid[:, 0], rfid[:, 1], "*k")

            for i in range(N_PARTICLE):
                # 红点：每个粒子的机器人位置。
                plt.plot(particles[i].x, particles[i].y, ".r")
                # 蓝叉：每个粒子估计出来的地标位置。
                plt.plot(particles[i].lm[:, 0], particles[i].lm[:, 1], "xb")

            # 蓝线：真实轨迹。
            plt.plot(hist_x_true[0, :], hist_x_true[1, :], "-b")
            # 黑线：dead reckoning 轨迹，仅由带噪声里程计积分得到。
            plt.plot(hist_x_dr[0, :], hist_x_dr[1, :], "-k")
            # 红线：FastSLAM 估计轨迹。
            plt.plot(hist_x_est[0, :], hist_x_est[1, :], "-r")
            # 黑叉：当前估计位置。
            plt.plot(x_est[0], x_est[1], "xk")
            plt.axis("equal")
            plt.grid(True)
            plt.pause(0.001)


if __name__ == '__main__':
    main()
