# IsaacLab（火山引擎版）Release Note · v2

分支 `release_v2`  ·  基线 Isaac Lab v3.0.0（Isaac Sim 6.2、rsl-rl-lib 5.5.1）

v2 的新能力有三项：昇腾 NPU 训练支持、SAC 与 FlashSAC 算法、基于世界模型的训练方法 SuperMimic。此外把 v1 的 SO-ARM101 机械臂任务迁移到 Isaac Lab 3.0。容器镜像与浏览器查看训练画面两节是使用层面的说明，不是本版本的功能主体。

昇腾部分让 Isaac Lab 的强化学习训练可以用昇腾 NPU 做策略学习。训练拆成物理仿真和策略学习两部分，两者经 [HeteroPulse](https://github.com/bytedance-iaas/HeteroPulse)
连接，可以分开部署：仿真可以放在 NVIDIA 显卡上，也可以用 Newton 的 CPU 后端放在昇腾服务器自己的 CPU 上。
算法支持 PPO、SAC 和 FlashSAC，共用一个训练入口，产出的 checkpoint 与上游 rsl-rl 格式相同。已验证任务为 Unitree G1
人形机器人速度跟踪（平地 `Isaac-Velocity-Flat-G1`、粗糙地形 `Isaac-Velocity-Rough-G1`），物理后端为 Newton / MJWarp。

## 主要功能

- **纯 NPU 训练**：一台昇腾服务器即可完成训练，不需要 NVIDIA 硬件。物理仿真拆成多个 Newton CPU 进程（默认 96 个）并绑核，铺满整机 CPU；策略学习用一张 NPU。
- **异构训练**：仿真和策略学习放在两个设备上，经 HeteroPulse 连接。仿真留在 NVIDIA 显卡上，策略学习放到另一台机器的昇腾 NPU 上，或者另一张 NVIDIA 显卡上；学习端不需要装 Isaac Sim。两端的配合方式有两种：
  - **串行**：先采集一轮数据，再更新策略，两端轮流等待。PPO、SAC、FlashSAC 都支持。
  - **异构重叠**（SAC 主推）：仿真端推进环境的同时，学习端做梯度更新，两端不再互相等待。SAC 的做法是把每轮的梯度更新均摊到每一步仿真里，每轮的更新次数和超参不变。支持 PPO、SAC。
  - **选 SAC 时的效果**（G1 平地，昇腾 NPU 学习 + 一张 NVIDIA 显卡仿真，内网直连）：异构重叠在 4090 上每次迭代 970 ms，只用这张 4090 训练是 2044 ms，快 2.11 倍；五种显卡上快 1.45～2.17 倍，reward 与只用显卡训练在同一水平。
- **SAC 与 FlashSAC**：以补丁形式加到 rsl-rl-lib 5.5.1 上（`sac_port/apply.sh`），与 PPO 共用训练入口，上游的训练脚本也可以直接使用。G1 平地与粗糙地形自带任务配置，用 `--agent` 切换：SAC 为 `rsl_rl_sac_cfg_entry_point`，FlashSAC 为 `rsl_rl_flashsac_cfg_entry_point`。粗糙地形上 SAC 的 reward 约为 PPO 的两倍。
- **SuperMimic 训练**：把 SuperMimic 官方代码移植到 Isaac Lab 上，并让它可以不依赖参考动作、直接按速度指令训练 G1 平地行走；提供两个预训练世界模型。定位是降低训练所需的仿真量：在自带任务 `Isaac-Velocity-Flat-G1` 上达到相同的行走精度，所需的仿真步数约为自带 PPO 的四分之一，使用预训练世界模型时约为十分之一。
- **SO-ARM101 机械臂**：v1 的 reach、lift、抓放三个任务迁移到 Isaac Lab 3.0，任务名不变，使用统一训练入口；修复了迁移中出现的底座固定与启动崩溃问题，以及 v1 即存在的 reach 训练发散。

此外有三处较小的改动，分别见“纯 NPU 训练”“浏览器查看训练画面”“容器镜像”三节：Newton 的 CPU 图回放使 CPU 仿真每次迭代快约 15%；浏览器查看训练画面改用上游自带的 `--viz viser`，不再依赖显卡的视频编码器；容器镜像按宿主机的 NVIDIA 驱动分 `cu130` 与 `cu128` 两个变体。

## 完整流程：起仿真 → 训练 → 取 checkpoint

```
  ① 起仿真(serve_shards.sh / serve_persist.sh)
        │  纯 NPU: 本机起多个 CPU 仿真进程      异构: N 卡机器起一个常驻仿真服务
        │  就绪后输出仿真地址
        ▼
  ② 训练(train_remote.py --target <仿真地址> --device npu:0)
        │  每步: 学习端发动作 ──HeteroPulse──▶ 仿真端推进一步, 回传观测 / 奖励
        │  学习端用采到的数据更新策略(PPO / SAC / FlashSAC)
        ▼
  ③ 产物: logs/rsl_rl/<实验名>/<时间戳>_<run_name>/
           checkpoint model_<迭代>.pt + TensorBoard 日志
```

1. **起仿真**：纯 NPU 用 `serve_shards.sh` 在本机起多个 CPU 仿真进程；异构用 `serve_persist.sh` 在 NVIDIA 机器上起一个常驻服务，学习端断开后不退出，下次训练直接重连。
2. **训练**：`train_remote.py` 连上仿真地址，把远端仿真当作本地环境使用。
3. **取 checkpoint**：checkpoint 按 rsl-rl 的格式定期保存在日志目录里，PPO 可以用 `--resume` 从 checkpoint 续训。

以上是纯 NPU 与异构两种形态的流程。只用 NVIDIA 显卡时不需要第 1 步，直接用上游的训练脚本。

## 三种部署形态

```
① 纯 NVIDIA              ② 异构                              ③ 纯 NPU
┌────────────┐          ┌──────────┐       ┌──────────┐     ┌────────────────┐
│ 一张 N 卡  │          │ NPU/N 卡 │  TCP  │ N 卡     │     │ 一台昇腾服务器 │
│ 物理仿真   │          │ 策略学习 │◀─────▶│ 物理仿真 │     │ CPU 多进程仿真 │
│ 策略学习   │          └──────────┘       └──────────┘     │ NPU 策略学习   │
└────────────┘                                               └────────────────┘
```

| | ① 纯 NVIDIA | ② 异构 | ③ 纯 NPU |
|---|---|---|---|
| 硬件 | 一张 NVIDIA 显卡 | NVIDIA 显卡（仿真）+ 昇腾 NPU 或另一张显卡（学习） | 一台昇腾服务器 |
| 学习端需装 Isaac Sim | 是 | 否 | 否 |
| 主要开销 | — | 每步一次网络往返 | CPU 物理仿真 |
| 适用场景 | 有 N 卡，要最快出结果 | 要把学习卸到另一个设备，或用异构重叠加速 SAC | 只有昇腾机器 |

## 学习循环：串行与异构重叠

`train_remote.py --mode` 选择学习循环。

| `--mode` | 做法 | 支持的算法 |
|---|---|---|
| `serial`（默认） | 先采集一轮数据，再更新策略，两端轮流等待 | PPO、SAC、FlashSAC |
| `overlap` | 仿真端推进环境的同时，学习端做更新 | PPO、SAC |

- **重叠 SAC**：每轮的梯度更新均摊到每一步仿真里做。每轮的更新次数和超参不变，采集用的策略约落后 1 次 actor 更新。
- **重叠 PPO**：采第 k 轮数据时，后台做第 k−1 轮的更新，采集用的策略落后一次更新。损失用解耦 PPO（按采集时的策略给样本加权修正），`--behav_w_max` 是丢弃样本的权重上限。
- **收益的前提**：仿真端和学习端要在两个设备上。两者挤在同一张显卡上时互相抢占，重叠 SAC 只快约 6%。

## 纯 NPU 训练

- **多进程仿真**：环境平均分给多个 Newton CPU 仿真进程。Warp 的 CPU 后端单进程只用得上一个核，拆开才能铺满整机。
- **绑核**：每个仿真进程固定在一个物理核及其超线程上，学习进程单独占几个核，互不抢占。
- **异步采集**：各仿真进程独立推进，不逐步同步，只在每次迭代结束时汇合。
- **CPU 图回放**：一个控制步的计算录成图再回放，仿真结果与不回放时一致，每次迭代快约 15%。

## 异构训练

- **环境即服务**：仿真端用 HeteroPulse 的常驻会话（`serve_resident`）把 Isaac Lab 环境包成服务，学习端把它当成普通的本地环境使用。同一时刻只服务一个学习端，第二个连接会立刻被拒绝并提示是谁在用；学习端异常退出后服务端自行释放，等下一个连接。
- **常驻服务**：仿真服务在学习端断开后不退出，免去每次几分钟的启动。
- **安全的数据格式**：张量按 HeteroPulse 的编码传输（JSON 头加原始缓冲区），不用 pickle，对端数据不会被当作代码执行；建立会话和每条数据流时校验共享令牌（`ENV_TOKEN`）；两端的 `remote_env/protocol.py` 不一致时握手直接报错。
- **通信库**：HeteroPulse 以 wheel 形式随仓库提供（`remote_env/wheels/`），镜像已预装；学习端在镜像之外（如昇腾主机）时执行 `pip install remote_env/wheels/heteropulse-*.whl`。`train_remote.py --streams N` 让大帧并行走 N 条额外的 TCP 连接；`remote_env/ping.py` 不起训练即可检查连通性与每步往返时延。
- **通信层实测**（G1 平地 4096 个环境，学习端 H20，20 轮，取末 10 轮的单轮耗时，括号内为同一机器上 gRPC 版的数值）：仿真端为 4090 时 PPO 0.74 s（0.90 s）、SAC 串行 2.25 s（2.45 s）、SAC 异构重叠 1.73 s（1.89 s）；仿真端与学习端同在一台 H20 机器时 PPO 0.88 s（0.96 s）、SAC 串行 2.38 s（2.51 s）、SAC 重叠 1.69 s（1.85 s）、FlashSAC 1.37 s（1.44 s）。`ping.py` 测得跨机一步往返约 25 ms，其中仿真器 22 ms，网络与编解码 3.2 ms，每步上传 0.61 MB、下载 2.07 MB；同机时网络与编解码不到 1 ms。在这条内网上 `--streams` 取 0、2、4、8 没有差别，保持默认 0 即可。
- PPO、SAC、FlashSAC 共用同一个仿真服务。

## 训练效果与耗时

任务为 G1 速度跟踪，reward 为末 50 次迭代的平均值。

### 单机：纯 NVIDIA 与纯 NPU

纯 NVIDIA 是一张 4090；纯 NPU 是一台昇腾 950PR 服务器，96 个 CPU 仿真进程加一张 NPU。每格为 wall clock 和 reward，单个随机种子。

| 任务 | 算法 | 环境数 | 迭代次数 | 纯 NVIDIA（4090） | 纯 NPU（昇腾 950PR） |
|---|---|---|---|---|---|
| 平地 | PPO | 4096 | 1500 | 18.8 min，26.96 | 47.6 min，27.91 |
| 平地 | SAC | 4096 | 800 | 27.9 min，27.79 | 42.5 min，26.69 |
| 粗糙地形 | PPO | 4096 | 1500 | 24.4 min，15.33 | 89.1 min，11.33 |
| 粗糙地形 | SAC | 8192 | 800 | 36.9 min，**28.45** | 117.7 min，**22.23** |

- **平地**：PPO 与 SAC 的 reward 接近。
- **粗糙地形用 SAC**：reward 约为 PPO 的两倍，wall clock 多 30%～50%。
- **纯 NPU 上 SAC 用异构重叠**：每次迭代从串行的 2603 ms 降到 1822 ms，快 1.43 倍。

### 异构：昇腾 NPU 学习 + NVIDIA 显卡仿真

昇腾 950PR 服务器做学习端，NVIDIA 显卡做仿真，两者经内网直连，每步的网络往返为 1.9～3.5 ms。平地 G1，SAC，一张 NPU 配一张显卡。NPU 学习端开降精度矩阵乘法（HF32，`train_remote.py` 默认开启）。

![SAC 异构重叠：一次迭代的时间和利用率](remote_env/figures/sac_het_overlap.png)

图中每张显卡画了三种做法的一次迭代：只用这张显卡（仿真和更新都在它上面）、异构串行、异构重叠。条形的长度是毫秒数，蓝色是显卡在算，橙色是 NPU 在算，灰色是在等对方或空闲。

- **4096 个环境**：异构重叠在五种显卡上都比只用显卡快，倍数为 1.45～2.17。4090 上每次迭代从 2044 ms 降到 970 ms，快 2.11 倍；4090D 快 2.17 倍，A30 快 2.00 倍，L4 快 1.90 倍，L20 快 1.45 倍。
- **时间省在哪里**：异构重叠把更新搬到 NPU 上，并且和采集同时进行，一次迭代的长度基本只剩采集的时间；NPU 的利用率为 38%～63%。
- **环境数加到吞吐上限**（4090、4090D、A30 为 32768，L20 为 16384，L4 为 8192）：仍然更快，倍数降到 1.12～1.60；这时 NPU 的利用率只有 11%～35%，一张 NPU 还有余量带更多的仿真。
- **reward**：4096 个环境、600 次迭代，五种显卡各两个随机种子共 10 次训练，末 50 次迭代的均值为 23.67，1 次低于 15；只用显卡训练的同一任务均值在 22～25 之间。

## SuperMimic 训练

[SuperMimic](https://github.com/HybridRobotics/supermimic) 是一种基于世界模型的人形机器人训练方法。世界模型是一个由仿真数据训练的神经网络，输入机器人当前的状态和动作，预测下一步的状态。PPO 这类方法让策略直接在仿真器里试错；SuperMimic 则让策略在世界模型里连续预测若干步，根据预测的结果更新策略，仿真器只提供训练世界模型的数据和预测的起点。策略的试错不再占用仿真器，训练所需的仿真步数（环境数与每个环境推进步数之积）因此减少。

官方代码运行在 mjlab 上，只支持一种任务：G1 跟踪参考动作。本版本把它移植到 Isaac Lab，并增加了不依赖参考动作、按速度指令行走的任务，使它可以与 Isaac Lab 自带的 PPO 配置在同一个任务上对比。

在本版本中，SuperMimic 的用途是减少训练所需的仿真步数。在 Isaac Lab 自带的 G1 平地行走任务 `Isaac-Velocity-Flat-G1` 上，达到同一行走精度所需的仿真步数如下：

| 方法 | 仿真步数 | 相对 PPO |
|---|---|---|
| Isaac Lab 自带的 PPO 配置 | 3930 万～5410 万 | 1 |
| SuperMimic | 1030 万～1410 万 | 约 1/4 |
| SuperMimic，使用预训练世界模型 | 390 万～510 万 | 约 1/10 |

- **预训练世界模型**：世界模型的输入不含任务信息，学到的是机器人对动作的响应，因此在一个任务上训练得到的世界模型可以用作同一机器人另一个任务的起点。表中第三行不含预训练本身的仿真量。
- **训练时间没有同比例缩短**：减少的仿真是用更多的网络计算换来的，仿真器本身的速度不变。该任务在显卡上的仿真开销较低，三行的 wall clock 依次为 5.0～6.8 min、7.2～9.1 min、3.8～4.5 min，只有使用预训练世界模型时短于 PPO。仿真开销更高的任务上未做测试。
- **结果的范围**：以上为一个任务的结果，前两行各 3 个随机种子，第三行为 4 次训练。

这部分与上文的昇腾训练相互独立，在一张 NVIDIA 显卡上运行。代码位于 `scripts/supermimic_official/`（官方代码的移植）和 `scripts/supermimic_flat/`（行走任务），英文说明见 `scripts/supermimic_flat/README.md`。

### 相对官方代码新增的能力

以下四项官方代码均不具备：

1. **在 Isaac Lab 上运行**。官方代码只支持 mjlab。移植版的算法文件与官方逐字相同，仅重写环境一层，物理后端可在 PhysX 与 Newton 之间切换（`--physics`）。
2. **不依赖参考动作的速度指令行走**。官方代码的奖励、终止和起始状态均依赖参考动作；其速度指令通道沿用跟踪奖励，线速度误差为 0.26～0.35 m/s。本版本保持算法不变，替换任务一层，线速度误差为 0.02～0.07 m/s。
3. **训练 Isaac Lab 自带任务**。`Isaac-Velocity-Flat-G1` 使用另一种 G1（37 关节）。仿真一侧保持自带任务原样，不需要额外的机器人模型文件，可与自带 PPO 在同一任务上直接对比。
4. **预训练世界模型与跨任务复用**。提供两个预训练世界模型，并验证了在一个任务上得到的世界模型可以作为同一机器人另一个任务的训练起点。

上面第 1 条用官方任务本身检验：在 Isaac Lab 上跑通官方的动作跟踪训练，并在两个物理后端上各跑一次。动作数据为 LAFAN1 的 40 段动作，这是本次测量所用的数据，不随镜像或仓库分发。29 关节 G1，20000 次更新，一张 4090，单个随机种子。跟踪得分沿用官方的定义：每段动作从首帧确定性回放一次、不加随机化，整段的累计奖励与满分之比，再对所有动作取均值。

| 物理后端 | 跟踪得分 | 完成的动作 | wall clock |
|---|---|---|---|
| Newton | 0.868 | 40 / 40 | 2.35 小时 |
| PhysX | 0.872 | 40 / 40 | 2.85 小时 |

两个后端的得分相差 0.004，40 段动作全部完成，说明移植后官方任务可以正常训练，且换后端不改变训练结果。这一组不与论文的数值作比较：物理引擎和环境实现都不同，数值不可比。

### 支持的任务

| 任务 | 机器人 | 参考动作 | 来源 | 训练入口 |
|---|---|---|---|---|
| 动作跟踪 | 29 关节 G1（官方 SuperMimic 所用） | 需要，由用户自备 | 官方任务的移植 | `scripts/supermimic_official/train.py` |
| 平地行走 | 29 关节 G1 | 不需要 | 本版本新增 | `scripts/supermimic_flat/train_flat.py` |
| 平地行走 | 37 关节 G1（自带任务 `Isaac-Velocity-Flat-G1`） | 不需要 | 本版本新增 | `scripts/supermimic_flat/stock_g1/train_stock.py` |

三个任务都不需要准备机器人模型。37 关节 G1 的正向运动学取自 Newton 求解器内部的 MuJoCo 模型；29 关节 G1 的模型（MJCF、网格与转换得到的 USD）随镜像提供，位于 `scripts/supermimic_official/assets/`。

动作跟踪另需动作数据，由用户自备，镜像与仓库都不含动作数据。格式为每段动作一个 CSV：每行一帧、30 fps、36 列——根位置 xyz [m]、根四元数 xyzw、29 个关节角 [rad]。训练启动时逐个校验，不合规的文件列出原因并退出（`--skip_motion_check` 跳过校验，`scripts/supermimic_official/check_motions.py` 可单独校验）。下载与放置的命令见 QUICKSTART 的“SuperMimic 动作跟踪”一节。

平地行走任务由官方任务一层替换得到，算法部分（世界模型及其训练、回放缓冲、策略更新、训练主循环）沿用官方文件，未作改动。官方任务一层有四处读取参考动作，逐项替换如下：

| | 官方动作跟踪 | 平地行走 |
|---|---|---|
| 策略的目标 | 参考动作的未来若干帧 | 速度指令：前向 0～1 m/s、侧向 ±0.5 m/s、转向 ±1 rad/s，各自独立随机采样 |
| 奖励 | 与参考动作的偏差 | Isaac Lab 自带 G1 平地任务的各项及权重 |
| 终止 | 偏离参考动作超过阈值 | 骨盆高度过低或倾斜过大，判为摔倒 |
| 起始状态 | 参考动作中的某一帧 | 站立姿态，朝向与初速度随机 |

- **奖励与终止的状态量形式**：世界模型的推演中只有机器人状态，没有传感器读数，推演所用的奖励与终止必须能由状态量算出。自带任务中依赖接触传感器的三处均已替换：两项读取脚底接触力的奖励改由脚的高度判断是否着地，“躯干触地”终止改为上表的骨盆高度与倾斜判据。
- **自带任务的接入方式**：训练 `Isaac-Velocity-Flat-G1` 时，仿真器一侧的奖励、终止、起始状态与随机化均为自带任务原样，状态量形式仅用于世界模型的推演。正向运动学取自 Newton 求解器内部的 MuJoCo 模型，无需另行提供机器人模型文件。
- **训练条件的差异**：自带任务的随机推力不在世界模型的输入之内，SuperMimic 训练时默认关闭（`--keep_push` 可保留）。

### 预训练世界模型

- **依据**：世界模型的输入为机器人状态、动作和随机化的物理参数，输出为下一步状态，其中不含指令、参考动作或奖励。它学到的是机器人对动作的动力学响应，与训练时执行的任务无关；任务之间的差别（目标与奖励）全部位于任务一层。因此，在一个任务上训练得到的世界模型可以直接用于同一机器人的其他任务。
- **目的**：在 SuperMimic 已降低的仿真量之上进一步减少仿真。世界模型从头训练时，训练前期的仿真数据主要用于学习机器人的动力学；从预训练的世界模型开始，这部分无需重新学习。
- **示例**：本版本以 G1 平地行走验证上述做法，为两种 G1 各提供一个预训练世界模型。跨任务复用由 37 关节的那个验证：它训练自“后退行走”，用于前进行走时把达标所需的更新次数降到约三分之一（1000～1375 次降到 375～500 次）。29 关节的那个训练自行走任务本身，因此用于行走是同任务热启动；它也可以直接载入动作跟踪任务——首次更新时的状态预测损失为 0.02，随机初始化的世界模型为 2.70，但跟踪任务上的收敛速度未做测量。

| | 29 关节 G1 | 37 关节 G1 |
|---|---|---|
| 对应的机器人 | 官方 SuperMimic 使用的 G1，电机参数按真实电机设置 | Isaac Lab 自带任务 `Isaac-Velocity-Flat-G1` 的 G1 |
| 训练数据 | 平地行走（速度指令）训练的全过程：5000 次更新，约 5100 万仿真步 | “后退行走”任务（前向指令 −1～0 m/s）训练的全过程：5000 次更新，约 5100 万仿真步 |
| 训练用时（一张 4090） | 25 分钟 | 28 分钟 |
| 已验证的目标任务 | 平地前进行走（与训练任务相同，属同任务热启动，见下文表格） | 平地前进行走（与训练任务不同，属跨任务复用） |
| 文件名 | `wm_g1_flat.pt`（35 MB） | `wm_g1_stock.pt`（35 MB） |
| 下载地址 | `https://isaaclab-ckpt-test.tos-cn-beijing.volces.com/supermimic/wm_g1_flat.pt` | `https://isaaclab-ckpt-test.tos-cn-beijing.volces.com/supermimic/wm_g1_stock.pt` |

- **文件内容**：仅含世界模型（网络权重与输入归一化统计量），不含策略。
- **使用方法**：训练时指定 `--wm_init <文件>`。世界模型以该文件为初值并在训练中继续更新，策略仍从头训练。
- **自行训练**：任意一次 SuperMimic 训练保存的 checkpoint 均包含世界模型，可直接用于 `--wm_init`。上表两个文件即分别用 `train_flat.py` 和 `stock_g1/train_stock.py --vx=-1.0,0.0` 跑 5000 次更新得到，命令见“快速开始”。
- **适用范围**：世界模型与机器人绑定，关节数、电机参数、动作缩放和控制周期须与训练时一致，更换机器人需重新训练。两个文件都训练自平地行走任务，没有用过动作数据。
- **不可冻结**：世界模型冻结后，策略会利用其预测误差（动作跟踪得分仅 0.58～0.62，约一半动作失败）。预训练世界模型是训练的起点，不能作为独立的仿真器使用。
- **预训练的成本**：未计入下文的对比。一次预训练的仿真量高于训练单个行走任务，需在同一机器人的多个任务上复用才能摊薄。

### 训练效果

以下两组都在本版本新增的平地行走任务上测得，与官方的动作跟踪任务无关。

#### 平地行走的仿真量：与自带 PPO 对比

任务为 Isaac Lab 自带的 `Isaac-Velocity-Flat-G1`（37 关节 G1），Newton，一张 4090，4096 个环境。自带 PPO 与世界模型从头训练各 3 个随机种子；使用预训练世界模型的为 4 次训练，其中 3 次的世界模型来自“后退行走”任务，1 次来自前进行走任务本身，两种来源的结果一致。

两种方法使用同一个评测脚本：每个环境执行一条固定指令 10 秒，统计不摔倒的比例和速度误差。“达标”指不摔倒比例 ≥ 0.99、线速度误差 ≤ 0.08 m/s、转向误差 ≤ 0.10 rad/s（误差按 10 秒内的平均速度计算），且下一次评测仍满足。仿真步数为从训练开始到达标时仿真器推进的总步数，即环境数与每个环境步数之积。

| 方法 | 达标时的仿真步数 | 相对 PPO | 达标时的 wall clock | 达标时的训练量 |
|---|---|---|---|---|
| 自带 PPO | 3930 万～5410 万 | 1 | 5.0～6.8 min | 400～550 次迭代 |
| SuperMimic，世界模型从头训练 | 1030 万～1410 万 | 约 1/4 | 7.2～9.1 min | 1000～1375 次更新 |
| SuperMimic，使用预训练世界模型 | 390 万～510 万 | 约 1/10 | 3.8～4.5 min | 375～500 次更新 |

- **仿真量**：SuperMimic 达标所需的仿真步数约为 PPO 的四分之一；使用预训练世界模型后降至从头训练的约 37%，约为 PPO 的十分之一。
- **wall clock**：未随仿真量同比例下降。该任务在 4090 上的仿真开销较低，而 SuperMimic 每次更新需训练世界模型并沿推演反向传播，计算量高于 PPO。世界模型从头训练时 wall clock 长于 PPO，使用预训练世界模型时短于 PPO。SuperMimic 的 wall clock 含启动时约 2 分钟的编译。
- **收敛后的精度**：两种方法一致，按平均速度计算的线速度误差为 0.04～0.06 m/s。
- **对比条件的差异**：PPO 训练时带自带任务的随机推力与观测噪声，SuperMimic 训练时不带推力；评测时两者均不带。评测间隔为 PPO 每 50 次迭代、SuperMimic 每 125 次更新（种子 1 的从头训练为每 250 次），达标点的分辨率受此限制。

#### 平地行走：29 关节 G1，使用预训练世界模型

机器人为官方 SuperMimic 使用的 G1，预训练世界模型为 `wm_g1_flat.pt`。它训练自同一个行走任务，因此这一组是同任务热启动，不是上一小节那样的跨任务复用。Newton，一张 4090，4096 个环境，单个随机种子，评测方式同上。

| 世界模型 | 训练量 | 仿真步数 | 10 秒不摔倒比例 | 线速度误差 | 转向误差 |
|---|---|---|---|---|---|
| 从头训练 | 1000 次更新 | 1030 万 | 1.00 | 0.052 m/s | 0.090 rad/s |
| 从头训练 | 5000 次更新 | 5120 万 | 1.00 | 0.033 m/s | 0.069 rad/s |
| `wm_g1_flat.pt` | 1000 次更新 | 1030 万 | 1.00 | 0.042 m/s | 0.061 rad/s |
| `wm_g1_flat.pt` | 5000 次更新 | 5120 万 | 1.00 | 0.024 m/s | 0.053 rad/s |

从 `wm_g1_flat.pt` 开始，约 1250 次更新即达到从头训练 5000 次更新的精度。

## SO-ARM101 机械臂

v1 的三个任务迁移到 Isaac Lab 3.0，放在 `isaaclab_tasks.contrib.so_arm101`，任务名与 v1 相同（`Isaac-SO-ARM101-Reach-v0`、`Isaac-SO-ARM101-Lift-Cube-v0`、`Isaac-SO-ARM101-PnP-Bin-v0`），使用 Isaac Lab 的统一训练入口，不再需要 v1 的包专用入口。奖励、观测、终止、随机化、机器人参数和 PPO 超参与 v1 相同，以下几处除外：

- **底座固定方式**：Isaac Sim 6 的 URDF 导入器生成的底座固定关节，在环境复制后锚点不随各环境的原点更新，除第一个环境外的机械臂全部被拉离原位而发散。加载前将关节树根移到根关节上，与官方 SO-101 资产的写法一致。
- **启动崩溃**：lift 与抓放任务原有的 `mdp` 星号导入会在仿真启动前加载 scipy，Kit 启动时 fork 子进程触发 scipy 的 OpenBLAS 回调而崩溃。改为按需加载。
- **reach 的动作裁剪**：v1 的 reach 在训练中途个别环境的动作增长到约 10⁸，PPO 发散后因噪声标准差为负而崩溃，v1 与迁移后的版本均复现。训练配置中增加 `clip_actions = 10`，该值不限制任何关节的全行程（最大需要 6.5）。这是对 v1 训练配置的修改。
- **碰撞形状**：新导入器不再把圆柱碰撞体替换为胶囊体，机械臂的碰撞几何与 v1 不同，无法消除。

同一台机器（RTX 4090）、同一配置（4096 个环境，随机种子 42，各任务默认迭代次数）下 v1 与 v2 的训练结果，数值为末 50 次迭代的均值：

| 任务 | v1 | v2 |
|---|---|---|
| lift，1500 次迭代 | 平均奖励 27.0 | 平均奖励 44.8 |
| 抓放，1500 次迭代 | 平均奖励 44.5，入箱结束的回合占 5.1% | 平均奖励 76.4，入箱结束的回合占 7.1% |
| reach，1000 次迭代 | 第 346 次迭代崩溃（种子 1 可跑完，末端位置误差 3.5 cm） | 加动作裁剪后跑完，末端位置误差 2.7 cm |

每项仅一个随机种子，v2 数值高于 v1 只说明迁移后可以正常训练，不足以说明 v2 优于 v1。两个版本每次迭代的用时相近。用 v2 的 lift 模型回放，可正常录制视频并导出 `policy.onnx` / `policy.pt`。

## 浏览器查看训练画面

v1 的 `--stream` 在容器内渲染画面，编码成视频推给观看页，没有视频编码器的训练卡（A30、A100 等）需要专门的推流链路。v2 改用上游 Isaac Lab 3.0 自带的 `--viz viser`：容器只发送机器人模型和每一帧的位姿，由浏览器绘制，不需要视频编码器。训练命令加 `--viz viser` 后，容器内 8080 端口提供网页，经 `kubectl port-forward` 转到本机即可打开。

- **实测**（G1 平地，64 个环境）：浏览器中可实时看到全部机器人及指令速度与实际速度的箭头，可暂停仿真、重置回合。
- **对训练速度的影响**：浏览器连接期间每次迭代约 0.83 秒，未连接时约 0.36 秒，关闭页面后即恢复。
- **与 v1 的差异**：查看器本身没有访问控制，靠端口转发限制访问；视角不自动跟随，需在浏览器中自行调整。

## 容器镜像

训练镜像在 Isaac Lab v3.0.0 的基础镜像（内含 Isaac Sim 6.2 和 `uv.lock` 锁定的全部依赖）之上，换入本分支源码，打上 SAC / FlashSAC 补丁，并补装基础镜像未包含的三类依赖：视频录制所需的 MoviePy、imageio-ffmpeg（版本取自 `uv.lock`，缺少时 `--video` 直接报错），SuperMimic 所需的 tyro，以及 `remote_env` 的通信库 HeteroPulse（wheel 随仓库提供）。换入的源码含 29 关节 G1 的机器人模型（约 27 MB），因此 SuperMimic 的任务在镜像里无需另行准备资产。

两个 Dockerfile 做的是同一件事，差别只在基础镜像从哪来：

| 文件 | 基础镜像 | 适用 |
|---|---|---|
| `docker/Dockerfile` | `BASE_IMAGE` 默认为火山镜像仓库中的 `physicalai/isaac-lab-base:3.0.0`，即重新分层后的 `nvcr.io/nvidia/isaac-lab:3.0.0` | 流水线与大多数场景，不传任何 build-arg 即可构建 |
| `docker/Dockerfile.v2` | `BASE_IMAGE` 没有默认值，必须指向自建的 `isaac-lab-base` | 需要自行构建基础镜像时 |

只有 `docker/Dockerfile` 会换内网的 apt / PyPI 源、设 `HF_ENDPOINT` 并装 oniond，这些可用 `--build-arg NO_MIRROR=1` 一次关掉；`Dockerfile.v2` 不做这些。

按宿主机的 NVIDIA 驱动选变体，两者只差 torch 的 CUDA 构建：

| 变体 | 构建参数 | torch | 适用驱动 |
|---|---|---|---|
| 官方原样 | `TORCH_CUDA=cu130`（默认） | 2.11.0+cu130 | 580 系列及以上 |
| 旧驱动 | `TORCH_CUDA=cu128` | 2.11.0+cu128 | 550 系列（535 未实测） |

v3.0.0 锁定的 torch 是 CUDA 13 构建，在 550 和 535 驱动上均实测到驱动过旧、CUDA 不可用（535.129.03 上报 `found version 12020`），所以旧驱动的节点必须用 `cu128` 变体。

流水线目前只有一个构建任务，不传构建参数，产出的是 `cu130` 变体。要让流水线同时产出 `cu128` 变体，需要再加一个构建任务，在构建参数中填 `--build-arg TORCH_CUDA=cu128`，并使用不同的镜像标签。

从现成的基础镜像构建（单步），默认的基础镜像可匿名拉取：

```bash
docker build -f docker/Dockerfile -t isaaclab:v2-cu130 .
docker build -f docker/Dockerfile --build-arg TORCH_CUDA=cu128 -t isaaclab:v2-cu128 .
```

也可以改用官方镜像，结果相同：

```bash
docker build -f docker/Dockerfile --build-arg BASE_IMAGE=nvcr.io/nvidia/isaac-lab:3.0.0 -t isaaclab:v2-cu130 .
```

自行构建基础镜像（两步）：

```bash
# 1. 上游的基础镜像(nvcr.io/nvidia/isaac-sim:6.2.0 + uv.lock 的依赖), 镜像名 isaac-lab-base
docker compose --env-file docker/.env.base -f docker/docker-compose.yaml --profile base build
# 2. 两个变体; BASE_IMAGE 没有默认值, 必须指向第 1 步的镜像
docker build -f docker/Dockerfile.v2 --build-arg BASE_IMAGE=isaac-lab-base -t isaaclab:v2-cu130 .
docker build -f docker/Dockerfile.v2 --build-arg BASE_IMAGE=isaac-lab-base --build-arg TORCH_CUDA=cu128 \
  -t isaaclab:v2-cu128 .
```

基础镜像的构建要下载约一千个 Python 包。直连 PyPI 很慢时，可以把 `uv.lock` 中的 `https://files.pythonhosted.org/` 整体替换为镜像站的对应地址（包的版本和校验值不变）。

**但这个替换只覆盖 PyPI。** `uv.lock` 里还有两个按 `git = "https://github.com/..."` 锁定的依赖（`isaac-sim/rl_games` 与 `ARISE-Initiative/robomimic`），它们走 git 传输，不受上述替换影响。在对 GitHub 的大仓库 git 传输受限的网络里，第 1 步会在 `uv sync` 处失败（表现为 `curl 92 HTTP/2 stream was not closed cleanly`、`early EOF` 或 `fetch-pack: invalid index-pack output`），且重试和 `http.version=HTTP/1.1` 都无效。这种网络下请走上面的单步路径，从现成的基础镜像构建。

流水线不能直接使用官方镜像：官方镜像把整个 `/isaac-sim` 放在一个 9.8 GiB 的层里，超过流水线推送步骤能处理的 8 GiB 上限，构建能通过但推送会失败。`physicalai/isaac-lab-base:3.0.0` 是用 `docker/relayer_base_image.py` 从官方镜像得到的：把这一层按原顺序拆成八层，逐个文件核对属性与内容后推送，其余各层与镜像配置原样保留，内容与官方镜像一致。基础镜像版本变化时重新运行该脚本即可。

## 命令行

| 脚本 | 用途 |
|---|---|
| `remote_env/serve_shards.sh` | 纯 NPU：起多个 CPU 仿真进程并绑核 |
| `remote_env/serve_persist.sh` | 异构：起常驻仿真服务 |
| `remote_env/train_remote.py` | 连接仿真地址训练 |
| `remote_env/ping.py` | 检查到仿真服务的连通性与每步往返时延 |
| `scripts/supermimic_official/train.py` | SuperMimic 动作跟踪训练（29 关节 G1，动作数据由用户自备） |
| `scripts/supermimic_official/check_motions.py` | 单独校验动作 CSV 是否符合格式 |
| `scripts/supermimic_flat/train_flat.py` | SuperMimic 平地行走训练（29 关节 G1） |
| `scripts/supermimic_flat/stock_g1/train_stock.py` | SuperMimic 训练自带任务 `Isaac-Velocity-Flat-G1` |
| `scripts/supermimic_flat/stock_g1/eval_stock.py` | 用同一套评测给 SuperMimic 和 PPO 的 checkpoint 打分 |

`train_remote.py` 的主要参数：`--agent` 选 PPO / SAC / FlashSAC，`--device` 选 NPU / GPU，`--mode` 选串行或异构重叠，`--npu_hf32` 开关 NPU 的降精度矩阵乘法（默认开），`--resume` 续训（仅 PPO），`--streams` 指定每个仿真服务额外的并行 TCP 连接数（默认 0）。学习端连接仿真服务时要求同一个 `ENV_TOKEN`，会话建立和每条数据流都校验。

## 快速开始

纯 NPU，平地 G1，PPO：

```bash
# 1. 起仿真: 96 个 CPU 仿真进程并绑核, 就绪后输出所有进程的地址
export ENV_TOKEN=<令牌>
T=$(SHARD_CPUS=8-31,40-127 TASK=Isaac-Velocity-Flat-G1 \
    bash remote_env/serve_shards.sh 96 4096 19000)

# 2. 训练: 在 NPU 上训练(换成 SAC: --agent rsl_rl_sac_cfg_entry_point; FlashSAC: --agent rsl_rl_flashsac_cfg_entry_point)
ASCEND_RT_VISIBLE_DEVICES=0 taskset -c 0-7,128-135 \
python remote_env/train_remote.py --task Isaac-Velocity-Flat-G1 --target $T \
  --device npu:0 --agent rsl_rl_cfg_entry_point --iters 1500

# 3. 取 checkpoint: logs/rsl_rl/<实验名>/<时间戳>_remote/model_<迭代>.pt
```

异构，昇腾 NPU 学习 + NVIDIA 显卡仿真，平地 G1，异构重叠 SAC：

```bash
# 1. NVIDIA 机器上起常驻仿真服务, 默认监听 18990 端口(ENV_PORT 可改)
export ENV_TOKEN=<令牌>
CUDA_VISIBLE_DEVICES=0 bash remote_env/serve_persist.sh

# 2. 昇腾机器上训练, 采集的同时做更新; 两端用同一个令牌
export ENV_TOKEN=<令牌>
ASCEND_RT_VISIBLE_DEVICES=0 python remote_env/train_remote.py --task Isaac-Velocity-Flat-G1 \
  --target <NVIDIA 机器地址>:18990 --device npu:0 --agent rsl_rl_sac_cfg_entry_point --mode overlap --iters 600
```

SuperMimic，自带任务 `Isaac-Velocity-Flat-G1`（一张 NVIDIA 显卡）：

```bash
# 1. 下载预训练世界模型
curl -sSL -o ~/wm_g1_stock.pt 'https://isaaclab-ckpt-test.tos-cn-beijing.volces.com/supermimic/wm_g1_stock.pt'
#    (可选)自行复现这个文件: 训练"后退行走", 其 checkpoint 即可用作 --wm_init
#    python scripts/supermimic_flat/stock_g1/train_stock.py --out runs/pre --vx=-1.0,0.0 --max_updates 5000

# 2. 用它训练前进行走; 不加 --wm_init 则世界模型从头训
python scripts/supermimic_flat/stock_g1/train_stock.py --out runs/walk --wm_init ~/wm_g1_stock.pt --max_updates 2500

# 3. 评测; PPO 的 checkpoint 用 --kind ppo --run logs/rsl_rl/g1_flat/<运行目录>
python scripts/supermimic_flat/stock_g1/eval_stock.py --kind sm --run runs/walk
```

SuperMimic，29 关节 G1 的行走与动作跟踪（一张 NVIDIA 显卡）：

```bash
# 行走: 机器人模型随镜像提供, 不需要准备任何文件
curl -sSL -o ~/wm_g1_flat.pt 'https://isaaclab-ckpt-test.tos-cn-beijing.volces.com/supermimic/wm_g1_flat.pt'
python scripts/supermimic_flat/train_flat.py --physics newton --out runs/flat --wm_init ~/wm_g1_flat.pt
python scripts/supermimic_flat/eval_flat.py --physics newton --run runs/flat

# 动作跟踪: 先把自备的动作 CSV 放到 ~/smport/motions_csv/, 格式见上文"支持的任务"
python scripts/supermimic_official/check_motions.py --dir ~/smport/motions_csv
python scripts/supermimic_official/train.py --physics newton --out runs/track
python scripts/supermimic_official/evaluate.py --physics newton --run runs/track
```

SO-ARM101 抓放（一张 NVIDIA 显卡，PhysX）：

```bash
# 训练(PhysX 任务需要 Isaac Sim, 入口用 ./isaaclab.sh -p); 换成 Isaac-SO-ARM101-Reach-v0 / Isaac-SO-ARM101-Lift-Cube-v0 即为另外两个任务
./isaaclab.sh -p scripts/reinforcement_learning/train.py --rl_library rsl_rl --task Isaac-SO-ARM101-PnP-Bin-v0 --num_envs 4096
# 回放并录制视频, 同时导出 policy.onnx / policy.pt 到 checkpoint 同级的 exported/ 目录
./isaaclab.sh -p scripts/reinforcement_learning/play.py --rl_library rsl_rl --task Isaac-SO-ARM101-PnP-Bin-Play-v0 \
  --num_envs 32 --video --video_length 400 --checkpoint logs/rsl_rl/lift/<运行目录>/model_1499.pt
```
