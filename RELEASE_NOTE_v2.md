# Isaac Lab 昇腾训练支持 v2.0 发布说明

**发布日期：2026-12-04**  ·  分支 `release-v2`  ·  基线 Isaac Lab v3.0.0（Isaac Sim 6.2、rsl-rl-lib 5.5.1）

v2.0 让 Isaac Lab 的强化学习训练可以用昇腾 NPU 做策略学习。训练拆成物理仿真和策略学习两部分，两者经 gRPC
连接，可以分开部署：仿真可以放在 NVIDIA 显卡上，也可以用 Newton 的 CPU 后端放在昇腾服务器自己的 CPU 上。
算法支持 PPO、SAC 和 FlashSAC，共用一个训练入口，产出的 checkpoint 与上游 rsl-rl 格式相同。已验证任务为 Unitree G1
人形机器人速度跟踪（平地 `Isaac-Velocity-Flat-G1`、粗糙地形 `Isaac-Velocity-Rough-G1`），物理后端为 Newton / MJWarp。

## 主要功能

- **纯 NPU 训练**：一台昇腾服务器即可完成训练，不需要 NVIDIA 硬件。物理仿真拆成多个 Newton CPU 进程（默认 96 个）并绑核，铺满整机 CPU；策略学习用一张 NPU。
- **异构训练**：仿真和策略学习放在两个设备上，经 gRPC 连接。仿真留在 NVIDIA 显卡上，策略学习放到另一台机器的昇腾 NPU 上，或者另一张 NVIDIA 显卡上；学习端不需要装 Isaac Sim。两端的配合方式有两种：
  - **串行**：先采集一轮数据，再更新策略，两端轮流等待。PPO、SAC、FlashSAC 都支持。
  - **异构重叠**（SAC 主推）：仿真端推进环境的同时，学习端做梯度更新，两端不再互相等待。SAC 的做法是把每轮的梯度更新均摊到每一步仿真里，每轮的更新次数和超参不变。支持 PPO、SAC。
  - **选 SAC 时的效果**（G1 平地，昇腾 NPU 学习 + 一张 NVIDIA 显卡仿真，内网直连）：异构重叠在 4090 上每次迭代 970 ms，只用这张 4090 训练是 2044 ms，快 2.11 倍；五种显卡上快 1.45～2.17 倍，reward 与只用显卡训练在同一水平。
- **SAC 与 FlashSAC**：以补丁形式加到 rsl-rl-lib 5.5.1 上（`sac_port/apply.sh`），与 PPO 共用训练入口，上游的训练脚本也可以直接使用。G1 平地与粗糙地形自带任务配置，用 `--agent` 切换：SAC 为 `rsl_rl_sac_cfg_entry_point`，FlashSAC 为 `rsl_rl_flashsac_cfg_entry_point`。粗糙地形上 SAC 的 reward 约为 PPO 的两倍。
- **CPU 图回放**：Newton 在 CPU 上也能把一个控制步的计算录成图再回放，CPU 仿真每次迭代快约 15%。
- **容器镜像**：基于 Isaac Lab v3.0.0 官方镜像，提供 580 驱动和 535 / 550 驱动两个变体。
- **世界模型训练（SuperMimic）**：把 SuperMimic 官方代码移植到 Isaac Lab 上（PhysX / Newton），并新增一条不需要参考动作的任务路径，可以直接按速度指令训练 G1 平地行走。详见“世界模型训练”一节。

## 完整流程：起仿真 → 训练 → 取 checkpoint

```
  ① 起仿真(serve_shards.sh / serve_persist.sh)
        │  纯 NPU: 本机起多个 CPU 仿真进程      异构: N 卡机器起一个常驻仿真服务
        │  就绪后输出仿真地址
        ▼
  ② 训练(train_remote.py --target <仿真地址> --device npu:0)
        │  每步: 学习端发动作 ──gRPC──▶ 仿真端推进一步, 回传观测 / 奖励
        │  学习端用采到的数据更新策略(PPO / SAC / FlashSAC)
        ▼
  ③ 产物: logs/rsl_rl/<实验名>/<时间戳>_<run_name>/
           checkpoint model_<迭代>.pt + TensorBoard 日志
```

1. **起仿真**：纯 NPU 用 `serve_shards.sh` 在本机起多个 CPU 仿真进程；异构用 `serve_persist.sh` 在 NVIDIA 机器上起一个常驻服务，学习端断开后不退出，下次训练直接重连。
2. **训练**：`train_remote.py` 连上仿真地址，把远端仿真当作本地环境使用。
3. **取 checkpoint**：checkpoint 按 rsl-rl 的格式定期保存在日志目录里，PPO 可以用 `--resume` 从 checkpoint 续训。纯 NVIDIA 形态不需要第 1 步，直接用上游的训练脚本。

## 三种部署形态

```
① 纯 NVIDIA              ② 异构                              ③ 纯 NPU
┌────────────┐          ┌──────────┐       ┌──────────┐     ┌────────────────┐
│ 一张 N 卡  │          │ NPU/N 卡 │ gRPC  │ N 卡     │     │ 一台昇腾服务器 │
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

- **环境即服务**：仿真端把 Isaac Lab 环境包成 gRPC 服务，学习端把它当成普通的本地环境使用。
- **常驻服务**：仿真服务在学习端断开后不退出，免去每次几分钟的启动。
- **安全的数据格式**：张量用 safetensors 传输，不用 pickle，对端数据不会被当作代码执行；每次调用带令牌校验。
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

## 世界模型训练（SuperMimic）

[SuperMimic](https://github.com/HybridRobotics/supermimic) 是一种基于世界模型的人形机器人训练方法：用仿真数据学一个预测机器人下一步状态的神经网络（世界模型），策略的更新在世界模型里推演完成，仿真器只负责采集数据。这部分与上文的昇腾训练相互独立，在一张 NVIDIA 显卡上运行。代码在 `scripts/supermimic_official/` 和 `scripts/supermimic_flat/`，说明见 `scripts/supermimic_flat/README.md`。

- **官方代码移植**（`scripts/supermimic_official/`）：官方代码只能在 mjlab 上运行。移植版的算法文件与官方逐字相同，只重写了环境一层，PhysX 和 Newton 用 `--physics` 切换。G1 动作跟踪（40 段 LAFAN1 动作）训练 20000 次更新后，跟踪得分 Newton 为 0.868、PhysX 为 0.872，40 段动作全部完成，用时分别为 2.35 小时和 2.85 小时（一张 4090，单个随机种子）。
- **不需要参考动作的行走任务**（`scripts/supermimic_flat/`）：官方代码的奖励、终止、起始状态都依赖参考动作，只能做动作跟踪；它自带的速度指令通道仍用跟踪奖励，实测线速度误差为 0.26～0.35 m/s。我们保留算法不变，替换了任务一层：速度指令独立采样，奖励和摔倒判定改成只用机器人状态计算，使它们可以在世界模型的推演里求值。奖励的各项和权重取自 Isaac Lab 自带的 G1 平地任务。
- **两种机器人都可用**：官方代码使用的 29 关节 G1（`train_flat.py`），和 Isaac Lab 自带任务 `Isaac-Velocity-Flat-G1` 的 37 关节 G1（`stock_g1/train_stock.py`，仿真一侧保持自带任务原样）。
- **世界模型可以跨任务复用**：29 关节 G1 上，动作跟踪训练得到的世界模型可以直接作为行走任务的起点（`--wm_init`），训练中继续更新。

行走任务的结果（Newton，一张 4090，4096 个环境，每行单个随机种子）。评测为每个环境拿一条固定指令走 10 秒（前向 0～1 m/s、侧向 ±0.5 m/s、转向 ±1 rad/s），统计不摔的比例和速度误差。

| 机器人 | 做法 | 训练量 | 仿真步数 | 10 秒不摔比例 | 线速度误差 | 转向误差 |
|---|---|---|---|---|---|---|
| 29 关节 G1 | 世界模型从头训 | 1000 次更新 | 1030 万 | 1.00 | 0.052 m/s | 0.090 rad/s |
| 29 关节 G1 | 世界模型取自动作跟踪训练 | 500 次更新 | 510 万 | 1.00 | 0.057 m/s | 0.063 rad/s |
| 29 关节 G1 | 世界模型取自动作跟踪训练 | 5000 次更新 | 5120 万 | 1.00 | 0.018 m/s | 0.041 rad/s |

在自带任务 `Isaac-Velocity-Flat-G1` 上与自带的 PPO 配置对比（同一个评测脚本，达标指不摔比例 ≥ 0.99、线速度误差 ≤ 0.08 m/s、转向误差 ≤ 0.10 rad/s，误差按 10 秒内的平均速度计算）：

| 方法 | 达标时的训练量 | 仿真步数 | wall clock |
|---|---|---|---|
| 自带 PPO | 300～400 次迭代之间 | 2950 万～3930 万 | 3.8～5.0 min |
| SuperMimic，世界模型从头训 | 750～1000 次更新之间 | 770 万～1030 万 | 5.9～7.2 min（其中约 2 min 为启动时的编译） |

- **仿真步数**：SuperMimic 达标所需的仿真步数约为 PPO 的四分之一到三分之一。
- **wall clock**：世界模型从头训时不比 PPO 快。29 关节 G1 上，使用已有的世界模型把达标所需的更新次数减少约一半。
- **收敛后的精度**：两种方法相同，平均速度口径的线速度误差都约为 0.04 m/s。
- **对比的不对等之处**：PPO 训练时带自带任务的随机推力和观测噪声，SuperMimic 训练时不带推力，评测时两者都不带。

## 容器镜像

`docker/Dockerfile.v2` 在 Isaac Lab v3.0.0 的基础镜像 `isaac-lab-base`（上游 `docker/Dockerfile.base` 的构建结果，内含 Isaac Sim 6.2 和 `uv.lock` 锁定的全部依赖）之上，换入本分支源码并打上 SAC / FlashSAC 补丁。按宿主机的 NVIDIA 驱动选变体，两者只差 torch 的 CUDA 构建：

| 变体 | 构建参数 | torch | 适用驱动 |
|---|---|---|---|
| 官方原样 | `TORCH_CUDA=cu130`（默认） | 2.11.0+cu130 | 580 系列及以上 |
| 旧驱动 | `TORCH_CUDA=cu128` | 2.11.0+cu128 | 550 系列（535 未实测） |

v3.0.0 锁定的 torch 是 CUDA 13 构建，在 550 驱动上会报驱动过旧、CUDA 不可用，所以旧驱动的节点必须用 `cu128` 变体。

```bash
# 1. 上游的基础镜像(nvcr.io/nvidia/isaac-sim:6.2.0 + uv.lock 的依赖), 镜像名 isaac-lab-base
docker compose --env-file docker/.env.base -f docker/docker-compose.yaml --profile base build
# 2. 两个变体; BASE_IMAGE 没有默认值, 必须指向第 1 步的镜像
docker build -f docker/Dockerfile.v2 --build-arg BASE_IMAGE=isaac-lab-base -t isaaclab:release-v2-cu130 .
docker build -f docker/Dockerfile.v2 --build-arg BASE_IMAGE=isaac-lab-base --build-arg TORCH_CUDA=cu128 \
  -t isaaclab:release-v2-cu128 .
```

基础镜像的构建要下载约一千个 Python 包。直连 PyPI 很慢时，可以把 `uv.lock` 中的 `https://files.pythonhosted.org/` 整体替换为镜像站的对应地址（包的版本和校验值不变）。

## 命令行

| 脚本 | 用途 |
|---|---|
| `remote_env/serve_shards.sh` | 纯 NPU：起多个 CPU 仿真进程并绑核 |
| `remote_env/serve_persist.sh` | 异构：起常驻仿真服务 |
| `remote_env/train_remote.py` | 连接仿真地址训练 |

| `scripts/supermimic_official/train.py` | SuperMimic 动作跟踪训练（29 关节 G1） |
| `scripts/supermimic_flat/train_flat.py` | SuperMimic 平地行走训练（29 关节 G1） |
| `scripts/supermimic_flat/stock_g1/train_stock.py` | SuperMimic 训练自带任务 `Isaac-Velocity-Flat-G1` |
| `scripts/supermimic_flat/stock_g1/eval_stock.py` | 用同一套评测给 SuperMimic 和 PPO 的 checkpoint 打分 |

`train_remote.py` 的主要参数：`--agent` 选 PPO / SAC / FlashSAC，`--device` 选 NPU / GPU，`--mode` 选串行或异构重叠，`--npu_hf32` 开关 NPU 的降精度矩阵乘法（默认开），`--resume` 续训（仅 PPO）。所有仿真端与学习端之间的调用都要求同一个 `ENV_TOKEN`。

## 已知限制

- 异构形态每步一次网络往返，延迟直接累加到训练时间，两端应放在同一局域网内。
- 异构形态当前为明文传输（h2c，无 TLS），只适合受信网络。
- 一个仿真服务同时只服务一个学习端。
- 异构重叠不支持 FlashSAC。
- SAC 和 FlashSAC 不能从 checkpoint 续训（经验回放缓冲区不落盘），中断后只能从头训练。
- SAC 平地的 reward 在不同随机种子之间波动较大，本文各表均为单个种子。
- 已验证任务仅为 G1 速度跟踪（平地与粗糙地形）。
- SuperMimic 的世界模型不能冻结后单独当作仿真器使用：冻结后训练出的策略会利用世界模型的误差，训练中必须继续更新。
- SuperMimic 的策略输入为机器人的真实状态（含机体线速度和高度），尚未验证只用机载传感器量的配置。
- SuperMimic 的奖励必须能由机器人状态算出；外力（如随机推力）不在世界模型的输入里，训练时需要关闭。
- SuperMimic 部分未在昇腾 NPU 上验证，本文各表均为单个随机种子。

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
