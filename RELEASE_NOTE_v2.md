# Isaac Lab 昇腾训练支持 v2.0 发布说明

**发布日期：2026-12-04**  ·  分支 `release-v2`  ·  基线 Isaac Lab v3.0.0（Isaac Sim 6.2、rsl-rl-lib 5.5.1）

v2.0 让 Isaac Lab 的强化学习训练可以用昇腾 NPU 做策略学习。训练拆成物理仿真和策略学习两部分，两者经 gRPC
连接，可以分开部署：仿真可以放在 NVIDIA 显卡上，也可以用 Newton 的 CPU 后端放在昇腾服务器自己的 CPU 上。
算法支持 PPO、SAC 和 FlashSAC，共用一个训练入口，产出的检查点与上游 rsl-rl 格式相同。已验证任务为 Unitree G1
人形机器人速度跟踪（平地 `Isaac-Velocity-Flat-G1`、粗糙地形 `Isaac-Velocity-Rough-G1`），物理后端为 Newton / MJWarp。

## 主要功能

- **纯 NPU 训练**：一台昇腾服务器即可完成训练，不需要 NVIDIA 硬件。物理仿真拆成多个 Newton CPU 进程（默认 96 个）并绑核，铺满整机 CPU；策略学习用一张 NPU。
- **异构训练**：仿真和策略学习放在两个设备上，经 gRPC 连接。仿真留在 NVIDIA 显卡上，策略学习放到另一台机器的昇腾 NPU 上，或者另一张 NVIDIA 显卡上；学习端不需要装 Isaac Sim。两端的配合方式有两种：
  - **串行**：先采集一轮数据，再更新策略，两端轮流等待。PPO、SAC、FlashSAC 都支持。
  - **异构重叠**（SAC 主推）：仿真端推进环境的同时，学习端做梯度更新，两端不再互相等待。SAC 的做法是把每轮的梯度更新均摊到每一步仿真里，每轮的更新次数和超参不变。支持 PPO、SAC。
  - **选 SAC 时的效果**（G1 平地，昇腾 NPU 学习 + 一张 NVIDIA 显卡仿真，内网直连）：异构重叠在 4090 上每次迭代 970 ms，只用这张 4090 训练是 2044 ms，快 2.11 倍；五种显卡上快 1.45～2.17 倍，reward 与只用显卡训练在同一水平。
- **SAC 与 FlashSAC**：与 PPO 共用训练入口，`--agent` 一个参数切换。粗糙地形上 SAC 的 reward 是 PPO 的 1.7～2.5 倍，但训练过程不稳定；FlashSAC 在平地上的确定性评测回报为 37.2，与论文的 37.35 一致。
- **CPU 图回放**：Newton 在 CPU 上也能把一个控制步的计算录成图再回放，CPU 仿真每次迭代快约 15%。
- **容器镜像**：基于 Isaac Lab v3.0.0 官方镜像，提供 580 驱动和 535 / 550 驱动两个变体。

## 完整流程：起仿真 → 训练 → 取检查点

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
           检查点 model_<迭代>.pt + TensorBoard 日志
```

1. **起仿真**：纯 NPU 用 `serve_shards.sh` 在本机起多个 CPU 仿真进程；异构用 `serve_persist.sh` 在 NVIDIA 机器上起一个常驻服务，学习端断开后不退出，下次训练直接重连。
2. **训练**：`train_remote.py` 连上仿真地址，把远端仿真当作本地环境使用。
3. **取检查点**：检查点按 rsl-rl 的格式定期保存在日志目录里，PPO 可以用 `--resume` 从检查点续训。纯 NVIDIA 形态不需要第 1 步，直接用上游的训练脚本。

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

- **重叠 SAC**：每轮的梯度更新均摊到每一步仿真里做。每步的经验一到就写入回放缓冲区，并完成这一步应做的更新份额。每轮的更新次数和超参不变，采集用的策略约落后 1 次 actor 更新。
- **重叠 PPO**：采第 k 轮数据时，后台做第 k−1 轮的更新，采集用的策略落后一次更新。损失用解耦 PPO（按采集时的策略给样本加权修正），`--behav_w_max` 是丢弃样本的权重上限。
- **收益的前提**：仿真端和学习端要在两个设备上。两者挤在同一张显卡上时互相抢占，重叠 SAC 只快约 6%。

## 移植到 Isaac Lab v3.0.0 后的验证

这一节的训练用来确认各项功能移植到 v3.0.0 后工作正常、结果与移植前一致。异构训练的速度结论以 v3.0.0-EA 基线上的测量为准，见后面"昇腾 NPU 学习 + NVIDIA 仿真"一节。

平地 G1，4096 个环境（FlashSAC 为 1024 个环境），单个随机种子。reward 为末 50 次迭代的平均值；FlashSAC 按论文的协议做确定性评测（1024 个新回合，取动作均值）。

异构形态的串行和异构重叠（PPO、SAC）在 v3.0.0 上也都跑完了全长训练，reward 正常。

### 580 驱动，RTX 4090，`cu130` 变体

| 算法 | 部署 | 墙钟 | reward |
|---|---|---|---|
| PPO（1500 次迭代） | 一张显卡 | 16.0 min | 28.39 |
| SAC（600 次迭代） | 一张显卡 | 20.2 min | 21.36 |
| FlashSAC（2035 次迭代） | 一张显卡 | 29.2 min | 评测回报 37.20 |

### 550 驱动，A30，`cu128` 变体

| 算法 | 部署 | 墙钟 | reward |
|---|---|---|---|
| PPO（1500 次迭代） | 一张显卡 | 36.7 min | 28.70 |
| SAC（600 次迭代） | 一张显卡 | 31.0 min | 23.61 |
| FlashSAC（2035 次迭代） | 一张显卡 | 50.5 min | 评测回报 37.21 |

### 纯 NPU 上的每次迭代耗时

一台昇腾 950PR 服务器，96 个 CPU 仿真进程加一张 NPU。SAC 串行每次迭代 2603 ms，异构重叠 1822 ms，快 1.43 倍；FlashSAC 串行 2801 ms。

### 粗糙地形与昇腾全长训练

PPO 用 4096 个环境、1500 次迭代；SAC 用 8192 个环境、800 次迭代。4090 的墙钟是训练本身的用时；昇腾的墙钟从启动仿真进程算到训练结束。

| 任务 | 机器 | PPO | SAC |
|---|---|---|---|
| 粗糙地形 | 4090 | 20.9 min，reward 12.69 | 35.1 min，reward **21.51**（三次运行见下） |
| 粗糙地形 | 昇腾 950PR | 74.0 min，reward 9.98 | 79.5 min，reward **24.48** |
| 平地 | 4090 | 见上表 | 30.0 min，reward 26.30 |
| 平地 | 昇腾 950PR | 49.1 min，reward 28.99 | 55.9 min，reward 27.67 |

- **粗糙地形用 SAC**：reward 是 PPO 的 1.7～2.5 倍，墙钟在昇腾上多 7%，在 4090 上多 68%。
- **平地用 PPO**：两者 reward 接近，PPO 更快。
- **粗糙地形 SAC 训练过程不稳定**：4090 上跑了三次。种子 42 第一次在第 528 次迭代出现 NaN（此前 reward 约 26）；同一种子重跑没有 NaN，第 300 次迭代前后 reward 掉到 2.6 后回升，最终 21.51；种子 43 在第 600 次迭代前后从 25.5 掉到 2.4 后回升，最终 21.32。昇腾上的一次运行也在第 600 次迭代前后掉到 −3.6，最终回升到 24.48。表中数字是掉分并恢复之后的结果。

### 昇腾 NPU 学习 + NVIDIA 仿真（在 v3.0.0-EA 基线上测得）

昇腾 950PR 服务器做学习端，NVIDIA 显卡做仿真，两者经内网直连，每步的网络往返为 1.9～3.5 ms。平地 G1，SAC，一张 NPU 配一张显卡。NPU 学习端开了降精度矩阵乘法（HF32，矩阵乘法内部用半精度计算，对应 NVIDIA 侧训练入口默认开启的 TF32）；`train_remote.py` 默认打开它，`--npu_hf32 0` 关闭。v3.0.0 上这一组合的各算法和两种学习循环都已跑通，速度未重测。

![SAC 异构重叠：一次迭代的时间和利用率](remote_env/figures/sac_het_overlap.png)

图中每张显卡画了三种做法的一次迭代：只用这张显卡（仿真和更新都在它上面）、异构串行、异构重叠。条形的长度是毫秒数，蓝色是显卡在算，橙色是 NPU 在算，灰色是在等对方或空闲。

- **4096 个环境**：异构重叠在五种显卡上都比只用显卡快，倍数为 1.45～2.17。4090 上每次迭代从 2044 ms 降到 970 ms，快 2.11 倍；4090D 快 2.17 倍，A30 快 2.00 倍，L4 快 1.90 倍，L20 快 1.45 倍。L20 自己做更新本来就快，所以把更新搬到 NPU 上省得最少。
- **时间省在哪里**：只用显卡时，采集和更新在同一张卡上轮流做，4090 的一次迭代里有一半时间显卡没有在算。异构重叠把更新搬到 NPU 上，并且和采集同时进行，一次迭代的长度基本只剩采集的时间；NPU 的利用率为 38%～63%。
- **环境数加到吞吐上限**（4090、4090D、A30 为 32768，L20 为 16384，L4 为 8192）：仍然更快，倍数降到 1.12～1.60。环境多了以后采集要 2～8 秒，而 NPU 每次迭代只需算 0.5～1 秒，能和采集重叠掉的更新只占一次迭代的一小部分。这时 NPU 的利用率只有 11%～35%，一张 NPU 还有余量带更多的仿真。
- **reward**：4096 个环境、600 次迭代，五种显卡各两个随机种子共 10 次训练，末 50 次迭代的均值为 23.67，1 次低于 15；只用显卡训练的同一任务均值在 22～25 之间。4090 的两次为 20.82 和 29.00。

## 纯 NPU 训练

- **多进程仿真**：环境平均分给多个 Newton CPU 仿真进程。Warp 的 CPU 后端单进程只用得上一个核，拆开才能铺满整机。
- **绑核**：每个仿真进程固定在一个物理核及其超线程上，学习进程单独占几个核，互不抢占。
- **异步采集**：各仿真进程独立推进，不逐步同步，只在每次迭代结束时汇合。
- **CPU 图回放**：一个控制步约 1630 次计算启动合并为 12 次回放，同一组动作下的仿真结果与不回放时一致。256 个环境的 CPU 仿真每次迭代从 16.4 s 降到 13.9 s。

## 异构训练

- **环境即服务**：仿真端把 Isaac Lab 环境包成 gRPC 服务，学习端把它当成普通的本地环境使用。
- **常驻服务**：仿真服务在学习端断开后不退出，免去每次几分钟的启动。
- **安全的数据格式**：张量用 safetensors 传输，不用 pickle，对端数据不会被当作代码执行；每次调用带令牌校验。
- PPO、SAC、FlashSAC 共用同一个仿真服务。

## SAC 与 FlashSAC

- 以补丁形式加到 rsl-rl-lib 5.5.1 上（`sac_port/apply.sh` 依次打两个补丁）。SAC 补丁加入算法、actor/critic 模型、经验回放缓冲区和 `OffPolicyRunner`；FlashSAC 补丁叠在其上，复用回放缓冲区和 `OffPolicyRunner`。
- G1 平地与粗糙地形自带任务配置：SAC 为 `rsl_rl_sac_cfg_entry_point`，FlashSAC 为 `rsl_rl_flashsac_cfg_entry_point`。
- 上游的训练入口可以直接使用这两种算法。

## 容器镜像

`docker/Dockerfile.v2` 在 Isaac Lab v3.0.0 的基础镜像 `isaac-lab-base`（上游 `docker/Dockerfile.base` 的构建结果，内含 Isaac Sim 6.2 和 `uv.lock` 锁定的全部依赖）之上，换入本分支源码并打上 SAC / FlashSAC 补丁。按宿主机的 NVIDIA 驱动选变体，两者只差 torch 的 CUDA 构建：

| 变体 | 构建参数 | torch | 适用驱动 | 验证情况 |
|---|---|---|---|---|
| 官方原样 | `TORCH_CUDA=cu130`（默认） | 2.11.0+cu130 | 580 系列及以上 | 580.105 上全部功能跑通 |
| 旧驱动 | `TORCH_CUDA=cu128` | 2.11.0+cu128 | 535 / 550 系列 | 550.144 上全部功能跑通；535 未实测 |

v3.0.0 锁定的 torch 是 CUDA 13 构建，在 550 驱动上会报驱动过旧、CUDA 不可用，所以旧驱动的节点必须用 `cu128` 变体。Isaac Sim 6.2 自身在 550 驱动上可以运行，PhysX 训练和 RTX 相机渲染都正常；DLSS 光线重建的降噪需要 580 驱动，在 550 上自动回退。

```bash
# 1. 上游的基础镜像(nvcr.io/nvidia/isaac-sim:6.2.0 + uv.lock 的依赖), 镜像名 isaac-lab-base
docker compose --env-file docker/.env.base -f docker/docker-compose.yaml --profile base build
# 2. 两个变体; BASE_IMAGE 没有默认值, 必须指向第 1 步的镜像
docker build -f docker/Dockerfile.v2 --build-arg BASE_IMAGE=isaac-lab-base -t isaaclab:release-v2-cu130 .
docker build -f docker/Dockerfile.v2 --build-arg BASE_IMAGE=isaac-lab-base --build-arg TORCH_CUDA=cu128 \
  -t isaaclab:release-v2-cu128 .
```

两个变体的训练验证是在已有容器里按 `Dockerfile.base` 和 `Dockerfile.v2` 的步骤逐步安装出同样的环境后做的。镜像本身按上面三条命令对应的步骤用 BuildKit 完整构建过一次，基础镜像和两个变体都构建成功，构建末尾的自检分别报告 `torch 2.11.0+cu130 CUDA 13.0` 和 `torch 2.11.0+cu128 CUDA 12.8`；构建出的镜像没有再单独跑训练。

基础镜像的构建要下载约一千个 Python 包，并从 GitHub 克隆 `rl-games` 和 `robomimic` 两个依赖。直连 PyPI 很慢的环境里，可以把 `uv.lock` 中的 `https://files.pythonhosted.org/` 整体替换为镜像站的对应地址（包的版本和校验值不变），所选镜像站要有完整的包文件（试构建用的是 `https://mirrors.aliyun.com/pypi/`，全部包都能取到）；GitHub 连接不稳定时这一步会失败，重试即可，已下载的包留在构建缓存里。

## 命令行

| 脚本 | 用途 |
|---|---|
| `remote_env/serve_shards.sh` | 纯 NPU：起多个 CPU 仿真进程并绑核 |
| `remote_env/serve_persist.sh` | 异构：起常驻仿真服务 |
| `remote_env/train_remote.py` | 连接仿真地址训练 |

`train_remote.py` 的主要参数：`--agent` 选 PPO / SAC / FlashSAC，`--device` 选 NPU / GPU，`--mode` 选串行或异构重叠，`--npu_hf32` 开关 NPU 的降精度矩阵乘法（默认开），`--resume` 续训（仅 PPO）。所有仿真端与学习端之间的调用都要求同一个 `ENV_TOKEN`。

## 已知限制

- 异构形态每步一次网络往返，延迟直接累加到训练时间，两端应放在同一局域网内。
- 异构形态当前为明文传输（h2c，无 TLS），只适合受信网络。
- 一个仿真服务同时只服务一个学习端。
- 异构重叠不支持 FlashSAC。
- SAC 和 FlashSAC 不能从检查点续训（经验回放缓冲区不落盘），中断后只能从头训练。
- SAC 平地的 reward 在不同随机种子之间波动较大，本文各表均为单个种子。
- 粗糙地形 SAC 训练不稳定：四次运行中一次出现 NaN，其余三次中途 reward 大幅下跌后恢复。同一随机种子的两次运行轨迹不同，结果不能逐次复现。长时间训练应保留中间检查点。
- 昇腾 NPU 学习 + NVIDIA 仿真的跨机组合在 v3.0.0 上只做了功能验证，速度数字沿用 v3.0.0-EA 基线上内网直连测得的结果。这些数字是在 NPU 开降精度矩阵乘法（`--npu_hf32 1`，默认值）的条件下测得的。
- 已验证任务仅为 G1 速度跟踪（平地与粗糙地形）。

## 快速开始

纯 NPU，平地 G1，PPO：

```bash
# 1. 起仿真: 96 个 CPU 仿真进程并绑核, 就绪后输出所有进程的地址
export ENV_TOKEN=<令牌>
T=$(SHARD_CPUS=8-31,40-127 TASK=Isaac-Velocity-Flat-G1 \
    bash remote_env/serve_shards.sh 96 4096 19000)

# 2. 训练: 在 NPU 上训练(换成 SAC: --agent rsl_rl_sac_cfg_entry_point)
ASCEND_RT_VISIBLE_DEVICES=0 taskset -c 0-7,128-135 \
python remote_env/train_remote.py --task Isaac-Velocity-Flat-G1 --target $T \
  --device npu:0 --agent rsl_rl_cfg_entry_point --iters 1500

# 3. 取检查点: logs/rsl_rl/<实验名>/<时间戳>_remote/model_<迭代>.pt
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
