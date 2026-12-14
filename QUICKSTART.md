# IsaacLab（火山引擎版）快速上手 · v2

本文说明如何进入训练容器、v2 提供哪些功能，以及常用操作对应的命令。各功能的原理与实测数据见 `RELEASE_NOTE_v2.md`。

## 一、版本与功能

| | |
|---|---|
| 上游基线 | Isaac Lab v3.0.0 |
| Isaac Sim | 6.2 |
| 分支 | `release-v2` |
| 物理后端 | 由任务决定：G1 默认 Newton（MuJoCo-Warp 求解器），SO-ARM101 为 PhysX |

| 功能 | 说明 |
|---|---|
| 上游内置任务与 PPO 训练 | 上游 Isaac Lab 3.0 原样提供 |
| SAC、FlashSAC 训练 | G1 平地、粗糙地形 |
| SO-ARM101 机械臂任务 | reach、lift、抓放，仅 PhysX |
| 浏览器实时查看训练画面 | `--viz viser` |
| 评估视频与可部署模型导出 | `policy.onnx` / `policy.pt` |
| 纯昇腾 NPU 训练 | 一台昇腾服务器完成仿真与学习 |
| 异构训练 | 昇腾 NPU 或另一张显卡做策略学习，NVIDIA 显卡做仿真 |
| Newton CPU 仿真的图回放 | CPU 仿真每次迭代快约 15% |
| SuperMimic 训练 | 基于世界模型的训练方法，含两个预训练世界模型 |

## 二、进入容器

以下标 **[本机]** 的命令在自己的电脑上执行，其余在容器内执行。`<pod名>` 以实际部署为准。

**[本机]**

```bash
kubectl exec -it <pod名> -- bash
```

进入后切换到源码目录并激活虚拟环境：

```bash
cd /workspace/isaaclab && source /opt/isaaclab-venv/bin/activate
```

镜像的默认入口会启动 Isaac Sim 无界面服务，部署时应将容器的启动命令改为常驻（例如 `sleep infinity`），再通过 `kubectl exec` 进入。

### 检查显卡是否空闲

```bash
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
```

显存占用不接近 0，说明卡上仍有训练在运行。终止训练时应按进程组终止，仅终止外层脚本时，占用显存的子进程可能仍在运行：

```bash
ps -eo pid,pgid,args | grep -E "train\.py|train_remote\.py|rsl_rl" | grep -v grep
```

```bash
kill -TERM -<上一步的 PGID>
```

再次用 `nvidia-smi` 确认显存已释放；仍未释放时改用 `kill -KILL -<PGID>`。

### 后台运行

训练耗时较长，应以后台方式启动并写入日志，否则断开连接后训练会随之终止。本文的训练命令均可按如下方式包装：

```bash
mkdir -p logs && setsid nohup <训练命令> > logs/<名称>.log 2>&1 < /dev/null &
```

容器以普通用户运行，`/workspace` 本身不可写，日志请放在 `/workspace/isaaclab` 下（如上面的 `logs/`）。

## 三、命令行

v2 使用上游 Isaac Lab 3.0 的命令行：

| 项目 | 写法 |
|---|---|
| 训练入口 | `python scripts/reinforcement_learning/train.py --rl_library rsl_rl` |
| 回放入口 | `python scripts/reinforcement_learning/play.py --rl_library rsl_rl` |
| 任务名 | 如 `Isaac-Velocity-Rough-G1`；查看全部任务：`python scripts/environments/list_envs.py` |
| 界面 | 默认无界面，不接受 `--headless`；需要在浏览器中查看时加 `--viz viser` |
| 物理后端 | 由任务配置决定，可在命令末尾用 `physics=<后端>` 指定，如 `physics=newton_mjwarp`、`physics=isaacsim_physx` |
| checkpoint | `--checkpoint` 指定文件路径；写 `latest` 时加载该实验最近一次训练目录中最新的模型 |
| 算法切换 | `--agent rsl_rl_sac_cfg_entry_point`（SAC）、`--agent rsl_rl_flashsac_cfg_entry_point`（FlashSAC），不加为 PPO |
| 参数覆盖 | 命令末尾追加 `env.xxx=值`、`agent.xxx=值` |
| 训练目录 | `logs/rsl_rl/<实验名>/<启动时刻>/` |

其他常用参数：`--num_envs`、`--max_iterations`、`--seed`、`--run_name`、`--video`、`--video_length`。

## 四、常用命令

除另有说明外，以下命令均在已激活虚拟环境的 `/workspace/isaaclab` 目录下执行。

### 单卡训练

G1 平地，PPO：

```bash
python scripts/reinforcement_learning/train.py --rl_library rsl_rl --task Isaac-Velocity-Flat-G1 --num_envs 4096 --max_iterations 1500 --seed 42
```

G1 粗糙地形，SAC：

```bash
python scripts/reinforcement_learning/train.py --rl_library rsl_rl --task Isaac-Velocity-Rough-G1 --agent rsl_rl_sac_cfg_entry_point --num_envs 8192 --max_iterations 800
```

FlashSAC 将 `--agent` 换为 `rsl_rl_flashsac_cfg_entry_point`。

覆盖奖励权重与算法超参：

```bash
python scripts/reinforcement_learning/train.py --rl_library rsl_rl --task Isaac-Velocity-Flat-G1 env.rewards.track_lin_vel_xy_exp.weight=2.0 agent.algorithm.gamma=0.99
```

可覆盖的参数名取自训练目录下 `params/env.yaml` 与 `params/agent.yaml` 的层级路径。

### 查看进度

```bash
grep -aE "Learning iteration|Mean reward|Time elapsed" logs/<名称>.log | tail -6
```

### 在浏览器中查看训练画面

训练或回放命令加 `--viz viser`，容器内会在 8080 端口启动网页查看器：

```bash
python scripts/reinforcement_learning/train.py --rl_library rsl_rl --task Isaac-Velocity-Flat-G1 --num_envs 64 --max_iterations 300 --viz viser
```

**[本机]** 将端口转发到本机，再用浏览器打开 `http://localhost:8080`：

```bash
kubectl port-forward pod/<pod名> 8080:8080
```

- **工作方式**：容器只发送机器人模型和每一帧的位姿，由浏览器绘制，不需要显卡的视频编码器。
- **操作**：浏览器中可自由旋转、缩放视角，可暂停仿真、重置回合；速度跟踪任务会显示指令速度与实际速度的箭头。
- **访问控制**：查看器本身没有访问控制，靠端口转发限制访问。

查看时训练会变慢：G1 平地 64 个环境，浏览器连接期间每次迭代约 0.83 秒，未连接时约 0.36 秒，关闭页面后即恢复。

### 回放、录制视频与导出模型

回放并导出模型：

```bash
python scripts/reinforcement_learning/play.py --rl_library rsl_rl --task Isaac-Velocity-Flat-G1 --num_envs 32 --checkpoint <训练目录>/model_1499.pt
```

要同时录制视频，入口必须换成 `./isaaclab.sh -p`，不能用 `python`：

```bash
./isaaclab.sh -p scripts/reinforcement_learning/play.py --rl_library rsl_rl --task Isaac-Velocity-Flat-G1 --num_envs 32 --video --video_length 400 --checkpoint <训练目录>/model_1499.pt
```

`--agent` 须与训练时一致。导出的 `policy.onnx` 与 `policy.pt` 位于 checkpoint 同级的 `exported/` 目录，视频位于训练目录的 `videos/play/` 下。

带 `--video` 时录完一段视频即自动退出；不带 `--video` 时回放会一直运行，需手动终止。

录制为什么要换入口：`--video` 需要启动 Kit 来渲染画面，而激活虚拟环境后直接用 `python` 运行时 Isaac Sim 不在 `PYTHONPATH` 上，会报 `Isaac Sim is not installed or not found on PYTHONPATH` 后退出；`./isaaclab.sh` 会先加载 Isaac Sim 的环境变量再执行。G1 的训练与不带 `--video` 的回放不受影响，它们走 Newton/MJWarp，用不到 Kit；SO-ARM101 使用 PhysX，训练和回放都要用 `./isaaclab.sh -p`。该脚本启动时会提示自己将在 Isaac Lab 3.1 移除，不影响本版本使用。

### 纯昇腾 NPU 训练

在昇腾服务器上执行。第一步在本机起多个 CPU 仿真进程，第二步在 NPU 上训练：

```bash
export ENV_TOKEN=<令牌>
T=$(SHARD_CPUS=8-31,40-127 TASK=Isaac-Velocity-Flat-G1 bash remote_env/serve_shards.sh 96 4096 19000)
```

```bash
ASCEND_RT_VISIBLE_DEVICES=0 taskset -c 0-7,128-135 python remote_env/train_remote.py --task Isaac-Velocity-Flat-G1 --target $T --device npu:0 --agent rsl_rl_cfg_entry_point --iters 1500
```

- `serve_shards.sh` 的三个参数依次为仿真进程数、总环境数、起始端口；就绪后输出全部进程的地址，作为 `--target` 传给学习端。
- `SHARD_CPUS` 与 `taskset` 的核号需按实际机器的 CPU 拓扑调整，使仿真进程与学习进程不共用物理核。
- CPU 仿真默认开启图回放（把一个控制步的计算录成图再回放），无需额外参数。
- 昇腾服务器上的仿真进程和学习端都要装通信库：`pip install remote_env/wheels/heteropulse-*.whl`（镜像内已预装）。

### 异构训练

NVIDIA 显卡一侧起常驻仿真服务。可用环境变量调整：`TASK`（任务，默认 `Isaac-Velocity-Flat-G1`）、`NUM_ENVS`（环境数，默认 4096）、`ENV_PORT`（端口，默认 18990）：

```bash
export ENV_TOKEN=<令牌>
CUDA_VISIBLE_DEVICES=0 bash remote_env/serve_persist.sh
```

昇腾一侧连接该服务训练，两侧使用同一个令牌：

```bash
export ENV_TOKEN=<令牌>
ASCEND_RT_VISIBLE_DEVICES=0 python remote_env/train_remote.py --task Isaac-Velocity-Flat-G1 --target <仿真端地址>:18990 --device npu:0 --agent rsl_rl_sac_cfg_entry_point --mode overlap --iters 600
```

`train_remote.py` 的主要参数：

| 参数 | 说明 |
|---|---|
| `--agent` | `rsl_rl_cfg_entry_point`（PPO）、`rsl_rl_sac_cfg_entry_point`（SAC）、`rsl_rl_flashsac_cfg_entry_point`（FlashSAC） |
| `--device` | 学习端设备，如 `npu:0`、`cuda:0` |
| `--mode` | `serial`（默认，采集与更新交替）或 `overlap`（异构重叠，采集与更新同时进行；不支持 FlashSAC） |
| `--npu_hf32` | NPU 降精度矩阵乘法，默认开启 |
| `--resume` | 从 checkpoint 续训，仅 PPO |
| `--streams` | 每个仿真服务额外的并行 TCP 连接数，大帧分片并行传输；默认 0，只用一条连接 |

两端通过 HeteroPulse 以明文 TCP 传输，令牌只能挡住不知道令牌的客户端，两侧应位于同一受信内网。学习端在镜像之外（如昇腾主机）时先执行 `pip install remote_env/wheels/heteropulse-*.whl`。不起训练也能检查连通性和每步往返时延：

```bash
ENV_TOKEN=<令牌> python remote_env/ping.py --target <仿真端地址>:18990 --steps 200
```

### SO-ARM101 机械臂

reach、lift、抓放三个任务已注册在 `isaaclab_tasks` 中，与其他任务使用同一个训练脚本。这三个任务使用 PhysX，需要 Isaac Sim，训练和回放的入口都是 `./isaaclab.sh -p`，用 `python` 会报 `Isaac Sim is not installed or not found on PYTHONPATH` 后退出：

```bash
./isaaclab.sh -p scripts/reinforcement_learning/train.py --rl_library rsl_rl --task Isaac-SO-ARM101-PnP-Bin-v0 --num_envs 4096 --max_iterations 1500
```

| 任务 | 任务名 | 默认迭代次数 |
|---|---|---|
| 末端到达指定位置 | `Isaac-SO-ARM101-Reach-v0` | 1000 |
| 抓起方块并举到目标位置 | `Isaac-SO-ARM101-Lift-Cube-v0` | 1500 |
| 抓起方块放进料箱 | `Isaac-SO-ARM101-PnP-Bin-v0` | 1500 |

回放时任务名换成对应的 `-Play-v0` 版本：

```bash
./isaaclab.sh -p scripts/reinforcement_learning/play.py --rl_library rsl_rl --task Isaac-SO-ARM101-PnP-Bin-Play-v0 --num_envs 32 --video --video_length 400 --checkpoint logs/rsl_rl/lift/<训练目录名>/model_1499.pt
```

- **训练目录**：reach 在 `logs/rsl_rl/reach/`；lift 与抓放共用同一套训练配置，都在 `logs/rsl_rl/lift/`。
- **物理后端**：三个任务按 PhysX 调参，只支持 PhysX，不要加 `physics=newton_mjwarp`。
- **详细说明**：见 `source/isaaclab_tasks/isaaclab_tasks/contrib/so_arm101/README.md`。

### SuperMimic 训练

训练 Isaac Lab 自带的 G1 平地任务，可选从预训练世界模型开始：

```bash
curl -sSL -o ~/wm_g1_stock.pt 'https://isaaclab-ckpt-test.tos-cn-beijing.volces.com/supermimic/wm_g1_stock.pt'
python scripts/supermimic_flat/stock_g1/train_stock.py --out runs/walk --max_updates 2500 --wm_init ~/wm_g1_stock.pt
```

不加 `--wm_init` 时世界模型从头训练。预训练世界模型文件的说明见 `RELEASE_NOTE_v2.md` 的“预训练世界模型”一节。评测 SuperMimic 或 PPO 的 checkpoint：

```bash
python scripts/supermimic_flat/stock_g1/eval_stock.py --kind sm --run runs/walk
```

```bash
python scripts/supermimic_flat/stock_g1/eval_stock.py --kind ppo --run logs/rsl_rl/g1_flat/<训练目录名>
```

29 关节 G1 的行走任务与动作跟踪所需的机器人模型随镜像提供，无需准备；它们同样可以从预训练世界模型开始：

```bash
curl -sSL -o ~/wm_g1_flat.pt 'https://isaaclab-ckpt-test.tos-cn-beijing.volces.com/supermimic/wm_g1_flat.pt'
python scripts/supermimic_flat/train_flat.py --physics newton --out runs/flat --wm_init ~/wm_g1_flat.pt
python scripts/supermimic_flat/eval_flat.py --physics newton --run runs/flat
```

### SuperMimic 动作跟踪

跟踪任务训练**你提供的动作数据**，镜像不含任何动作数据。每段动作一个 CSV，放在容器内 `~/smport/motions_csv/`。格式：每行一帧、30 fps、36 列——根位置 xyz [m]、根四元数 xyzw、29 个关节角 [rad]，列顺序见 `scripts/supermimic_flat/README.md`。训练启动时自动校验：不合规的文件会逐条列出原因并退出，`--skip_motion_check` 跳过校验。

把数据放进容器：在 TOS 控制台把 CSV 上传到你的桶，对每个对象「获取链接」生成预签名 URL，再在容器内逐段拉取：

```bash
mkdir -p ~/smport/motions_csv
curl -sSL -o ~/smport/motions_csv/<动作名>.csv '<预签名URL>'
```

完整流程示例（示例动作是程序生成的占位动作——站立摆臂，仅用于验证流程能走通；训练效果请换成真实动作数据）：

```bash
mkdir -p ~/smport/motions_csv
curl -sSL -o ~/smport/motions_csv/example_motion.csv 'https://isaaclab-ckpt-test.tos-cn-beijing.volces.com/supermimic/example_motion.csv'
python scripts/supermimic_official/train.py --physics newton --out runs/track --motions example_motion --max_updates 2000
python scripts/supermimic_official/evaluate.py --physics newton --run runs/track
```

## 五、取回训练产物

**单个文件**（`exported/policy.onnx`、某一个 `model_<迭代>.pt`）用 `kubectl cp`，拷完两端各算一次 md5 对一下：

```bash
# [本机]
kubectl cp <pod名>:/workspace/isaaclab/logs/rsl_rl/<实验名>/<训练目录名>/exported/policy.onnx ./policy.onnx
md5 -q ./policy.onnx          # Linux 用 md5sum
kubectl exec <pod名> -- md5sum /workspace/isaaclab/logs/rsl_rl/<实验名>/<训练目录名>/exported/policy.onnx
```

**整个训练目录不要用 `kubectl cp`。** 它走 Kubernetes API Server 的 exec 流，几百 MB 以上会在中途断开，留下一个大小只差零点几个百分点、看不出异常的残缺文件（实测：一个 736 MB 的归档拷到 735 MB 断开，md5 不符）。改为先在容器里打包，再从容器直接推到你自己的 TOS 桶：

```bash
# [容器] 1. 打包。不要用 czf：checkpoint 压不动，803 MB 只压到 736 MB，却要十分钟单核
cd /workspace/isaaclab/logs/rsl_rl/<实验名>
tar cf /tmp/run_archive.tar <训练目录名>

# [容器] 2. 记下校验值，下载完用它核对
md5sum /tmp/run_archive.tar

# [容器] 3. 上传。链接在你自己机器上签好再贴进来，容器内不需要 AK/SK
curl -T /tmp/run_archive.tar '<预签名 PUT 链接>'
```

签链接时按容器实际访问的域名签，即内网端点 `tos-cn-beijing.ivolces.com`——签名把主机名也算在内，用公网域名 `tos-cn-beijing.volces.com` 签的链接在容器里会被拒绝，反过来也一样。这两段传输（容器到桶、桶到本机）都不经过 API Server，没有上面那个尺寸限制。之后怎么从桶里取回由你决定（控制台、`tosutil`、SDK 均可），拿到本机再 `md5sum` 一次，与第 2 步的值一致即为完整。

镜像内只有 `curl` 与 `wget`，没有预装 TOS 客户端或 SDK。没有桶时的备选：容器内 `python -m http.server`（解释器在 `$VIRTUAL_ENV/bin/python`）配 `kubectl port-forward`，再用 `curl` 下载，同样核对 md5；速度与 `kubectl cp` 相同，好处是断流时 `curl` 会报错而不是留下坏文件。
