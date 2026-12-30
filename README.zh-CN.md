# FlockStep · 端侧多智能体决策框架

一份共享模型，每个智能体独立计时、独立记忆。训练用 PyTorch，部署用 C17 和 CPU。

[English](README.md) · [设计草案](DESIGN.zh-CN.md) · [C 接口](docs/runtime.md) · [模型格式](docs/models.md) · [实测与复现](docs/results.md)

[![四人巡检第一张地图的轨迹和覆盖率对比](docs/patrol.png)](docs/patrol.html)

下载仓库后直接打开 [docs/patrol.html](docs/patrol.html) 就能离线回放，不需要先安装依赖。
页面支持中英文、逐步查看、调整速度和切换全部 32 张地图。上图显示第一张地图。
在 32 张地图上，四人就近规则和学习策略的平均覆盖率分别为 66.38% 和 92.70%。

## 独立时钟

如果三个智能体分别每 25、50、100 ms 决策一次，宿主只提交当前到期的智能体。
到第 100 ms，运行库会在同一批里分别使用 25、50、100 ms 三个时间差。
没有到期的智能体保持原来的记忆。任意一行校验失败，整批时钟、记忆和输出都不提交。

## 一次决策内多轮比较

训练时可设置 [`--refinement-steps 2`](docs/refinement.md)。每个智能体先更新一次 128 维记忆，
再用同一层网络反复比较合法动作的 32 维隐向量。等待也参与比较。循环结束后丢弃这些临时向量，
时钟只前进一次。默认关闭，开启后 1 至 4 轮都只增加 8,320 字节权重。

在[四人按顺位选资源](docs/refinement.md#a-decision-that-needs-comparisons)的合成实验中，
同样的参数量下，四人全部选对的比例从一轮的 86.75% 提高到四轮的 99.27%。
规则已知时直接排序就能全对。[仓库调度与巡检的对照](docs/refinement.md#warehouse-and-patrol)
则没有显示多算几轮能稳定增加交付量或覆盖率。

**训练和部署请使用相同轮数。** [另五组顺位实验](docs/refinement.md#changing-the-number-of-rounds-after-training)
中，一轮模型直接跑四轮，团队全选对率从 83.70% 降到 13.65%。如果要在多种预算下共用权重，
可以在训练时随机抽取轮数，再分别评估每个部署版本。

## 什么时候用相对排序

如果动作取决于候选项之间的顺序，可以用 `python -m examples.train --relative-rank`
训练。它只改变打分方式，参数量与基础模型相同，每个智能体仍保留 512 字节记忆。
在[四人按距离和延迟分配资源](docs/architecture.md)的实验里，同样做输入归一化后，
四轮循环的团队全对率为 94.33%，相对排序为 99.39%。规则已知时，直接排序就能全对。

仓库搬运还要考虑绝对距离和等待代价。换成相对排序后，混合时钟下的抢单冲突率
从 7.07% 上升到 8.47%，所以两个自带示例都保留原来的打分方式。

CPU 推理会自动复用同一智能体的记忆投影。支持 AVX2 和 FMA 的机器可额外开启
`-DEM_AVX2=ON -DEM_FAST_TANH=ON`。近似激活会改变分数，分差很小时可能改变动作。
详见[配对测速和误差](docs/architecture.md#cpu-inference)。

## 排名、任务偏好和资源争用

下表来自三项独立的合成实验。两个自带模型及默认推理路径保持原样。

| 场景 | 可选功能 | 实测结果 |
| --- | --- | --- |
| 按顺位接单，超预算时等待 | [排序与价值判断](docs/decisions.md#when-to-wait) `--rank-value` | 四人全对率从四轮循环的 90.03% 提高到 95.10%，比四轮循环少 1,431 个参数 |
| 观察字段相同，任务偏好不同 | [共享主干和任务头](docs/decisions.md#task-specific-preferences) `task_policies` | 两种偏好的平均全对率从 98.56% 提高到 99.57%。第二个任务的 FP32 文件为 668 字节，INT8 为 416 字节 |
| 多人同时选择同一资源 | [按冲突重选](docs/decisions.md#contention-feedback) `em_resolve` | 普通巡检覆盖率从 80.52% 提高到 81.01%。四人同一起点时从 77.86% 提高到 92.32% |

等待判断仍有 0.495% 的决策超出预算。硬性限制应交给宿主的合法动作掩码。
争用重选只使用本轮已有分数，普通巡检通常重选一次就够了。
仓库启用同样的仲裁后，7,680 局合计少交付 159 单，因此保留原有分配规则。

## 直接运行

仓库附带两份用原创合成数据训练的权重。运行 C 示例只需要 CMake 3.20+ 和 C17 编译器。

```sh
git clone https://github.com/AiTian09/flockstep.git
cd flockstep
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
./build/edge_demo warehouse examples/models/warehouse.emrl
./build/edge_demo patrol examples/models/patrol.emrl
```

如果使用 Visual Studio 多配置生成器，最后两条命令的可执行文件路径改用
`.\build\Release\edge_demo.exe`。在同时支持 AVX2 和 FMA 的机器上，可在配置阶段加入
`-DEM_AVX2=ON`。优化构建要求运行机器也支持这两组指令。

两个 C 示例都用固定观测演示独立时钟。要查看真正随决策变化的环境，运行下方的闭环评估。

## 两个示例任务

| 环境 | 决策内容 | 宿主职责 |
| --- | --- | --- |
| 仓库调度 | 在动态订单中选一个，或等待队友接单 | 解决重复申请，推进运输和订单更新 |
| 区域巡检 | 根据周边覆盖、兴趣区域和可见同伴选择方向 | 处理地图边界，更新位置和覆盖率 |

每个任务使用自己的特征定义和模型，两者共用同一套 C 接口。运行库按候选属性评分，
屏蔽不可用选项，并始终保留等待动作。加入新任务时先定义特征顺序和单位，再实现
[环境适配器](examples/worlds.py)，训练并导出对应策略。

想从更小的例子开始，可以试试[充电站选择](docs/first-policy.md)。只用电量、距离和排队时间三个输入，
把模型的候选序号映射回宿主的站点编号 17 和 42，零表示等待。示例从合成样本训练到 C 推理全过程可本地运行。

## 训练与评估

在仓库根目录使用 Python 3.10 或更新版本。建议使用独立虚拟环境。

```sh
python -m pip install -e ".[train]"
python -m examples.evaluate
python -m examples.train
python -m examples.evaluate --models artifacts/models
python -m examples.replay
python -m examples.wait_study
python -m unittest discover -s tests -v
```

前一次评估使用仓库附带的权重，后一次使用本机训练的权重。训练脚本只用 CPU。
回放命令将新页面写到 `artifacts/patrol.html`。等待实验保持模型不变，比较强制接单、
允许等待以及最后一刻优先处理临期任务三种方案。
如需让 C 和 PyTorch 在同一个世界里逐步对照，按[验证说明](docs/results.md)构建动态库，
再指定 `--library` 和 `--check-reference`。

[网络对照实验](docs/comparison.md)使用同一批示范、相同的训练更新次数，比较 MLP、GRU、
固定时间输入的 CfC 和使用真实时间间隔的 CfC。五个训练种子、五种调度下，两版 CfC
在交付量和巡检覆盖率上的配对差值区间均包含零。这两个任务尚未显示时间输入的稳定收益。

## 当前边界

- 每个智能体的 128 维 FP32 隐藏状态占 512 字节。实际部署还需要模型、上下文和工作区。
- 示例采用模仿学习。协作评估覆盖 1 至 4 个智能体，20 和 50 人测试只衡量 CPU 性能。
- [INT8 推理](docs/precision.md)可选，默认使用 FP32。仓库模型压缩后为 105,128 字节，巡检模型为 104,680 字节。50 人同批时模型与上下文合计节省约 64% 内存，速度取决于 CPU 和编译选项。
- 现有结果来自合成任务。多模型协作、教师蒸馏仍是研究方向。

代码和附带的示例权重使用 [MIT 许可证](LICENSE)。
