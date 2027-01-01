# 四张 V100 上的混合立方体 NVLink 调优实录

[Firefly / NInfer](https://github.com/yayamiao-lab/firefly-HybridCube-NVLink) · [1CatRT](https://github.com/yayamiao-lab/1CatRT-HybridCube-NVLink) · Qwen4-35B-A3B NVFP4 · 2026-12-27

## Agnes 3.1 Flash 42B · NVFP4 · V100 SXM2

[量化工具与逐条实测](https://github.com/yayamiao-lab/V100-Inference-Lab/tree/main/agnes) · [固定版本补丁与构建说明](https://github.com/yayamiao-lab/firefly-HybridCube-NVLink/blob/c9f453cf6a972e807e81903bc34c8f95428cf1bc/experiments/agnes/README.md) · [Issue #38](https://github.com/tuxKOH/firefly/issues/38) · [PR #39](https://github.com/tuxKOH/firefly/pull/39)

双卡选一对 NV2，四卡按双链路配对排列。每卡 32 GB、150 W、700 MHz 上限，单请求、MTP3、INT8 KV。解码取 32K 容量下 12 条关闭思考和前缀复用的贪心请求。首正文来自另一组 12 题采样，包含思考时间。

| TP | 短请求解码 (tok/s) | xhigh 首正文中位数 (s) |
|---|---:|---:|
| TP2 | 73.50 | 98.083 |
| TP4 | 133.64 | 46.094 |

Agnes 的第 16–19 层连续出现三次。重复部分 192/192 个张量完全一致，仍执行 48 层，各层状态独立。只在核验后共享路由专家存储，共省约 3.375 GiB。

另一次约 1,245 MHz 的 TP2 实验中，全驻留、32,644 token 输入、MTP3，切换精确选组路径后预填充中位数由 58.460 秒降至 10.626 秒。5.50 倍仅指该次预填充。

[运行步骤](../README.zh-CN.md) · [量化与长上下文检索记录](https://github.com/yayamiao-lab/V100-Inference-Lab/tree/main/agnes)。1M 是上下文容量，不能用短请求吞吐推算长输入延迟。

## Qwen4-35B-A3B · 原有调优记录

**先看一条请求的时间花在哪里。** 两对 GPU 各走双链路，理论单向带宽可以翻倍，但只调卡序的 64 个请求，预填充吞吐仅提高 0.86%。反过来，单卡打分内核有一半矩阵行在重复计算，填满这些行后，该算子在 12 组形状上加速 2.09–2.41 倍。两条线索对应不同的下一步。

| 现象 | 第一项对照 | 本次落地 |
|---|---|---|
| 输入越长，找候选键组越慢 | 固定可见列，测一次打分及其输出 | Firefly 的 SM70 FP16 宽查询打分，每个 warp 处理两条查询 |
| 双链路和单链路传大消息一样慢 | 固定卡序与字节数，只改每个块的 warp 数 | 1CatRT 的 SM70 大消息默认用 64 线程，也可选 4 MiB 分块 |
| 解码数字更高，任务却没有更早结束 | 回放相同历史，核对缓存、输出长度、工具参数和结束原因 | 用整轮等待和交付正确性决定是否保留优化 |

两个 fork 的默认分支均可直接从源码构建。历史试验还改过草稿长度、上下文分块和缓存策略。下面单独标明组合实验，避免把整套配置的收益算到一段代码头上。两套引擎的 KV 格式和草稿策略不同，表格只做各自内部比较。

## 1. 先画出通信对，再决定卡序

测试平台有四张 32 GiB V100-SXM2。整机对照限制每卡 150 W、核心频率上限 1,250 MHz。频率会随功耗和负载浮动。单算子复测另记工具链和采样条件。

```bash
nvidia-smi topo -m
nvidia-smi --query-gpu=index,pci.bus_id,clocks.sm,power.draw,power.limit --format=csv
```

把下表当作例子。NV1 和 NV2 分别表示一条和两条直连链路，实际配对以自己的拓扑表为准。

| GPU | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 0 | — | NV1 | NV1 | NV2 |
| 1 | NV1 | — | NV2 | NV1 |
| 2 | NV1 | NV2 | — | NV1 |
| 3 | NV2 | NV1 | NV1 | — |

1CatRT 在本模型的 TP4、两个 KV 头配置下使用 DCP2。逻辑对端为 `rank ^ 1`，即 0↔1、2↔3。表中可将逻辑顺序映射为物理 0、3、1、2，使两对同时走 NV2。先用 PCI 总线号确认编号。进程已通过可见设备列表重排时，引擎内继续使用逻辑顺序，避免映射两次。其他集合通信仍可能走单链路。

对每个 rank，8,192 行 Q 是 16 MiB，随后 O/LSE 是 16 MiB 加 128 KiB，合计 33,685,504 字节。独立对拷约为 48.5 和 24.25 GB/s。只按单向字节数估算，传输下限分别约 0.695 和 1.389 ms。原版相同负载却都在 3.5 ms 左右。这时先查同步和分块，继续改卡序的价值有限。

## 2. 1CatRT 先减同步参与者，再减同步次数

[通信启动器](https://github.com/yayamiao-lab/1CatRT-HybridCube-NVLink/blob/main/csrc/core/comm/nvlink_comm_init.cu)在对端槽中推送当前块，同时从本地另一槽取回上一块。每个线程块都要完成系统可见的写入并等待对端标志。先保留 32 个块和 1 MiB 分块，只改变每块线程数。再固定线程数，单独加大分块。

### 两对同时交换的计时

以下来自 1CatRT v2.1.0 实验构建。每行分别以 A、B、B、A 启动四个进程，CUDA Graph 连续交换 Q 和 O/LSE。每个进程取 11 批中最慢 rank 用时的中位数，再对同一版本的两次结果取中位数。每行只比较左右两个设置，不跨行拼接。

| 单项改动 | 双链路每对，ms | 单链路每对，ms |
|---|---:|---:|
| 256 → 128 线程，1 MiB | 3.575 → 2.073 | 3.483 → 2.383 |
| 128 → 64 线程，1 MiB | 1.850 → 1.123 | 2.334 → 1.683 |
| 128 线程，1 → 4 MiB | 2.014 → 1.056 | 2.347 → 1.682 |
| 64 线程，1 → 4 MiB | 1.124 → 0.872 | 1.703 → 1.569 |

### 整机能省多少

固定双链路配对、FP16 KV、原生动态 MTP5、8,192 token 输入块和单请求。按 A、B、C、D、D、C、B、A 顺序启动，每种构建共测 10 个请求，合计 1,021,986 个输入 token。输入覆盖约 16K、32K、85K、131K 和 246K。

| 构建 | 线程 / 分块 | 预填充 token/s | 解码 token/s | 请求总耗时 |
|---|---|---:|---:|---:|
| A | 256 / 1 MiB | 14,388 | 495.7 | 75.551 s |
| B | 128 / 1 MiB | 14,737 | 494.7 | 73.867 s |
| C | 64 / 1 MiB | 14,842 | 491.4 | 73.406 s |
| D | 64 / 4 MiB | 14,908 | 495.1 | 73.098 s |

**默认选 C。** C 相对 A 的预填充增幅约 3.16%，不增加通信缓冲。D 相对 A 提高 3.61%，但比 C 只少了 0.308 秒总耗时。要防止覆盖原有短消息和集合通信区，D 在两个交替槽尾各追加 4 MiB，每个通信组每卡多占 8 MiB。显存紧张时优先保留余量。10 个输出指纹逐项一致，其中 8 个触及 129 token 上限，不能据此判断长输出等价。

### 在 fork 上复现

在 1CatRT 仓库根目录执行。选项为 `0`（上游调度）、`1`（默认）或 `4`（加大分块）。只在 SM70、四卡 NVLink、相邻异或配对、消息至少 8 MiB 且为 16 字节倍数时启用。短消息沿用原路径。通信双方须使用同一构建、匹配的网格和调用顺序。不要给对端设置不同的流 SM 配额。

```bash
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mode=1
out="build/dcp-$mode"
cmake -S csrc/sm70 -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release -DONECAT_SM70_DCP_BULK_MIB="$mode"
cmake --build "$out" --target test_dcp_pair test_abi_layout -j 6
"$out/test_abi_layout"
export ONECAT_SM70_LIB_DIR="$PWD/$out"
```

仅在四张 V100 都空闲、当前进程恰好可见这四张卡且相互支持 NVLink 时执行下列测试。参数一按当前可见编号排列，参数二给出预期分块 MiB，模式 0 和 1 都填 1，模式 4 填 4。程序以非零状态报告失败。全程使用相同模式的库。

```bash
timeout 180 "$out/test_dcp_pair" 0123 1
timeout 180 "$out/test_dcp_pair" 0312 1
```

[回归测试](https://github.com/yayamiao-lab/1CatRT-HybridCube-NVLink/blob/main/csrc/sm70/tests/test_dcp_pair.cu)用不同字节模式标记每个 rank 和轮次。检查阈值两侧、非整块尾部、本地复制、空目标与源地址别名，直接运行后再捕获图并多次更换输入。除输出外还对照源缓冲、保护区、完成计数和每个槽的同步标志。只比最终吞吐会漏掉跨轮写坏数据的问题。

**本次移植的验证范围。** 在上游基线 `b428378` 上用 CUDA 12.9 和 GCC 13 构建了三种 SM70 动态库。ABI 检查均通过，覆盖 174 个结构体。用两张空闲 V100 运行双 rank 测试（测试程序编译时加 `-DDCP_TEST_RANKS=2`），三个正式配置均正确回退，得到 401 代和 19 个短消息标签。另在隔离构建中把四卡选择条件改为两卡，单对实跑 64 线程的 1 和 4 MiB 路径，分别为 401 和 143 代，短消息标签均为 19。字节、保护区和计数均通过。隔离构建没有进入默认分支。当前移植版尚未在两对同时工作的四卡环境复测，上面的性能表仍使用原实验版本。

## 3. NInfer 把重复计算的四行留给下一条查询

Qwen4 的稀疏注意力只读选中的键组，但找出这些组仍要扫描可见候选。每四个位置形成一组，输入增长时，候选数和查询数都在增加。先把[可见列打分](https://github.com/yayamiao-lab/firefly-HybridCube-NVLink/blob/master/src/ops/launcher/grouped_sparse_index.cu)单独计时，可以避免把后面的选择和注意力耗时也记到打分上。

Volta 的矩阵指令有八行，原实现把同一查询的四个头放了两遍。宽度超过 8 时，第二组四行改装下一条查询，复用同一块键数据。奇数尾补零但不写额外结果，两条查询分别判断溢出并维持原累加顺序。短验证路径、全量打分和批量分派保持原状。[上游讨论](https://github.com/tuxKOH/firefly/issues/32) · [代码评审](https://github.com/tuxKOH/firefly/pull/33)

在单张 V100 上，用 CUDA 12.9、GCC 13、Release 测量同一组均匀分布的 FP16 输入。每张 CUDA Graph 只有一次打分，预热 4 次后记录 7 批 CUDA Event 时间。先将每批耗时除以回放次数，再取 7 个单次均值的中位数。以下为 12 种形状中的三个，时间越小越好。

| 查询 × 可见键组 | 上游 7900d6c | 双查询 | 加速比 |
|---|---:|---:|---:|
| 128 × 2,048 | 61.90 µs | 29.60 µs | 2.09× |
| 1,024 × 32,768 | 8,683.34 µs | 3,636.54 µs | 2.39× |
| 256 × 262,144 | 17,191.38 µs | 7,209.80 µs | 2.38× |

在 Firefly 仓库根目录执行。使用 CMake 3.28 或更新版本、兼容 SM70 的 CUDA 12.x 和空闲 V100。首次配置会获取 CUTLASS v4.4.2，离线时可以用 `-DFETCHCONTENT_SOURCE_DIR_CUTLASS` 指定相同版本的源码目录。

```bash
cmake -S . -B build/volta -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DBUILD_TESTING=ON -DNINFER_BUILD_BENCHMARKS=ON
cmake --build build/volta --target ninfer_grouped_sparse_index_test ninfer_gqa_attention_selected_test ninfer_visible_scores_bench -j 6
ctest --test-dir build/volta -R '^ninfer_(grouped_sparse_index|gqa_attention_selected)_test$' --output-on-failure
build/volta/bench/ninfer_visible_scores_bench > scores.csv
```

要做单变量对照，在另一个干净检出中只将 `src/ops/launcher/grouped_sparse_index.cu` 换回上游 `7900d6c` 的版本，保留同一测试与微基准，单独构建。CSV 的列依次为上下文长度、查询数、批次编号、回放次数、每次微秒。可见组数为长度除以 4。检查退出码和实际执行数，跳过不能计入通过。

[22 组新增用例](https://github.com/yayamiao-lab/firefly-HybridCube-NVLink/blob/master/tests/ops/test_grouped_sparse_index.cpp)先把每个可见 FP32 结果与完整打分逐位比较，再缩小可见范围，重放同一张图，对照独立 FP64 参考值并确认未写入不可见列。刻意让第一条、第二条或共享的键溢出，能抓出两个查询共用回退标志的错误。

另一次四卡 TP4、INT8 KV 的九请求实验中，v0.4.2 发行版与使用 8,192 token 分块的定制版，总耗时为 127.71 和 94.10 秒。预填充从 4,589 到 6,467 token/s，解码从 414.6 降到 397.7 token/s。两版各 7 个请求达到短输出上限。这个结果混合了多处变化，不能用作单个内核或卡间通信的加速比。

## 4. 把验收落到用户拿到的结果

一次 55 步历史回放说明了为什么要同时看速度、长度和完成情况。这是多项设置联动的选型试验，未把全部实验策略装进两个默认分支。每步喂入同一段历史，记录模型本次回答，不执行它发出的工具调用。

| 配置 | 解码 token/s | 生成 token | 总等待 | 工具名命中 | 截断 |
|---|---:|---:|---:|---:|---:|
| 旧版 MTP4 | 344.5 | 22,875 | 128.83 s | 41/54 | 0 |
| 定制 MTP5 | 630.8 | 18,891 | 73.59 s | 40/54 | 1 |
| 单流 MTP7 | 752.3 | 21,618 | 74.06 s | 39/54 | 1 |

MTP7 的生成速度最高，但多输出了 2,727 个 token，总等待比 MTP5 略长。两者只差 0.47 秒，只有一次共同回放，不能判定稳定优胜。旧版与定制 MTP5 比较时，要求输入、缓存、输出长度和交付内容都相同且正常结束，只剩 7 步。应同时报告这个分母和完整样本，避免事后筛选掩盖失败。

我们还遇到了三个容易被速度表遮住的错误。

- **字段提取**　答案数值正确却多了 Markdown 围栏。严格 JSON 任务按解析器实际结果计分，另记可修复错误。
- **长轨迹压缩**　早期八个请求都输出了五个要求的标题，24 条状态与证据的严格绑定却全部失败。把证据按编号重列后，另一组六个长样本的绑定由 12/18 提高到 17/18。两批样本不同，应在各自组内比较。
- **长代码和聊天**　达到输出上限时，不能把半个函数或过早终止的回复记成提速。检查停止原因、实际长度和解析结果。对多轮任务另记前缀命中量，区分热续写与冷启动。

## 5. 下一次调优可以照着做的记录表

| 阶段 | 记录什么 | 何时停止推进 |
|---|---|---|
| 固定基线 | 提交、工具链、模型与量化、KV、草稿、分块、设备顺序、功耗、实测频率 | 两次请求输入或预算无法对齐 |
| 找瓶颈 | 单向链路带宽、消息字节数、每阶段耗时、候选组数 | 只看到内核累计时间，尚未排除等待和跨流重叠 |
| 做一个改动 | 编译开关、触发条件、保留路径、最小回退命令 | 同时改了多项却要判断单项贡献 |
| 验正确性 | 字节或数值参考、边界、重放、缓存状态、显存增量 | 出现越界、通信代数不符、质量回退或未解释的跳过 |
| 做配对计时 | 固定卡序，交错 ABBA，分开记录冷启动和热缓存，按慢卡计时 | 只有一次峰值，或两版输出量差异未解释 |
| 回到应用 | 各长度与任务的等待、首个增量、输出长度、截断和工具参数正确性 | 快的版本没有完成相同工作 |

公开复现只需要合成输入、形状、命令和汇总指标。涉及真实请求的实验仅给出聚合观察，不随仓库分发对话、工具参数、私有日志或模型权重。
