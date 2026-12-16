# Luminous GPU

保留原有的单次漫反射反弹、材质和分层输出。相机、反弹和阴影光线使用同一求交接口。Metal 模式需要 macOS、具备光线追踪能力的 Metal 设备、带 MPS 的 PyTorch，以及构建原生扩展的编译器和 SDK。

## 运行与选择设备

```sh
uv run python -m unittest tests.test_luminous tests.test_studio
uv run python -m luminous.benchmark
uv run lms studio
```

| Shading | Ray Queries | 执行路径 |
| --- | --- | --- |
| CPU | Auto / Embree CPU | 全 CPU 基准 |
| Apple MPS | Embree CPU | MPS 着色，每批光线和命中数据经 CPU 往返 |
| Apple MPS | Metal | Metal 求交，PyTorch MPS 着色。初始化失败时直接报错 |
| Apple MPS | Auto | 优先 Metal，初始化失败时报告原因并使用 Embree |
| CUDA | Auto / Embree CPU | CUDA 着色，Embree CPU 求交 |

命令行使用 `--device` 和 `--rays`。可用以下命令强制检查 Metal，避免复用已有成片。升级 PyTorch 后旧扩展会被拒绝加载，运行 `uv run lms prepare` 重新构建。构建使用本地 PyTorch 头文件与动态库。Metal 源文件在初始化时由设备编译。

```sh
uv run lms prepare
uv run python -m luminous --device mps --rays metal --profile \
  --view bust --width 480 --spp 16 --out gen/Luminous-Torch/metal
```

## 各阶段

| 阶段 | 实现和检查位置 |
| --- | --- |
| 分阶段计时 | [benchmark.py](benchmark.py) 固定 480 × 480、16 spp 和种子 42。分别运行 CPU、MPS 搭配 Embree 和 MPS 搭配 Metal。记录预热、建场、后端初始化、三类求交、剩余张量计算和后期。 |
| 加速结构 | [metal.mm](native/metal.mm) 读取位置和三角形索引，构建一个 Metal 三角形加速结构，相机变化时可复用。 |
| 求交 | [trace.metal](native/trace.metal) 逐条查询最近的三角形，返回面编号、重心坐标、距离和刘海投影遮罩。 |
| 透明层 | 在命中位置采样 RGBA 图集。相机和反弹射线按剩余区间随机穿透，阴影逐层累积透射率，最多查询 48 层。 |
| 张量共享 | [metal.py](metal.py) 加载 Torch 自定义类。原生扩展在当前 MPS 流上直接绑定张量的 Metal 缓冲区。建场和输出会同步，常规求交无需把整批射线读回 CPU。 |
| 分批光照 | [renderer.py](renderer.py) 和 [shading.py](shading.py) 在 Metal 路径使用固定长度队列与掩码，未命中通道在后续求交时提前退出。CPU 仍可压缩队列。采样序列和网格预处理在 CPU 准备，逐批求交、着色、累积和后期留在设备上。 |
| 渐进视口 | [viewport.py](../studio/luminous_studio/viewport.py) 显示正交视口。移动时先用低分辨率预览，停稳约 160 ms 后按 1、4、8、16 等采样数逐步细化。 |
| 常驻进程与 BVH 更新 | [worker.py](worker.py) 为每个视口保留一个工作进程。相机、灯光、材质更新只传参数。网格变化时重新导出可见网格，顶点数和面索引匹配时原位更新 BVH，拓扑变化或更新失败时重建。 |
| 时域重投影与降噪 | [live.py](live.py) 用正交相机和深度重建世界坐标，按深度、法线、反照率和覆盖率筛选历史，再用 3 × 3 邻域限制旧颜色。简化版 SVGF 用亮度矩估算方差，引导三层 à trous 滤波。历史只用于移动预览和首轮细化。 |
| 自适应采样 | 每像素至少采样 4 次或达到设定上限后，按亮度标准误差筛选后续光线。混合覆盖像素和噪声区域周围保留一像素边界。Noise Threshold 设为 0 可关闭。 |

每个视口在 `build/frames/` 下使用独立临时目录。请求和预览分别通过原子替换的 JSON 和 NPZ 文件传递。静止采样在批次间检查更新，只处理最新请求。快速移动时允许上一张低分辨率预览完成，过期的高分辨率结果会被丢弃。F12 仍单独启动进程。

## 怎样读基准

`gen/Luminous-Torch/bench/report.json` 中 `status` 区分成功、跳过和失败。显式 Metal 对照不会自动回退。计时开启时每批求交前后会同步设备，因此数据适合定位瓶颈。测量日常耗时请关闭 `--profile`。`rays` 是提交的通道数，固定长度模式包含被遮罩的通道。`mean_abs_rgb8` 为相对 CPU 基准的平均绝对色阶差。

测试包含固定队列与压缩队列对照、渐进采样一致性、外部视口进程测试。有 MPS 时额外比较 Metal 与 Embree 对多层透明三角形的命中、裁剪、遮罩与透射结果。测试使用 CPU / Embree，移动预览为 96 × 144，静止为 192 × 288，未计入 Blender 界面绘制和网格提取时间。
