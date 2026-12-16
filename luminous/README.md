# Luminous Torch · 一次漫反射反弹

从 PMX 原模直接生成的静态角色（绑定姿势）开始，固定相机、直接照明、阴影、环境遮蔽和辉光，只改变次级光线带回的颜色。先试[离线对比页](../gallery/Luminous-Torch.html)里的半身构图，切换「关闭反弹」和「还原 1×」，留意腕环靠近皮肤的地方。特写可以观察刘海与脸颊之间的染色。

## 运行

在项目根目录执行。实验环境为 Python 3.13、PyTorch 2.14.1、NumPy、Pillow、C++17 和 Embree 4，Metal 扩展另用 Objective-C++20 和 macOS 14 SDK 或更新版本。角色材质由 `uv run lms prepare-character yyb-10th` 从 PMX 与贴图生成，不需要 Blender 或物理求解。

```sh
uv run lms prepare                                  # 编译 trace.so 与 metal.so
uv run python -m luminous --view bust --width 480 --spp 16
for view in bust portrait full; do uv run python -m luminous --view $view --width 960 --spp 64 --linear; done
open gallery/Luminous-Torch.html
uv run python -m unittest tests.test_luminous tests.test_studio
```

每次运行都会重新渲染所选构图。切换设备、采样数或场景做对照时，用命令行指定独立的输出目录。

```sh
uv run python -m luminous --scene gen/Luminous-Studio/M12-Still.glb \
  --view portrait --width 720 --spp 32 --device cpu --threads 6 \
  --batch 131072 --seed 42 --linear --out gen/Luminous-Torch/test
```

`--device auto` 依次选择 CUDA、MPS、CPU。也可指定 `cuda`、`mps` 或 `cpu`。显式选择不可用的设备会报错。已在 macOS 的 CPU / Embree 与 MPS / Metal 上验证，CUDA 未验证。`--rays auto` 在 MPS 上优先使用 Metal，初始化失败时选择 Embree。用 `--rays metal` 强制 Metal，或 `--rays embree` 对照 CPU 求交。详见 [GPU](GPU.md)。调整 `--batch` 可以控制每批主射线数，减少显存占用。

## 与 Blender 共用的调参预设

在 Blender 的 **Luminous Studio → Presets** 中选择 Studio、Pearl 或 Neon。Studio 恢复初始值。通过 **Export JSON** 保存设置，在另一台机器用 **Import JSON** 或 `--config` 读取。修改后重新按 F12。各分组的用途见[插件说明](../studio/ADDON.md)。

```sh
uv run python -m luminous --preset Neon --export-config gen/Luminous-Torch/neon.json
uv run python -m luminous --config gen/Luminous-Torch/neon.json --view bust --width 480 --linear --out gen/Luminous-Torch/Neon
```

`--export-config` 只写配置。每次渲染也会保存实际使用的 `<view>-config.json`。显式 `--spp`、`--seed` 优先于预设。裸命令保持每像素 8 次采样，内置预设为 20 次。设备、分辨率、场景相机、模型和文件路径不随预设移动。Framing Zoom 和 Frame X/Y 基于各自的原始取景框计算。

配置使用[共享参数定义](config.py)。可以只填写要改动的值，缺省项采用 Studio 初始值。下面的配置缩窄第一层发丝高光、略微增强反弹光并降低辉光。

```json
{
  "version": 1,
  "settings": {
    "hair_width": 0.075,
    "bounce": 1.3,
    "bloom_power": 0.7
  }
}
```

## 跨机离线渲染

在源机运行 `uv run lms prepare-character yyb-10th`，它会打印生成的 GLB 路径。渲染端需要项目里的 `lms/`、`luminous/`、`pyproject.toml`、`uv.lock` 和这个 GLB，用 `--scene` 指定它。GLB 内含几何与贴图，因此渲染端无需 PMX、Blender 或动作文件。

目标机安装上述运行依赖，运行 `uv run lms prepare` 重新编译本机的求交库。macOS 默认加载 Blender 内的 `libembree4.dylib`，Linux 默认查找 `libembree4.so.4`，可用环境变量 `EMBREE_LIBRARY` 指定动态库路径。渲染过程中无需启动 Blender。如果想在另一台机器查看结果，保持 `gallery/` 与 `gen/` 的相对位置。当前提供本地 CLI、Python API 和 [Blender F12 插件](../studio/ADDON.md)，未实现网络服务。运行 `uv run lms studio` 会打开绑定姿势的角色。

## 实验边界

- [场景](scene.py) 把顶点、索引、贴图和材质属性转换为张量，按 UV 计算发丝切线。
- [求交](tracing.py) 把 Embree 4 注册为 CPU 算子 `luminous::trace`。相机与反弹射线按贴图透明度随机穿透，阴影射线累积透射率。替换后端时可实现 [RayQuery](shading.py) 接口。
- [着色](shading.py) 用 PyTorch 计算发丝各向异性高光、皮肤柔光、眼部高光、衣料反射、主光软阴影和轮廓光。每次采样沿余弦加权半球发射一条次级射线，对命中位置再做主光可见性测试，并取回漫反射与自发光。未命中时贡献为零。这是一套独立的风格化着色实验，尚未完整移植 C++ 材质，也未为几何求交实现自动微分。
- [采样与后期](renderer.py) 使用 Sobol 序列分批累积线性图层，以法线、深度、底色、自发光与覆盖率引导降噪。最后加辉光、压缩高光并编码为 sRGB。

## 生成物

在 `gen/Luminous-Torch/` 下，每个构图使用 `bust`、`portrait` 或 `full` 前缀。

| 文件后缀 | 内容 |
| --- | --- |
| `-beauty.png`、`-direct.png` | 一次反弹成片、关闭反弹的基准图。两者都含环境遮蔽和辉光 |
| `-bounce.png` | 单独的反弹光，在线性空间放大 4 倍后显示 |
| `-albedo.png`、`-normal.png`、`-depth.png`、`-ao.png` | 调色后的底色、世界空间着色法线、相机深度、环境遮蔽 |
| `-linear.npz` | 开启 `--linear` 后保存的 float32 [H,W,3] 数组，含 direct、bounce、raw_bounce |
| `-light.js` | 同时生成的离线预览。最多宽 640 像素，每通道 16 位定点数 |
| `.json` | 采样数、随机种子、设备和分段耗时，未计入图片与数据写盘 |

预览在浏览器中计算 `display(direct + gain * bounce, settings)`，沿用配置中的曝光、饱和度和高光压缩。原尺寸研究数据请用 NPZ。可以用 `display(direct + raw_bounce)` 对照反弹光降噪前的结果。
