# Luminous Studio · 角色资产

`uv run lms prepare-character yyb-10th` 直接读取 PMX 和贴图，写出一个自包含的 GLB，放在缓存目录的 `render/` 下。文件名由模型、贴图内容和导出代码决定，改一张贴图就会得到新文件，换动作不会。无需启动 Blender，也不运行任何求解器。

`uv run lms studio` 在 Blender 中打开它。也可以在「文件 → 导入 → glTF 2.0」中手动导入，使用场景里的 `Full` 正交相机。

- **几何**是 PMX 的绑定姿势和展示底座。动画渲染时，几何全部来自 Blender 中求值后的网格，只使用这里的材质。
- **材质**嵌入原始 PNG。节点的 `luminousPart` 保存部件编号，编号、粗糙度、发光和眼球参数集中在 [yyb.py](../luminous/yyb.py)。

插件的用法见 [ADDON.md](ADDON.md)。
