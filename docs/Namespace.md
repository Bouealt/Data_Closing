# 推荐命名

## ✅ 推荐的简写命名方案

| 模块名称                 | 含义解释         | 推荐缩写             | 说明                       |
| -------------------- | ------------ | ---------------- | ------------------------ |
| Scene Classification | 场景识别（城市、高速等） | `scene_cls`      | 明确表示是分类任务，常见于多类环境识别      |
| Scene Understanding  | 场景理解（更广泛）    | `scene_under`    | 若模型含多任务、语义等，可使用此名称       |
| Scene Recognition    | 场景识别（语义级）    | `scene_recog`    | 若强调“识别”动作，可选此名称          |
| Scene Analyzer       | 场景分析器（结构性更强） | `scene_analyzer` | 适用于 extractor 模块，表达通用性更强 |

---

## ✅ 示例对比

错误命名（易混淆）：

```python
class SceneDetExtractor:  # ❌ 误导为目标检测器
```

推荐命名（表达清晰）：

```python
class SceneClsExtractor:           # ✅ 表达分类器
class SceneAnalyzerExtractor:      # ✅ 泛化表达，适合多场景模块
class DetSceneClassifier:          # ✅ Det（数据闭环）前缀 + 分类器语义
```

---

## ✅ 命名风格统一建议（用于项目中）

| 模块类型 | 命名风格示例                                  |
| ---- | --------------------------------------- |
| 分类器  | `scene_cls`, `weather_cls`, `road_cls`  |
| 检测器  | `detector`, `obj_det`, `ped_det`        |
| 提取器  | `SceneClsExtractor`, `FatigueExtractor` |
| 注册名  | `scene_classification_v1`               |

---

如你当前项目是数据闭环结构中的 `scene_classification` 模块，推荐命名为：

```python
@EXTRACTOR.register_module()
class SceneClsExtractor(ABCExtractor):
```

也支持你项目风格继续使用统一的前缀命名，如：

```python
class DetSceneClassifier:  # Det 是你平台 Extractor 前缀，SceneClassifier 表达语义
```

---

如果你希望我统一整理一份模块命名规范（包含 det/cls/seg/rec 等），可以告诉我，我会提供一套可落地的模块命名模板表格。是否需要？
