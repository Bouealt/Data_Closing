
## 1.`FILTERS` 通用存储结构说明

### 1.1 总体结构

* 文件为 JSON 格式，顶层为一个对象（dict）。
* 每个 key 代表一种场景回归器（Filter），命名采用 **snake\_case** 风格，通常由类名 CamelCase 转换而来。
* 每个 value 为该场景回归器的检测（或推理）结果，结构可为单一布尔值、字符串，或嵌套对象（dict）。

### 1.2 KEY 的命名规则

* KEY 为场景回归器类别（类名）的 snake\_case 格式，后缀为 `_filter`。

  * 如：`PedestrianCrossingFilter` → `pedestrian_crossing_filter`
* 推荐转换方法：将 CamelCase 类名去除末尾 `Filter`，并转为 snake\_case，再补全 `_filter` 后缀。

### 1.3 VALUE 的命名规则

* 每个 KEY 对应的 VALUE：

  * **单一属性/布尔检测**：属性名通常以 `have_` 为前缀，后接对应对象名的 snake\_case（无 `_filter` 后缀）。

    * 如：`have_pedestrian_crossing`, `have_zebra_crossing`
    * VALUE 可为 `true`/`false` 或枚举值（如 `"unknown"`）。
  * **多属性嵌套**：若过滤结果包含多个维度（如场景属性），则 VALUE 为一个嵌套对象，各字段也采用 snake\_case，并用 `have_` 前缀表示 boolean 类型，其他字段直接描述（如 `video_location`, `video_period`）。

* 如：

  ```json
  "scene_cls_filter": {
      "have_scene_cls": {
          "video_location": "unknown",
          "video_period": "night",
          "have_foggy": false
          // ...
      }
  }
  ```

### 1.4 典型结构示例

```json
{
    "xxx_filter": {
        "have_xxx": true | false | "unknown"
    },
    "yyy_filter": {
        "have_yyy": {
            "sub_attr1": ...,
            "sub_attr2": ...,
            "have_sub_flag": true | false
        }
    }
}
```

#### 简化总结表

| 级别        | 命名风格                    | 说明                       | 示例                           |
| --------- | ----------------------- | ------------------------ | ---------------------------- |
| 顶层 KEY    | snake\_case + `_filter` | 场景回归器类别（类名转蛇形 + `_filter`） | `pedestrian_crossing_filter` |
| VALUE 属性名 | `have_` + snake\_case   | 单个结果布尔/枚举标志              | `have_pedestrian_crossing`   |
| 嵌套属性      | 见各自字段                   | 可有多个子字段，布尔用 `have_` 前缀   | `have_foggy`, `video_period` |

---

### 1.5 用法和扩展建议

* 新增场景回归器时，类名遵循 PascalCase，落地 JSON 采用上述命名自动转换。
* 支持多级嵌套和多字段组合，无需修改整体规范。
* 对于带多结果的 Filter，优先将主属性命名为 `have_xxx`，子属性则根据实际业务扩展。
* 对于多类型/枚举场景（如天气、时间段），字段名为具体含义（如 `video_weather`, `video_period`），取值为字符串或枚举。

---

## 2.`FILTERS` 通用存储结构示例

### 2.1 转换逻辑

* 类名 `PedestrianCrossingFilter` → KEY: `pedestrian_crossing_filter`，实现函数`camel_to_snake`
* 属性名 `havePedestrianCrossing` → VALUE 属性: `have_pedestrian_crossing`，实现函数`filter_class_to_snake_key`
* 多属性场景：`SceneClsFilter` → `scene_cls_filter`，其值为对象，包含多个场景标签

---

如需自动化转换，可以使用如下函数：

```python
import re


def camel_to_snake(name: str) -> str:
    return re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()

def filter_class_to_snake_key(class_name: str) -> str:
    """
    Convert a filter class name (e.g. PedestrianCrossingFilter)
    to its default filter_key (e.g. have_pedestrian_crossing).
    """
    # Remove possible trailing "Filter"
    if class_name.endswith('Filter'):
        class_name = class_name[:-6]
    # Insert underscores between lower-upper transitions, lowercase everything
    s1 = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', class_name)
    s2 = re.sub('([a-z0-9])([A-Z])', r'\1_\2', s1)
    key = 'have_' + s2.lower()
    return key
```

### 2.2 完整结果

```json
{
    "pedestrian_crossing_filter": {
        "have_pedestrian_crossing": false
    },
    "cyclist_crossing_filter": {
        "have_cyclist_crossing": false
    },
    "zebra_crossing_filter": {
        "have_zebra_crossing": false
    },
    "pedestrian_density_filter": {
        "have_pedestrian_density": false
    },
    "coming_vehicle_turn_filter": {
        "have_coming_vehicle_turn": false
    },
    "occlusion_cls_filter": {
        "have_occlusion_cls": false
    },
    "scene_cls_filter": {
        "have_scene_cls": {
            "video_location": "unknown",
            "video_period": "night",
            "have_foggy": false,
            "have_rainy": false,
            "have_strong_light": false,
            "have_wet_road": false,
            "have_snowy": false,
            "have_ramp": false,
            "have_tunnel": false,
            "have_right_turn": false,
            "have_bus_station": false
        }
    },
    "scene_vlm_filter": {
        "have_scene_vlm": {
            "video_location": "city road",
            "video_period": "night",
            "video_weather": "cloudy",
            "video_illumination": "low light",
            "have_tollbooth": false,
            "have_tunnel": false,
            "have_bus_station": true,
            "have_construction_zone": false,
            "have_overloaded_vehicle": false,
            "have_construction_vehicle": false,
            "have_video_anomaly": false
        }
    },
    "cipv_consistency_filter": {
        "have_cipv_consistency": false
    },
    "object_consistency_filter": {
        "have_object_consistency": true
    },
    "cutin_cutout_filter": {
        "have_cutin_cutout": false
    }
}
```



## 3.`FILTERS`结果分布统计

总视频数: 12359
| 名字 | 场景 | 准确率 | 筛选结果<br>数量/占比 | 筛选结果(中文)<br>数量/占比 |
|---|---|---|---|---|
| scene_cls_filter | 时段 | 99.00% | day: 8689/12359(70.31%)<br>night: 3670/12359(29.69%) | 白天: 8689/12359(70.31%)<br>夜晚: 3670/12359(29.69%) |
| scene_vlm_filter | 时段 | 99.00% | day: 0/2724(0.00%)<br>night: 2724/2724(100.00%) | 白天: 0/2724(0.00%)<br>夜晚: 2724/2724(100.00%) |
| scene_vlm_filter | 视频异常 | 99.00% | True: 83/83(100.00%) | 正例: 83/83(100.00%) |
| cyclist_crossing_filter | 骑行者横穿 | 96.00% | True: 1264/1264(100.00%) | 正例: 1264/1264(100.00%) |
| pedestrian_crossing_filter | 行人横穿 | 92.00% | True: 852/852(100.00%) | 正例: 852/852(100.00%) |
| zebra_crossing_filter | 斑马线场景 | 92.00% | True: 4587/4587(100.00%) | 正例: 4587/4587(100.00%) |
| scene_cls_filter | 隧道 | 90.90% | True: 169/169(100.00%) | 正例: 169/169(100.00%) |
| pedestrian_density_filter | 行人密度场景 | 90.00% | True: 610/610(100.00%) | 正例: 610/610(100.00%) |
| coming_vehicle_turn_filter | 对向车转弯/掉头 | 90.00% | True: 32/32(100.00%) | 正例: 32/32(100.00%) |
| occlusion_cls_filter | AEB镜头遮挡 | 90.00% | True: 2/2(100.00%) | 正例: 2/2(100.00%) |
| scene_vlm_filter | 路段 | 90.00% | city: 0/138(0.00%)<br>highway: 138/138(100.00%)<br>country: 0/138(0.00%) | 城市道路: 0/138(0.00%)<br>高速道路: 138/138(100.00%)<br>乡村道路: 0/138(0.00%) |
| scene_vlm_filter | 天气 | 90.00% | cloudy: 5835/7908(73.79%)<br>rainy: 2055/7908(25.99%)<br>snowy: 0/7908(0.00%)<br>foggy: 18/7908(0.23%) | 多云: 5835/7908(73.79%)<br>雨天: 2055/7908(25.99%)<br>雪天: 0/7908(0.00%)<br>雾天: 18/7908(0.23%) |
| scene_vlm_filter | 光照条件 | 90.00% | dazzling: 167/167(100.00%)<br>low_light: 0/167(0.00%)<br>street_lighting: 0/167(0.00%)<br>normal_light: 0/167(0.00%) | 强光: 167/167(100.00%)<br>弱光: 0/167(0.00%)<br>街灯: 0/167(0.00%)<br>正常: 0/167(0.00%) |
| scene_vlm_filter | 载货三轮车 | 76.85% | True: 385/385(100.00%) | 正例: 385/385(100.00%) |
| scene_vlm_filter | 异形车 | 71.00% | True: 541/541(100.00%) | 正例: 541/541(100.00%) |
| scene_vlm_filter | 公交站 | 50.00% | True: 8248/8248(100.00%) | 正例: 8248/8248(100.00%) |
| cutin_cutout_filter | Cut-in/Cut-out | 50.00% | True: 3152/3152(100.00%) | 正例: 3152/3152(100.00%) |
| scene_vlm_filter | 收费站 | 8.00% | True: 302/302(100.00%) | 正例: 302/302(100.00%) |
| scene_vlm_filter | 施工区域 | 8.00% | True: 4485/4485(100.00%) | 正例: 4485/4485(100.00%) |
| scene_vlm_filter | 隧道 | 6.00% | True: 768/768(100.00%) | 正例: 768/768(100.00%) |
| scene_cls_filter | 路段 | 0.00% | city: 3208/3219(99.66%)<br>highway: 9/3219(0.28%)<br>parking: 0/3219(0.00%)<br>gas: 0/3219(0.00%)<br>country: 2/3219(0.06%)<br>underground_parking: 0/3219(0.00%) | 城市道路: 3208/3219(99.66%)<br>高速道路: 9/3219(0.28%)<br>停车场: 0/3219(0.00%)<br>加油站: 0/3219(0.00%)<br>乡村道路: 2/3219(0.06%)<br>地下停车场: 0/3219(0.00%) |
| scene_cls_filter | 有雾 | 0.00% | True: 0/12359(0.00%) | 正例: 0/12359(0.00%) |
| scene_cls_filter | 有雨 | 0.00% | True: 56/56(100.00%) | 正例: 56/56(100.00%) |
| scene_cls_filter | 强光 | 0.00% | True: 2391/2391(100.00%) | 正例: 2391/2391(100.00%) |
| scene_cls_filter | 湿路 | 0.00% | True: 396/396(100.00%) | 正例: 396/396(100.00%) |
| scene_cls_filter | 有雪 | 0.00% | True: 0/12359(0.00%) | 正例: 0/12359(0.00%) |
| scene_cls_filter | 坡道 | 0.00% | True: 0/12359(0.00%) | 正例: 0/12359(0.00%) |
| cipv_consistency_filter | CIPV不一致 | 0.00% | True: 8188/8188(100.00%) | 正例: 8188/8188(100.00%) |
| object_consistency_filter | 行人车辆误漏检 | 0.00% | True: 4995/4995(100.00%) | 正例: 4995/4995(100.00%) |