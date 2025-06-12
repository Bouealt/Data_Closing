# 数据闭环模型池



## 1. 模型池说明

深圳和重庆模型池路径：

```
/defaultShare/data_closing/models
```

[【数据闭环模型池说明】](https://alidocs.dingtalk.com/i/nodes/93NwLYZXWygK6qpjSXkoGynYJkyEqBQm?utm_scene=team_space)

[【数据闭环模型池清单】](https://alidocs.dingtalk.com/i/nodes/oP0MALyR8k7d3qYPc62ozG0X83bzYmDO?utm_scene=team_space)



### **1.1 模型版本号命名规范**

### **✅ 命名结构建议格式：**

**🔹 内部模型（用于ADAS/DSM/APC/数据闭环/模型管理）**

```
[项目]_[功能]_[主版本号]_[功能子模块]_[子版本号]
```

**示例：**

- `adas_det_v1.1.4_finetune_v1.1`：ADAS检测模型，主版本为1.1.4，finetune策略子模块，子版本1.1
- `adas_det_v2.0.0_vpt_v1.1`：ADAS检测模型，使用VPT方案，主版本2.0.0，子版本1.1

**🔹 开源模型**

保持与 Huggingface 官方模型名称一致，避免歧义。

**示例：**

- `Qwen2-VL-7B-Instruct`

------

### 1.2 建议版本号命名（参考 GDINO 命名规范）

| 模型名称              | 建议版本号                      | 命名说明                                       |
| --------------------- | ------------------------------- | ---------------------------------------------- |
| AEB/Scene_ClassifyNet | `adas_scene_v1.0_classify_v1.0` | `v1.0` 为基线版本，`classify` 表示场景分类模块 |
| AEB/Scene_OccClsNet   | `adas_scene_v1.0_occcls_v1.0`   | `occcls` 表示镜头遮挡分类子模块                |

------