数据闭环[[整体框架]](https://alidocs.dingtalk.com/i/nodes/dpYLaezmVNLvdK7BUXpawRnY8rMqPxX6?utm_scene=team_space) | [[知识专栏]](https://alidocs.dingtalk.com/i/nodes/MNDoBb60VLrKdBmqFNG97v038lemrZQ3?utm_scene=team_space) | [[支持算子]](docs/Operators.md) | [[API(建设中)]](xxx) | [[模型池]](https://alidocs.dingtalk.com/i/nodes/93NwLYZXWygK6qpjSXkoGynYJkyEqBQm?utm_scene=team_space) | [[数据更新记录]](https://alidocs.dingtalk.com/i/nodes/qnYMoO1rWxDGLqXMIMbEEA11W47Z3je9?utm_scene=team_space)

# 🚗 AEB 闭环数据（Data Closing for AEB）

<div align="center">
  <img src="docs/imgs/dc_framework.png" width="600" />
</div>

## 为什么选择-data-closing

AEB数据闭环方案，基于视频构建数据回流机制，支持大小模型感知，差异化挖掘，问题回归，自动化标注，模型评估等功能。

----

## 新消息

- ![new](docs/imgs/log_new.png) [2025-05-23] 我们发布了第一批问题回归算子。请参阅文档[FILTER](docs/FILTER.md)

- ![new](docs/imgs/log_new.png) [2025-05-20] 修改了数据流方案,从逐阶段修改为逐视频执行, 在8k个视频的测试下，时耗和内存都得到了极大降低。(时间：48h -> 2h30m， 内存 OOM -> 5G)。请参阅[数据闭环处理流优化:逐阶段处理->逐视频处理](https://alidocs.dingtalk.com/i/nodes/gwva2dxOW4KobeEMsa7PZZwN8bkz3BRL?utm_scene=team_space)。
<div align="center">
  <img src="docs/imgs/dc_vertical_pipline.png" width="700" />
</div>

- ![new](docs/imgs/log_new.png) [2025-04-30] 打通AEB数据闭环第一个版本。请参阅
<div align="center">
  <img src="docs/imgs/dc_data_process.jpeg" width="700" />
</div>

<details>
<summary> History News:
</summary>>

- [2025-03-06] 我们发布【数据闭环方案/问题回归算子设计】[数据闭环方案/问题回归算子设计](https://alidocs.dingtalk.com/i/nodes/7NkDwLng8ZMZb2gXFYaM5Q77JKMEvZBY?utm_scene=team_space)。

- [2025-02-11] 我们发布【数据闭环方案/数据管理设计】[数据闭环方案/数据管理设计](https://alidocs.dingtalk.com/i/nodes/Obva6QBXJw9GrqkgSgkGq2NQWn4qY5Pr?utm_scene=team_space)。

- [2025-02-10] 我们发布【数据闭环方案/触发器设计】[数据闭环方案/触发器设计](https://alidocs.dingtalk.com/i/nodes/Obva6QBXJw9GrqkgSgeKvbEGWn4qY5Pr?utm_scene=team_space)。

</details>
<div id="table" align="center"></div>

目录
===
- [新消息](#新消息)
- [为什么选择 Data-closing？](#为什么选择-data-closing)
- [知识专栏](#知识专栏)
- [安装](#安装)
  - [前置条件](#前置条件)
  - [集群镜像开箱使用方案(推荐)](#集群镜像(推荐))
  - [从源码安装 (指定部分算子)](#从源码安装)
  - [使用 pip 安装](#使用-pip-安装)
  - [使用 Docker 安装](#使用-docker-安装)
  - [安装校验](#安装校验)
- [快速上手](#快速上手)
  - [数据上传](#💡快速上手)
  - [数据处理](#数据处理)
- [源码协议](#源码协议)
- [贡献](#贡献)
- [致谢](#致谢)
- [参考文献](#参考文献)

## 知识专栏

[详细请查阅钉钉文档【人工智能研发部/技术预研&技术攻关/AEB数据闭环】](https://alidocs.dingtalk.com/i/nodes/MNDoBb60VLrKdBmqFNG97v038lemrZQ3?utm_scene=team_space)

## 安装

### 前置条件

* 推荐 Python>=3.9,<=3.10
* gcc >= 5 (at least C++14 support)
* 推荐A30以上的GPU，部分算子需要用到GPU，显存不低于12GB
* torch>=2.0.0

### 集群镜像(推荐)
[集群适配镜像更新记录文档](https://alidocs.dingtalk.com/i/nodes/dpYLaezmVNLvdK7BUazv5prP8rMqPxX6?utm_scene=team_space)

```
# 重庆
10.30.25.10:5000/other/data_closing_v1.2-huhong:data_closing
# 深圳
192.168.80.66/other/data_closing_v1.2-qsjiang
# 欧洲数据中心, envs
conda activate data_closing
```

### 从源码安装
* 运行以下命令以安装 `data_closing` 可编辑模式的最新基础版本

```shell
cd <path_to_data_closing>
pip install -v -e .
```

* 部分算子功能依赖于较大的或者平台兼容性不是很好的第三方库，因此用户可按需额外安装可选的依赖项:

```shell
cd <path_to_data_closing>
pip install -v -e .  # 安装最小依赖，支持基础功能
# pip install -v -e .[建设中] # 安装部分工具库的依赖
```

### 使用 pip 安装

目前仅内部使用，需要找寻数据闭环管理员，索取whl安装包。

### 安装校验

```python
import data_closing as dc
print(dc.__version__)
```

## 💡快速上手

```bash
# 原始的264视频->loader(加载数据->解码数据->提取帧头信息)->filter(场景回归)->saver(保存数据)
python main.py --config config/demo.yaml
```

```bash
# MP4/AVI视频(loader后数据)->filter(场景回归)->saver(保存数据)
python main_raw.py --config config/raw_video.yaml
```

## 🧾数据上传

---

本目录结构包含了**TAIX** 和 **BUS** 两类 AEB 报警数据的视频采集与测试样本。数据来源于不同地区不同时间段的车辆行驶过程中自动紧急制动（AEB）触发视频。

---

### 📁数据目录结构

```bash
/sampleclips/Data_closed_loop/raw_uploads # 数据上传路径
├── bus_aeb/               # 公交车AEB报警视频数据
│   ├── shenzhen_20250317/
│   ├── shenzheng_20250220-20250225/
│   ├── ...
│   └── shenzheng_20250516/
└── taix_aeb/              # 出租AEB报警视频数据
    ├── shenzheng_20250223-20250224/          # 原始数据
    ├── shenzheng_20250223-20250224_test/     # ✅ 测试集，共11段测试视频 (≤15秒)
    ├── shenzheng_20250302-20250303/
    ├── ...
    └── shenzheng_20250515-20250516/
```

---

### ✅ 数据说明

#### 🔬 测试数据

* 路径：`taix_aeb/shenzheng_20250223-20250224_test`
* 简介：包含 **11个 AEB 报警测试视频**，每段视频长度 **不超过 15 秒**。
* 用途：用于算法模块快速验证、模型效果评估等闭环测试流程。

#### 📦 原始数据

* 路径：

  ```
  taix_aeb/
    ├── shenzheng_20250223-20250224
    ├── shenzheng_20250302-20250303
    ├── shenzheng_20250309-20250310
    ├── shenzheng_20250316-20250317
    ├── shenzheng_20250323-20250324
    ├── shenzheng_20250403-20250404
    ├── shenzheng_20250409-20250410
    └── shenzheng_20250417-20250418
  ```
* 简介：由数据团队提供的原始 AEB 报警触发视频。
* 特征：均为带帧头的短视频，**长度小于等于 15 秒**。

---


#### 📌数据命名规范建议

* 视频目录命名格式：`{地区}_{YYYYMMDD}-{YYYYMMDD}` 表示对应的采集日期范围。
* 测试集可通过添加 `_test` 后缀标记，例如：`shenzheng_20250223-20250224_test`。

---


## 源码协议

Data-Closing 在 Apache License 2.0 协议下发布，仅限于Streamax内部使用。

## 贡献

大模型和数据闭环是一个高速发展的领域，我们非常欢迎贡献新功能、修复漏洞以及文档改善。请参考[开发者指南](docs/DeveloperGuide_ZH.md)。

## 致谢

感谢Streamax相关支撑团队和成员，感谢公司提供资源。

## 参考文献

如果您发现Data-Closing对您的研发有帮助，请引用以下工作，[GDINO-VPT](https://alidocs.dingtalk.com/i/nodes/a9E05BDRVQ6gd9b4CEK3eavdJ63zgkYA?utm_scene=team_space)。

- GDINO-VPT: AEB精标数据集1.7W测试结果，目前GDINO预训练和Visual prompt tuning微调带来的效果提升：**54.7->68.3**
  - GDINO-L官网模型微调：54.7
  - GDINO-L锐明预训练1.0：56.9，微调56.9（这个可视化效果明显更好）
  - GDINO-L锐明预训练1.1：59.4
  - GDINO-L官网模型Visual Prompt微调：62.3
  - GDINO-L预训练1.1用Visual Prompt微调，68.3

```
@inproceedings{liu2024grounding,
  title={Grounding dino: Marrying dino with grounded pre-training for open-set object detection},
  author={Liu, Shilong and Zeng, Zhaoyang and Ren, Tianhe and Li, Feng and Zhang, Hao and Yang, Jie and Jiang, Qing and Li, Chunyuan and Yang, Jianwei and Su, Hang and others},
  booktitle={European Conference on Computer Vision},
  pages={38--55},
  year={2024},
  organization={Springer}
}


```