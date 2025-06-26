# 数据闭环配置说明

### 1. 快速开始

运行命令：

```bash
python main.py --config config/xxx.yaml
```



## 2. config示例说明

### 2.1 输入数据类型

- raw：原始视频流（无帧头、无封装，只有视频数据），示例：`config/example/example_pipeline_video_raw_input.yaml` 经过解码loader，常用于多次extractor和filter执行。

- bs（Bitstream）：表示“比特流”，包括编码后的帧及其头信息，常用于指 H.264/H.265 编码后的视频流，示例如下：
    - `config/example/example_pipeline_video_bs_all.yaml` **（参数最全）**所有数据闭环最全算子的参数说明。
    - `config/example/example_pipeline_video_bs_fast.yaml`**（偏轻量模型，效率优先）** 视频打标能用小模型的就用大模型。
    - `config/example/example_pipeline_video_bs_high.yaml` **（大模型，精度优先）**视频打标签用大模型就用大模。



### 2.2 runner说明

- loader(`SimplePipelineLoader` )一次解码后，`extractor`和`filter`可以多次run,结果通过update和追加方式更新。

- loader(`RawPipelineLoader`)必须依赖经过`SimplePipelineLoader`得到的`xxx.mp4`（原始视频raw流）、`xxx.raw.json`（原始帧头信息）、`·xxx.parsed.json`（筛选帧头信息）

  

## 3. config参数说明

### 3.1 目录结构

- `runner`：核心执行入口，包含输入、输出目录、解码配置、抽取器、过滤器及保存器。

- `loader`：视频流加载解码，解析帧头及检测结果，必须要用，才能加载数据，且只能支持`[".h264", ".h265", ".264", ".265", ".mp4"]`中的一种或多种。

- `extractors`：大模型感知算子。

- `filters`：视频打标签算子。

- `saver`：结果保存策略配置。



### 3.2 参数说明

#### 3.2.1 runner(数据执行流)

**功能描述：数据执行流控制核心模块，支持顺序执行**。

- `__type__`：指定执行流程类型（如 PipelineRunner）。
- `workers`：并发任务数，通常设置为1或更高。
- `extensions`：待处理视频文件后缀。
- `directory`：**输入目录**，支持配置多个文件夹。
- `output_directory`：**结果输出目录**，建议用绝对路径。
- `intermediate_dir`：中间文件存放目录。
- `enable_deduplicate`：启用去重（避免重复片段）。
- `enable_validate`：输入合法性检查。
- `resume`：启用断点恢复（已存在输出时跳过）。

------

#### 3.2.2 loader(数据加载器)

**功能描述：数据加载模块，目前只支持加载`[".h264", ".h265", ".264", ".265", ".mp4"]`视频，支持顺序执行。**

- `__type__`：数据加载/解码类型（如 SimplePipelineLoader）。
- `decoder`：解码配置
  - `__type__`：解码工具封装类型。
  - `needMp4`/`needCan`/`needAll`：是否需要提取MP4/CAN/全部数据。
  - `aseKey`：加密密钥。
- `header_parsers`：数据头/检测结果解析器（如AEB头部、检测框等）。

------

#### 3.2.3 extractors(模型感知增强器)

**功能描述：感知增强模块，包括大模型和补充感知结果，支持顺序执行。**

- 支持**多模型级联感知**，每个模型一个配置。
- 典型类型包括：
  - `GdinoDetExtractor`：`GDINO`检测模型
  - `QwenVlmExtractor`：`VLM`视觉大模型
  - `SceneClsExtractor`：AEB场景识别小模型
  - `OcclusionClsExtractor`：AEB镜头遮挡分类小模型
- 每项均可独立指定模型路径、类别列表、推理参数及设备ID。

------

#### 3.2.4 filters(场景回归器)

**功能描述：用于视频打标签工具，支持顺序执行。**

- 多类型过滤器按需组合（可选/可扩展）。
- 常用过滤器说明：
  - `PedestrianCrossingFilter`：检测行人穿越
  - `CyclistCrossingFilter`：检测骑行穿越
  - `ZebraCrossingFilter`：检测斑马线
  - `PedestrianDensityFilter`：人群密度筛选
  - `SceneClsFilter`/`SceneVlmFilter`：基于分类/大模型文本结果进行过滤
  - `CipvConsistencyFilter`/`ObjectConsistencyFilter`：目标一致性检查
  - `CutinCutoutFilter`：加塞/切出场景筛选
- 每个过滤器可配置关联模型、目标类别、阈值等。

------

#### 3.2.5 saver

**功能描述：数据保存。**

- 负责导出最终**筛选后的视频片段/标签**。
- `__type__`：保存类型（如 SimpleSaver）。
- `overwrite`：是否覆盖已存在结果。
- `directory`：输出路径。



## 4. config全部参数

```yaml
# 处理数据对象: 带帧头文件推理,对应main.py
# python main.py --config config/example/example_pipeline_video_bs_input.yaml
# raw：原始视频流（无帧头、无封装）
# es（Elementary Stream）：只包含视频码流 + 帧头（如 H.264/H.265 编码帧头），但无容器封装，是 raw 更进一步的编码格式
# bs（Bitstream）：表示“比特流”，包括编码后的帧及其头信息，常用于指 H.264/H.265 编码后的视频流

# runner 备注
# (1) loader(SimplePipelineLoader)一次解码后，extractor和filter可以多次run,结果通过update和追加方式更新。
# (2) loader(RawPipelineLoader)必须依赖经过SimplePipelineLoader得到的xxx.mp4（原始视频raw流）、xxx.raw.json（原始帧头信息）、xxx.parsed.json（筛选帧头信息）


runner:
  __type__: "PipelineRunner"              # 数据闭环执行流程，逐视频执行
  workers: 1                              # 并发 worker 数量，控制同时处理的任务数
  # extensions: [".h264", ".h265", ".264", ".265", ".mp4"]
  extensions: [".h264", ".h265", ".264", ".265"] # 如果使用SimplePipelineLoader，exten

  directory:                              # 输入数据路径（可添加多个目录）
    - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250223-20250224_test  # test_data
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250223-20250224
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250302-20250303
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250309-20250310
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250316-20250317
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250323-20250324
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250403-20250404
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250409-20250410
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250417-20250418
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250425-20250426
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250503-20250504
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250508-20250509
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250515-20250516
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250522-20250523
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250529-20250530
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250606-20250607
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250612-20250613
    # - /sampleclips/Data_closed_loop/raw_uploads/taix_aeb/shenzheng_20250620-20250621

  output_directory: &output_directory "/defaultShare/data_closing/videos/dl_aebs/taix_aeb/shenzheng_20250223-20250224_test"  # 输出目录
  intermediate_dir: &tmp_root "/defaultShare/data_closing/temp/shenzheng_20250223-20250224_test"   # 缓存目录，程序会自动回收
  enable_deduplicate: true               # 是否去重处理（避免重复片段）
  enable_validate: true                  # 是否启用输入合法性校验
  resume: true                           # 若输出已存在，是否跳过（恢复模式）

  loader:
    __type__: "SimplePipelineLoader"     # 管道加载器（逐视频加载）
    intermediate_dir: *tmp_root

    decoder:
      __type__: "ExtractToolWrapper"     # 解压+解码工具封装类
      needMp4: true                      # 是否需要提取 mp4 文件
      needCan: true                      # 是否需要提取 CAN 总线文件
      needAll: true                      # 是否提取所有类型（覆盖具体字段）
      aseKey: "CUSTOMER_04.1347"         # 数据加密密钥,如不同的AEB密钥不同
      tmp_root: *tmp_root                # 引用中间目录路径

    header_parsers:
      - __type__: "AebHeaderParser"      # 解析 AEB 数据头部信息
      - __type__: "DetHeaderParser"      # 解析检测结果（如检测框、属性）

        classes:                         # AEB检测模型的解析classes配置 
          - cls_idx: 0                   
            cls_name: "car"
            attr:
              - { attr_idx: 0, attr_name: "car" }
              - { attr_idx: 1, attr_name: "bus" }
              - { attr_idx: 2, attr_name: "truck" }
              - { attr_idx: 3, attr_name: "car_reg" }
              - { attr_idx: 4, attr_name: "car_big_reg" }
              - { attr_idx: 5, attr_name: "car_front" }
              - { attr_idx: 6, attr_name: "car_big_front" }
              - { attr_idx: 7, attr_name: "tricyclist" }
              - { attr_idx: 8, attr_name: "tricycle_reg" }

          - cls_idx: 1
            cls_name: "person"
            attr:
              - { attr_idx: 0, attr_name: "pedestrian" }
              - { attr_idx: 1, attr_name: "motorcyclist" }
              - { attr_idx: 2, attr_name: "bicyclist" }
              - { attr_idx: 3, attr_name: "head" }
              - { attr_idx: 4, attr_name: "two_wheeler" }

          - cls_idx: 2
            cls_name: "crossing"
            attr:
              - { attr_idx: 0, attr_name: "crossing" }

          - cls_idx: 3
            cls_name: "reggreenlight"

          - cls_idx: 4
            cls_name: "zebra_crossing"

  extractors:
    - __type__: "GdinoDetExtractor"       # 通用GDINO微调大模型Extractor名字
      config_path: /defaultShare/data_closing/models/gdino_rm/v1.0/gdino_pretrain_or_finetune_1.7w_aebs.py # 配置文件
      checkpoint_path: /defaultShare/data_closing/models/gdino_rm/v1.0/gdino_pretrain_1.7w_aebs_zero_shot_56.9_finetune_56.9.pth # 模型文件
      prompt: "car . bus . truck . tricycle . bicycle . motorcycle . car_reg . car_big_reg . car_front . car_big_front . tricycle_reg . upspeed . unspeed . downspeed . height . other_sign . person . bicyclist . motorcyclist . tricyclist . zebra_crossing . bridge . trafficlight . license ." # 需要使用的prompt类别
      bbox_conf_threshold: 0.30 # box筛选阈值
      classes: # option class # 类别
        - cls_idx: 0
          cls_name: car
        - cls_idx: 1
          cls_name: bus
        - cls_idx: 2
          cls_name: truck
        - cls_idx: 3
          cls_name: tricycle
        - cls_idx: 4
          cls_name: bicycle
        - cls_idx: 5
          cls_name: motorcycle
        - cls_idx: 6
          cls_name: person
        - cls_idx: 7
          cls_name: bicyclist
        - cls_idx: 8
          cls_name: motorcyclist
        - cls_idx: 9
          cls_name: tricyclist
        - cls_idx: 10
          cls_name: zebra_crossing
        - cls_idx: 11
          cls_name: car_reg
        - cls_idx: 12
          cls_name: car_big_reg
        - cls_idx: 13
          cls_name: car_front
        - cls_idx: 14
          cls_name: car_big_front
        - cls_idx: 15
          cls_name: tricycle_reg
        - cls_idx: 16
          cls_name: upspeed
        - cls_idx: 17
          cls_name: unspeed
        - cls_idx: 18
          cls_name: downspeed
        - cls_idx: 19
          cls_name: height
        - cls_idx: 20
          cls_name: other_sign
        - cls_idx: 21
          cls_name: bridge
        - cls_idx: 22
          cls_name: trafficlight
        - cls_idx: 23
          cls_name: license
      task_id: aeb                          # 任务类型
      extractor_key: gdino_det_extractor    # 模型输出的保存字段
      device: "cuda:0"                      # 运行设备
      version: "adas_det_v1.1.4_finetune_v1.1" # 算法版本号

    - __type__: "QwenVlmExtractor"          # VLM大模型Extractor名字
      text:                                 # 指令
        [
        "Please determine if there is a roadside construction zone in the video that meets all the following criteria: With construction vehicles and fencing under construction and visible signage explicitly indicating construction (e.g., 'Road Work Ahead' warning signs);  Options: [True Roadside Construction Zone, False].",
        "I have three questions below, please just pick the answer in brackets after each question to output, 1. Are Expressway toll station with manual toll windows featured in the video ( True, Flase)? 2. Is there a Expressway  tunnel in the video (True, Flase)? 3.Is there a bus stop sign on the side of the road in the video (True, Flase)?",
        "Are there construction/engineering vehicles on the road? (Criteria: Concrete mixer, excavator, crane, road roller; exclude yellow non-construction vehicles). Options: [True Construction Vehicle, False].",
        "Please determine if there is an loaded cargo tricycle in the video that meets all the following criteria : Vehicle Type : Must be a three-wheeled vehicle (not electric scooters/mopeds), Exclusion Criteria : Exclude electric scooters/mopeds with standard cargo baskets/bags (not modified for freight)；Exclude temporary parked vehicles with unloaded cargo nearby. Options: [True Overloaded Cargo Tricycle, False].",
        "I have five questions below, please just pick the answer in brackets after each question to output, 1. What is the weather like in the video (sunny, cloudy, rainy, snowy, foggy)? 2. What are the lighting conditions (dazzling, low light, street lighting, normal light)? 3. What are the road conditions (dry road, wet road, snow paved road)? 4. What are the road types (city road, highway, country road)? 5. What is the approximate time of day in the video (dawn, noon, dusk, night)?",
        "Is there object occlusion in the video content? (Criteria: Blurred video content). Options: [True, False]"
        ]
      task_id: aeb                        # 任务类型
      extractor_key: qwen_vlm_extractor   # 和上述一致
      device: "cuda:1"
      version: "Qwen2-VL-7B-Instruct"
      checkpoint_path: "/defaultShare/data_closing/models/recognizer/Qwen2-VL-7B-Instruct"

    - __type__: "SceneClsExtractor"
      task_id: aeb
      extractor_key: scene_cls_extractor
      device: "cuda:0"
      version: "adas_scene_v1.0_classify_v1.0"
      checkpoint_path: "/defaultShare/data_closing/models/recognizer/adas_scene_v1.0_classify_v1.0.pth"

    - __type__: "OcclusionClsExtractor"
      task_id: aeb
      extractor_key: occlusion_cls_extractor
      device: "cuda:0"
      version: "adas_scene_v1.0_occcls_v1.0"
      checkpoint_path: "/defaultShare/data_closing/models/recognizer/adas_scene_v1.0_occcls_v1.0.pth"

    # #TODO: Not impl
    # - __type__: "LaneSegExtractor"
    #   task_id: aeb
    #   extractor_key: lane_seg_extractor
    #   device: "cuda:1"
    #   version: "adas_lane_v1.1.0"
    #   checkpoint_path: "adas_lane_todo"

    # #TODO: Not recommended
    # - __type__: "LaneEnsembleExtractor"
    #   config_path: /defaultShare/data_closing/models/lane/model_best.pth.tar
    #   vp_model_path: /defaultShare/data_closing/models/lane/exp0219-2_9.pth
    #   test_dir: *tmp_root
    #   cut_height: 128
    #   task: lane_det_2d
    #   visualize: false
    #   device: "cuda:0"
    #   distributed: false
    #   version: "lane_ensemble_vx.x.x"
    #   task_id: aeb
    #   gpu_ids: "0"
    #   extractor_key: lane_ensemble_extractor
    #   seed: 42

  filters: # filter如果依赖extractors的结果需要先用extractors处理获取感知信息,才能执行filter
    - __type__: "PedestrianCrossingFilter" # filter名字
      task_id: aeb                         # 任务类型
      model_source: "det_header_parser"    # 使用感知信息
      iou_threshold: 0.3                   # IOU阈值
      max_age: 10                          # 跟踪参数
      n_init: 3                            # 跟踪参数
      target_classes:                      # 支持类别
        - person
        # - pedestrian
      filter_key: "have_pedestrian_crossing" # 保存结果字段，根据snake转换得到

    - __type__: "CyclistCrossingFilter"
      task_id: aeb
      model_source: "det_header_parser"
      iou_threshold: 0.3
      max_age: 10
      n_init: 3
      target_classes:
        - bicyclist
        - motorcyclist
        - tricyclist
      filter_key: "have_cyclist_crossing"

    - __type__: "ZebraCrossingFilter"
      task_id: aeb
      model_source: "det_header_parser"
      iou_threshold: 0.3
      max_age: 10
      n_init: 3
      target_classes:
        - zebra_crossing
        # - crossing
      filter_key: "have_zebra_crossing"
      bbox_conf_threshold: 0.3
      min_frames: 25

    - __type__: "PedestrianDensityFilter"
      task_id: aeb
      model_source: "det_header_parser"
      target_classes:
        - person
        # - pedestrian
        # - person_o
        - bicyclist
        - motorcyclist
        - tricyclist
      filter_key: "have_pedestrian_density"
      max_distance: 60.0
      num_person: 20
      min_frames: 5

    - __type__: "ComingVehicleTurnFilter"
      task_id: aeb
      model_source: "det_header_parser"
      target_classes:
        - car_front
        - big_car_front
      filter_key: "have_coming_vehicle_turn"
      min_lateral_ratio: 0.5
      min_pixel_span: 200
      steering_threshold: 10

    - __type__: "OcclusionClsFilter"
      task_id: aeb
      model_source: "occlusion_cls_extractor"
      filter_key: "have_occlusion_cls"
      min_frames: 20
      occ_threshold: 0.7

    - __type__: "SceneClsFilter"
      task_id: aeb
      model_source: "scene_cls_extractor"
      target_classes:
        - video_location
        - video_period
        # 天气标签: [foggy, rainy, strong_light, wet_road, snowy]
        - have_foggy
        - have_rainy
        - have_strong_light
        - have_wet_road
        - have_snowy
        # 特殊路段标签: [ramp, tunnel, right_turn, bus_station]
        - have_ramp
        - have_tunnel
        - have_right_turn
        - have_bus_station
      filter_key: "have_scene_cls"
      unknown_value: "unknown"
      score_threshold: 0.6
      min_frames: 5

    - __type__: "SceneVlmFilter"
      task_id: aeb
      model_source: "qwen_vlm_extractor"
      target_classes:
        - video_location
        - video_period
        - video_weather
        - video_illumination
        - have_tollbooth
        - have_tunnel
        - have_bus_station
        - have_construction_zone
        - have_overloaded_vehicle
        - have_construction_vehicle
        - have_video_anomaly
      filter_key: "have_scene_vlm"
      unknown_value: "unknown"

    - __type__: "CipvConsistencyFilter"
      task_id: aeb
      model_source: "gdino_det_extractor"
      target_classes:
        - car
        - bus
        - truck
        - van
        - person
        - motorcyclist
        - bicyclist
        - tricyclist
        - car_reg
        - car_front
        - car_big_reg
        - car_big_front
        - tricycle_reg
        # - pedestrian
      filter_key: "have_cipv_consistency"
      iou_threshold: 0.75
      min_frames: 5

    - __type__: "ObjectConsistencyFilter"
      task_id: aeb
      model_source: "gdino_det_extractor"
      target_classes:
        - car
        - bus
        - truck
        - van
        - person
        - motorcyclist
        - bicyclist
        - tricyclist
        - car_reg
        - car_front
        - car_big_reg
        - car_big_front
        - tricycle_reg
        # - pedestrian
      filter_key: "have_object_consistency"
      iou_threshold: 0.75
      min_frames: 5

    - __type__: "CutinCutoutFilter"
      task_id: aeb
      model_source: "det_header_parser"
      target_classes:
        - car
        - bus
        - truck
        - van
        - person
        - motorcyclist
        - bicyclist
        - tricyclist
      filter_key: "have_cutin_cutout"
      iou_threshold: 0.75
      max_age: 10
      n_init: 3
      min_frames: 5

  saver:
    __type__: "SimpleSaver"            # 简单保存器，将符合条件片段保存至目录
    overwrite: true
    directory: *output_directory       # 引用统一输出路径

```
