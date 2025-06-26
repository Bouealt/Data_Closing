## notes

- `example` 表示完整的闭环过程，用来视频打标签的完整例子。

    - `config/example/example_pipeline_video_bs_all.yaml` **（参数最全）**所有数据闭环最全算子的参数说明。
    - `config/example/example_pipeline_video_bs_fast.yaml`**（偏轻量模型，效率优先）** 视频打标能用小模型的就用大模型。
    - `config/example/example_pipeline_video_bs_high.yaml` **（大模型，精度优先）**视频打标签用大模型就用大模。
    - `config/example/example_pipeline_video_raw_input.yaml` **(MP4视频输入)** 经过`SimplePipelineLoader`得到的`xxx.mp4`（原始视频raw流）、`xxx.raw.json`（原始帧头信息）、`·xxx.parsed.json`（筛选帧头信息）


- `user` 提供更加灵活的用法，模块拆解。

    - `config/user/example_pipeline_video_bs_1.yaml`  **带帧头视频输入, 完整闭环流程, 执行loader->extractor->filter**
    - `config/user/example_pipeline_video_bs_2.yaml`  **带帧头视频输入, 进行帧头解码, 执行loader**
    - `config/user/example_pipeline_video_raw_1.yaml` **mp4输入, 执行loader->extractor**
    - `config/user/example_pipeline_video_raw_2.yaml` **mp4输入, 执行loader->filter**
    - `config/user/example_pipeline_video_raw_3.yaml` **mp4输入, 执行loader->extractor->filter**