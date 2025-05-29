# 数据处理说明


## 1.1 数据处理示例

```python
# 原始的264视频->loader(加载数据->解码数据->提取帧头信息)->filter(场景回归)->saver(保存数据)
python main.py --config config/demo.yaml
```

```python
# MP4/AVI视频(loader后数据)->filter(场景回归)->saver(保存数据)
python main_raw.py --config config/raw_video.yaml
```