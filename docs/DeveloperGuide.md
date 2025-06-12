# 开发者指南
- [1.编码规范](#1编码规范)

## 1.编码规范

我们将编码规范定义在 `.pre-commit-config.yaml` 中。在向仓库贡献代码之前，请使用 `pre-commit` 工具对代码进行自动规范化。

```shell
# ===========install pre-commit tool===========
pip install pre-commit

cd <path_to_data_juicer>
# install pre-commit script for data_juicer
pre-commit install


# ===========check all files===========
git add .
pre-commit run --all-files

# commit after all checking are passed
git commit -m "<your_commit_message>"
```

代码上传规范[代码上传规范](https://alidocs.dingtalk.com/i/nodes/KGZLxjv9VG3POBpxfo9Y7y5gV6EDybno?utm_scene=team_space)