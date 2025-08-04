# Git 版本控制规则

## 分支管理策略

### 分支命名规范

#### 主要分支
- `main`: 主分支，用于生产环境
- `develop`: 开发分支，用于集成功能
- `release/*`: 发布分支，用于版本发布准备

#### 功能分支
```bash
# 新功能开发
feature/aeb-filter-optimization
feature/video-loader-enhancement
feature/multi-gpu-support

# 功能分支命名格式
feature/{module}-{description}
```

#### 修复分支
```bash
# 问题修复
fix/memory-leak-in-processor
fix/config-parsing-error
fix/gpu-oom-issue

# 修复分支命名格式
fix/{module}-{issue-description}
```

#### 发布分支
```bash
# 版本发布
release/v1.2.0
release/v1.3.0-beta

# 热修复
hotfix/critical-bug-fix
hotfix/security-patch
```

### 分支工作流

#### 功能开发流程
```bash
# 1. 从develop分支创建功能分支
git checkout develop
git pull origin develop
git checkout -b feature/new-aeb-filter

# 2. 开发功能
# ... 编写代码 ...

# 3. 提交代码
git add .
git commit -m "feat(filters): 添加新的AEB过滤器"

# 4. 推送到远程
git push origin feature/new-aeb-filter

# 5. 创建Pull Request到develop分支
```

#### 发布流程
```bash
# 1. 从develop创建发布分支
git checkout develop
git checkout -b release/v1.2.0

# 2. 版本号更新
# 更新setup.py中的版本号
# 更新CHANGELOG.md

# 3. 合并到main和develop
git checkout main
git merge release/v1.2.0
git tag v1.2.0

git checkout develop
git merge release/v1.2.0

# 4. 删除发布分支
git branch -d release/v1.2.0
```

## 提交信息规范

### 约定式提交格式
```
<type>(<scope>): <description>

[optional body]

[optional footer(s)]
```

### 提交类型
- `feat`: 新功能
- `fix`: 修复bug
- `docs`: 文档更新
- `style`: 代码格式调整（不影响功能）
- `refactor`: 代码重构
- `test`: 测试相关
- `chore`: 构建过程或辅助工具的变动
- `perf`: 性能优化
- `ci`: CI/CD相关
- `build`: 构建系统或外部依赖变动

### 提交示例
```bash
# 新功能
feat(filters): 添加AEB场景回归过滤器
feat(loader): 支持批量视频处理

# 修复
fix(processor): 修复内存泄漏问题
fix(config): 修复配置文件解析错误

# 文档
docs(readme): 更新安装说明
docs(api): 添加API文档

# 测试
test(filters): 添加过滤器单元测试
test(integration): 添加端到端测试

# 重构
refactor(utils): 重构视频处理工具函数
refactor(core): 优化核心组件架构

# 性能
perf(loader): 优化视频加载性能
perf(gpu): 减少GPU内存使用

# 构建
build(deps): 更新依赖版本
build(docker): 优化Docker镜像
```

### 提交信息最佳实践

#### 1. 描述要清晰明确
```bash
# ✅ 好的提交信息
feat(filters): 添加基于GDINO的AEB场景检测过滤器

# ❌ 不好的提交信息
feat: 添加过滤器
```

#### 2. 使用现在时态
```bash
# ✅ 正确
feat(filters): 添加新的过滤器

# ❌ 错误
feat(filters): 添加了新的过滤器
```

#### 3. 包含影响范围
```bash
# ✅ 明确范围
feat(filters): 添加AEB场景过滤器
feat(loader): 优化视频加载性能
feat(utils): 添加视频格式验证工具

# ❌ 范围不明确
feat: 添加新功能
```

#### 4. 详细描述（可选）
```bash
feat(filters): 添加AEB场景回归过滤器

- 支持基于GDINO模型的场景检测
- 添加置信度阈值配置
- 支持批量处理优化
- 添加详细的日志记录

Closes #123
```

## 代码审查规范

### 审查清单
- [ ] 代码符合项目编码规范
- [ ] 添加了必要的测试用例
- [ ] 更新了相关文档
- [ ] 性能影响评估
- [ ] 向后兼容性检查
- [ ] 安全性检查
- [ ] 错误处理完善

### 审查重点

#### 1. 代码质量
```python
# 检查是否正确继承和实现抽象方法
class NewFilter(ABCFilter):
    def apply(self, data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        # 确保实现完整
        pass

# 检查配置验证逻辑
def validate_config(config: Dict[str, Any]) -> bool:
    # 确保验证逻辑完整
    pass
```

#### 2. 性能影响
- 内存使用是否合理
- GPU利用率是否优化
- 处理速度是否可接受

#### 3. 错误处理
- 异常处理是否完善
- 错误信息是否清晰
- 日志记录是否详细

### 审查流程
```bash
# 1. 创建Pull Request
# 2. 自动检查通过（CI/CD）
# 3. 代码审查
# 4. 修改反馈
# 5. 再次审查
# 6. 合并代码
```

## 版本管理

### 语义化版本控制
```
MAJOR.MINOR.PATCH
```

- `MAJOR`: 不兼容的API修改
- `MINOR`: 向下兼容的功能性新增
- `PATCH`: 向下兼容的问题修正

### 版本发布流程
```bash
# 1. 更新版本号
# setup.py
__version__ = "1.2.0"

# 2. 更新CHANGELOG.md
## [1.2.0] - 2025-01-XX
### Added
- 新增AEB场景回归过滤器
- 支持批量视频处理

### Fixed
- 修复内存泄漏问题
- 修复配置文件解析错误

# 3. 创建发布分支
git checkout -b release/v1.2.0

# 4. 合并到main
git checkout main
git merge release/v1.2.0
git tag v1.2.0

# 5. 推送到远程
git push origin main
git push origin v1.2.0
```

## 协作规范

### 提交频率
- 每个功能点完成后立即提交
- 避免大量代码一次性提交
- 提交前进行代码自检

### 冲突解决
```bash
# 1. 拉取最新代码
git pull origin develop

# 2. 解决冲突
# 编辑冲突文件
git add .
git commit -m "resolve: 解决合并冲突"

# 3. 推送更新
git push origin feature/branch-name
```

### 分支清理
```bash
# 删除已合并的功能分支
git branch --merged develop | grep feature/ | xargs git branch -d

# 删除远程已合并分支
git fetch -p
```

## Git配置

### 全局配置
```bash
# 设置用户信息
git config --global user.name "Your Name"
git config --global user.email "your.email@streamax.com"

# 设置默认编辑器
git config --global core.editor "code --wait"

# 设置换行符处理
git config --global core.autocrlf input
```

### 项目配置
```bash
# .gitignore 配置
# 忽略Python缓存文件
__pycache__/
*.py[cod]
*$py.class

# 忽略构建文件
build/
dist/
*.egg-info/

# 忽略日志文件
*.log
logs/

# 忽略数据文件
data/
output/
*.mp4
*.avi
*.264

# 忽略IDE文件
.vscode/
.idea/
```

### Git Hooks
```bash
# .git/hooks/pre-commit
#!/bin/sh
# 运行代码质量检查
python -m black --check .
python -m flake8 .
python -m pytest tests/ --cov=data_closing --cov-fail-under=80
```

## 最佳实践

### 1. 提交前检查
```bash
# 检查代码格式
python -m black --check .

# 检查代码质量
python -m flake8 .

# 运行测试
python -m pytest tests/

# 检查类型
python -m mypy data_closing/
```

### 2. 提交信息模板
```bash
# .gitmessage 模板
# <type>(<scope>): <description>
#
# <body>
#
# <footer>
```

### 3. 分支保护
- 设置main分支为保护分支
- 要求Pull Request审查
- 要求CI/CD检查通过
- 禁止直接推送到main分支

### 4. 标签管理
```bash
# 创建版本标签
git tag -a v1.2.0 -m "Release version 1.2.0"

# 推送标签
git push origin v1.2.0

# 查看标签
git tag -l
```

## 常见问题解决

### 1. 撤销提交
```bash
# 撤销最后一次提交（保留修改）
git reset --soft HEAD~1

# 撤销最后一次提交（丢弃修改）
git reset --hard HEAD~1

# 修改最后一次提交信息
git commit --amend
```

### 2. 合并分支
```bash
# 合并分支（保留历史）
git merge feature/branch-name

# 变基合并（线性历史）
git rebase develop
```

### 3. 查看历史
```bash
# 查看提交历史
git log --oneline --graph

# 查看文件修改历史
git log -p filename

# 查看分支图
git log --graph --all --decorate
```

## 工具推荐

### 1. Git GUI工具
- GitKraken
- SourceTree
- GitHub Desktop

### 2. 命令行工具
- tig: 文本模式Git浏览器
- lazygit: 终端Git客户端
- git-flow: Git工作流工具

### 3. 代码审查工具
- GitHub Pull Requests
- GitLab Merge Requests
- Gerrit Code Review 