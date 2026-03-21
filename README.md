# KG_POMDP

面向 AI2-THOR 长时序家居任务的知识图谱自适应规划项目。当前仓库主要包含：

- `src/kg_adapt/`: KG-ADAPT 的核心实现，包括 KG 构建、D/U 路由、POMDP 编译与规划。
- `experiments/`: 长时序对比实验、Detic 感知实验、消融实验脚本。
- `data/task/`: 任务与场景配置。
- `data/kg_snapshots/`: 一部分可直接复现的 KG 快照结果。
- `epog-main/`: 保留了运行基线所需的 EPoG 代码，但不提交其虚拟环境和模型权重。

这个仓库准备上传到 GitHub 时，策略是：

- 保留源码、配置、实验脚本、小体积任务数据和论文草稿。
- 不提交虚拟环境、临时日志、PDF、第三方大仓库和模型权重。
- 用脚本和文档说明如何把缺失依赖重新下载回来。

## 仓库外的大文件

以下内容不会上传到 GitHub：

- `Detic/`: 第三方感知仓库，按需克隆。
- `POMDPPlanners/`: 第三方 POMDP 规划库，按需克隆，并自动打一个兼容性补丁。
- `Detic/models/detic_swinb.pth`: Detic 权重。
- `models/all-MiniLM-L6-v2/`: sentence-transformers 模型。
- `.venv/`、`epog-main/.venv/`、`temp/`、本地 PDF 和中间记录文件。

详细说明见 [docs/DOWNLOADS.md](docs/DOWNLOADS.md)。

## 快速开始

```bash
git clone https://github.com/LKmubihei/KG_POMDP.git
cd KG_POMDP

# 1. 安装当前仓库的 Python 依赖
uv sync

# 2. 下载未纳入仓库的第三方依赖和模型
bash tools/setup_external_deps.sh

# 3. 可选：安装额外依赖
uv pip install -e POMDPPlanners
uv pip install -e epog-main
```

如果你需要运行 Detic 感知实验，还需要继续按照 [Detic 官方安装文档](https://github.com/facebookresearch/Detic/blob/main/docs/INSTALL.md) 安装它的编译依赖和 `detectron2` 相关环境。`tools/setup_external_deps.sh` 只负责把 Detic 源码和权重放到正确位置。

## 常用命令

```bash
# 单元测试
pytest

# 长时序对比实验
DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python \
  experiments/long_horizon_comparison.py --task prepare_breakfast --scenes 4,69,134

# Detic 感知实验
DISPLAY=:0 PYTHONPATH=src:epog-main .venv/bin/python \
  experiments/detic_perception_experiment.py --real-llm
```

## 推荐上传内容

首次推到 GitHub 时，建议重点提交这些目录和文件：

- `src/`
- `experiments/`
- `tests/`
- `conf/`
- `schema/`
- `data/`
- `epog-main/`（仅代码）
- `paper/`
- `tools/`
- `pyproject.toml`
- `uv.lock`
- `README.md`
- `README_CN.md`
- `docs/DOWNLOADS.md`
- `third_party/patches/`

## 说明

- `epog-main/` 当前保留在仓库中，是因为其源码本身体积不大，删除后反而会增加环境恢复成本。
- `Detic/` 和 `POMDPPlanners/` 没有直接纳入仓库，是为了避免嵌套 Git 仓库和大文件提交问题。
- `POMDPPlanners` 需要应用一个很小的兼容性补丁，脚本会自动处理。
