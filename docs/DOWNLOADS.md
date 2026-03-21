# 大文件与第三方依赖下载说明

为了把仓库干净地上传到 GitHub，以下内容不直接提交：

| 内容 | 原因 | 获取方式 |
|---|---|---|
| `Detic/` | 第三方仓库，且含大模型权重 | 运行 `bash tools/setup_external_deps.sh` |
| `POMDPPlanners/` | 第三方仓库，且是嵌套 Git 仓库 | 运行 `bash tools/setup_external_deps.sh` |
| `Detic/models/detic_swinb.pth` | 单文件很大 | 运行 `bash tools/setup_external_deps.sh` |
| `models/all-MiniLM-L6-v2/` | 预训练模型目录较大 | 运行 `bash tools/setup_external_deps.sh` |
| `.venv/`、`epog-main/.venv/` | 本地环境，不应提交 | 本地自行创建 |
| `temp/`、PDF、日志 | 中间产物 | 运行实验时自动生成 |

## 一键恢复

```bash
bash tools/setup_external_deps.sh
```

这个脚本会做四件事：

1. 克隆 `Detic`
2. 克隆 `POMDPPlanners`
3. 给 `POMDPPlanners` 自动打兼容性补丁
4. 下载 Detic 权重和 `all-MiniLM-L6-v2` 模型

## 手动恢复

如果你想手动执行，命令如下：

```bash
# 1. 第三方仓库
git clone https://github.com/facebookresearch/Detic.git
git -C Detic checkout 436cda2a2347df60a7c66daca0e8c59f93dc5e79

git clone https://github.com/yaacovpariente/POMDPPlanners.git
git -C POMDPPlanners checkout 05bf1f9d82a2e888b17cac2976b7229889f89fbe
git -C POMDPPlanners apply third_party/patches/pomdpplanners-policy-import.patch

# 2. Detic 权重
mkdir -p Detic/models
curl -L \
  https://dl.fbaipublicfiles.com/detic/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth \
  -o Detic/models/detic_swinb.pth

# 3. all-MiniLM-L6-v2
python - <<'PY'
from sentence_transformers import SentenceTransformer
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").save(
    "models/all-MiniLM-L6-v2"
)
PY
```

如果本地没有 `sentence_transformers`，可以在安装好环境后再执行上面的 Python 命令。

## 额外说明

- `POMDPPlanners` 的补丁很小，只是让 `pkg_resources` 缺失时返回 `"unknown"`，避免导入失败。
- `Detic` 的源码会下载到仓库根目录下的 `Detic/`，这样现有导入路径不需要改。
- `all-MiniLM-L6-v2` 默认下载到根目录 `models/`，与当前实验脚本保持一致。
