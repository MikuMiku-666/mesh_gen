# PyTorchEMD：PyTorch 2.3 / PPU-ZW810E 编译

针对用户提供的环境：`PT`、PyTorch `2.3.0`、CUDA 兼容版本 `12.3`、`CUDA_HOME=/usr/local/PPU_SDK/CUDA_SDK`、设备 `PPU-ZW810E`。

只提供代码与命令；尚未实际编译或在 PPU 上验证。CUDA_HOME 有值只能证明路径被识别，仍需该目录中存在 PPU SDK 的 nvcc wrapper 和开发头文件。

## 同步后执行

在服务器已有 PT 环境中执行以下命令。下载、编译文件均保存在已忽略的 `references/`，不升级 PyTorch，不安装 NVIDIA CUDA，不修改训练数据和权重。

```bash
conda activate PT
cd /mnt/data/lzy/workspace/mesh_gen

export CUDA_HOME=/usr/local/PPU_SDK/CUDA_SDK
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

"$CUDA_HOME/bin/nvcc" --version
mkdir -p references
git clone https://github.com/daerduoCarey/PyTorchEMD.git references/PyTorchEMD

python tools/prepare_pytorch_emd_ppu.py \
  --repo references/PyTorchEMD --build --check --device cuda:0
```

如果该目录已是之前克隆的原始仓库，跳过 `git clone`，直接运行适配命令。脚本不做联网下载。默认 SDK 路径与用户的实际输出一致，编译架构参数为 `8.0`，构建并行数为 4（可用 `--jobs 2` 降低）。`--device` 只影响验证使用哪张卡，编译本身不要求运行模型。

默认只适配源码；`--build` 才编译，`--check` 才运行验证。因此可以分开排查：

```bash
python tools/prepare_pytorch_emd_ppu.py --repo references/PyTorchEMD
python tools/prepare_pytorch_emd_ppu.py --repo references/PyTorchEMD --build
python tools/prepare_pytorch_emd_ppu.py --repo references/PyTorchEMD --check --device cuda:0
```

成功验证会输出 `"status": "passed"`、实际加载的扩展文件路径及检查结果。仅导入成功不能证明计算正确。验证使用同位置点集和沿单轴平移 1 米的点集，核对每点平方运输代价分别约为 0 和 1，并检查双向输入梯度、非默认计算流以及 17/512 两种点数。这是编译和通路检查，未证明与 NVIDIA 版在真实数据上数值完全一致；正式对照还应使用相同真实点云核对两种设备的误差。

## 适配范围

来源为 [PyTorchEMD 上游仓库](https://github.com/daerduoCarey/PyTorchEMD)。补丁仅修改以下接口和边界处理：

- 去除旧 THC / CUDAApplyUtils 头文件依赖，使用现代 Tensor、检查和 CUDA 错误处理接口。
- 使用当前输入设备的 guard 和 PyTorch 当前 CUDA stream；前向和反向均处理。
- 保护原内核在无效线程上提前读取 `ratioL[k]` 的位置，不改变有效点的计算。

匹配流程、平方距离代价和原有近似算法保留。输入点集的大小不是由安装脚本决定。原实现的非等点数质量比例还存在整数除法等历史行为；本次不修改这些算法细节，不把它当作任意不同点数下规范化 OT 的可靠替代。

脚本在覆盖前校验所有预期接口，仅适配已知源码结构；原文件备份为 `cuda/emd_kernel.cu.mesh_gen_original`，版本与前后 SHA256 写入 `.mesh_gen_emd_patch.json`。重复执行会校验并复用同一补丁。若上游结构或已打补丁的文件发生变化，脚本报错，请使用新目录检查，不自动覆盖未知改动。

## 在项目中使用

目前项目的 `--mmwaveflow-emd-repo` 只接到额外的 `--mmwaveflow-512` 对照分支。安装扩展不会改变自有数据的变点数评测，也不会自动加入 EMD 指标。若做 mmBody 论文协议对照，可在离线评测命令中显式增加：

```text
--mmwaveflow-512 \
--mmwaveflow-emd-repo references/PyTorchEMD \
--mmwaveflow-require-emd
```

这组参数会额外进行 512 点重采样和固定 512 点生成，独立于主变点数结果。不要为自有数据的常规评测添加这组参数。扩展算法可接受的输入形状与项目当前选用的评测协议是两件事。

## 常见错误

- `THC/THC.h`、`AT_CHECK` 错误：确认执行过本项目适配脚本，编译的是 `references/PyTorchEMD` 中的源码。
- `nvcc` 不存在：需要 PPU SDK 的开发工具链；不要用 NVIDIA Toolkit 替换当前 SDK。
- `undefined symbol`：确认使用 PT 环境中的同一个 Python 编译和运行，并加载脚本打印的这个目录中的扩展。
- 编译成功但运行异常：保留编译输出和完整 traceback。接口适配并不保证当前 PPU SDK 支持原内核的全部行为。

补丁逻辑的回归命令（在服务器执行）：

```bash
python -m pytest -q tests/test_prepare_pytorch_emd_ppu.py
```

官方依据：[PPU 编译器及 nvcc wrapper](https://help.aliyun.com/zh/document_detail/3030344.html)、[PPU 编译架构兼容说明](https://help.aliyun.com/zh/document_detail/2864720.html)、[上游编译入口](https://github.com/daerduoCarey/PyTorchEMD/blob/master/setup.py)。
