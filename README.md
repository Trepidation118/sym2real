# README

## 项目简介

本仓库用于课程实践：在**纯仿真**条件下复现“符号回归主干 + 轻量残差 + MPPI”的自适应控制路线，并与常见 NN 主干对比。

## 依赖

* Python ≥ 3.10
* JAX（与本机 CUDA 版本匹配）
* MuJoCo / `mujoco-python`
* PySR
* NumPy / Matplotlib / SciPy / tqdm

> 提示：首次运行 PySR 会构建搜索器；MuJoCo 需配置好动态库路径。

## 快速开始

1. 创建并激活环境（示例）：

```bash
conda create -n sym2real python=3.10
conda activate sym2real
pip install mujoco mujoco-python pysr jax numpy matplotlib scipy tqdm
```

2. 按“收数据→拟合主干（SR）→放入MPPI→再收数据→少样本残差适配”的循环运行你现有脚本；如需保存图表或日志，请在**既有结构**下新增子目录。

## 版权与致谢

本实践的核心思路与大量实现工作来源于**原始开源项目**：`generalroboticslab/sym2real`。
在此向原项目的作者与贡献者致以诚挚感谢；本仓库仅为学习目的的**仿真级复现与对比**，不包含也不替代原项目的全部功能与实验。
原项目地址：`https://github.com/generalroboticslab/sym2real`（请以原仓库为准获取最新代码、数据与文档）。
