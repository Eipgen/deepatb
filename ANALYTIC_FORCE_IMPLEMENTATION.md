# DeePaTB 解析力实施方案

## 当前实施状态

`analytic_force` 分支已经完成当前仓库能够独立交付的部分：

- 严格解析 Amesp 能量、密度矩阵和 `Cartesian Force`，缺失字段不再静默返回零；
- 生成 `dm_eig.npy` 和冻结密度解析导数 `grad_vx.npy`；
- 生成并校验 `f_base.npy`、`f_ref.npy` 和 `l_f_delta.npy`；
- 启用能量—力联合训练，并在训练前强制校验力数据是否完整；
- 提供冻结密度力推理和总能量中心差分工具；
- 提供自洽修正势 `V_NN = dE_NN/dD` 的后端无关实现；
- 提供针对官网 2026-08-23 Amesp 二进制的版本锁定后 SCF 响应接口；
- 增加单元测试、真实 PySCF 积分有限差分测试和 Slurm GPU 验证。

当前 H₂ 端到端验证中，`grad_vx` 对真实 PySCF 投影积分的最大有限差分误差约为 `1.2e-10`。冻结密度 DeePaTB 力的键轴分量为约 `0.07151 Hartree/Bohr`，同一总能量的中心差分为约 `0.05584 Hartree/Bohr`；约 `0.01566 Hartree/Bohr` 的差异直接证明冻结密度结果不能冒充严格总能量导数，必须补上密度响应。

新增的实验性后 SCF 接口已经补上普通 aTB 密度对坐标的响应。H₂O 实测中，Python 描述符与 Amesp `.deephf` 的最大差异约为 `5.25e-6`；Amesp 解析响应力与密度有限差分最大差异约为 `1.56e-5 Hartree/Bohr`；基础力、ML 显式力和 ML 响应力之和与同一后 SCF DeePaTB 总能量中心差分的最大差异同样约为 `1.56e-5 Hartree/Bohr`，达到本方案 `< 1e-4 Hartree/Bohr` 的验收目标。

严格自洽总力仍需要 Amesp 在每轮 SCF 中接收 `V_NN`，并在解析梯度中加入 NN Pulay 项。仓库内仅包含 Amesp 可执行文件，没有该回调或可修改的当前 aTB SCF 源码，因此不能在 Python 后处理中伪装完成这一后端步骤。实际能力探测确认：

- 随仓库提供的 Amesp 2.1(dev) 会以 `Stop : error keyword: "deephf" in >ope!` 拒绝 `deephf on`；
- 官网 2026-08-23 更新的 `Amesp_2.1_dev.zip` 接受 `deephf on`，但要求方法名使用 `aTB1`/`aTB2`，不能继续使用旧别名 `aTB`；
- 新版实测会生成 `<stem>.deephf`，手册将该选项定义为 `Calculate the deepHF density project`；带 `force` 运行时仍只输出标准 aTB 梯度，没有 DeepHF/NN 梯度项；
- 新版的 DeePHF 专用符号只有 `deephf_project_` 和投影矩阵对角化例程，未发现向 SCF 注入外部修正势或加入 NN 梯度的公开 DeePHF 接口；但完整二进制内部已经包含 `cpscf_*`、`cpscf_add_lmat_*`、`cpscf_add_pmat_*`、`cpscf_3n_*` 和 `scc_atb_gradient_` 等例程，说明 Amesp 已具备 CP-SCF 和 aTB 梯度能力；
- GitHub 上公开的 Amesp 源码最后更新于 2016-11-01，尚不包含当前 aTB 实现，不能用于修改本仓库所依赖的 aTB SCF。

因此，`deephf on` 本身只能作为描述符一致性验证和更直接的 `dm_eig` 生成路径，不能视为严格自洽解析力接口。不过 Amesp 并不缺少响应求解器；`deepatb/amesp_response.py` 已通过版本锁定的 GDB 内存注入，把 ML 产生的 `W` 和 `L` 矩阵接入现有 TDA-aTB CPSCC/梯度路径，实现了后 SCF DeePHF 能量模型的实验性严格解析梯度。该实现仍不等于把 ML 势加入每轮 SCF 的自洽 DeePKS 模型。

## 1. 目标与范围

为 DeePaTB 增加原子力计算、力标签训练和推理接口，并最终实现与预测总能量严格一致、可用于结构优化和分子动力学的解析力。

建议分两个阶段实施：

1. **冻结密度解析力（MVP）**：固定 Amesp/aTB 密度矩阵，只计算投影描述符对坐标的显式导数。该方案可以在当前 Python 仓库内实现，用来打通数据、训练、推理和测试链路。
2. **自洽解析力（最终方案）**：把神经网络修正势加入 aTB 自洽场，在变分一致的总能量上计算解析梯度。这一阶段需要 Amesp 提供 SCF 和梯度接口，或者修改 Amesp 后端。

数值中心差分力应首先实现，并作为两个阶段共同的正确性基准。

## 2. 当前实现现状

当前程序已经具备以下基础：

- `Amesp/Bin/gamesp.py` 能从 Amesp 输出的 `Cartesian Force` 区域读取基础力。
- `job/01_prepare/03_get_aTB_decriptor.py` 能从 Amesp 密度矩阵生成 `dm_eig.npy`。
- 使用的 `deepks-kit` 训练器本身支持 `l_f_delta.npy`、`grad_vx.npy` 和 `force_factor`。

启动 `analytic_force` 分支前缺少的部分包括（前四项现已在阶段一完成）：

- 数据准备只生成能量标签，没有生成参考力、aTB 基础力和力差标签。
- 描述符生成阶段通过 `detach().cpu().numpy()` 切断了坐标导数链。
- 训练配置中 `force_factor: 0`，没有启用力损失。
- 能量推理脚本在 `torch.no_grad()` 中运行，只能输出能量。
- 当前仓库没有将神经网络修正势加入 Amesp 自洽场的接口。

## 3. 数学定义

当前 DeePaTB 总能量可表示为：

\[
E(R)=E_{\mathrm{aTB}}(R,D)+E_{\mathrm{NN}}(\lambda(P(D,R)))+E_{\mathrm{atom}}
\]

对原子 \(A\)，投影密度矩阵和描述符定义为：

\[
P_A=O_A^T D O_A
\]

\[
\lambda_A=\operatorname{eigvalsh}(P_A)
\]

其中：

- \(R\) 是原子坐标；
- \(D\) 是 Amesp 输出的 AO 密度矩阵；
- \(O_A\) 是 AO 基与原子投影基之间的重叠矩阵；
- \(\lambda_A\) 对应当前保存的 `dm_eig`；
- \(E_{\mathrm{atom}}\) 是元素能量常数，对坐标的导数为零。

冻结密度近似下的神经网络修正力为：

\[
F_K^{\mathrm{NN}}
=
-\frac{\partial E_{\mathrm{NN}}}{\partial\lambda}
\frac{\partial\lambda}{\partial R_K}
\]

总力为：

\[
F_K^{\mathrm{DeePaTB}}
=
F_K^{\mathrm{aTB}}+F_K^{\mathrm{NN}}
\]

## 4. 阶段一：冻结密度解析力

### 4.1 建立数值差分基准

新增一个总能量中心差分工具，例如：

```text
job/03_force/check_force_finite_difference.py
```

对每个原子和笛卡尔分量计算：

\[
F_{Kx}^{\mathrm{FD}}
=
-\frac{E(R+\delta e_{Kx})-E(R-\delta e_{Kx})}{2\delta}
\]

建议默认参数：

```text
delta = 1e-4 ~ 1e-3 Bohr
```

中心差分需要大约 \(6N\) 次额外能量计算，速度较慢，但实现简单，适合作为解析力的回归测试和符号、单位基准。

### 4.2 生成描述符坐标导数

扩展 `job/01_prepare/03_get_aTB_decriptor.py`，在现有投影重叠积分基础上增加导数积分：

```python
ipovlp = gto.intor_cross("int1e_ipovlp", mol, pmol)
```

在固定密度矩阵 \(D\) 时：

\[
\frac{\partial P_A}{\partial R_K}
=
\frac{\partial O_A^T}{\partial R_K}DO_A
+
O_A^TD\frac{\partial O_A}{\partial R_K}
\]

然后通过投影密度矩阵本征值的雅可比构造：

\[
\mathrm{grad\_vx}_{KxAv}
=
\frac{\partial\lambda_{Av}}{\partial R_{Kx}}
\]

建议从作者修改版 `deepks-kit/deepks/scf/grad.py` 移植并整理以下函数：

- `t_batch_jacobian`
- `t_make_grad_pdm_x`
- `t_make_grad_eig_x`

生成的数据格式应与 `deepks-kit` 的 `Reader` 保持一致：

```text
grad_vx.npy: (nframe, natom_raw, 3, natom, nproj)
```

当前体系使用 `nproj = 108`。`grad_vx` 的存储量按 \(O(N^2 n_{proj})\) 增长；对于较大体系，应支持逐体系生成、分批读取，必要时评估使用 `float32`。

### 4.3 生成力标签

新增：

```text
job/01_prepare/05_get_delta_force.py
```

每个体系保存：

```text
f_base.npy       Amesp/aTB 基础力
f_ref.npy        MP2、CCSD(T) 或其他参考方法的力
l_f_delta.npy    f_ref - f_base
```

形状统一为：

```text
(nframe, natom, 3)
```

必须统一数据约定：

```text
坐标：Bohr
能量：Hartree
力：Hartree/Bohr
```

`Amesp/Bin/gamesp.py` 中已有一次负号转换，因此实现时必须通过单原子位移测试确认 Amesp 输出的是力 \(-\partial E/\partial R\) 还是梯度 \(\partial E/\partial R\)。解析失败时应抛出异常，不能继续使用默认全零数组。

### 4.4 启用能量—力联合训练

修改 `job/02_train/train_input.yaml`：

```yaml
data_args:
  batch_size: 1
  group_batch: 16
  extra_label: true
  f_name: l_f_delta
  gvx_name: grad_vx

train_args:
  energy_factor: 1.0
  force_factor: 0.1
```

力权重需要根据能量和力标签的数量级调节，不能只根据总损失数值判断。训练和验证日志应分别报告：

- 能量 RMSE/MAE；
- 力分量 RMSE/MAE；
- 每个体系的最大力误差。

网络修正力计算为：

```python
eig.requires_grad_(True)
energy_correction = model(eig)

dE_deig = torch.autograd.grad(
    energy_correction,
    eig,
    grad_outputs=torch.ones_like(energy_correction),
    create_graph=True,
)[0]

force_correction = -torch.einsum(
    "...bxap,...ap->...bx",
    grad_vx,
    dE_deig,
)
```

训练阶段必须使用 `create_graph=True`，因为力损失还需要继续对模型参数求导。

### 4.5 增加力推理接口

新增：

```text
job/02_train/get_deepatb_force.py
```

推理时不能使用当前能量脚本中的 `torch.no_grad()`。建议同时输出以下字段：

```text
energy_base
energy_correction
energy_total
force_base
force_correction
force_total
```

最终组合方式为：

```python
force_total = force_base + force_correction
```

元素常数能量不依赖坐标，因此不贡献力。

### 4.6 阶段一的限制

冻结密度版本没有包含：

\[
\frac{\partial E_{\mathrm{NN}}}{\partial D}
\frac{dD}{dR}
\]

因此，它不一定严格等于当前 DeePaTB 总能量的数值导数。在代码和文档中应称为“冻结密度解析修正力”，在完成有限差分验证之前，不应宣称其严格能量守恒。

## 5. 阶段二：自洽、严格解析力

### 5.1 构造神经网络修正势

直接对投影密度矩阵求导：

\[
G_A=\frac{\partial E_{\mathrm{NN}}}{\partial P_A}
\]

网络对 AO 密度矩阵产生的修正势为：

\[
V_{\mathrm{NN}}
=
\frac{\partial E_{\mathrm{NN}}}{\partial D}
=
\sum_A O_A G_A O_A^T
\]

应将其加入每轮 aTB SCF 的有效哈密顿矩阵：

\[
H_{\mathrm{eff}}
=
H_{\mathrm{aTB}}+V_{\mathrm{NN}}
\]

SCF 收敛后，密度矩阵是修正后总能量的驻点。这样可以通过变分条件处理密度响应，而不需要为每个坐标显式计算完整的 \(dD/dR\)。

### 5.2 严格解析梯度

严格力应由以下两部分组成：

1. 在修正后轨道和密度矩阵上的 aTB SCF 拉格朗日梯度；
2. 投影基随坐标变化产生的 NN 显式 Pulay 项。

NN 显式梯度为：

\[
\frac{\partial E_{\mathrm{NN}}}{\partial R_K}
=
\sum_A \operatorname{Tr}
\left[
G_A
\left(
\frac{\partial O_A^T}{\partial R_K}DO_A
+
O_A^TD\frac{\partial O_A}{\partial R_K}
\right)
\right]
\]

解析力取该梯度的负值。

### 5.3 Amesp 后端接口要求

Amesp 至少需要提供：

- 每轮 SCF 的 AO 密度矩阵；
- AO 基函数顺序、壳层和原子映射；
- AO—投影基重叠矩阵及其坐标导数；
- 向 SCF 有效哈密顿矩阵加入 \(V_{\mathrm{NN}}\) 的接口；
- 在核梯度中加入 NN Pulay 项的接口；
- 收敛后能量、密度和基础梯度的统一访问接口。

当前仓库不包含 Amesp SCF 源代码。如果现有 Amesp 二进制没有这些钩子，严格自洽版本不能仅通过 Python 后处理完成。

### 5.4 后 SCF CP-SCF/Z-vector 接入（已实现实验版）

二进制符号和运行信息表明，Amesp 内部已经实现 CP-SCF，而不是需要从零重写响应求解器。可复用的符号包括：

- `cpscf_close_`、`cpscf_open_`；
- `cpscf_add_lmat_*`、`cpscf_add_pmat_*`；
- `cpscf_3n_*`；
- `pre_mp2_cpscf_*`、`pre_tddft_cpscf_*`；
- `scc_atb_gradient_`。

二进制中还能找到 `Time of P,W,L for CPSCF` 和 `3N-CPSCF converged` 等运行信息。由此应将此前的结论修正为：**Amesp 不缺 CP-SCF 能力，当前缺少的是 DeePHF/ML 与现有 CP-SCF 模块之间的公开连接接口。**

对于保持普通 aTB 密度不变的后 SCF DeePHF 能量模型，现已实现以下流程：

1. Amesp 完成普通 aTB SCF，输出收敛轨道和密度；
2. Python 计算 ML 能量及 AO 修正势 \(V_{\mathrm{NN}}=\partial E_{\mathrm{NN}}/\partial D\)；
3. 用 Amesp 内部的 MO 系数构造：

   \[
   V_{\mathrm{NN}}^{\mathrm{MO}}=C^T V_{\mathrm{NN}} C
   \]

4. 在 TDA-aTB 已准备好响应矩阵、但尚未调用求解器的位置注入占据—占据的 \(W\) 块和占据—虚轨道的 \(L\) 块：

   \[
   W_{ij}\mathrel{+}=\frac{V_{ij}^{\mathrm{MO}}}{c_{\mathrm{TDA}}},
   \qquad
   L_{ia}\mathrel{+}=\frac{V_{ia}^{\mathrm{MO}}}{c_{\mathrm{TDA}}}
   \]

   其中 \(c_{\mathrm{TDA}}\) 直接读取 Amesp 运行时的 `atbctda`；当前 aTB1 实测值为 `1.15`。只注入 \(L_{ia}\) 会遗漏占据轨道正交约束对应的能量加权密度/Pulay 项，不能得到正确总响应。
5. Amesp 复用自身 CPSCC、哈密顿/重叠导数和 SCC/aTB 参数导数，完成响应梯度收缩；
6. 分别运行未注入和已注入的同一 TDA-aTB 梯度，两者力之差消去全部 TDA 激发态贡献，只保留线性的 ML 密度响应力；
7. 将该响应力与 Python 已实现的 ML 显式描述符/Pulay 力及 Amesp 基础力相加。

总力写为：

\[
F_{\mathrm{total}}
=F_{\mathrm{aTB}}
+F_{\mathrm{ML,explicit}}
+F_{\mathrm{ML,response}}
\]

当前实现等效于以下接口：

```text
Python -> Amesp：AO 基下的 V_NN
Amesp：变换到 MO 基，补充 W_ij 和 L_ia，调用已有 CPSCC 并完成响应梯度收缩
Amesp -> Python：Natom x 3 的 ML 响应梯度
```

官网二进制是静态可执行文件，没有共享库或输入关键词接口，因此实验版通过 GDB 在运行中写入矩阵。它只接受 SHA-256 为 `4e8656ab04c11914f65e2dd24177b9c1834012d6f2f176453f41d3f48aad58d6` 的已验证二进制；地址变化时直接拒绝运行。当前仅验证 `aTB1`、限制性闭壳层体系。该约束使错误显式暴露，但此路径仍属于版本相关的研究接口，不应替代 Amesp 官方 API。

该路线能得到第 1 种“后 SCF DeePHF 能量模型”的严格解析梯度，但不会把 ML 势加入 SCF，因此与第 2 种自洽 DeePKS 能量模型仍然不同。

### 5.5 当前阻塞项与恢复条件

截至 2026-08-26，官网新版 Amesp 的 `deephf on` 仍只公开导出密度投影描述符。标准运行未发现读取外部 \(L_{ia}\)/\(V_{\mathrm{NN}}\)、单独输出 \(P_{ia}\) 或输出 ML 响应梯度的关键词。实验性后 SCF 严格解析梯度已经通过版本锁定注入实现；后续仍有两项工程路线：

1. **后 SCF 正式接口**：获得当前 aTB 版本的源码或官方接口文档，把实验性注入替换为受支持的 \(W_{ij}\)/\(L_{ia}\)/\(V_{\mathrm{NN}}\) 输入和 ML 响应梯度输出；
2. **自洽 DeePKS 解析梯度**：获得向每轮 SCF 注入 \(V_{\mathrm{NN}}\) 以及向解析梯度加入 NN Pulay 项的回调或源码。

如果上述接口均不可获得，才需要在 Python 中重新实现 aTB CP-SCF/Z-vector，或改用具有公开响应接口的兼容后端。严格自洽阶段需要满足以下任一恢复条件后才能继续：

1. 获得当前 aTB 版本的 Amesp 源码，并允许修改 SCF 哈密顿矩阵构造与解析梯度；
2. 获得 Amesp 官方提供的外部势回调和梯度回调 API/ABI 文档及兼容二进制；
3. 改用一个完整公开 aTB SCF、轨道响应和解析梯度接口的后端，并完成与 Amesp 能量、AO 排序和参数的逐项一致性验证。

后端接通后，`deepatb/self_consistent.py` 已能计算 `E_NN` 和 `V_NN = dE_NN/dD`，可作为每轮 SCF 回调的 Python 侧核心。后端还必须返回修正后的收敛密度，并把 NN 显式 Pulay 项加入同一套解析梯度；只在 SCF 结束后修正一次能量或力不满足验收标准。

## 6. 测试与验收标准

### 6.1 单元测试

1. **描述符一致性**：Amesp `deephf on` 与 Python 生成的 `dm_eig` 在同一几何和密度下保持一致。
2. **密度导数测试**：任意对称扰动矩阵 \(H\) 应满足：

   \[
   \frac{E(D+\epsilon H)-E(D-\epsilon H)}{2\epsilon}
   \approx
   \langle V_{\mathrm{NN}},H\rangle
   \]

3. **固定密度几何导数测试**：`grad_vx` 收缩结果与固定密度的有限差分结果一致。
4. **符号和单位测试**：沿解析力方向做小位移时，总能量应下降。

### 6.2 集成测试

对小分子逐原子、逐分量比较解析力与总能量中心差分：

```text
目标最大分量误差：< 1e-4 Hartree/Bohr
```

同时检查：

- 总平移力 \(\sum_K F_K\) 接近零；
- 总转矩接近零；
- 原子重新排序后结果等价；
- CPU 和 GPU 计算结果一致；
- 近简并本征值附近不出现异常力尖峰；
- 结构优化过程中总能量稳定下降；
- 短时间 NVE 分子动力学中没有明显非物理能量漂移。

如果冻结密度解析力与总能量有限差分存在系统性差异，应记录为密度响应误差，不能通过调整符号或经验缩放掩盖。

## 7. 推荐实施顺序

- [x] 整理力、梯度、坐标和能量的单位及符号约定。
- [x] 实现总能量中心差分力，建立测试基准。
- [x] 生成 `f_base.npy`、`f_ref.npy` 和 `l_f_delta.npy`。
- [x] 生成并验证 `grad_vx.npy`。
- [x] 增加冻结密度力推理接口。
- [x] 打开 `force_factor`，完成能量—力联合训练。
- [x] 比较冻结密度解析力与总能量中心差分，量化密度响应误差。
- [x] 探测 Amesp 后端能力；确认 DeePHF 只公开提供密度投影，但 Amesp 内部已经包含 CP-SCF 和 aTB 梯度例程。
- [x] 通过版本锁定的 Amesp CPSCC 注入完成后 SCF 严格解析梯度，并通过总能量有限差分验证。
- [ ] 获得兼容后端后，将 \(V_{\mathrm{NN}}\) 耦合进 aTB SCF。
- [ ] 实现并验证自洽 NN Pulay 项，达到严格解析力验收标准。

## 8. 本机 GPU 运行方式

本机已确认安装 Slurm，可以用下面的命令检查 `srun` 是否可用：

```bash
command -v srun
srun --version
```

可以通过 `srun` 申请 GPU。交互式任务示例：

```bash
srun --partition=main \
     --gres=gpu:5090:1 \
     --cpus-per-task=4 \
     --mem=16G \
     --time=04:00:00 \
     --pty bash
```

进入分配的计算节点后，先检查 GPU：

```bash
nvidia-smi
```

然后激活带 CUDA PyTorch 和 modified deepks-kit 的 DeePaTB 环境并运行训练或测试：

```bash
conda activate <GPU版DeePaTB环境>
cd /path/to/deepatb/job/02_train
sh train_gpu.sh
```

也可以直接提交非交互式命令：

```bash
srun --partition=main \
     --gres=gpu:5090:1 \
     --cpus-per-task=4 \
     --mem=16G \
     --time=04:00:00 \
     bash job/02_train/train.sh
```

如果以后切换到其他集群或分区，可以覆盖：

```bash
--partition=<GPU分区名>
```

本机已经实际验证：`main` 分区可以申请 `gpu:5090:1`，分配到的设备为 NVIDIA GeForce RTX 5090。基础 Conda 环境安装的是 CPU 版 PyTorch，不能因为成功申请 GPU 就假定训练会使用 GPU；`cuda13` 环境中的 CUDA PyTorch 已通过力收缩和二阶反向传播测试。正式训练环境还必须安装 modified deepks-kit，并保持 `numpy==1.26.1`。

仓库提供的 `job/02_train/train_gpu.sh` 默认使用：

```text
partition=main
gres=gpu:5090:1
cpus=4
memory=16G
time=04:00:00
```

这些值可以通过 `SLURM_PARTITION`、`SLURM_GRES`、`SLURM_CPUS_PER_TASK`、`SLURM_MEM` 和 `SLURM_TIME` 环境变量覆盖。`train.sh` 会在日志中打印 PyTorch 版本、`torch.cuda.is_available()` 和实际设备，防止任务虽然申请了 GPU，却仍在 CPU 上运行。
