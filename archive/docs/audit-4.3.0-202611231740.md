> **[Archived Document | Version `4.3.0-202611231740`]** 原文件：`审计v4.md`（已过时归档，v4.0–v4.3 审计报告）。对应历史产物见 [`../releases/4.3.0-202611231622/`](../releases/4.3.0-202611231622/)，当前最新文档见 [`../../README.md`](../../README.md)。

# CnS v4.x（v4.0 → v4.1 → v4.3）全链路代码与产物深度审计报告

> **审计对象**：仓库 `new-achi-v4-t` 分支（基于 `origin/new-achi-v4-t = 1400242`，较 `main = 493dec8` 前进 7 个提交）
> **审计范围**：`src/v4/*`、`src/v3/*` 变更模块、`scripts/v4*`、`scripts/v41*`、`README.md`、以及 `outputs/` 与 `manual_review/` 中的全量指标、逐字清单与 OTF 实测数据。
> **环境声明**：
> - 本次审计时，仓库内尚未包含 v4.x 模型权重文件（`checkpoints/v4*_zh_sdf_global.pt` 均未入库，当前仅见 `v3_zh_sdf_light.pt` 等早期权重）；
> - 目标宿主机 **`arkciela@192.168.0.144`**（Windows / RTX 5070 Ti）当前会话不可达（预期夜间提供 v4.x 权重并恢复连通）。因此本文中所有指标与结论均严格来自**源码静态审计 + 仓库现有 v4/v41/v43 产物统计 + 本机 `NotoSansCJK-VF.ttc` / `FOT-SkipPro-B.OTF` 几何可达性实测**，需要依赖真实神经网络权重前向的特征图诊断留至第 6 节标准验证流程。

---

## 0. 核心结论摘要

1. **为什么移除 `Tier0_LocalInpaint` 后「子」字问题有所好转，但远未根治？**
   - **好转之处**：提交 `47593f5` 将 `SCVariants` 绕过 `Tier0_LocalInpaint` 直送整字 `Tier3_GlobalSDF`，并把低 Chamfer 字符的 `p95_limit` 从 `72.3` 放宽到 `92.0`。这消除了 `局部掩膜拼缝截断` 问题——典型如 **`孔`** 从 `v4.1` 的被拒恢复为连续无接缝输出（`p95 = 84.86`）；`SCVariants.otf` 中的微碎岛（`< 400 UPEM²`）也从 `v4.1` 的 `52` 个降至 `1` 个（只剩 `孩`）。
   - **未根治的深层根因**：
     1. **架构物理可达性封顶**：`GlobalGlyphTransformer` 的 `flow_head` 最大位移仅 `max_shift_px = ±8.0 px`（`≈ 37.25 UPEM`），而 SkipPro 原厂「子」部竖弯钩相对思源的位移 `p99` 高达 **`112–209 UPEM`**，有 **`14.0%–23.8%`** 的目标墨迹落在 8px 形变上限之外（若错用未设字重的 VF Thin 默认字重，比例更恶化到 **`23.2%–36.0%`**）；即便 `7a10117` 将 `active_gate` 膨胀为 `15×15 max_pool`（外扩 `+7px`），实测 **`子`（1,065 px）、`孑`（1,529 px）、`好`（795 px）、`仔`（710 px）、`孔`（287 px）** 仍有大量目标墨迹落在门控截断死区之外。
     2. **训练样本位置冲突与稀缺**：`FOT-SkipPro-B.OTF` 训练集中，上下结构底部的 `子` 有 **14 字**（其竖弯钩相对内收，`p99 = 102–126u`），而极端外弓的左偏旁 `⿰子` 仅有 **8 字**（`孔孖孜孤孩孫孺孾`）、右偏旁 `⿰*子` 仅有 **4 字**（`仔好孖耔`）。外弓稀疏样本在全局平均回归下被占比更高且紧贴输入的“直柱子”拉偏，形成**向思源直柱塌缩**。
     3. **`StructuralGateV3` 的「以直量弯」反向淘汰**：用原生 **SkipPro 真值** 过门控，**`子 (p95=137.8)`、`孑 (135.0)`、`仔 (116.0)`、`好 (95.3)`、`孔 (94.2)`、`孖 (119.6)` 全部 FAIL**！结果 `v4.3` 出现逆淘汰：**越忠实还原大弯钩越过不去（`孑 p94.25`、`好 94.25`、`仔 95.11` 被拦回原厂），把弯钩压直贴近思源的反而容易通过**；且 `p95_limit` 在 `chamfer = 28.0` 处存在**阶跃断崖**，直接把 `孖 (ch=28.02, p95=87.0)` 误杀。
     4. **v4 合成器缺少孤岛清理**：`7a10117` 只在 v3 `local_inpainter.py` 中加入了 `< 400 UPEM²` 碎点过滤，`src/v4/synthesizer_v4.py` 并未同步，导致 **`孩 (106.5 u²)`** 与 **`孓 (686.1 u²)`** 依然带着浮空黑点直接打进成品字体。
     5. **`v4.3` 上 `SCVariants` 整体被拦掉 28%（`369 / 1,320`）**：「子」字族 11 个 `SCVariants` 目标中仍有 **6 个（`孑 仔 好 孜 孖 孺`）被整字拦截回退**，通过的 `孔 孩 孚 孳` 与缺字 `孙 籽 孪 孢 孓` 仍不同程度扁直、歪挤或带碎点。

2. **代码链路存在 P0 级训练与环境缺陷**
   - **`Stage 1` 训练 100% 空转（零梯度死锁）**：`scripts/v4_train.py:198-206` 在 Stage 1 仅开放 `transformer / patch_conv / unpatch_conv` 梯度，冻结其余所有层（包括 `flow_head` 与 `refine_head`）；而 `src/v4/model_v4.py:219-228` 将这两个 head 末端**全零初始化**。于是前 5 轮中 `flow_px ≡ 0`、`delta_sdf ≡ 0`、Transformer 输出完全被零乘截断，`sdf_l1` 纹丝不动地卡在 `0.807`、`flow_tv == 0.0`。
   - **后处理 `zero_mid` 崩塌（`67.99% -> 19.18%`）**：`v4.3` Tier 3 共触发 `25,151` 次轮廓守卫回退，直线吸附留存仅 `479` 次（**`1.87%` 留存率**），近 81% 的合成字含中段弯曲/多余控制点。
   - **环境污染与 VF 字体兼容漏洞**：`README.md` 与 `scripts/v4*` 混入了协作者机器名 `llm24g`、RTX 4090 / 3060、`comfyui` Conda、不存在的 `safe_exec.py` 与 `/usr/share/fonts/.../NotoSansCJK-Regular.ttc`；而 **`arkciela@192.168.0.144`** 使用 `NotoSansCJK-VF.ttc`（`fvar` 默认 `wght = 100.0` Thin），若直接沿用 `weight=None` 默认逻辑，推理输入将暴瘦并恶化形变错位。

---

## 1. 版本演进总览与全量量化对比 (`v3.0 → v4.0 → v4.1 → v4.3`)

### 1.1 Git 提交历史与仓库产物盘点

`new-achi-v4-t` 在 `main`（`493dec8`）之上历经 7 次提交：

| 提交 | 说明 | 关键代码与产物变化 |
| :--- | :--- | :--- |
| `ef19850` | 推送 v4 | 新增 `src/v4/*`（36M 参数 `GlobalGlyphTransformer`）、`scripts/v4_*` 与初版产物；因 `sn_jp` 误用 `zh-Hans` 默认语言，导致 **`CnS-SkipPro-B-v4-SCVariants.otf` 为空（8.9 KB）** |
| `4d55056` | v4 工程修正 | 修复 `sn_jp` 语言绑定（改为 `weight=None`）；`ids.txt` URL 修正为 `cjkvi/cjkvi-ids`；新增 `src/v4/synthesizer_v4.py`（接管 Tier 3 全局合成）；更新 `curve_constrain.py` |
| `dffdbc8` | 推送 v4.1 | 默认纯 v4 模式（`--use_legacy_v3_tiers` 默认关，全部 `4,094` 缺字直入 Tier 3）；`up0` 改为 `128→256` 带 `f0` skip；加入 Eikonal + Curvature Loss + Taubin 弧平滑；产出 `v41` 系列字体 |
| `7a10117` | 修正训练掩码 | `model_v4.py`：`delta_scale` `0.95 → 1.5`，`active_gate` 改为 `15×15 max_pool` 膨胀；`losses_v4.py`：`flow_tv_weight` `0.08 → 0.02`，`flow_l2_weight` `0.01 → 0.002`；`v4_train.py` 新增 `--resume`；`local_inpainter.py` 加入 `<400u²` 碎点过滤；新增 `v41_pipeline.py` 并修改 `README.md` |
| `47593f5` | 移除 v3 `Tier0_LocalInpaint` 干扰 | `v4_build_tg8105.py` 纯 v4 模式不再调用 `Stage 0a/0b` 与 `Tier 1`，所有 `SCVariants` 全部直射 Tier 3；`structural_gate.py:233` 在 `chamfer<=28.0` 且漏失率 `<=0.15` 时将 `p95_limit` 从 `72.3` 提至 `92.0` |
| `e8d2001` | 推送 v4.3 | `v41_pipeline.py` 增加 `train` 子命令（从零重训 5+35 轮）；产出 `v43` 三套 OTF、`v43_metrics.json`、`v43_train_log.json` 及 `compare_v42_vs_v43.png`（注：`v42` 无独立产物文件入库） |
| `1400242` | 推送 v4.3 待审字形 | 补交 `manual_review/v43_needs_review.json` 与 `v43_needs_review.otf`（精确 `374` 字：`SCVariants 369` + `Missing 5`） |

### 1.2 全库量化指标与轮廓质量对比（实测统计）

数据来源：`outputs/{v3,v4,v41,v43}_metrics.json`、`outputs/{v3,v4,v41,v43}_glyph_manifest.json` 与对输出 OTF 孤岛面积脚本实测。

| 指标项 | `v3` (`493dec8`) | `v4` 修正版 (`4d55056`) | `v4.1` (`dffdbc8`) | `v4.3` (`e8d2001`) | 趋势与审计信号 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 缺字打包数 / 目标数 | `4,088 / 4,106` | `4,105 / 4,106` | `4,094 / 4,101` | `4,096 / 4,101` | 覆盖率稳定在 `99.8%–99.9%` |
| 缺字中 `Tier3` 占比 | `55.5%` (`2,268`) | `51.7%` (`2,122`) | **`100%`** (`4,094`) | **`100%`** (`4,096`) | 放弃 `MasterDirect` 与 `Tier1/2` |
| 异体打包数 / 目标数 | `1,183 / 1,422` | `1,110 / 1,323` | `1,031 / 1,323` | **`951 / 1,320`** | **`v4.3` 异体交付量骤降 232 字** |
| 异体 `Tier0` 占比 | `75.46%` | `76.27%` | `73.47%` | **`0.00%`** | `47593f5` 起全部转 `Tier3` |
| `keep_already_sc` | `726` | `871` | `871` | **`874`** | `p95=92` 导致 `耔/禘/次` 无声翻转 |
| `BlockedToReview` 总数 | `257` (Var `239` + Miss `18`) | `214` (Var `213` + Miss `1`) | `299` (Var `292` + Miss `7`) | **`374` (Var `369` + Miss `5`)** | **`27.95%` 的陆标异体被门控丢弃！** |
| 主要拦截原因分布 | `diff_zone=235`, `holes=18` | `diff_zone=213` | `diff_zone=289`, `p95=9` | **`diff_zone=367`, `p95=8`** | 纯模型无法攻克部件级 `diff_zone` |
| 门控通过率 `gate_pass_rate` | `95.35%` | `96.06%` | `94.49%` | **`93.10%`** | 逐代走低 |
| 合并库 TG-8105 覆盖 | `8,087 / 8,105` | `8,104 / 8,105` | `8,098 / 8,105` | `8,100 / 8,105` | `L1:3497 / L2:3000 / L3:1603` |
| 全量均值节点数 `on_curve_nodes` | `192.16` | `194.28` | `133.85` | **`129.80`** | `max_err=1.8–2.2` + Taubin 简化了曲线 |
| **`zero_mid`（无中段波浪点比例）** | **`67.99%`** (`3584/5271`) | `59.46%` (`3101/5215`) | **`21.42%`** (`1098/5125`) | **`19.18%`** (`968/5047`) | **严重退化：80.8% 生成字无纯直线段** |
| 直线吸附 vs 轮廓回退统计 | `snap=2,435 / rev=15,698` | `snap=1,420 / rev=15,033` | `snap=554 / rev=26,939` | `snap=501 / rev=26,867` | **`Tier3` 吸附留存率仅 `1.87%`** |
| 输出 `< 400 u²` 微碎岛（Missing / Var） | `13` / `149` | — | `19` / `52` | **`4` (`塆询谌馕`) / `1` (`孩 106.5`)** | 接缝碎岛锐减，但 Tier3 未过滤漏网 |
| 输出 `400–700 u²` 碎点（Missing / Var） | `3` (`孓 540.6`等) / `25` | — | `7` / `3` | `3` (`孓 686.1, 犷 418.5, 酃 637.7`) / `1` (`冱 481.0`) | **`孓` 浮空噪点至今仍在** |

### 1.3 训练日志核心对比 (`v41_train_log.json` vs `v43_train_log.json`)

两份日志均记录：`GlobalGlyphTransformer`（`36,009,700` 参数、`batch_size=16`、`decoder_version='v41'`、`resumed_from=None`，总训练时长 ~55 min：`3301.5s` vs `3311.6s`）。

| 阶段 / 轮次 | `v4.1` 指标 | `v4.3` 指标 | 异常诊断 |
| :--- | :--- | :--- | :--- |
| **Stage 1 Ep 1** | `sdf=0.80826`, `iou=0.60896`, **`flow_tv=0.0`** | `sdf=0.80787`, `iou=0.60873`, **`flow_tv=0.0`** | **完全零梯度** |
| **Stage 1 Ep 5 (终)** | `sdf=0.80856`, `iou=0.60867`, **`flow_tv=0.0`** | `sdf=0.80692`, `iou=0.60953`, **`flow_tv=0.0`** | 5 轮损失无任何下降，`303s` 纯空转 |
| Stage 2 Ep 1 | `sdf=0.62563`, `iou=0.65901`, `flow_tv=0.02915` | `sdf=0.62144`, `iou=0.65816`, `flow_tv=0.02331` | 解冻后才真正开始收敛 |
| **Stage 2 Ep 35 (终)** | `sdf=0.13928`, `grad=0.00578`, `cldice=0.02408`, `iou=0.78384`, `eik=0.02672`, `curv=0.18432`, **`flow_tv=0.00135`** | **`sdf=0.13086`**, `grad=0.00527`, `cldice=0.02247`, `iou=0.78523`, `eik=0.01624`, `curv=0.18249`, **`flow_tv=0.04457`** | `7a10117` 下调 flow 正则后，**`flow_tv` 终值飙升 `33×`**，形变场明显粗糙/震荡 |

---

## 2. 「子」字族在移除 `Tier0_LocalInpaint` 后为何好转但未根治

### 2.1 移除 `Tier0_LocalInpaint`（`47593f5`）解决了什么问题？

SkipPro-B 原厂「子」部最显著的设计语言是**极大跨度的 C 形向右外弓竖弯钩**（下文实测其骨架相对直体思源黑体向右外偏高达 `102–209 UPEM`）。

在 `v3 / v4 / v4.1` 中，大部分 `SCVariants` 走 `tier0_stage0b_local_inpaint_batch`（`src/v3/local_inpainter.py`）：
1. `_build_local_inpaint_masks` 只针对日标与陆标的骨架差异区 `D_jp ∪ D_sc`（`22u` 阈 + `34u / r1` 局部膨胀带）生成编辑掩膜 `m1 / m2`，再将原厂图 `sdf_orig` 与模型预测图 `sdf_pred` 按权重 `m1` 混合（`v4.0` 甚至还乘了 `0.92` 导致 8% 残影）；
2. 当右/左部件替换幅度大，或 SkipPro 外弓超出差分混合带时，**掩膜内的预测笔画与掩膜外的原厂外弓在边界发生几何错位**，矢量化后形成明显的**断裂缺口、对角锯齿或孤立碎斑**（最典型的即 `v3 / v4` 的 **`孑`** 竖弯钩中段锯齿断裂，及 `v4.1` 多达 `52` 个 `<400u²` 的接缝碎屑）。
3. 提交 `47593f5` 将 `SCVariants` 彻底摘除 `Stage 0a/0b` 直连整字 `Tier3_GlobalSDF`，并追加 `p95_limit = 92.0` 放宽条文：
   - **正面效果**：消除了局部与全局轮廓的混合接缝。以 **`孔`** 为例，在 `v4.1` 中卡在 `p95 = 72.5` 被拒；在 `v4.3` 改为整字 `Tier3` 后以 `p95 = 84.86 <= 92.0` 通过，肉眼可见原本断续锯齿的竖弯钩恢复为光滑连续曲线。全库 `SCVariants` 中的 `<400u²` 微碎岛由 `52` 个直接降到 **`1` 个**。

### 2.2 「子」字族跨版本实测全景（未根治的直接证据）

下表汇总 TG-8105 中典型「子」字族字符的原厂门控体检结果、以及 `v3 → v4.1 → v4.3` 的真实流向与产物尺寸（均来自脚本实测 `FOT-SkipPro-B.OTF`、`NotoSansCJK-VF.ttc@wght=300/400`、`*_glyph_manifest.json` 及输出 OTF）：

| 汉字 (编码/等级) | SkipPro 原厂过 Gate? (`ch / p95 / 拒因`) | Noto JP vs SC 差分 (`dsc / djp`) | `v3` 结果 | `v4.1` 结果 | **`v4.3` 结果（现状与缺陷）** |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **`子`** (`5B50`, L1) | ❌ **原厂 FAIL** (`33.94 / 137.8`, `p95, strip`) | `0 / 0` | `KEEP_V1_V2` | `KEEP_V1_V2` | `KEEP_V1_V2`（因 `dsc=0` 豁免直留，**逃过自我封杀**） |
| **`孑`** (`5B51`, L2) | ❌ FAIL (`39.34 / 135.0`, `ch,p95,strip,diff`) | `77 / 75` | `Tier0_LocalInpaint` (`58.45`, 中段锯齿) | `Tier3` (`70.08`) | ❌ **REGRESSED 被拒** (`Blocked`: **`p95 = 94.25 > 92.0`**) |
| **`仔`** (`4ED4`, L1) | ❌ FAIL (`31.48 / 116.0`, `p95,strip,diff`) | `116 / 122` | ❌ Blocked (`diff_zone`) | `Tier3` (`71.40`) | ❌ **REGRESSED 被拒** (`Blocked`: **`p95 = 95.11`, `diff_zone`**) |
| **`好`** (`597D`, L1) | ❌ FAIL (`26.11 / 95.3`, `p95,diff`) | `119 / 159` | `Tier0_LocalInpaint` (`36.25`) | `Tier3` (`65.25`, **被拉直压扁**) | ❌ **REGRESSED 被拒** (`Blocked`: **`p95 = 94.25`, `diff_zone`**) |
| **`孖`** (`5B56`, L3) | ❌ FAIL (`34.81 / 119.6`, `p95,strip,diff`) | `53 / 60` | `Tier0_RegionInpaint` (`43.50`) | ❌ Blocked (`p95=79.1`) | ❌ **被悬崖误杀** (`Blocked`: **`ch=28.02 > 28.0`, `p95=87.0`**) |
| **`孜`** (`5B5C`, L2) | ❌ FAIL (`27.98 / 74.8`, `diff_zone`) | `48 / 61` | `Tier0_LocalInpaint` (`43.50`) | ❌ Blocked (`diff_zone`) | ❌ **被拒** (`Blocked`: `diff_zone(cov=0.47,res=0.44)`) |
| **`孺`** (`5B7A`, L2) | ❌ FAIL (`18.95 / 50.8`, `diff_zone`) | `45 / 60` | `Tier3` (`29.89`) | ❌ Blocked (`diff_zone`) | ❌ **被拒** (`Blocked`: `diff_zone(cov=0.44,res=0.16)`) |
| **`孔`** (`5B54`, L1) | ❌ FAIL (`26.95 / 94.2`, **`仅 p95 失败`**) | `170 / 170` | `Tier0_LocalInpaint` (`50.75`) | ❌ Blocked (`p95=72.5`) | ⚠️ `Tier3` 通过 (`ch=24.44, p95=84.86`)，接缝消失但外弓明显扁于原厂 |
| **`孩`** (`5B69`, L1) | ❌ FAIL (`25.58 / 71.4`, `diff_zone`) | `88 / 90` | `Tier0_LocalInpaint` (`61.94`) | ❌ Blocked (`diff_zone`) | ⚠️ `Tier3` 通过 (`p95=50.75`)，**OTF 含 `106.5 u²` 碎点岛** |
| **`孤`** (`5B64`, L1) | ❌ FAIL (`23.81 / 58.0`, `diff_zone`) | `105 / 104` | `Tier0_LocalInpaint` (`44.10`) | ❌ Blocked (`diff_zone`) | `Tier3` 通过 (`p95=58.0`) |
| **`孚`** (`5B5A`, L2) | ❌ FAIL (`30.46 / 82.7`, `p95,diff`) | `177 / 168` | `Tier0_RegionInpaint` (`36.25`) | `Tier0_LocalInpaint` (`50.75`) | ⚠️ `Tier3` 通过 (`p95=66.92`)，外弓直化偏向思源 |
| **`孳`** (`5B73`, L2) | ❌ FAIL (`14.80 / 49.1`, `diff_zone`) | `67 / 53` | `Tier0_LocalInpaint` (`36.25`) | `Tier0_LocalInpaint` (`36.25`) | ⚠️ `Tier3` 通过 (`p95=36.25`, **`mid=2`**)，底部扁直 |
| **`耔`** (`8014`, L3) | ✅ PASS (`21.43 / 87.0` 在 `v4.3` 下) | `26 / 22` | `Tier0_LocalInpaint` (`43.50`) | `Tier0_RegionInpaint` (`68.30`) | ⚠️ **`KEEP_ALREADY_SC`**（因 `p95_limit=92` 门控外泄无声退回保留） |
| **`孓`** (`5B53`, L2) | 缺字 (`orig=0`) | — | `Tier3` (`43.5`, `540.6u²` 碎点) | `Tier3` (`71.40`) | ❌ **`Tier3` 含 `686.1 u²` 浮空黑点** (`mid=3`)，捺画断短 |
| **`籽`** (`7C7D`, L1) | 缺字 (`orig=0`) | — | `Tier3` (`43.50`) | `Tier3` (`66.84`, `mid=3`) | ⚠️ `Tier3` (`ch=22.56, p95=73.4, mid=4`)，右旁「子」明显拉直 |
| **`孙`** (`5B59`, L1) | 缺字 (`orig=0`) | — | `Tier3` (`48.63`) | `Tier3` (`43.50`, `mid=2`) | ⚠️ `Tier3` (`ch=23.33, p95=72.03, mid=0`)，外弓曲线减弱 |
| **`孪`** (`5B6A`, L2) | 缺字 (`orig=0`) | — | `Tier3` (`36.25`) | `Tier3` (`45.85`, `mid=4`) | ⚠️ `Tier3` (`p95=59.05, mid=4`)，上「亦」下「子」均生硬歪斜 |
| `字/存/孝/学/季/孟/孕/孛/孥` | ✅ PASS (`p95 = 58.0–81.1`) | `0–5` | `KEEP` | `KEEP` | `KEEP`（原厂底部「子」较直，故通过） |

**触目惊心的事实**：在 `v4.3` 中，需要替换重绘的 11 个含「子」`SCVariants` 里，有 **6 个（`孑 仔 好 孜 孖 孺`，占比 54.5%）干脆没有进入成品 `SCVariants.otf`（被拦后在合并字库里直接漏出原厂日文或未改字形）**；而 `v4.1` 本尚能生成的 `好 / 孑 / 仔` 反而全部在 `v4.3` 退化为被拒；新放行的 `孩` 与缺字 `孓` 仍自带微碎浮空孤岛。

---

### 2.3 六大技术根因逐层拆解

#### 根因 1：模型结构的物理可达性封顶——`max_shift_px = 8.0` 与 `active_gate` 无法够到 SkipPro 外弓
在 `src/v4/model_v4.py:287-303` 中，生成网络的前向合成公式被严格约束在以思源输入 SDF 为锚点的邻域内：
```python
flow_px = self.max_shift_px * torch.tanh(self.flow_head(u0))   # max_shift_px = 8.0 px (≈ 37.25 UPEM)
warped_bases = self._warp_tensor(torch.cat([ch0, ch1], dim=1), flow_px)
union_dil = F.max_pool2d(union_sdf, kernel_size=15, stride=1, padding=7) # +7px (≈ 32.59 UPEM)
active_gate = torch.sigmoid((union_dil + 0.96) * 15.0)
pred_sdf = torch.clamp(base_blend + active_gate * delta_sdf, -1.0, 1.0)
```
在 `256×256` 画布（`padding=96`，对应 `1192 UPEM`）下，`1 px = 4.65625 UPEM`，`trunc_px = 16 px`（`≈ 74.5 UPEM`）：
- **扭曲上限死锁**：`flow_head` 最大只能将思源「子」的直立笔画搬移 `8 px = 37.25 UPEM`；
- **门控可写死区**：`union_sdf = max(ch0, ch1) ≈ -0.96` 处于 `trunc_px = 16 px` 外沿；虽 `7a10117` 通过 `15×15 max_pool` 向外扩了 `+7 px`，使 `active_gate` 总写入半径达到约 `16 + 7 ≈ 23 px`（`≈ 107 UPEM`），**只要 SkipPro 的外弓顶点距思源中心线超过 ~107 UPEM，`active_gate -> 0`，`pred_sdf` 被强制钳死回负值背景 `-1.0`**！

对 SkipPro-B 真值轮廓与 Noto 输入（`Regular wght=400` 及错配 `VF default wght=100`）进行像素级可达性实测结果如下：

| 字符 | 目标总墨迹像素 | 常规 `Regular 400` 输入：`active_gate` 外不可达像素 | 常规 `400`：目标墨迹 `> 8px` 形变上限占比 | 常规 `400`：骨架 `p99` 位移 | **`VF-100` 默认输入：`> 8px` 占比** | **`VF-100`：`gate` 外不可达像素** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`子`** | `12,240` | **`1,065 px`** (`8.7%`) | **`23.1%`** | **`182 u`** | `31.9%` | `1,150 px` |
| **`孑`** | `13,711` | **`1,529 px`** (`11.2%`) | **`23.8%`** | **`209 u`** | `35.5%` | `1,562 px` |
| **`好`** | `17,863` | **`795 px`** (`4.5%`) | **`14.0%`** | **`154 u`** | `23.2%` | `874 px` |
| **`仔`** | `15,907` | **`710 px`** (`4.5%`) | **`15.1%`** | **`149 u`** | `26.3%` | `893 px` |
| **`孔`** | `16,187` | **`287 px`** (`1.8%`) | **`16.9%`** | **`112 u`** | **`36.0%`** | `181 px` |
| **`孚`** | `15,337` | **`507 px`** (`3.3%`) | **`11.4%`** | **`140 u`** | `26.0%` | `531 px` |
| `字/学/李/存` | `14.9k–16.7k` | `157–383 px` | `7.4%–11.4%` | `102–126 u` | `17.0%–28.2%` | `268–421 px` |

这意味着：**即使给 `GlobalGlyphTransformer` 最完美的梯度，模型在物理结构上也画不完 `孑`（丢 1,529 px）和 `子`（丢 1,065 px）的完整外弓外缘**；网络只能在把弯曲幅度向思源侧回缩，以换取 `active_gate` 内的完整连续连通！

#### 根因 2：训练集内部正交冲突（「直柱下字底」稀释「极弯左右旁」）
按 `data_v2/ids.txt` 对 `FOT-SkipPro-B.OTF`（`0x4E00–0x9FFF` 训练集）中直接含「子」组件的汉字进行拆分统计：
- **上下结构底部 `*子`（`14` 字）**：`享 孕 字 孚 孛 季 孥 学 孳 孶 學 孿 斈 李` —— 多数结构压缩扁稳、`子` 接近垂直收拢（`字/学/李/存` 原厂直接通过 `StructuralGateV3`）；
- **左右偏旁 `⿰子`（仅 `8` 字）**：`孔 孖 孜 孤 孩 孫 孺 孾`；
- **左右偏旁 `⿰*子`（仅 `4` 字）**：`仔 好 孖 耔`；
- **TG-8105 缺字中直接含「子」需新造（`7` 字）**：`孙 孢 孪 孽 籽 虸 觃`。

在极度不平衡的样本比例下，加上 `Stage 1` 全局注意力热身失效（见 3.1 节），模型在端到端全局拟合时学到了一个“安全折中解”：只要输入局部出现「子」，预测输出就趋向于保守、微弯但靠内的折中曲率——于是底部字（`挛/孽/孚/孳`）能勉强对付，左右极端外弓字（`籽/孙/孔`）曲率不足，且在 `delta_scale=1.5` 放大残差后反而更容易产生边界噪点与 `flow_tv` 抖动（`0.00135 -> 0.04457`）。

#### 根因 3：`StructuralGateV3` 成为“直体警察”，反向淘汰高保真还原（且偶联污染分类器）
`StructuralGateV3`（`src/v3/structural_gate.py`）使用 **Noto Sans Light (`zh-Hans`)** 作为整个几何验收的参考标尺：
1. **真值自相矛盾**：如第 2.2 节表所示，SkipPro 原厂的 `子 (p95=137.8)`、`孑 (135.0)`、`仔 (116.0)`、`好 (95.3)`、`孔 (94.2)` 全部在 `Gate` 前落马！
2. **逆向选择（Reverse Selection）**：模型生成得越像 SkipPro 原厂大弯钩，它的 `p95` 就越接近 `95–138`，直接撞上 `p95 <= 92.0` 的天花板被拦截；相反，**像 `v4.1 好 (p95=65.25)`、`v4.3 孚 (66.92)`、`v4.3 孳 (36.25)` 这样钩被大幅拉直的妥协结果，反而顺畅拿高分过检！**
3. **阶跃阈值悬崖 (`structural_gate.py:233`)**：
   ```python
   p95_limit = 92.0 if (chamfer <= 28.0 and miss_sc <= 0.15 and miss_cand <= 0.15) else 72.3
   ```
   `v4.3` 的 **`孖` 实测 `chamfer = 28.02`，`p95 = 87.0`**——仅仅超过 `28.0` **`0.02 UPEM`**，`p95_limit` 就从 `92.0` 断崖跌回 `72.3`，把本来放行标准下的 `87.0` 拦截淘汰！
4. **分类器与门控硬耦合**：`variant_classifier.py:217` 调用同一份 `gate.check(skip_ext.get_cmds(ch), ...)` 来判决原厂是否需要进入 `SC_VARIANT`（`KEEP_ALREADY_SC`）。结果 `47593f5` 为了让 `孔` 过门控而修改 `p95_limit = 92.0`，同时**连带导致 `耔`（`ch=21.43, p95=87.0`）、`禘`、`次` 3 个字在分类阶段无声跳变为 `KEEP_ORIG`**，不再重绘！

#### 根因 4：Tier 3 孤岛滤波缺失，碎点直接注入成库
Commit `7a10117` 在 `src/v3/local_inpainter.py:855-880`（`_assemble_blended_islands`）中针对混合阶段孤立碎斑增加了面积 `< 400 UPEM²` 且不与膨胀 `SC ref` 相交的清理逻辑；但是 `src/v4/synthesizer_v4.py` 在实现纯 Tier 3 向量化后处理 `vectorize_and_constrain()` 时**遗漏了该逻辑**。
结果实测：
- **`CnS-SkipPro-B-v43-SCVariants.otf` 中，`孩` 带有 `106.5 u²` 碎点岛**（与主轮廓完全脱离）；
- **`CnS-SkipPro-B-v43-Missing.otf` 中，`塆 (270.7)、询 (123.5)、谌 (374.6)、馕 (37.5)`** 全数携小于 `400 u²` 碎点出厂；
- **`孓` 的漂浮碎点达 `686.1 u²`**（`isls = [266056.0, 686.0]`），即使单纯引入 `< 400 u²` 阈值也依然无法拦截，需要叠加「与参考骨架距离过远/孤立小岛面积占比」综合过滤。

#### 根因 5：`diff_zone` 对左右异形组合的 28% 拦截率
在没有部件级 `Stage 0a`（如 `SkipPro` 原生供体拼接 `子 + 攵/需/瓜/亥`）与 `Tier 1` 兜底的情况下，`孜 / 孺 / 好 / 仔` 要凭一次全字推理同时把非目标部件画准、且把目标异形部件的 `D_jp` 残留降到 `res_djp <= 0.35`（`cov_dsc >= 0.62`）。而 `ZHSDFSynthesizerV4` 的三次重试参数 `attempts = [(0.0, 40.0), (-0.04, 43.0), (0.05, 37.0)]` 只是全局字重/均径微调，无法修补跨偏旁骨架结构错位——直接造成 **`v4.3` 上 `369 / 1,320`（`27.95%`）`SCVariants` 全军被阻（`diff_zone` 占 367 例）**。

#### 根因 6：`no_snap_mask` 参照错位与 98.13% 轮廓回退毁掉 `zero_mid`
`optimize_synthesized_contours_v3`（`src/v3/curve_constrain.py:184`）以**直体思源 `ref_sc_cmds`** 为输入构建 `no_snap_mask`（检测 `6°–42°` 曲率点再膨胀 `28u`），但在实际应用到 SkipPro 弯曲字形（如 `子` 外弓 vs 思源直立）时，两者的弯曲段坐标并不对齐；与此同时，只要任何直段微调导致整圈闭合轮廓与原始拟合之间 **双向 Hausdorff `> 4.5 UPEM` 或面积相对变化 `> 1.8%`**（在 `256×256` 下 `1px = 4.656u`，单像素微调极易超过 `4.5u`！），守卫便会触发 `reverted_cnt += 1` 将**整条闭合轮廓完全退回**至 `_fit_unconstrained_contour`。

实测全库 `v4.3` Tier 3 (`5,047` 字)：**`reverted_contours = 25,151`，`snapped_contours = 479`（直线吸附留存率仅为 `1.87%`）**！退回后的 `_fit_unconstrained_contour`（`curve_constrain.py:150-168`）用 `max_err = 1.8` 的三次 Bézier 拟合**所有**轮廓段（包括本该零控制点的横竖直边），导致全库 `zero_mid` 从 `v3` 的 `67.99%` 断崖跌至 `19.18%`。

---

## 3. v4 全链路代码逐模块深度审计

### 3.1 缺陷总表（按严重度分级）

| 优先级 | 所在文件与位置 | 缺陷名称 | 现象与量化危害 |
| :---: | :--- | :--- | :--- |
| **P0** | `scripts/v4_train.py:198-206` vs `src/v4/model_v4.py:219-228` | **`Stage 1` 零初始化冻结死锁** | Stage 1 冻结了全零初始化的 `flow_head` 与 `refine_head[-1]`，导致 Transformer 的 `d(loss)/d(θ) ≡ 0`，`v4.1` & `v4.3` 前 5 轮损失停在 `0.807`、纯白训 `303s` |
| **P0** | `src/v4/dataset_v4.py:141`、`scripts/v4_build_tg8105.py:89`、`scripts/v4_evaluate.py:103` | **`NotoSansCJK-VF.ttc` 默认 `weight=None` 错配** | VF 字体 `fvar` 默认 `wght = 100.0` (Thin)，并非训练所用的 Regular `400`；实测使 `子` 超限比例由 `23.1%` 恶化到 `31.9%`、`孔` 由 `16.9%` 恶化到 `36.0%` |
| **P0** | `src/v4/dataset_v4.py:108,303` vs `scripts/v4_train.py:166` | **缓存命名缺权重标识 & `holdout` 集合分裂** | `.npy` 缓存 `tag` 仅含 `n{len(holdout)}_s{S}`，换字体/换字重会静默读错旧缓存；`v4_train.py` 留存 `26` 字而 `dataset_v4/evaluate` 为 `28` 字（多 `龙丝`） |
| **P1** | `src/v4/model_v4.py:287-303` | **`max_shift=8px` 与 `active_gate` 死区上限** | 可达边界锁定在 `~107u` 内，物理截断 `孑 (1,529px)`、`子 (1,065px)`、`好 (795px)` 等大幅外弓 |
| **P1** | `src/v4/synthesizer_v4.py:114-188` | **无孤岛清除 + `ok_raw` 跳过平滑** | 未同步 `local_inpainter.py:855-880` 的碎点过滤，漏出 `孩 106.5u²` / `孓 686.1u²`；`ok_raw` 回退直接吐出未经 Taubin 滤波的毛糙线段 |
| **P1** | `src/v3/structural_gate.py:233` vs `src/v3/variant_classifier.py:217` | **28.0u 阶跃悬崖 & Gate/Classifier 耦合** | `chamfer=28.02` 误杀 `孖`；修改 Gate 参数无声改写 `KEEP_ALREADY_SC`（`耔/禘/次`）；真值原厂过不了门导致逆淘汰 |
| **P1** | `src/v3/curve_constrain.py:171-283` | **98.13% 轮廓回退导致 `zero_mid` 降至 19.18%** | `max_hausdorff=4.5u` 小于 `256` 画布 1 像素 (`4.656u`)，触发几乎所有轮廓回退到自由三次 Bézier，直边长出冗余点 |
| **P1** | `scripts/v4_evaluate.py:104,199,223` | **评测盲区 (`n_eval=14`, `leak_ratio=null`)** | `holdout` 中 14 个简体字不在 SkipPro 内被跳过；`_has_weight` 遇到静态 Regular/Bold TTC 返回 `False` 导致 `outputs/v4_eval_report.json` `leak_ratio` 全为 `null` |
| **P2** | `src/v4/losses_v4.py:69-70,251-290` | **`flow_tv` 正则失衡 & 未使用的死代码** | `flow_tv_weight` 降至 `0.02` 后 `v4.3` 终值反弹 `33×` (`0.04457`)；`OCRClassifierHead` 死代码（训练从未调用且含 `3060/4090` 注释） |
| **P2** | `scripts/v4_build_tg8105.py:122-135` | **纯 v4 模式无效组件初始化** | 纯 v4 模式下仍耗时构建实际不再使用的 `DonorBankV3` 与 `AtomicStrokeAssemblerV3`（注：`manual_review/v43_needs_review.*` 已于 `1400242` 补齐入库） |
| **P2** | `src/v4/model_v4.py:4-31` | **头部文档与实际架构脱节** | 注释仍写 `~30M`、旧版 `Up0 s2->4x` 及旧公式，实际参数为 `36,009,700` (`v41`) |

### 3.2 各模块细节证据补注

- **`scripts/v4_train.py` 与 `src/v4/model_v4.py` 的梯度死锁机理**：
  - `model_v4.py:219-228` 初始化 `self.flow_head.weight = 0, bias = 0`，`self.refine_head[-1].weight = 0, bias = 0`。
  - 于是 Stage 1 中任意输入经过任何更新后的 `transformer / patch_conv / unpatch_conv` 得到改变的 `spatial` → `u3..u0`，但进入 `flow_head(u0)` 恒输出 `0`，`warped_bases` 恒等于原输入的 `[ch0, ch1]`；进入 `refine_head([u0, warped_bases])` 最后一层亦恒输出 `[0, 0]`，即 `alpha_uni ≡ 0.5`、`delta_sdf ≡ 0`、`pred_sdf ≡ clamp(0.5*(ch0+ch1), -1, 1)`。
  - **数学结果**：$\frac{\partial \mathcal{L}}{\partial \text{transformer}} \equiv \mathbf{0}$。实测 `v41_train_log.json` 与 `v43_train_log.json` 的 Stage 1 Epoch 1–5 均完美印证这一点。
- **`scripts/v4_evaluate.py` 的度量失效**：
  - `holdout` 设为 28 字（`志洳菜嘉改栅畴逡红语银饭伞丌习乡卫专书东言直令骨微道龙丝`），因 `110: if not skip_ext.has_char(ch): continue`，**14 个需要缺字补全的简体字（`红语银饭伞丌习乡卫专书东龙丝`）在评估中被全部跳过**，导致 `outputs/v4_eval_report.json` 实际上只测了 14 个原厂已有字（`n_eval = 14`），无法反映 Missing 生成器对简体部件的真实泛化力！
  - 此外，`_has_weight(noto_sans)` 仅检测 `"fvar" in TTFont`（第 204 行），在原作者机器的静态 `NotoSansCJK-Regular.ttc` 上必然返回 `False`，从而跳过 `sn620` 计算，造成 `v4_eval_report.json` 中 14 个字的 `leak_ratio` 全为 `null`。

---

## 4. 协作者环境污染清查与 `arkciela@192.168.0.144` 标准化改造方案

### 4.1 仓库中的协作者环境硬编码污染清单

分支 `new-achi-v4-t` 中混入了协作者本地调试节点（`llm24g`、RTX 4090 / 3060、`comfyui` Conda 环境、Ubuntu 系统路径 `/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc` 以及仓外脚本 `safe_exec.py`），逐项清查如下：

| 文件与行号 | 污染 / 硬编码内容 | 对当前环境运行的影响 |
| :--- | :--- | :--- |
| `README.md:27-46` | 顶部工作流重写为基于 `v41_pipeline.py` 调度 `llm24g`（RTX 4090 / `comfyui` Conda），覆盖了 `v3.0` 原生执行逻辑 | 误导后续操作人员使用不存在的节点与 Conda 环境 |
| `scripts/v41_pipeline.py:5,35-38,91-93,168,231,293,296,305` | `HOST="llm24g"`、`CONDA_ENV="comfyui"`、`REMOTE_ROOT="~/cns_font"`、`NOTO_REMOTE="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"`；通过 `[sys.executable, str(ROOT / "safe_exec.py"), ...]` 远程执行 | **直接报错中断**：仓库根目录下不存在 `safe_exec.py`；主机名、路径与 Linux 静态 TTC 路径均不适配 `192.168.0.144` |
| `scripts/v4_deploy.py:3,19-21,59,103,141` | 硬编码 `llm24g`、`~/miniconda3/.../conda activate comfyui`、`~/cns_font`、`RTX 4090`；同步列表中还缺少 `src/v4/synthesizer_v4.py` | 目标机为 Windows venv，无 Conda/Linux `~/cns_font`，且部署文件不全 |
| `scripts/v4_deploy_test.py:3,19-21,84` | 同上，硬编码 `llm24g` / `comfyui` / `4090` | 不可在 `192.168.0.144` 执行 |
| `scripts/v4_setup_remote.sh:3,7` | 注释指导运行仓外 `safe_exec.py llm24g -e comfyui`，硬编码 `~/cns_font` | 无法适配 Windows 宿主机 |
| `scripts/v4_download_ids.py:7` | 硬编码 Linux 绝对路径 `out_path = "/home/llm24g/cns_font/data_v2/ids.txt"` | 在任何非 `llm24g` 机器上直接 `FileNotFoundError` |
| `scripts/v41_compare_tags.py:53,100-102` | `--noto_sans` 默认 `/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc`，且 `ImageFont.truetype` 未做 VF 变体轴设置 | Windows 无此路径；若传入 VF 会以最细字重 `100` 渲染对照图 |
| `scripts/v41_render_compare.py:7` / `v41_render_radicals.py:14` / `v4_check_font.py:6-7` / `v4_test_dataset.py:11` | 硬编码 `/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc`（及 `Bold.ttc`） | 跨平台运行失败，无命令行参数覆盖（除 `v4_test_dataset.py` 无 CLI 解析外均写死常量） |
| `scripts/v4_scale_test.py:2` / `v4_vram_test.py:4` / `src/v4/losses_v4.py:257` | 注释与说明绑定 `4090` / `3060` 异构节点 | 仅文档误导，需清理 |

### 4.2 向 `arkciela@192.168.0.144` 主环境标准化对齐规范

与仓库既有主环境脚本规范（如 `scripts/train_gpu_5070ti.py`、`scripts/v3_train_and_ablate.py:66` 及 Plan 3.0 执行宿主机配置）保持一致，后续所有训练、生成与评估脚本应统一围绕以下单一真实环境构建：

| 环境维度 | 标准化设定（`arkciela@192.168.0.144`） |
| :--- | :--- |
| **SSH 目标与硬件** | `arkciela@192.168.0.144`（Windows 宿主机，NVIDIA **RTX 5070 Ti**） |
| **远端工作根目录** | `G:\llm\from-127\CnS-` |
| **Python 运行时** | `G:\llm\from-127\.venv\Scripts\python.exe`（纯 venv，不依赖 Conda / `comfyui` / `safe_exec.py`） |
| **思源无衬线底库路径** | `G:\llm\from-127\fonts\NotoSansCJK-VF.ttc`（及本机 `/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc`） |
| **VF 字重参数关键约束** | 1. **推理现有 v4.x 权重（Phase A 过渡阶段）**：必须给全链路显式传入 `--noto_weight 400`，确保输入密度严格对齐原权重训练分布（Regular）；<br>2. **Phase B 按 Plan 3.0 重训阶段**：按设计回归去皮轻骨架 `--noto_weight 300`（Sans Light），并在数据集缓存命名中显式嵌入字重（如 `v4_full_w300_...`）。 |
| **脚本跨平台约定** | 所有脚本通过 CLI `--noto_sans`（支持环境变量 `CNS_NOTO_SANS` 兜底）+ `Path(__file__).resolve().parents[1]` 定位；调度工具直接用标准 OpenSSH `ssh` / `scp`（支持 `scp` 到 `G:/llm/from-127/CnS-/...` 或 `git pull` 同步）。 |

---

## 5. 分阶段修复方案

### Phase A：免重训快速修复（不改权重结构，拿到 v4.x 权重即可立即对比 A/B）

> **适用范围**：今晚拿到协作者提供的 `v4.x` checkpoint 后，仅修改推理策略、门控、后处理与环境适配即可在 `192.168.0.144` 上跑通并立即验证改善幅度。

1. **恢复“选择性混合分流”以治标止损 `SCVariants`（保连续 + 提覆盖）**
   - 保留 `v4.3` 不再对任意整字套用 `Stage 0b` 混合掩膜（继续彻底避免 `Tier0_LocalInpaint` 边界断齿），但针对 **`Stage 0a` 纯矢量手术（`tier0_stage0a_vector_surgery`）与选择性 `Tier 1` 原生部件拼接** 予以恢复——尤其是 **`FOT-SkipPro-B.OTF` 自带原生 `子`、`孔`、`仔`、`孤`、`孩`、`孺` 等整部件供体**！
   - 当左/右旁异形区（如 `孜`、`孺`、`好`、`仔`）可通过原生/Donor 精准替补时优先走纯矢量，仅把无法原生组合的送入 `Tier3_GlobalSDF`，避免 `369 / 1,320 (28%)` 异体被整字重绘并拦截报废。
2. **修复 `ZHSDFSynthesizerV4` 的孤岛清理与 `ok_raw` 路径**
   - 把 `src/v3/local_inpainter.py:855-880` 的 `< 400 UPEM²` 且零重叠滤除逻辑抽成公共辅助函数，接入 `src/v4/synthesizer_v4.py`（立即消灭 `SCVariants` `孩 106.5u²` 与 `Missing` `塆/询/谌/馕` 等 4 个噪点）；
   - 对类似 **`孓 (686.1u²)`** 的较高面积游离斑点，追加**最大不连通孤岛与膨胀参考骨架最小距离校验**（如小岛面积 `< 1,000 u²` 且距参考骨架中心最近距离 `> 35u` 时强制剔除）；
   - 将 `synthesizer_v4.py:173-175` 的 `ok_raw` 兜底改为先经过 `_fit_unconstrained_contour`（含 Taubin 平滑），禁止未经平滑的粗糙锯齿多边形直接过门。
3. **解耦 `StructuralGateV3` 与 `variant_classifier`，消除“直体警察”逆淘汰**
   - **消除 `28.0 UPEM` 阶跃悬崖 (`structural_gate.py:233`)**：改为随 `chamfer` 平滑过渡或明确对非异体区域的外弓偏移豁免，先释放 `孖 (ch=28.02, p95=87.0)`；
   - **区分「错字/残留」与「原生书法曲弓风格」**：在 `StructuralGateV3.check` 中，若目标含 `子` 族外弓部件，或对 `keep_already_sc` 判定独立建立轻量 `ClassifierConfig`（不随 `Gate` 参数微调而无声改变分类集合，防止 `耔/禘/次` 静默漂移）；更进一步，在评估 `好/孑/仔/孔` 的 `p95` 时，允许以 SkipPro 原生对应同族旁作为曲率包络上界参考，不再单边逼模型压直竖弯钩。
4. **修复 `optimize_synthesized_contours_v3` 的 98.13% 整圈回退 Bug**
   - 问题症结在于：`max_hausdorff_upem = 4.5` 在 `256` 分辨率下甚至低于 1 个采样像素（`4.656u`），且只要某一条直角拐角投影造成 1 处偏差 `> 4.5u`，整条封闭轮廓所有直边一并回退。
   - **改进**：(a) 分段级而非整圈级验证 Hausdorff / 角度偏差，只回退确实超标的弧段，保留通过直线核检验（`L >= 52u, max_perp <= 4.5u`）的横竖边为干净直线原语；(b) 将 `256` 画布下直线段局部允许阈值按像素精度上调至 `5.5–6.0u`（或先在 `3×` 上采样 SDF 轮廓空间稳健拟合直线再测 Hausdorff），把 `zero_mid` 从 `19.18%` 救回 `> 75%`。
5. **全脚本适配 `arkciela@192.168.0.144` 与 `--noto_weight`**
   - 给 `src/v4/dataset_v4.py`、`scripts/v4_train.py`、`scripts/v4_evaluate.py`、`scripts/v41_compare_tags.py` 统一补全 `--noto_weight` 参数支持（其中对 VF 字体在评测 `v4.x` 旧权重时务必传 `--noto_weight 400`），并修复 `v4_evaluate.py` 对静态 Bold/Regular 字体无法测 `leak_ratio` 的判断；
   - 将 `README.md` 顶栏与 `scripts/v41_pipeline.py` / `v4_download_ids.py` 等彻底迁回 `192.168.0.144`（`G:\llm\from-127\...`）原生 SSH/SCP + `.venv` 架构，去除对不存在 `safe_exec.py` 与 `llm24g / comfyui` 的全部硬编码。

### Phase B：结构与训练治本方案（彻底解决「子」字族形变塌缩与全局退化）

> **适用范围**：如需在 `192.168.0.144`（RTX 5070 Ti）上重训下一代权重（v4.4 / v5.0），从根上解决当前架构与损失瓶颈。

1. **修复 Stage 1 零梯度空转 Bug（`scripts/v4_train.py:198`）**
   - Stage 1 若要冻住底层特征提取器（CNN Encoder `stem / down1..down3`），**必须让 `transformer + patch_conv + unpatch_conv + up3..up0 + flow_head + refine_head` 一同保持 `requires_grad = True`**（或为 `flow_head / refine_head` 设非零初始化 / 独立更高学习率），保证 Transformer 自第 1 轮起就拿到非零梯度并承担大跨度部件感知任务。
2. **打破 `±8px` Flow 与 `active_gate` 物理天花板**
   - 将 `max_shift_px` 从 `8.0` 适度放宽至 **`14.0–16.0 px`**（约 `65–75 UPEM`），并把 `active_gate` 的膨胀核扩大至 `25×25` 或按骨架局部可达半径动态缩放（也可配合辅助 **局部非截断前景加权 Loss** 替代硬 `active_gate` 乘性抹零），使模型真正有物理表达空间覆盖 `孑 (p99=209u)`、`子 (182u)`、`好 (154u)` 的极端弯钩而不丢边角像素。
3. **解决左右旁/底部「子」样本失衡与输入风格统一**
   - 对训练集中仅占 8+4 字的极端书法外弓 `⿰子 / ⿰*子` 及其同类强曲率偏旁实施 **过采样（Oversampling，如 3×–4×）或位置敏感加权**，防止被底部 14 字直柱「子」平均化拉偏；
   - 统一回归 Plan 3.0 的 **`NotoSansCJK-VF.ttc --noto_weight 300`（Sans Light）** 重新制表建缓存，并将字重与字体哈希写入缓存文件名（`tag = f"v4_{font_stem}_w{weight}_n{len(holdout)}_s{canvas_size}"`），同时统一 `v4_train.py`、`dataset_v4.py`、`v4_evaluate.py` 的 28 字（及额外强曲率探索）Holdout 集。
4. **重新标定 Flow 正则强度与补全微调验证体系**
   - 在放宽 `max_shift_px` 后恢复合理的 `flow_tv_weight`（建议回测 `0.05–0.08` 区间，修正 `v4.3` 上 `flow_tv` 飙升 33 倍至 `0.04457` 的形变场抖动），并在每轮训练结束增加 Holdout 验证日志与组件级监控指标。

---

## 6. 今晚取得 v4.x 权重并连通 `arkciela@192.168.0.144` 后的执行清单

待获得 v4.x `.pt` 权重且 `192.168.0.144` 上线后，建议严格按以下顺序开展实证验证：

1. **权重入位与基线一致性核验**：
   - 将权重放置于 `arkciela@192.168.0.144` 的 `G:\llm\from-127\CnS-\checkpoints\`（确认是 `v4.1` 还是 `v4.3` checkpoint，通过 `ZHSDFSynthesizerV4` 自动识别 `decoder_version`）；
   - 确认远端 `G:\llm\from-127\fonts\NotoSansCJK-VF.ttc` 与 `.venv\Scripts\python.exe` 可正常访问。
2. **补齐「VF Regular 400 vs VF Default 100」前向探针实验（首要排查）**：
   - 专门针对 **「子」字族全集（含 `子 孑 孓 孔 仔 好 孚 孜 孖 孤 孩 孺 孙 孪 孢 籽 孳`）** 运行一次轻量推理探针脚本，同时导出模型的中间张量：**`flow_px` 幅度场、`active_gate` 掩膜、`base_blend` 与 `delta_sdf` 叠加前后零等值线**；
   - 定量核对：究竟有多少占比的外弓缺失来自 `--noto_weight` 默认 `100`（如直接误用 VF 时）、有多少来自 `active_gate` 截断、有多少来自模型自身在 `base_blend + delta_sdf` 上就已经把 `子` 往思源方向压直、又有多少是过不了 `StructuralGateV3`。
3. **重跑修复版 `v4_evaluate.py`（传入 `--noto_weight 400`）**：
   - 补算此前全部为 `null` 的 14 字 `leak_ratio`，并加入对原厂缺失简体偏旁字的伪合成可视化评估（不仅测这 14 个原厂已有字）。
4. **执行 Phase A A/B 测试**：
   - 应用第 5 节 Phase A（选择性 `Stage 0a` / 孤岛清理 / 解耦去悬崖 Gate / 分段轮廓不盲目回退后处理）在 `192.168.0.144`（RTX 5070 Ti）重打包对比，检查：
     - `SCVariants` 拦截数能否从 **`369 (27.95%)`** 大幅回落；
     - `子` 字族 11 个异体中 `孑 / 仔 / 好 / 孖 / 孜 / 孺` 能否不再掉进 `BlockedToReview`；
     - **`孩 (106.5u²)` / `孓 (686.1u²)`** 及 `Missing` 中 4 个微碎点是否全部清零；
     - 全库 `zero_mid` 是否从 **`19.18%`** 恢复到 **`> 70%`** 水平。
5. **决策是否启动 Phase B 重训**：
   - 若探针显示 `v4.3` 模型在 `Tier 3` 纯 Missing 字（`籽 孙 孪 孢 孓`，无原厂可借用）上的 `active_gate` 死区与“直柱折中”依然无法接受，则在 RTX 5070 Ti 上直接启动 Phase B（修复 Stage 1 冻结 + 扩大 Flow/Gate 上限 + `--noto_weight 300` Light 重构 + 稀有 `⿰子 / ⿰*子` 过采样）完成根本性重训。
