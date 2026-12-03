# CnS-

基于 [`inputs/FOT-SkipPro-B.OTF`](./inputs/FOT-SkipPro-B.OTF) 既有 **7,912 个原版汉字**，面向 **《通用规范汉字表》8,105 全集** 进行简体补全、大陆规范异体字重绘与原厂字形保护。

- **当前最新已构建版本**：`4.8.0-202612020238`（`GlobalGlyphTransformerV46` 5 通道 `radical_mask` + 32×32 局部注意力 + 单程 SDF→CFF 矢量化器 + 人工参考样本微调）

---

## 1. 最新终产物（`4.8.0-202612020238`）

| 产物 | 相对路径 | 说明 |
| :--- | :--- | :--- |
| 完整合并字库 | [`dist/CnS-SkipPro-B-4.8.0-202612020238-Full.otf`](./dist/CnS-SkipPro-B-4.8.0-202612020238-Full.otf) | `11.17 MB`，原厂基底 + `4,091` 缺字 + `934` 异体字，通规覆盖 **`8,095 / 8,105`**（L1 `3,493` / L2 `2,999` / L3 `1,603`），门禁通过率 `92.64%`，`HARD_KEEP_12` 逐点校验通过 |
| 独立缺字分卷 | [`dist/CnS-SkipPro-B-4.8.0-202612020238-Missing.otf`](./dist/CnS-SkipPro-B-4.8.0-202612020238-Missing.otf) | `1.88 MB`，`4,091` 个原字体缺失字形（`cmap ∩ FOT-SkipPro-B == ∅`） |
| 独立异体分卷 | [`dist/CnS-SkipPro-B-4.8.0-202612020238-SCVariants.otf`](./dist/CnS-SkipPro-B-4.8.0-202612020238-SCVariants.otf) | `470 KB`，`934` 个非豁免陆标异体字形（`cmap ⊆ FOT-SkipPro-B`） |

对应中间产物与诊断文件：

- **评测指标、训练日志与逐字清单**：[`artifacts/metrics/metrics-4.8.0-202612020238.json`](./artifacts/metrics/metrics-4.8.0-202612020238.json)、[`artifacts/metrics/train-log-4.8.0-202612020238.json`](./artifacts/metrics/train-log-4.8.0-202612020238.json)、[`artifacts/metrics/glyph-manifest-4.8.0-202612020238.json`](./artifacts/metrics/glyph-manifest-4.8.0-202612020238.json)
- **门控拦截待审字形（399 字）**：[`artifacts/review/needs-review-4.8.0-202612020238.otf`](./artifacts/review/needs-review-4.8.0-202612020238.otf)、[`artifacts/review/needs-review-4.8.0-202612020238.json`](./artifacts/review/needs-review-4.8.0-202612020238.json)

---

## 2. 目录结构与版本规范

所有历史文档、检查点、中间产物与终产物统一采用 **语义化版本号 + 构建时间戳** `x.y.z-buildtime`（`buildtime` 为 `YYYYMMDDHHMM`，东八区）。

```text
CnS-/
├── README.md                       # 项目总览与目录/版本索引
├── pyproject.toml                  # PEP 621 包配置（提供 `cns` CLI 与可编辑安装）
├── requirements.txt                # Python 依赖
├── configs/                        # [声明式配置] 支持 inherits 继承与 CLI 覆写
│   ├── default.yaml                # 全局默认路径、画布、训练/推理/QA 参数
│   ├── release-4.8.yaml            # 4.8 发布配置
│   └── bmp-sampling.yaml           # 直出位图 / 多样性抽样配置
├── inputs/                         # [原始输入] 仅存放原始源字体、人工参考样本与外部字表，保持原相对结构，严禁混入代码或产物
│   ├── FOT-SkipPro-B.OTF           # 基底原厂字体 (1000 UPEM, CFF, 7,912 CJK)
│   ├── data_v2/
│   │   ├── ids.txt                 # cjkvi-ids 拆字表（本地缓存，Git 忽略）
│   │   ├── mmh_dictionary.txt      # MakeMeAHanzi 字典（本地缓存，Git 忽略）
│   │   └── tg8105/                 # 《通用规范汉字表》一/二/三级字表 (3,500+3,000+1,605)
│   ├── data_v3/
│   │   └── variant_policy.tsv      # HARD_KEEP_12 原厂强锁定策略表
│   └── manual_review/
│       └── CnS-Font-Human-sample.otf  # 人工精修 81 字简体/异体参考字库（微调原始输入）
├── src/
│   ├── cns/                        # [核心包] 分层领域模块 + 可插拔切面管线（严禁依赖 legacy/scripts）
│   │   ├── config/                 # Typed Dataclass Schema + YAML 继承加载器
│   │   ├── runtime/                # ArtifactStore、SHA-256 血缘、EventBus、跨平台多进程
│   │   ├── geometry/               # 轮廓/绕向/布尔并、光栅化、骨架、SDF 原语
│   │   ├── fonts/                  # Noto 自动发现、HarfBuzz/CFF 提取、HARD_KEEP_12 不变量与打包
│   │   ├── linguistics/            # TG-8105、IDS 解析、变体分类器
│   │   ├── features/               # 4/5 通道去皮特征（无 torch）与双数据集加载器
│   │   ├── models/                 # 模型注册表、v4.5/v4.6 Transformer、v2 自描述 Checkpoint 协议
│   │   ├── losses/                 # 损失注册表与复合 SDF/雾化/不确定性损失
│   │   ├── vectorize/              # Vectorizer 协议与注册表（single_pass / marching_cubes）
│   │   ├── qa/                     # RepairPipeline、GatePipeline、StructuralGate、GlyphQAGateV46 与评分
│   │   ├── inference/              # 核心推理切面：Source → Perturbation → SDFPredictor → Aggregator → Multi-Sink
│   │   ├── pipelines/              # train / human_sample / build / sample / analysis 业务编排
│   │   └── cli/                    # 统一 `cns` CLI（bmp / sample / build / train / train-human / merge / compare / zoom / stats）
│   └── legacy/                     # [历史冻结] v1 / v2 / v3 / v4 / v45 归档实现
├── scripts/                        # [兼容入口] 薄包装脚本转发至 `cns` CLI，历史脚本归入 legacy/
│   ├── train/                      # v46_train.py, v47_train_human_sample.py
│   ├── build/                      # v46_build_tg8105.py, merge_fonts.py
│   ├── analysis/                   # v46_select.py, compare_versions.py, v46_zoom_compare.py, v46_manifest_family_stats.py 等
│   └── legacy/                     # 历史版本脚本 (v1/, v2/, v3/, v4/)
├── tests/                          # [回归测试] pytest 架构边界、不变量、Checkpoint、推理切面与 E2E 测试
├── docs/                           # [活跃文档] 技术报告（英文版 + zh/ 中文版）
│   └── paper/4.4.0-202611301630/
├── artifacts/                      # [活跃中间产物] 当前版本指标、清单、待审字形，以及运行期 checkpoints/analysis/bmp/logs/cache
│   ├── metrics/                    # 训练日志、汇总指标、逐字清单 (.json)
│   └── review/                     # 门控拦截待审字形 (.otf / .json)
├── dist/                           # [终产物] 当前最新可用成品字体 (.otf)
└── archive/                        # [历史归档] 已过时的历史规划、报告与各版本终产物/中间产物
    ├── docs/                       # 历史规划与过时审计/运行报告 (x.y.z-buildtime)
    └── releases/                   # 历史版本产物 (0.1.0 ~ 4.7.0，内分 dist/ 与 artifacts/)
```

---

## 3. 常用命令

```bash
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .

# 0. 查看统一 CLI 子命令
cns --help

# 1. 从模型 checkpoint 直出位图（可同趟同时扇出 NPZ 与诊断拼图，且自动从 v2 checkpoint 继承元数据）
cns bmp --config configs/bmp-sampling.yaml \
  --ckpt artifacts/checkpoints/zh-sdf-global-<semver>.pt \
  --chars "红级练计认议" --samples 3 --mc --jitter --consensus \
  --dump_npz artifacts/analysis/sample.npz \
  --contact_sheet_dir artifacts/analysis/sheets

# 2. 基于人工参考样本预检/建库/微调（默认读取 inputs/manual_review/CnS-Font-Human-sample.otf）
cns train-human --dry_run
cns train-human --noto_weight 300 --build

# 3. 直接调用双数据集训练器（输出 v2 自描述 checkpoint 至 artifacts/checkpoints/）
cns train --noto_weight 300 --use_radical_mask

# 4. 全量构建通规 8,105 分卷与合并字体（终产物输出至 dist/，指标至 artifacts/metrics/，待审至 artifacts/review/）
cns build --ckpt_path artifacts/checkpoints/zh-sdf-global-<semver>.pt --emit_full

# 5. 单独合并分卷字库并校验 HARD_KEEP_12 逐点一致
cns merge --emit_merged

# 6. 跨版本量化与可视化对比、逐字放大与部首统计（自动检索 dist/ 与 archive/releases/）
cns compare --a 4.6.0-202611270944 --b 4.8.0-202612020238
cns stats

# 7. 运行回归测试（无 GPU 环境自动跳过 CUDA/训练测试）
pytest -v

# （所有原有 `python scripts/{train,build,analysis}/*.py ...` 命令均保持向后兼容）
```

---

## 4. 文档与历史归档索引

### 活跃文档

- **技术报告（arXiv 格式，含 §7.1.4 修订）**：[English (`00_overview.md`)](./docs/paper/4.4.0-202611301630/00_overview.md) ｜ [中文版 (`zh/00_overview.md`)](./docs/paper/4.4.0-202611301630/zh/00_overview.md)

### 已归档历史版本（`archive/`）

| 版本号 (`x.y.z-buildtime`) | 里程碑摘要 | 归档产物目录 | 关联归档文档 |
| :--- | :--- | :--- | :--- |
| `0.1.0-202611212150` | M1 PoC（本地实验，Git 忽略） | `archive/releases/0.1.0-202611212150/` | — |
| `1.0.0-202611220037` | 局部 Patch-Conv SDF + PatchGAN，GB2312 补全 | [`archive/releases/1.0.0-202611220037/`](./archive/releases/1.0.0-202611220037/) | [`plan-1.0.0-202611212059.md`](./archive/docs/plan-1.0.0-202611212059.md) |
| `2.0.0-202611221507` | 矢量优先架构 + 通规 8,105 单包合集 | [`archive/releases/2.0.0-202611221507/`](./archive/releases/2.0.0-202611221507/) | [`plan-2.0.1-202611221123.md`](./archive/docs/plan-2.0.1-202611221123.md) |
| `3.0.0-202611222012` | 去皮 Sans Light、StructuralGateV3、104 母件库与双独立分卷 | [`archive/releases/3.0.0-202611222012/`](./archive/releases/3.0.0-202611222012/) | [`plan-3.0.0-202611221622.md`](./archive/docs/plan-3.0.0-202611221622.md)、[`manual-edit-guide-3.0.0-202611221936.md`](./archive/docs/manual-edit-guide-3.0.0-202611221936.md) |
| `4.0.0-202611231044` | 36M 全局上下文 Transformer SDF 初版与工程修正 | [`archive/releases/4.0.0-202611231044/`](./archive/releases/4.0.0-202611231044/) | [`summary-report-4.1.0-202611231429.md`](./archive/docs/summary-report-4.1.0-202611231429.md) |
| `4.1.0-202611231330` | 纯 v4 模式、`up0` 跳连升级、Eikonal/曲率损失与 Taubin 平滑 | [`archive/releases/4.1.0-202611231330/`](./archive/releases/4.1.0-202611231330/) | [`summary-report-4.1.0-202611231429.md`](./archive/docs/summary-report-4.1.0-202611231429.md) |
| `4.3.0-202611231622` | 移除 `Tier0_LocalInpaint`、全量直出 `Tier3` 与深度审计 | [`archive/releases/4.3.0-202611231622/`](./archive/releases/4.3.0-202611231622/) | [`audit-4.3.0-202611231740.md`](./archive/docs/audit-4.3.0-202611231740.md) |
| `4.4.0-202611231831` | Direct SDF Prediction Head（移除分段 `base_blend`） | [`archive/releases/4.4.0-202611231831/`](./archive/releases/4.4.0-202611231831/) | [`docs/paper/4.4.0-202611301630/`](./docs/paper/4.4.0-202611301630/00_overview.md) |
| `4.5.0-202611250054` | `wght=300` 对齐、`max_shift=14.0` 与 `StructuralGateV45` | [`archive/releases/4.5.0-202611250054/`](./archive/releases/4.5.0-202611250054/) | [`audit-progress-4.6.0-202611261612.md`](./archive/docs/audit-progress-4.6.0-202611261612.md) |
| `4.6.0-202611270944` | 5 通道 `radical_mask` + 32×32 局部注意力 + 单程矢量化器 + 纟/讠 伪标签微调 | [`archive/releases/4.6.0-202611270944/`](./archive/releases/4.6.0-202611270944/) | [`audit-progress-4.6.0-202611261612.md`](./archive/docs/audit-progress-4.6.0-202611261612.md)、[`run-report-4.6.0-202611280809.md`](./archive/docs/run-report-4.6.0-202611280809.md) |
| `4.7.0-202611282057` | 引入人工精修 81 字参考字库（`CnS-Font-Human-sample.otf`）微调 | [`archive/releases/4.7.0-202611282057/`](./archive/releases/4.7.0-202611282057/) | — |
