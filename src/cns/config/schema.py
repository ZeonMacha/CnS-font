"""Typed project configuration schemas (Single Source of Truth)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class CanvasConfig:
    """Shared UPEM <-> pixel coordinate contract across training, inference, vectorization, and QA."""

    canvas_size: int = 256
    padding: float = 96.0
    upem: int = 1000
    cjk_ascender: int = 880
    trunc_px: float = 16.0

    @property
    def em_ratio(self) -> float:
        return float(self.upem) / float(self.upem + 2.0 * self.padding)

    @property
    def span_upem(self) -> float:
        return float(self.upem + 2.0 * self.padding)

    @property
    def upem_per_px(self) -> float:
        return self.span_upem / float(self.canvas_size)


@dataclass
class PathsConfig:
    skip_otf: str = "inputs/FOT-SkipPro-B.OTF"
    noto_sans: Optional[str] = None
    tg_dir: str = "inputs/data_v2/tg8105"
    ids_path: str = "inputs/data_v2/ids.txt"
    policy_tsv: str = "inputs/data_v3/variant_policy.tsv"
    human_sample_otf: str = "inputs/manual_review/CnS-Font-Human-sample.otf"
    dist_dir: str = "dist"
    artifacts_dir: str = "artifacts"
    archive_dir: str = "archive"


@dataclass
class ModelConfig:
    arch: str = "transformer_v46"
    in_channels: int = 5
    d_model: int = 768
    n_transformer_layers: int = 4
    n_heads: int = 12
    dropout: float = 0.1
    mc_dropout: float = 0.08
    max_shift_px: float = 14.0
    use_radical_mask: bool = True
    use_local_attn_32: bool = True
    use_skip_warp: bool = False
    noto_weight: Optional[int] = 300


@dataclass
class VectorizerConfig:
    name: str = "single_pass"
    fit_tol_u: float = 2.2
    smooth_iters: int = 4


@dataclass
class QASettings:
    detail_qa: bool = False
    repair_phantoms: bool = True
    drop_speckles: bool = True
    canvas_size: int = 384


@dataclass
class InferenceConfig:
    batch_size: int = 8
    bmp_dir: str = "artifacts/bmp"
    bmp_ext: str = "png"
    bmp_size: int = 256
    bmp_binary: bool = False
    bmp_dw: float = 0.0
    bmp_ru: float = 40.0
    bmp_mc: bool = False
    bmp_jitter: bool = False
    bmp_samples: int = 1
    seed: Optional[int] = None
    sinks: List[str] = field(default_factory=lambda: ["bitmap"])


@dataclass
class TrainConfig:
    batch_size: int = 16
    stage1_epochs: int = 5
    stage2_epochs: int = 15
    stage1_lr: float = 1.5e-4
    stage2_lr: float = 5.0e-5
    warmup_epochs: int = 2
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    val_target_size: int = 200
    radical_boost: float = 3.0
    extra_mix_ratio: Optional[float] = 0.22
    extra_loss_weight: float = 1.0
    extra_val_ratio: float = 0.10
    gap_boost: float = 4.5
    border_weight: float = 1.5
    fog_weight: float = 0.45
    uncert_weight: float = 0.08
    flow_tv_weight: float = 0.06
    flow_l2_weight: float = 0.005
    warp_align_weight: float = 0.0


@dataclass
class BuildConfig:
    batch_size: int = 16
    emit_full: bool = True
    version_prefix: str = "4.8.0"


@dataclass
class ProjectConfig:
    canvas: CanvasConfig = field(default_factory=CanvasConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    vectorizer: VectorizerConfig = field(default_factory=VectorizerConfig)
    qa: QASettings = field(default_factory=QASettings)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    build: BuildConfig = field(default_factory=BuildConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
