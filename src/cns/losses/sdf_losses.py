"""Composite SDF loss functions (v4.5 and v4.6 with gap/border/fog/uncertainty terms)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from cns.losses.registry import register_loss
from cns.models.blocks import warp_tensor


class SoftSkeletonize(nn.Module):
    """Differentiable iterative morphological thinning for soft-clDice."""

    def __init__(self, num_iter: int = 5) -> None:
        super().__init__()
        self.num_iter = num_iter

    @staticmethod
    def _soft_erode(img: torch.Tensor) -> torch.Tensor:
        p1 = -F.max_pool2d(-img, (3, 1), stride=(1, 1), padding=(1, 0))
        p2 = -F.max_pool2d(-img, (1, 3), stride=(1, 1), padding=(0, 1))
        return torch.minimum(p1, p2)

    @staticmethod
    def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(img, (3, 3), stride=(1, 1), padding=(1, 1))

    def _soft_open(self, img: torch.Tensor) -> torch.Tensor:
        return self._soft_dilate(self._soft_erode(img))

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        img1 = self._soft_open(img)
        skel = F.relu(img - img1)
        for _ in range(self.num_iter - 1):
            img = self._soft_erode(img)
            img1 = self._soft_open(img)
            delta = F.relu(img - img1)
            skel = skel + F.relu(delta - skel * delta)
        return skel


def compute_sdf_fog_ratio(
    sdf: torch.Tensor,
    trunc_px: float = 16.0,
    band: float = 0.15,
    min_grad_ratio: float = 0.55,
) -> torch.Tensor:
    """Compute per-sample fraction of zero-level-set band pixels with flat gradient."""
    s = sdf.float()
    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=s.device) / 8.0
    sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=s.device) / 8.0
    gx = F.conv2d(s, sobel_x.view(1, 1, 3, 3), padding=1)
    gy = F.conv2d(s, sobel_y.view(1, 1, 3, 3), padding=1)
    gnorm = torch.sqrt(gx * gx + gy * gy + 1e-8)

    expected = 1.0 / max(trunc_px, 1.0)
    near_zero = (s.abs() < band).float()
    low_grad = (gnorm < min_grad_ratio * expected).float()
    fog_px = (near_zero * low_grad).sum(dim=(1, 2, 3))
    band_px = near_zero.sum(dim=(1, 2, 3)).clamp_min(1.0)
    return fog_px / band_px


@register_loss("sdf_v46")
class GlobalGlyphLossV46(nn.Module):
    """Composite v4.6 loss with per-sample weighting, narrow-gap, border, fog & uncertainty terms."""

    def __init__(
        self,
        boundary_weight: float = 8.0,
        thin_ink_boost: float = 2.5,
        gap_boost: float = 4.5,
        border_weight: float = 1.5,
        grad_weight: float = 2.0,
        stem_norm_weight: float = 1.6,
        cldice_weight: float = 0.85,
        iou_weight: float = 0.6,
        flow_tv_weight: float = 0.06,
        flow_l2_weight: float = 0.005,
        warp_align_weight: float = 0.0,
        eikonal_weight: float = 0.25,
        fog_weight: float = 0.45,
        curv_weight: float = 0.50,
        curv_tv_weight: float = 0.15,
        uncert_weight: float = 0.08,
        trunc_px: float = 16.0,
    ) -> None:
        super().__init__()
        self.boundary_weight = boundary_weight
        self.thin_ink_boost = thin_ink_boost
        self.gap_boost = gap_boost
        self.border_weight = border_weight
        self.grad_weight = grad_weight
        self.stem_norm_weight = stem_norm_weight
        self.cldice_weight = cldice_weight
        self.iou_weight = iou_weight
        self.flow_tv_weight = flow_tv_weight
        self.flow_l2_weight = flow_l2_weight
        self.warp_align_weight = warp_align_weight
        self.eikonal_weight = eikonal_weight
        self.fog_weight = fog_weight
        self.curv_weight = curv_weight
        self.curv_tv_weight = curv_tv_weight
        self.uncert_weight = uncert_weight
        self.trunc_px = trunc_px
        self.soft_skel = SoftSkeletonize(num_iter=5)

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]) / 8.0
        dxx = torch.tensor([[0.0, 0.0, 0.0], [1.0, -2.0, 1.0], [0.0, 0.0, 0.0]])
        dyy = torch.tensor([[0.0, 1.0, 0.0], [0.0, -2.0, 0.0], [0.0, 1.0, 0.0]])
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))
        self.register_buffer("dxx", dxx.view(1, 1, 3, 3))
        self.register_buffer("dyy", dyy.view(1, 1, 3, 3))

    def _spatial_grad(self, sdf: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gx = F.conv2d(sdf, self.sobel_x.to(device=sdf.device, dtype=sdf.dtype), padding=1)
        gy = F.conv2d(sdf, self.sobel_y.to(device=sdf.device, dtype=sdf.dtype), padding=1)
        return gx, gy

    @staticmethod
    def _weighted_batch_mean(
        per_sample: torch.Tensor, sample_weight: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if sample_weight is None:
            return per_sample.mean()
        w = sample_weight.to(device=per_sample.device, dtype=per_sample.dtype).clamp_min(1e-4)
        return (per_sample * w).sum() / w.sum().clamp_min(1e-4)

    def forward(
        self,
        pred_sdf: torch.Tensor,
        target_sdf: torch.Tensor,
        flow_px: torch.Tensor,
        pred_logvar: Optional[torch.Tensor] = None,
        sample_weight: Optional[torch.Tensor] = None,
        input_sdf: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        h_in, w_in = pred_sdf.size(2), pred_sdf.size(3)
        crop = 4 if (h_in > 8 and w_in > 8) else 0
        if crop > 0:
            p = pred_sdf[:, :, crop:-crop, crop:-crop]
            t = target_sdf[:, :, crop:-crop, crop:-crop]
            f = flow_px[:, :, crop:-crop, crop:-crop]
        else:
            p, t, f = pred_sdf, target_sdf, flow_px

        if sample_weight is not None:
            sw = sample_weight.to(device=p.device, dtype=torch.float32).clamp_min(1e-4)
            sw_norm = sw / sw.mean().clamp_min(1e-4)
            sw4 = sw_norm.view(-1, 1, 1, 1)
        else:
            sw_norm = None
            sw4 = None

        p_full32 = pred_sdf.float()
        t_full32 = target_sdf.float()
        if crop > 0:
            border_mask = torch.ones((1, 1, h_in, w_in), device=p.device, dtype=torch.float32)
            border_mask[:, :, crop:-crop, crop:-crop] = 0.0
            border_err = (p_full32 - t_full32).abs() + 4.0 * F.relu(p_full32 + 0.50)
            per_border = (border_mask * border_err).sum(dim=(1, 2, 3)) / border_mask.sum().clamp_min(1.0)
            loss_border = self.border_weight * self._weighted_batch_mean(per_border, sw_norm)
        else:
            loss_border = torch.zeros((), device=p.device, dtype=torch.float32)

        p32 = p.float()
        t32 = t.float()
        txx32 = F.conv2d(t32, self.dxx.to(device=t32.device, dtype=t32.dtype), padding=1)
        tyy32 = F.conv2d(t32, self.dyy.to(device=t32.device, dtype=t32.dtype), padding=1)
        t_curv32 = txx32.abs() + tyy32.abs()
        lap_t32 = txx32 + tyy32

        near_edge = (t32.abs() < 0.35).float()
        thin_ink = ((t32 > 0.0) & (t32 < 0.28)).float()
        narrow_gap = ((t32 < 0.0) & (t32 > -0.30) & (lap_t32 > 0.03)).float()
        weights = (
            1.0
            + self.boundary_weight * near_edge
            + self.thin_ink_boost * thin_ink
            + self.gap_boost * narrow_gap
        )
        err_l1 = (p32 - t32).abs()
        gap_bridge = self.gap_boost * narrow_gap * F.relu(p32 - t32)
        per_sdf = (weights * err_l1 + gap_bridge).mean(dim=(1, 2, 3))
        loss_sdf = self._weighted_batch_mean(per_sdf, sw_norm)

        pgx, pgy = self._spatial_grad(p)
        tgx, tgy = self._spatial_grad(t)
        edge_band = (t.abs() < 0.45).float() + 0.1
        per_grad = (edge_band * ((pgx - tgx).abs() + (pgy - tgy).abs())).mean(dim=(1, 2, 3))
        loss_grad = self._weighted_batch_mean(per_grad, sw_norm)

        stem_mask = ((t32.abs() < 0.30) & (t_curv32 < 0.16)).float()
        if sw4 is not None:
            stem_mask = stem_mask * sw4

        p_norm = torch.sqrt(pgx * pgx + pgy * pgy + 1e-6)
        t_norm = torch.sqrt(tgx * tgx + tgy * tgy + 1e-6)
        pnx, pny = pgx / p_norm, pgy / p_norm
        tnx, tny = tgx / t_norm, tgy / t_norm
        loss_stem_norm = (
            stem_mask.to(dtype=pnx.dtype) * ((pnx - tnx).abs() + (pny - tny).abs())
        ).sum() / stem_mask.sum().clamp_min(16.0)

        pred_ink = torch.sigmoid(p32 * 16.0)
        targ_ink = torch.sigmoid(t32 * 16.0)
        s_pred = self.soft_skel(pred_ink)
        s_targ = self.soft_skel(targ_ink)
        tprec = (s_pred * targ_ink).sum(dim=(1, 2, 3)) / (s_pred.sum(dim=(1, 2, 3)) + 1e-5)
        tsens = (s_targ * pred_ink).sum(dim=(1, 2, 3)) / (s_targ.sum(dim=(1, 2, 3)) + 1e-5)
        cl_dice_per = 2.0 * tprec * tsens / (tprec + tsens + 1e-5)
        loss_cldice = 1.0 - self._weighted_batch_mean(cl_dice_per, sw_norm)

        inter = (pred_ink * targ_ink).sum(dim=(1, 2, 3))
        union = (pred_ink + targ_ink - pred_ink * targ_ink).sum(dim=(1, 2, 3)) + 1e-6
        soft_iou_per = inter / union
        soft_iou_val = self._weighted_batch_mean(soft_iou_per, sw_norm)
        loss_iou = 1.0 - soft_iou_val

        tv_x = (f[:, :, :, 1:] - f[:, :, :, :-1]).abs().mean()
        tv_y = (f[:, :, 1:, :] - f[:, :, :-1, :]).abs().mean()
        loss_flow = self.flow_tv_weight * (tv_x + tv_y) + self.flow_l2_weight * (f ** 2).mean()

        if input_sdf is not None and self.warp_align_weight > 0.0:
            # FP32 warp alignment gives flow_px direct supervision toward target_sdf geometry
            warped_in_full = warp_tensor(input_sdf.float(), flow_px.float())
            warped_in_c = warped_in_full[:, :, crop:-crop, crop:-crop] if crop > 0 else warped_in_full
            warp_l1_per = (warped_in_c - t32).abs().mean(dim=(1, 2, 3))
            loss_warp_align = self._weighted_batch_mean(warp_l1_per, sw_norm)
        else:
            loss_warp_align = torch.zeros((), device=p.device, dtype=torch.float32)

        pgx32, pgy32 = self._spatial_grad(p32)
        tgx32, tgy32 = self._spatial_grad(t32)
        p_gnorm = torch.sqrt(pgx32 * pgx32 + pgy32 * pgy32 + 1e-6)
        t_gnorm = torch.sqrt(tgx32 * tgx32 + tgy32 * tgy32 + 1e-6)
        expected_gnorm = 1.0 / max(self.trunc_px, 1.0)
        eik_mask = ((t32.abs() < 0.35) & (t_gnorm > 0.5 * expected_gnorm)).float()
        if sw4 is not None:
            eik_mask = eik_mask * sw4
        loss_eikonal = (
            eik_mask * ((p_gnorm - expected_gnorm) / expected_gnorm) ** 2
        ).sum() / eik_mask.sum().clamp_min(16.0)

        zero_band = ((t32.abs() < 0.18) & (t_gnorm > 0.5 * expected_gnorm)).float()
        if sw4 is not None:
            zero_band = zero_band * sw4
        grad_deficit = F.relu(0.65 * expected_gnorm - p_gnorm) / expected_gnorm
        loss_fog = (zero_band * (grad_deficit ** 2)).sum() / zero_band.sum().clamp_min(16.0)

        pnx32, pny32 = pgx32 / p_gnorm, pgy32 / p_gnorm
        tnx32, tny32 = tgx32 / t_gnorm, tgy32 / t_gnorm
        dpnx_dx, _ = self._spatial_grad(pnx32)
        _, dpny_dy = self._spatial_grad(pny32)
        dtnx_dx, _ = self._spatial_grad(tnx32)
        _, dtny_dy = self._spatial_grad(tny32)
        kappa_p = (dpnx_dx + dpny_dy).clamp(-2.0, 2.0)
        kappa_t = (dtnx_dx + dtny_dy).clamp(-2.0, 2.0)

        curve_mask = (
            (t32.abs() < 0.30) & (t_gnorm > 0.5 * expected_gnorm) & (t_curv32 >= 0.04) & (t_curv32 < 0.55)
        ).float()
        if sw4 is not None:
            curve_mask = curve_mask * sw4
        loss_curv = (curve_mask * (kappa_p - kappa_t).abs()).sum() / curve_mask.sum().clamp_min(16.0)

        smooth_band = ((t32.abs() < 0.30) & (t_gnorm > 0.5 * expected_gnorm) & (t_curv32 < 0.55)).float()
        if sw4 is not None:
            smooth_band = smooth_band * sw4
        cm_x = smooth_band[:, :, :, 1:] * smooth_band[:, :, :, :-1]
        cm_y = smooth_band[:, :, 1:, :] * smooth_band[:, :, :-1, :]
        tv_kx = (cm_x * (kappa_p[:, :, :, 1:] - kappa_p[:, :, :, :-1]).abs()).sum() / cm_x.sum().clamp_min(16.0)
        tv_ky = (cm_y * (kappa_p[:, :, 1:, :] - kappa_p[:, :, :-1, :]).abs()).sum() / cm_y.sum().clamp_min(16.0)
        loss_curv_tv = tv_kx + tv_ky

        if pred_logvar is not None and self.uncert_weight > 0.0:
            lv_raw = pred_logvar[:, :, crop:-crop, crop:-crop] if crop > 0 else pred_logvar
            lv = lv_raw.float().clamp(-6.0, 2.0)
            abs_err_det = (p32 - t32).abs().detach().clamp_min(1e-4)
            u_mask = (t32.abs() < 0.45).float()
            if sw4 is not None:
                u_mask = u_mask * sw4
            nll = abs_err_det * torch.exp(-lv) + lv
            loss_uncert = (u_mask * nll).sum() / u_mask.sum().clamp_min(16.0)
        else:
            loss_uncert = torch.zeros((), device=p.device, dtype=torch.float32)

        total = (
            loss_sdf
            + loss_border
            + self.grad_weight * loss_grad
            + self.stem_norm_weight * loss_stem_norm
            + self.cldice_weight * loss_cldice
            + self.iou_weight * loss_iou
            + loss_flow
            + self.warp_align_weight * loss_warp_align
            + self.eikonal_weight * loss_eikonal
            + self.fog_weight * loss_fog
            + self.curv_weight * loss_curv
            + self.curv_tv_weight * loss_curv_tv
            + self.uncert_weight * loss_uncert
        )

        metrics = {
            "sdf_l1": float(loss_sdf.detach()),
            "border_l1": float(loss_border.detach()),
            "gap_bridge": float(gap_bridge.mean().detach()),
            "grad_l1": float(loss_grad.detach()),
            "stem_norm": float(loss_stem_norm.detach()),
            "cldice": float(loss_cldice.detach()),
            "soft_iou": float(soft_iou_val.detach()),
            "flow_tv": float((tv_x + tv_y).detach()),
            "flow_mean_px": float(torch.sqrt(f[:, 0:1] ** 2 + f[:, 1:2] ** 2 + 1e-8).mean().detach()),
            "warp_align": float(loss_warp_align.detach()),
            "eikonal": float(loss_eikonal.detach()),
            "fog_loss": float(loss_fog.detach()),
            "curv_l1": float(loss_curv.detach()),
            "curv_tv": float(loss_curv_tv.detach()),
            "uncert_nll": float(loss_uncert.detach()),
        }
        return total, metrics
