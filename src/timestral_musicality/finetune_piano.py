"""PyTorch fine tuning and held out evaluation pipeline for Timestral expressive curves."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Union

from ..realize.timestral_curves import (
    CHANNEL_SCALES,
    TARGET_CHANNEL_NAMES,
    load_timestral_forecaster,
    resolve_timestral_model_id,
)


def _require_training_deps() -> tuple[Any, Any, Any, Any]:
    try:
        import numpy as np  # type: ignore
        import torch  # type: ignore
        from safetensors.torch import save_file  # type: ignore
        from timestral import TimestralForecaster  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Fine tuning requires optional dependencies numpy, torch, safetensors, and timestral. "
            "Install with: pip install 'sheet2midi[timestral]'"
        ) from exc
    return np, torch, save_file, TimestralForecaster


def _pick_device(torch: Any, requested: str) -> str:
    req = (requested or "auto").strip().lower()
    if req != "auto":
        return req
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _to_float_tensor(torch: Any, nested: Any, device: str) -> Any:
    def replace_none(obj: Any) -> Any:
        if obj is None:
            return float("nan")
        if isinstance(obj, list):
            return [replace_none(x) for x in obj]
        return float(obj)

    return torch.tensor(replace_none(nested), dtype=torch.float32, device=device)


def musical_pinball_smoothness_loss(
    pred_quantiles: Any,
    target: Any,
    quantile_levels: tuple[float, ...],
    smooth_weight: float = 0.2,
    channel_scales: tuple[float, ...] | None = CHANNEL_SCALES,
) -> Any:
    """Channel balanced masked multi quantile pinball loss plus smoothness L1 on rubato and CC11."""
    import torch as _torch  # type: ignore

    # pred_quantiles: (B, V, H, Q), target: (B, V, H)
    valid = ~_torch.isnan(target)
    safe_target = _torch.nan_to_num(target, nan=0.0).unsqueeze(-1)
    q_levels = _torch.tensor(quantile_levels, dtype=pred_quantiles.dtype, device=pred_quantiles.device)
    err = safe_target - pred_quantiles
    n_ch = int(target.shape[1])
    if channel_scales is not None and len(channel_scales) >= n_ch:
        scales = _torch.tensor(
            [max(1e-4, float(s)) for s in channel_scales[:n_ch]],
            dtype=pred_quantiles.dtype,
            device=pred_quantiles.device,
        )
        err = err / scales.view(1, n_ch, 1, 1)
    else:
        scales = None

    pinball = _torch.maximum(q_levels * err, (q_levels - 1.0) * err)
    mask_q = valid.unsqueeze(-1).expand_as(pinball).to(pred_quantiles.dtype)
    pinball_loss = (pinball * mask_q).sum() / mask_q.sum().clamp_min(1.0)

    if smooth_weight <= 0.0 or target.shape[-1] < 2:
        return pinball_loss

    med_idx = quantile_levels.index(0.5) if 0.5 in quantile_levels else len(quantile_levels) // 2
    med = pred_quantiles[..., med_idx]
    # Smoothness on channel 0 (log_ioi_ratio) and channel 4 (cc11_envelope_residual)
    smooth_ch = [c for c in (0, 4) if c < n_ch]
    if not smooth_ch:
        return pinball_loss
    d_err = (med[:, smooth_ch, 1:] - med[:, smooth_ch, :-1]) - _torch.nan_to_num(
        target[:, smooth_ch, 1:] - target[:, smooth_ch, :-1], nan=0.0
    )
    if scales is not None:
        d_err = d_err / scales[smooth_ch].view(1, len(smooth_ch), 1)
    d_mask = (valid[:, smooth_ch, 1:] & valid[:, smooth_ch, :-1]).to(pred_quantiles.dtype)
    smooth_loss = (d_err.abs() * d_mask).sum() / d_mask.sum().clamp_min(1.0)
    return pinball_loss + smooth_weight * smooth_loss


def _forward_batch(
    torch: Any,
    forecaster: Any,
    batch_rows: list[dict[str, Any]],
    device: str,
    style_dropout: float = 0.0,
    context_noise: float = 0.0,
    rng: random.Random | None = None,
) -> tuple[Any, Any]:
    ctx = _to_float_tensor(torch, [r["context"] for r in batch_rows], device)
    tgt = _to_float_tensor(torch, [r["target"] for r in batch_rows], device)
    known = _to_float_tensor(torch, [r["known_covariates"] for r in batch_rows], device)

    cat_raw = [r["categorical_known_covariates"] for r in batch_rows]
    if style_dropout > 0.0 and rng is not None:
        cat_mod = []
        for sample_cats in cat_raw:
            copied = [list(c) for c in sample_cats]
            if len(copied) >= 4 and rng.random() < style_dropout:
                copied[3] = [0] * len(copied[3])
            cat_mod.append(copied)
        cat_raw = cat_mod
    cat_known = _to_float_tensor(torch, cat_raw, device)

    obs_mask = ~torch.isnan(ctx)
    if context_noise > 0.0:
        n_ch = int(ctx.shape[1])
        noise_scales = torch.tensor(
            [float(CHANNEL_SCALES[i]) * float(context_noise) if i < len(CHANNEL_SCALES) else float(context_noise) for i in range(n_ch)],
            dtype=ctx.dtype,
            device=device,
        ).view(1, n_ch, 1)
        safe_ctx = torch.nan_to_num(ctx, nan=0.0)
        ctx = torch.where(obs_mask, safe_ctx + torch.randn_like(safe_ctx) * noise_scales, ctx)
    pred_len = int(tgt.shape[-1])
    b = int(ctx.shape[0])

    # Assemble target + encoded categorical + continuous known covariates using upstream helpers
    enc_target = forecaster._encoding_target(ctx, obs_mask)
    enc_cat = forecaster._encode_categorical(cat_known, enc_target)
    if enc_cat is not None:
        all_known = torch.cat([known, enc_cat], dim=1)
    else:
        all_known = known

    rows, mask, role_ids, known_future, known_future_mask, n_tgt = forecaster._assemble_rows(
        ctx, obs_mask, pred_len, None, all_known
    )
    b_all, v_all, t_pad = rows.shape
    ps = forecaster.patch_size
    horizon_patches = math.ceil(pred_len / ps)
    max_blk = max(1, int(forecaster.config.block_size))
    group_ids = torch.arange(b_all, device=device).repeat_interleave(v_all)

    # Support multi block horizons cleanly if horizon_patches > block_size
    if horizon_patches <= max_blk:
        out_packed = forecaster.model.predict_block(
            rows.reshape(b_all * v_all, t_pad),
            mask.reshape(b_all * v_all, t_pad),
            group_ids,
            horizon_patches,
            role_ids=role_ids,
            known_future=known_future,
            known_future_mask=known_future_mask,
        )
        q_dim = out_packed.shape[-1]
        pred_q = out_packed.reshape(b_all, v_all, horizon_patches * ps, q_dim)[:, :n_tgt, :pred_len, :]
        return pred_q, tgt

    # Multi block differentiable decode
    cur_rows = rows.reshape(b_all * v_all, t_pad)
    cur_mask = mask.reshape(b_all * v_all, t_pad)
    blocks: list[Any] = []
    remaining = horizon_patches
    offset = 0
    while remaining > 0:
        blk = min(max_blk, remaining)
        blen = blk * ps
        kf_blk = known_future[:, offset:offset + blen] if known_future is not None else None
        kfm_blk = known_future_mask[:, offset:offset + blen] if known_future_mask is not None else None
        out_blk = forecaster.model.predict_block(
            cur_rows,
            cur_mask,
            group_ids,
            blk,
            role_ids=role_ids,
            known_future=kf_blk,
            known_future_mask=kfm_blk,
        )
        blocks.append(out_blk)
        remaining -= blk
        offset += blen
        if remaining > 0:
            med_blk = out_blk[..., forecaster.median_index]
            if kf_blk is not None and kfm_blk is not None:
                is_known = (role_ids == 2).unsqueeze(-1)
                fb_vals = torch.where(is_known, kf_blk, med_blk)
                fb_mask = torch.where(is_known, kfm_blk, torch.ones_like(kfm_blk))
            else:
                fb_vals = med_blk
                fb_mask = torch.ones_like(med_blk, dtype=torch.bool)
            cur_rows = torch.cat([cur_rows, fb_vals], dim=-1)
            cur_mask = torch.cat([cur_mask, fb_mask], dim=-1)
            if cur_rows.shape[-1] > forecaster.max_context:
                cur_rows = cur_rows[:, -forecaster.max_context:]
                cur_mask = cur_mask[:, -forecaster.max_context:]

    full_out = torch.cat(blocks, dim=1)
    q_dim = full_out.shape[-1]
    pred_q = full_out.reshape(b_all, v_all, horizon_patches * ps, q_dim)[:, :n_tgt, :pred_len, :]
    return pred_q, tgt


def _save_checkpoint(save_file: Any, forecaster: Any, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    forecaster.config.save(out_dir / "config.json")
    state = {k: v.detach().cpu().contiguous() for k, v in forecaster.model.state_dict().items()}
    save_file(state, str(out_dir / "model.safetensors"))


def finetune_timestral(
    dataset_dir: Union[str, Path],
    out_dir: Union[str, Path],
    *,
    base_model: str = "timestral-5m",
    epochs: int = 10,
    batch_size: int = 8,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    smooth_weight: float = 0.2,
    style_dropout: float = 0.15,
    context_noise: float = 0.03,
    warmup_epochs: int = 1,
    patience: int = 4,
    max_grad_norm: float = 1.0,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Fine tune a Timestral checkpoint on windowed aligned score to performance JSONL data."""
    _, torch, save_file, TimestralForecaster = _require_training_deps()
    ds_path = Path(dataset_dir)
    train_rows = _load_jsonl(ds_path / "train.jsonl")
    val_rows = _load_jsonl(ds_path / "val.jsonl")
    if not train_rows:
        raise ValueError(f"No training windows found in {ds_path / 'train.jsonl'}")

    random.seed(seed)
    torch.manual_seed(seed)
    resolved_device = _pick_device(torch, device)
    resolved_model = resolve_timestral_model_id(base_model)
    forecaster = TimestralForecaster.from_pretrained(resolved_model, device=resolved_device)
    model = forecaster.model
    q_levels = tuple(forecaster.quantile_levels)

    # Group batches by (context_len, horizon_len) so tensors stack cleanly
    def iter_batches(rows: list[dict[str, Any]], shuffle: bool) -> list[list[dict[str, Any]]]:
        buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
        for r in rows:
            key = (len(r["context"][0]), len(r["target"][0]))
            buckets.setdefault(key, []).append(r)
        batches: list[list[dict[str, Any]]] = []
        rng_local = random.Random(seed)
        for b_rows in buckets.values():
            items = list(b_rows)
            if shuffle:
                rng_local.shuffle(items)
            for i in range(0, len(items), max(1, batch_size)):
                batches.append(items[i:i + max(1, batch_size)])
        if shuffle:
            rng_local.shuffle(batches)
        return batches

    def eval_loss() -> float:
        if not val_rows:
            return float("nan")
        model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for batch in iter_batches(val_rows, shuffle=False):
                pred_q, tgt = _forward_batch(torch, forecaster, batch, resolved_device, style_dropout=0.0)
                loss = musical_pinball_smoothness_loss(pred_q, tgt, q_levels, smooth_weight=smooth_weight)
                losses.append(float(loss.item()))
        return sum(losses) / max(1, len(losses))

    initial_val_loss = eval_loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_ep = max(1, epochs)
    warm_ep = max(0, min(total_ep - 1, int(warmup_epochs)))

    def _lr_lambda(ep_idx: int) -> float:
        if warm_ep > 0 and ep_idx < warm_ep:
            return float(ep_idx + 1) / float(warm_ep + 1)
        denom = max(1, total_ep - warm_ep)
        progress = min(1.0, max(0.0, float(ep_idx - warm_ep) / float(denom)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    rng = random.Random(seed)
    dest = Path(out_dir)

    best_val_loss = initial_val_loss if math.isfinite(initial_val_loss) else float("inf")
    best_epoch = 0
    epochs_without_improve = 0
    history: list[dict[str, Any]] = []
    saved_any = False

    for epoch in range(1, total_ep + 1):
        model.train()
        train_losses: list[float] = []
        for batch in iter_batches(train_rows, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            pred_q, tgt = _forward_batch(
                torch,
                forecaster,
                batch,
                resolved_device,
                style_dropout=style_dropout,
                context_noise=context_noise,
                rng=rng,
            )
            loss = musical_pinball_smoothness_loss(pred_q, tgt, q_levels, smooth_weight=smooth_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            train_losses.append(float(loss.item()))
        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        mean_train = sum(train_losses) / max(1, len(train_losses))
        cur_val = eval_loss()
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(mean_train, 5),
                "val_loss": round(cur_val, 5) if math.isfinite(cur_val) else None,
                "lr": round(cur_lr, 7),
            }
        )
        if not val_rows or (math.isfinite(cur_val) and cur_val < best_val_loss):
            best_val_loss = cur_val if math.isfinite(cur_val) else mean_train
            best_epoch = epoch
            epochs_without_improve = 0
            _save_checkpoint(save_file, forecaster, dest)
            saved_any = True
        else:
            epochs_without_improve += 1
            if val_rows and patience > 0 and epochs_without_improve >= patience:
                break

    if not saved_any:
        _save_checkpoint(save_file, forecaster, dest)

    report = {
        "base_model": resolved_model,
        "checkpoint_dir": str(dest),
        "device": resolved_device,
        "epochs_requested": epochs,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "context_noise": context_noise,
        "warmup_epochs": warm_ep,
        "patience": patience,
        "train_windows": len(train_rows),
        "val_windows": len(val_rows),
        "initial_val_loss": round(initial_val_loss, 5) if math.isfinite(initial_val_loss) else None,
        "best_val_loss": round(best_val_loss, 5) if math.isfinite(best_val_loss) else None,
        "final_train_loss": history[-1]["train_loss"] if history else None,
        "history": history,
    }
    (dest / "training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = min(len(xs), len(ys))
    if n < 2:
        return 0.0
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    vx = sum((x - mx) ** 2 for x in xs[:n])
    vy = sum((y - my) ** 2 for y in ys[:n])
    if vx < 1e-12 or vy < 1e-12:
        return 0.0
    cov = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    return cov / math.sqrt(vx * vy)


def _eval_one_model(model_id: str, val_rows: list[dict[str, Any]], device: str) -> dict[str, Any]:
    np, torch, _, _ = _require_training_deps()
    forecaster = load_timestral_forecaster(model_id, device=device)
    q_levels = tuple(forecaster.quantile_levels)
    q10_level = min(q_levels, key=lambda lv: abs(lv - 0.1))
    q90_level = min(q_levels, key=lambda lv: abs(lv - 0.9))

    balanced_losses: list[float] = []
    raw_losses: list[float] = []
    cov_hits = 0
    cov_total = 0
    ch_preds: list[list[float]] = [[] for _ in range(len(TARGET_CHANNEL_NAMES))]
    ch_tgts: list[list[float]] = [[] for _ in range(len(TARGET_CHANNEL_NAMES))]

    for row in val_rows:
        ctx = np.asarray([row["context"]], dtype=np.float32)
        known = np.asarray([row["known_covariates"]], dtype=np.float32)
        cat_known = np.asarray([row["categorical_known_covariates"]], dtype=np.float32)
        tgt_raw = row["target"]
        pred_len = len(tgt_raw[0])
        fc = forecaster.forecast(
            ctx,
            prediction_length=pred_len,
            known_covariates=known,
            categorical_known_covariates=cat_known,
            symmetric_averaging=False,
            clip_nonnegative=False,
        )
        pred_q = fc.quantiles.detach().to(dtype=torch.float32)
        tgt_t = _to_float_tensor(torch, [tgt_raw], pred_q.device)
        bal_loss = musical_pinball_smoothness_loss(
            pred_q, tgt_t, q_levels, smooth_weight=0.0, channel_scales=CHANNEL_SCALES
        )
        raw_loss = musical_pinball_smoothness_loss(
            pred_q, tgt_t, q_levels, smooth_weight=0.0, channel_scales=None
        )
        balanced_losses.append(float(bal_loss.item()))
        raw_losses.append(float(raw_loss.item()))

        med = fc.median.detach().cpu().numpy()[0]
        q10 = fc.quantile(q10_level).detach().cpu().numpy()[0]
        q90 = fc.quantile(q90_level).detach().cpu().numpy()[0]
        for c_idx in range(min(len(TARGET_CHANNEL_NAMES), med.shape[0])):
            for h_idx in range(pred_len):
                tv = tgt_raw[c_idx][h_idx]
                if tv is None or not math.isfinite(float(tv)):
                    continue
                tv_f = float(tv)
                ch_preds[c_idx].append(float(med[c_idx, h_idx]))
                ch_tgts[c_idx].append(tv_f)
                cov_total += 1
                if float(q10[c_idx, h_idx]) <= tv_f <= float(q90[c_idx, h_idx]):
                    cov_hits += 1

    per_channel: dict[str, dict[str, float]] = {}
    for c_idx, cname in enumerate(TARGET_CHANNEL_NAMES):
        ps = ch_preds[c_idx]
        ts = ch_tgts[c_idx]
        if ps:
            mae = sum(abs(p - t) for p, t in zip(ps, ts)) / len(ps)
            corr = _pearson(ps, ts)
        else:
            mae = 0.0
            corr = 0.0
        per_channel[cname] = {"mae": round(mae, 5), "pearson_r": round(corr, 4), "samples": len(ps)}

    return {
        "model": resolve_timestral_model_id(model_id),
        "val_windows": len(val_rows),
        "balanced_pinball_loss": round(sum(balanced_losses) / max(1, len(balanced_losses)), 5),
        "raw_pinball_loss": round(sum(raw_losses) / max(1, len(raw_losses)), 5),
        "pinball_loss": round(sum(raw_losses) / max(1, len(raw_losses)), 5),
        "q10_q90_coverage": round(cov_hits / max(1, cov_total), 4),
        "channels": per_channel,
    }


def evaluate_checkpoint(
    checkpoint: str,
    dataset_dir: Union[str, Path],
    *,
    baseline: str | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Evaluate a Timestral checkpoint (and optional zero shot baseline) on val.jsonl."""
    _, torch, _, _ = _require_training_deps()
    resolved_device = _pick_device(torch, device)
    ds_path = Path(dataset_dir)
    val_rows = _load_jsonl(ds_path / "val.jsonl")
    if not val_rows:
        raise ValueError(f"No validation windows found in {ds_path / 'val.jsonl'}")

    result: dict[str, Any] = {
        "device": resolved_device,
        "checkpoint": _eval_one_model(checkpoint, val_rows, resolved_device),
    }
    if baseline:
        base_metrics = _eval_one_model(baseline, val_rows, resolved_device)
        result["baseline"] = base_metrics
        result["balanced_pinball_delta"] = round(
            result["checkpoint"]["balanced_pinball_loss"] - base_metrics["balanced_pinball_loss"], 5
        )
        result["raw_pinball_delta"] = round(
            result["checkpoint"]["raw_pinball_loss"] - base_metrics["raw_pinball_loss"], 5
        )
        result["pinball_delta"] = result["raw_pinball_delta"]
    return result
