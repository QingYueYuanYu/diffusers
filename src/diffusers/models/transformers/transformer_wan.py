# Copyright 2025 The Wan Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import atexit
import json
import math
import os
import tempfile
import zipfile
from typing import Any, Dict, Optional, Tuple, Union
from xml.sax.saxutils import escape

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...configuration_utils import ConfigMixin, register_to_config
from ...loaders import FromOriginalModelMixin, PeftAdapterMixin
from ...utils import USE_PEFT_BACKEND, deprecate, logging, scale_lora_layers, unscale_lora_layers
from ...utils.torch_utils import maybe_allow_in_graph
from .._modeling_parallel import ContextParallelInput, ContextParallelOutput
from ..attention import AttentionMixin, AttentionModuleMixin, FeedForward
from ..attention_dispatch import dispatch_attention_fn
from ..cache_utils import CacheMixin
from ..embeddings import PixArtAlphaTextProjection, TimestepEmbedding, Timesteps, get_1d_rotary_pos_embed
from ..modeling_outputs import Transformer2DModelOutput
from ..modeling_utils import ModelMixin
from ..normalization import FP32LayerNorm

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

_KVINFO_DISABLED_CONFIGS = set()
_ATTNSCORE_VALUE_STORES: Dict[str, Dict[str, Dict[str, Any]]] = {}
_ATTNSCORE_DIRTY_FILES = set()
_ATTNSCORE_FLUSH_COUNTS: Dict[str, int] = {}
_ATTNSCORE_ATEXIT_REGISTERED = False
_KVINFO_COMPRESSION_METADATA_WRITTEN = set()


def _mean_cosine_similarity(x: torch.Tensor, y: torch.Tensor) -> float:
    if x.shape != y.shape:
        return -1.0
    x_v = x.float().reshape(-1, x.shape[-1])
    y_v = y.float().reshape(-1, y.shape[-1])
    return float(F.cosine_similarity(x_v, y_v, dim=-1).mean().item())


def _get_kvinfo_pool_size() -> int:
    pool_size = _get_int_env("KVINFO_POOL_SIZE", 1)
    if pool_size < 1:
        logger.warning("Invalid KVINFO_POOL_SIZE=%d, fallback to 1", pool_size)
        return 1
    return pool_size


def _resolve_kvinfo_pool_dim(dim_spec: str, ndim: int) -> int:
    normalized = dim_spec.strip().lower()
    if normalized in {"last", "dim", "hidden", "hidden_dim", "head_dim"}:
        dim = -1
    elif normalized in {"seq", "sequence", "token", "tokens"}:
        dim = 1
    elif normalized in {"head", "heads"}:
        dim = 2
    else:
        try:
            dim = int(normalized)
        except ValueError as exc:
            raise ValueError(f"invalid KVINFO_POOL_DIM={dim_spec!r}") from exc

    if dim < 0:
        dim += ndim
    if dim < 0 or dim >= ndim:
        raise ValueError(f"KVINFO_POOL_DIM={dim_spec!r} is out of range for tensor ndim={ndim}")
    return dim


def _mean_pool_tensor_dim(tensor: torch.Tensor, dim: int, pool_size: int) -> torch.Tensor:
    if pool_size <= 1 or tensor.ndim == 0:
        return tensor

    length = tensor.shape[dim]
    if length <= 1:
        return tensor

    moved = tensor.movedim(dim, -1)
    remainder = length % pool_size
    if remainder:
        moved = F.pad(moved, (0, pool_size - remainder))

    pooled_len = moved.shape[-1] // pool_size
    viewed = moved.reshape(*moved.shape[:-1], pooled_len, pool_size)
    pooled = viewed.float().mean(dim=-1)
    if remainder:
        pooled[..., -1] = viewed[..., -1, :remainder].float().mean(dim=-1)

    return pooled.to(dtype=tensor.dtype).movedim(-1, dim)


def _compress_kvinfo_tensor(tensor: torch.Tensor) -> torch.Tensor:
    pool_size = _get_kvinfo_pool_size()
    if pool_size <= 1:
        return tensor

    dim_spec = os.getenv("KVINFO_POOL_DIM", "-1")
    try:
        dim = _resolve_kvinfo_pool_dim(dim_spec, tensor.ndim)
    except ValueError as exc:
        logger.warning("%s; skip KVINFO average pooling", exc)
        return tensor

    return _mean_pool_tensor_dim(tensor, dim, pool_size)


def _write_kvinfo_compression_metadata(save_dir: str) -> None:
    pool_size = _get_kvinfo_pool_size()
    if pool_size <= 1 or save_dir in _KVINFO_COMPRESSION_METADATA_WRITTEN:
        return

    metadata = {
        "mode": "mean_pool",
        "pool_size": pool_size,
        "pool_dim": os.getenv("KVINFO_POOL_DIM", "-1"),
        "note": (
            "Compression is applied before saving KV/hidden-state tensors. "
            "For Wan KV tensors, dim=-1 is head_dim; for hiddenstates, dim=-1 is hidden_dim."
        ),
    }
    metadata_path = os.path.join(save_dir, "kvinfo_compression.json")
    tmp_path = f"{metadata_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")
    os.replace(tmp_path, metadata_path)
    _KVINFO_COMPRESSION_METADATA_WRITTEN.add(save_dir)


# 这里是根据相似度进行保存
def _maybe_save_kv_tensor(
    tensor: torch.Tensor,
    save_dir: str,
    kind: str,
    timestep_idx: int,
    block_idx: int,
    cond_tag: str,
    kvinfo_dir: str,
) -> None:
    config_key = (kvinfo_dir, cond_tag, block_idx, kind)
    if config_key in _KVINFO_DISABLED_CONFIGS:
        return

    current_path = os.path.join(save_dir, f"{kind}_t{timestep_idx}_b{block_idx}_{cond_tag}.pt")
    tensor_cpu = _compress_kvinfo_tensor(tensor.detach()).cpu()

    if timestep_idx == 0:
        torch.save(tensor_cpu, current_path)
        return

    prev_path = os.path.join(save_dir, f"{kind}_t{timestep_idx - 1}_b{block_idx}_{cond_tag}.pt")
    if not os.path.exists(prev_path):
        torch.save(tensor_cpu, current_path)
        return

    prev_tensor = torch.load(prev_path, map_location="cpu")
    # 相似度这里暂时修改为0.95
    if _mean_cosine_similarity(prev_tensor, tensor_cpu) > 0.95:
        _KVINFO_DISABLED_CONFIGS.add(config_key)
        return

    torch.save(tensor_cpu, current_path)

# 这里根据时间步进行保存，保存前6个timestep下的结果(因为预测前五个的话需要六个数据)
def _maybe_save_kv_tensor2(
    tensor: torch.Tensor,
    save_dir: str,
    kind: str,
    timestep_idx: int,
    block_idx: int,
    cond_tag: str,
    kvinfo_dir: str,
) -> None:

    current_path = os.path.join(save_dir, f"{kind}_t{timestep_idx}_b{block_idx}_{cond_tag}.pt")
    tensor_cpu = _compress_kvinfo_tensor(tensor.detach()).cpu()

    # if timestep_idx < 6:
    #     torch.save(tensor_cpu, current_path)
    #     return 
    # 这里暂时五十步都保存
    torch.save(tensor_cpu, current_path)


def _get_kvinfo_save_dir() -> tuple[str, str]:
    kvinfo_root = os.getenv("KVINFO_ROOT", "/mnt/nas/nas_192.168.7.2/lyz/xdit_self/results/kvinfo")
    kvinfo_dir = os.getenv("KVINFODIR", "default")
    save_dir = os.path.join(kvinfo_root, kvinfo_dir)
    os.makedirs(save_dir, exist_ok=True)
    _write_kvinfo_compression_metadata(save_dir)
    return save_dir, kvinfo_dir


def _collect_attnscore_enabled() -> bool:
    return os.getenv("COLLECTATTNSCORE", "0") == "1"


def _get_int_env(name: str, default: int) -> int:
    value = os.getenv(name, str(default))
    try:
        return int(value)
    except ValueError:
        logger.warning("Invalid integer env %s=%s, fallback to %d", name, value, default)
        return default


def _build_heatmap_ticks(size: int) -> tuple[list[int], list[str]]:
    if size <= 12:
        step = 1
    elif size <= 24:
        step = 2
    else:
        step = max(1, math.ceil(size / 12))

    positions = list(range(0, size, step))
    labels = [str(idx) for idx in positions]
    return positions, labels


def _save_heatmap(
    matrix: torch.Tensor,
    save_path: str,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix_cpu = matrix.detach().float().cpu()
    fig_width = max(6.0, min(14.0, 0.6 * matrix_cpu.shape[1] + 2.0))
    fig_height = max(5.0, min(14.0, 0.6 * matrix_cpu.shape[0] + 2.0))

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=160)
    image = ax.imshow(matrix_cpu.numpy(), cmap="viridis", aspect="auto", vmin=vmin, vmax=vmax)

    x_positions, x_labels = _build_heatmap_ticks(matrix_cpu.shape[1])
    y_positions, y_labels = _build_heatmap_ticks(matrix_cpu.shape[0])
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, rotation=90 if len(x_positions) > 10 else 0)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels)

    ax.set_xticks([idx - 0.5 for idx in range(matrix_cpu.shape[1] + 1)], minor=True)
    ax.set_yticks([idx - 0.5 for idx in range(matrix_cpu.shape[0] + 1)], minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.3, alpha=0.35)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def _flush_attnscore_value_file(save_path: str) -> None:
    store = _ATTNSCORE_VALUE_STORES.get(save_path)
    if store is None or save_path not in _ATTNSCORE_DIRTY_FILES:
        return

    tmp_path = f"{save_path}.tmp"
    suffix = os.path.splitext(save_path)[1].lower()
    if suffix == ".xlsx":
        _write_attnscore_excel_file(tmp_path, store)
    elif suffix in {".txt", ".tsv"}:
        _write_attnscore_text_file(tmp_path, store)
    else:
        payload = {
            "format": "wan_attnscore_v1",
            "entries": store,
        }
        torch.save(payload, tmp_path)
    os.replace(tmp_path, save_path)
    _ATTNSCORE_DIRTY_FILES.discard(save_path)


def _flush_all_attnscore_value_files() -> None:
    for save_path in list(_ATTNSCORE_DIRTY_FILES):
        try:
            _flush_attnscore_value_file(save_path)
        except Exception as exc:
            logger.warning("Failed to flush attention score values to %s: %s", save_path, exc)


def _ensure_attnscore_atexit_hook() -> None:
    global _ATTNSCORE_ATEXIT_REGISTERED
    if _ATTNSCORE_ATEXIT_REGISTERED:
        return
    atexit.register(_flush_all_attnscore_value_files)
    _ATTNSCORE_ATEXIT_REGISTERED = True


def _record_attnscore_values(
    frame_scores: torch.Tensor,
    frame_similarity: torch.Tensor,
    save_dir: str,
    *,
    timestep_idx: int,
    block_idx: int,
    cond_tag: str,
) -> None:
    _ensure_attnscore_atexit_hook()

    value_file_name = os.getenv("ATTNSCORE_VALUE_FILE", "attnscore_values.xlsx")
    save_path = os.path.join(save_dir, value_file_name)
    entry_key = f"t{timestep_idx:04d}_b{block_idx:03d}_{cond_tag}"

    store = _ATTNSCORE_VALUE_STORES.setdefault(save_path, {})
    store[entry_key] = {
        "timestep_idx": timestep_idx,
        "block_idx": block_idx,
        "cond_tag": cond_tag,
        "frame_scores": frame_scores.detach().cpu(),
        "frame_similarity": frame_similarity.detach().cpu(),
    }
    _ATTNSCORE_DIRTY_FILES.add(save_path)

    flush_interval = max(1, _get_int_env("ATTNSCORE_FLUSH_INTERVAL", 2048))
    _ATTNSCORE_FLUSH_COUNTS[save_path] = _ATTNSCORE_FLUSH_COUNTS.get(save_path, 0) + 1
    if _ATTNSCORE_FLUSH_COUNTS[save_path] % flush_interval == 0:
        _flush_attnscore_value_file(save_path)


def _excel_column_name(index: int) -> str:
    result = []
    while index > 0:
        index, remainder = divmod(index - 1, 26)
        result.append(chr(ord("A") + remainder))
    return "".join(reversed(result))


def _write_excel_sheet_xml(sheet_path: str, rows: list[list[Union[str, int, float]]]) -> None:
    with open(sheet_path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>')
        f.write(
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            "<sheetData>"
        )
        for row_idx, row in enumerate(rows, start=1):
            f.write(f'<row r="{row_idx}">')
            for col_idx, value in enumerate(row, start=1):
                if value is None or value == "":
                    continue
                cell_ref = f"{_excel_column_name(col_idx)}{row_idx}"
                if isinstance(value, str):
                    f.write(
                        f'<c r="{cell_ref}" t="inlineStr"><is><t>{escape(value)}</t></is></c>'
                    )
                else:
                    f.write(f'<c r="{cell_ref}"><v>{value}</v></c>')
            f.write("</row>")
        f.write("</sheetData></worksheet>")


def _build_frame_block_ranges(num_frames: int, num_blocks: int) -> list[tuple[int, int]]:
    if num_frames <= 0:
        return []

    num_blocks = max(1, min(num_blocks, num_frames))
    base_size, remainder = divmod(num_frames, num_blocks)
    ranges = []
    start = 0
    for block_idx in range(num_blocks):
        block_size = base_size + (1 if block_idx < remainder else 0)
        end = start + block_size
        ranges.append((start, end))
        start = end
    return ranges


def _compute_prefix_block_stats(
    frame_scores: torch.Tensor,
    *,
    num_blocks: int,
) -> tuple[list[dict[str, Union[int, float]]], float, float, float]:
    num_query_frames, num_key_frames = frame_scores.shape
    block_ranges = _build_frame_block_ranges(num_query_frames, num_blocks)
    if not block_ranges:
        return [], 0.0, 0.0, 0.0

    query_frame_to_block = {}
    for block_idx, (start, end) in enumerate(block_ranges):
        for frame_idx in range(start, end):
            query_frame_to_block[frame_idx] = block_idx

    rows = []
    prefix_means = []
    for query_frame in range(num_query_frames):
        prefix_end_frame = min(query_frame, num_key_frames - 1)
        prefix_frame_count = prefix_end_frame + 1
        prefix_scores = frame_scores[query_frame, :prefix_frame_count]
        prefix_score_sum = float(prefix_scores.sum().item())
        prefix_score_mean = prefix_score_sum / prefix_frame_count
        prefix_means.append(prefix_score_mean)
        rows.append(
            {
                "query_frame": query_frame,
                "query_frame_block": query_frame_to_block[query_frame],
                "prefix_end_frame": prefix_end_frame,
                "prefix_frame_count": prefix_frame_count,
                "prefix_score_sum": prefix_score_sum,
                "prefix_score_mean": prefix_score_mean,
            }
        )

    return rows, float(sum(prefix_means) / len(prefix_means)), float(min(prefix_means)), float(max(prefix_means))


def _write_attnscore_excel_file(save_path: str, store: Dict[str, Dict[str, Any]]) -> None:
    entries = sorted(
        store.items(),
        key=lambda item: (
            item[1]["timestep_idx"],
            item[1]["block_idx"],
            item[1]["cond_tag"],
        ),
    )

    num_frame_blocks = max(1, _get_int_env("ATTNSCORE_FRAME_BLOCKS", 4))
    max_score_cols = max((entry["frame_scores"].shape[1] for _, entry in entries), default=0)
    max_sim_cols = max((entry["frame_similarity"].shape[1] for _, entry in entries), default=0)

    summary_rows: list[list[Union[str, int, float]]] = [
        [
            "entry_key",
            "timestep_idx",
            "block_idx",
            "cond_tag",
            "num_query_frames",
            "num_key_frames",
            "num_frame_blocks",
            "prefix_score_mean_over_queries",
            "prefix_score_min",
            "prefix_score_max",
        ]
    ]
    score_rows: list[list[Union[str, int, float]]] = [
        ["entry_key", "timestep_idx", "block_idx", "cond_tag", "query_frame"]
        + [f"kv_frame_{idx}" for idx in range(max_score_cols)]
    ]
    sim_rows: list[list[Union[str, int, float]]] = [
        ["entry_key", "timestep_idx", "block_idx", "cond_tag", "query_frame"]
        + [f"sim_frame_{idx}" for idx in range(max_sim_cols)]
    ]
    prefix_rows: list[list[Union[str, int, float]]] = [
        [
            "entry_key",
            "timestep_idx",
            "block_idx",
            "cond_tag",
            "query_frame",
            "query_frame_block",
            "prefix_end_frame",
            "prefix_frame_count",
            "prefix_score_sum",
            "prefix_score_mean",
        ]
    ]

    for entry_key, entry in entries:
        frame_scores = entry["frame_scores"]
        frame_similarity = entry["frame_similarity"]
        prefix_stats, prefix_mean_all, prefix_min, prefix_max = _compute_prefix_block_stats(
            frame_scores, num_blocks=num_frame_blocks
        )
        summary_rows.append(
            [
                entry_key,
                entry["timestep_idx"],
                entry["block_idx"],
                entry["cond_tag"],
                frame_scores.shape[0],
                frame_scores.shape[1],
                num_frame_blocks,
                prefix_mean_all,
                prefix_min,
                prefix_max,
            ]
        )

        for query_idx in range(frame_scores.shape[0]):
            score_rows.append(
                [
                    entry_key,
                    entry["timestep_idx"],
                    entry["block_idx"],
                    entry["cond_tag"],
                    query_idx,
                ]
                + frame_scores[query_idx].tolist()
            )

        for query_idx in range(frame_similarity.shape[0]):
            sim_rows.append(
                [
                    entry_key,
                    entry["timestep_idx"],
                    entry["block_idx"],
                    entry["cond_tag"],
                    query_idx,
                ]
                + frame_similarity[query_idx].tolist()
            )

        for row in prefix_stats:
            prefix_rows.append(
                [
                    entry_key,
                    entry["timestep_idx"],
                    entry["block_idx"],
                    entry["cond_tag"],
                    row["query_frame"],
                    row["query_frame_block"],
                    row["prefix_end_frame"],
                    row["prefix_frame_count"],
                    row["prefix_score_sum"],
                    row["prefix_score_mean"],
                ]
            )

    with tempfile.TemporaryDirectory() as tmp_dir:
        summary_xml = os.path.join(tmp_dir, "sheet1.xml")
        score_xml = os.path.join(tmp_dir, "sheet2.xml")
        sim_xml = os.path.join(tmp_dir, "sheet3.xml")
        prefix_xml = os.path.join(tmp_dir, "sheet4.xml")

        _write_excel_sheet_xml(summary_xml, summary_rows)
        _write_excel_sheet_xml(score_xml, score_rows)
        _write_excel_sheet_xml(sim_xml, sim_rows)
        _write_excel_sheet_xml(prefix_xml, prefix_rows)

        with zipfile.ZipFile(save_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "[Content_Types].xml",
                (
                    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                    '<Default Extension="xml" ContentType="application/xml"/>'
                    '<Override PartName="/xl/workbook.xml" '
                    'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                    '<Override PartName="/xl/worksheets/sheet1.xml" '
                    'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                    '<Override PartName="/xl/worksheets/sheet2.xml" '
                    'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                    '<Override PartName="/xl/worksheets/sheet3.xml" '
                    'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                    '<Override PartName="/xl/worksheets/sheet4.xml" '
                    'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                    "</Types>"
                ),
            )
            zf.writestr(
                "_rels/.rels",
                (
                    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" '
                    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
                    'Target="xl/workbook.xml"/>'
                    "</Relationships>"
                ),
            )
            zf.writestr(
                "xl/workbook.xml",
                (
                    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                    '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                    "<sheets>"
                    '<sheet name="summary" sheetId="1" r:id="rId1"/>'
                    '<sheet name="frame_scores" sheetId="2" r:id="rId2"/>'
                    '<sheet name="frame_similarity" sheetId="3" r:id="rId3"/>'
                    '<sheet name="prefix_block_stats" sheetId="4" r:id="rId4"/>'
                    "</sheets></workbook>"
                ),
            )
            zf.writestr(
                "xl/_rels/workbook.xml.rels",
                (
                    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" '
                    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                    'Target="worksheets/sheet1.xml"/>'
                    '<Relationship Id="rId2" '
                    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                    'Target="worksheets/sheet2.xml"/>'
                    '<Relationship Id="rId3" '
                    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                    'Target="worksheets/sheet3.xml"/>'
                    '<Relationship Id="rId4" '
                    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                    'Target="worksheets/sheet4.xml"/>'
                    "</Relationships>"
                ),
            )
            zf.write(summary_xml, arcname="xl/worksheets/sheet1.xml")
            zf.write(score_xml, arcname="xl/worksheets/sheet2.xml")
            zf.write(sim_xml, arcname="xl/worksheets/sheet3.xml")
            zf.write(prefix_xml, arcname="xl/worksheets/sheet4.xml")


def _write_attnscore_text_file(save_path: str, store: Dict[str, Dict[str, Any]]) -> None:
    entries = sorted(
        store.items(),
        key=lambda item: (
            item[1]["timestep_idx"],
            item[1]["block_idx"],
            item[1]["cond_tag"],
        ),
    )
    num_frame_blocks = max(1, _get_int_env("ATTNSCORE_FRAME_BLOCKS", 4))

    with open(save_path, "w", encoding="utf-8") as f:
        for entry_key, entry in entries:
            prefix_stats, prefix_mean_all, prefix_min, prefix_max = _compute_prefix_block_stats(
                entry["frame_scores"], num_blocks=num_frame_blocks
            )
            f.write(
                f"{entry_key}\ttimestep={entry['timestep_idx']}\tblock={entry['block_idx']}\tcond={entry['cond_tag']}\n"
            )
            f.write(
                "prefix_summary\t"
                f"num_frame_blocks={num_frame_blocks}\t"
                f"prefix_score_mean_over_queries={prefix_mean_all:.8f}\t"
                f"prefix_score_min={prefix_min:.8f}\t"
                f"prefix_score_max={prefix_max:.8f}\n"
            )
            f.write("frame_scores\n")
            for row in entry["frame_scores"].tolist():
                f.write("\t".join(f"{value:.8f}" for value in row) + "\n")
            f.write("frame_similarity\n")
            for row in entry["frame_similarity"].tolist():
                f.write("\t".join(f"{value:.8f}" for value in row) + "\n")
            f.write("prefix_block_stats\n")
            for row in prefix_stats:
                f.write(
                    "\t".join(
                        [
                            f"query_frame={row['query_frame']}",
                            f"query_frame_block={row['query_frame_block']}",
                            f"prefix_end_frame={row['prefix_end_frame']}",
                            f"prefix_frame_count={row['prefix_frame_count']}",
                            f"prefix_score_sum={row['prefix_score_sum']:.8f}",
                            f"prefix_score_mean={row['prefix_score_mean']:.8f}",
                        ]
                    )
                    + "\n"
                )
            f.write("\n")


def _maybe_save_attnscore_heatmaps(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    timestep_idx: int,
    block_idx: int,
    is_cond: bool,
    tokens_per_frame: Optional[int],
) -> None:
    if not _collect_attnscore_enabled():
        return
    if timestep_idx < 0 or block_idx < 0:
        return
    if tokens_per_frame is None or tokens_per_frame <= 0:
        return

    max_timesteps = _get_int_env("ATTNSCORE_MAX_TIMESTEPS", 50)
    if max_timesteps >= 0 and timestep_idx >= max_timesteps:
        return

    if query.shape[1] % tokens_per_frame != 0 or key.shape[1] % tokens_per_frame != 0:
        logger.warning(
            "Skip attention score dump at t=%d b=%d due to non-divisible seq len (query=%d key=%d tokens_per_frame=%d)",
            timestep_idx,
            block_idx,
            query.shape[1],
            key.shape[1],
            tokens_per_frame,
        )
        return

    query_frames = query.shape[1] // tokens_per_frame
    key_frames = key.shape[1] // tokens_per_frame
    if query_frames <= 1 or key_frames <= 1:
        return

    head_dim = query.shape[-1]
    query_frame = query.detach().float().reshape(
        query.shape[0], query_frames, tokens_per_frame, query.shape[2], head_dim
    )
    key_frame = key.detach().float().reshape(
        key.shape[0], key_frames, tokens_per_frame, key.shape[2], head_dim
    )

    query_frame = query_frame.mean(dim=2).permute(0, 2, 1, 3).contiguous()
    key_frame = key_frame.mean(dim=2).permute(0, 2, 1, 3).contiguous()

    frame_logits = torch.matmul(query_frame, key_frame.transpose(-1, -2)) / math.sqrt(head_dim)
    frame_scores = torch.softmax(frame_logits, dim=-1).mean(dim=(0, 1)).cpu()

    normalized_scores = F.normalize(frame_scores, dim=-1)
    frame_similarity = normalized_scores @ normalized_scores.transpose(0, 1)
    frame_similarity = frame_similarity.clamp(-1.0, 1.0).cpu()

    attnscore_root = os.getenv(
        "ATTNSCORE_ROOT",
        os.getenv("KVINFO_ROOT", os.path.join(os.getcwd(), "results", "attnscore")),
    )
    attnscore_dir = os.getenv("ATTNSCOREDIR", os.getenv("KVINFODIR", "default"))
    save_dir = os.path.join(attnscore_root, attnscore_dir)
    os.makedirs(save_dir, exist_ok=True)

    cond_tag = "cond" if is_cond else "uncond"
    pp_rank = 0
    file_stem = f"attnscore_t{timestep_idx}_b{block_idx}_rank{pp_rank}_{cond_tag}"
    title_suffix = f"t={timestep_idx} block={block_idx} rank={pp_rank} {cond_tag}"

    _record_attnscore_values(
        frame_scores,
        frame_similarity,
        save_dir,
        timestep_idx=timestep_idx,
        block_idx=block_idx,
        cond_tag=cond_tag,
    )

    _save_heatmap(
        frame_scores,
        os.path.join(save_dir, f"{file_stem}_frame_scores.png"),
        title=f"Wan Self-Attn Frame Scores | {title_suffix}",
        xlabel="Key/Value Frame",
        ylabel="Query Frame",
        vmin=0.0,
        vmax=1.0,
    )
    _save_heatmap(
        frame_similarity,
        os.path.join(save_dir, f"{file_stem}_frame_similarity.png"),
        title=f"Wan Self-Attn Frame Similarity | {title_suffix}",
        xlabel="Query Frame",
        ylabel="Query Frame",
        vmin=-1.0,
        vmax=1.0,
    )

def _get_qkv_projections(attn: "WanAttention", hidden_states: torch.Tensor, encoder_hidden_states: torch.Tensor):
    # encoder_hidden_states is only passed for cross-attention
    if encoder_hidden_states is None:
        encoder_hidden_states = hidden_states

    if attn.fused_projections:
        if attn.cross_attention_dim_head is None:
            # In self-attention layers, we can fuse the entire QKV projection into a single linear
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            # In cross-attention layers, we can only fuse the KV projections into a single linear
            query = attn.to_q(hidden_states)
            key, value = attn.to_kv(encoder_hidden_states).chunk(2, dim=-1)
    else:
        query = attn.to_q(hidden_states)
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
    return query, key, value


def _get_added_kv_projections(attn: "WanAttention", encoder_hidden_states_img: torch.Tensor):
    if attn.fused_projections:
        key_img, value_img = attn.to_added_kv(encoder_hidden_states_img).chunk(2, dim=-1)
    else:
        key_img = attn.add_k_proj(encoder_hidden_states_img)
        value_img = attn.add_v_proj(encoder_hidden_states_img)
    return key_img, value_img


class WanAttnProcessor:
    _attention_backend = None
    _parallel_config = None

    def __init__(self):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "WanAttnProcessor requires PyTorch 2.0. To use it, please upgrade PyTorch to version 2.0 or higher."
            )

    def __call__(
        self,
        attn: "WanAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        timestep_idx = -1,
        block_idx = -1,
        is_cond = True,
        tokens_per_frame: Optional[int] = None,
    ) -> torch.Tensor:
        encoder_hidden_states_img = None
        if attn.add_k_proj is not None:
            # 512 is the context length of the text encoder, hardcoded for now
            image_context_length = encoder_hidden_states.shape[1] - 512
            encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
            encoder_hidden_states = encoder_hidden_states[:, image_context_length:]

        query, key, value = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        # print(f"Check Key Shape there: {key.shape}")
        
        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:

            def apply_rotary_emb(
                hidden_states: torch.Tensor,
                freqs_cos: torch.Tensor,
                freqs_sin: torch.Tensor,
            ):
                x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
                cos = freqs_cos[..., 0::2]
                sin = freqs_sin[..., 1::2]
                out = torch.empty_like(hidden_states)
                out[..., 0::2] = x1 * cos - x2 * sin
                out[..., 1::2] = x1 * sin + x2 * cos
                return out.type_as(hidden_states)

            query = apply_rotary_emb(query, *rotary_emb)
            key = apply_rotary_emb(key, *rotary_emb)

        # print(f"Check Key Shape thereee: {key.shape}")
        
        # I2V task
        hidden_states_img = None
        if encoder_hidden_states_img is not None:
            key_img, value_img = _get_added_kv_projections(attn, encoder_hidden_states_img)
            key_img = attn.norm_added_k(key_img)

            key_img = key_img.unflatten(2, (attn.heads, -1))
            value_img = value_img.unflatten(2, (attn.heads, -1))

            hidden_states_img = dispatch_attention_fn(
                query,
                key_img,
                value_img,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )
            hidden_states_img = hidden_states_img.flatten(2, 3)
            hidden_states_img = hidden_states_img.type_as(query)

        # print(f"Check Key Shape: {query.shape}; Value Shape: {key.shape}")
        # if query.shape == key.shape:
        #     print(f"HaHa")
        
        # 这里回头需要验证下，收集的key是否需要有位置编码
        if os.getenv("COLLECTKVINFO", "0") == "1":
            # 这里是为了只保存self attention，而不是cross attention
            if query.shape == key.shape:
                assert query.shape == value.shape
                save_dir, kvinfo_dir = _get_kvinfo_save_dir()
                cond_tag = "cond" if is_cond else "uncond"
                # _maybe_save_kv_tensor(key, save_dir, "key", timestep_idx, block_idx, cond_tag, kvinfo_dir)
                # _maybe_save_kv_tensor(value, save_dir, "value", timestep_idx, block_idx, cond_tag, kvinfo_dir)
                _maybe_save_kv_tensor2(key, save_dir, "key", timestep_idx, block_idx, cond_tag, kvinfo_dir)
                _maybe_save_kv_tensor2(value, save_dir, "value", timestep_idx, block_idx, cond_tag, kvinfo_dir)

        if query.shape == key.shape:
            _maybe_save_attnscore_heatmaps(
                query,
                key,
                timestep_idx=timestep_idx,
                block_idx=block_idx,
                is_cond=is_cond,
                tokens_per_frame=tokens_per_frame,
            )
        
        hidden_states = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        if hidden_states_img is not None:
            hidden_states = hidden_states + hidden_states_img

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states


class WanAttnProcessor2_0:
    def __new__(cls, *args, **kwargs):
        deprecation_message = (
            "The WanAttnProcessor2_0 class is deprecated and will be removed in a future version. "
            "Please use WanAttnProcessor instead. "
        )
        deprecate("WanAttnProcessor2_0", "1.0.0", deprecation_message, standard_warn=False)
        return WanAttnProcessor(*args, **kwargs)


class WanAttention(torch.nn.Module, AttentionModuleMixin):
    _default_processor_cls = WanAttnProcessor
    _available_processors = [WanAttnProcessor]

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        eps: float = 1e-5,
        dropout: float = 0.0,
        added_kv_proj_dim: Optional[int] = None,
        cross_attention_dim_head: Optional[int] = None,
        processor=None,
        is_cross_attention=None,
    ):
        super().__init__()

        self.inner_dim = dim_head * heads
        self.heads = heads
        self.added_kv_proj_dim = added_kv_proj_dim
        self.cross_attention_dim_head = cross_attention_dim_head
        self.kv_inner_dim = self.inner_dim if cross_attention_dim_head is None else cross_attention_dim_head * heads

        self.to_q = torch.nn.Linear(dim, self.inner_dim, bias=True)
        self.to_k = torch.nn.Linear(dim, self.kv_inner_dim, bias=True)
        self.to_v = torch.nn.Linear(dim, self.kv_inner_dim, bias=True)
        self.to_out = torch.nn.ModuleList(
            [
                torch.nn.Linear(self.inner_dim, dim, bias=True),
                torch.nn.Dropout(dropout),
            ]
        )
        self.norm_q = torch.nn.RMSNorm(dim_head * heads, eps=eps, elementwise_affine=True)
        self.norm_k = torch.nn.RMSNorm(dim_head * heads, eps=eps, elementwise_affine=True)

        self.add_k_proj = self.add_v_proj = None
        if added_kv_proj_dim is not None:
            self.add_k_proj = torch.nn.Linear(added_kv_proj_dim, self.inner_dim, bias=True)
            self.add_v_proj = torch.nn.Linear(added_kv_proj_dim, self.inner_dim, bias=True)
            self.norm_added_k = torch.nn.RMSNorm(dim_head * heads, eps=eps)

        self.is_cross_attention = cross_attention_dim_head is not None

        self.set_processor(processor)

    def fuse_projections(self):
        if getattr(self, "fused_projections", False):
            return

        if self.cross_attention_dim_head is None:
            concatenated_weights = torch.cat([self.to_q.weight.data, self.to_k.weight.data, self.to_v.weight.data])
            concatenated_bias = torch.cat([self.to_q.bias.data, self.to_k.bias.data, self.to_v.bias.data])
            out_features, in_features = concatenated_weights.shape
            with torch.device("meta"):
                self.to_qkv = nn.Linear(in_features, out_features, bias=True)
            self.to_qkv.load_state_dict(
                {"weight": concatenated_weights, "bias": concatenated_bias}, strict=True, assign=True
            )
        else:
            concatenated_weights = torch.cat([self.to_k.weight.data, self.to_v.weight.data])
            concatenated_bias = torch.cat([self.to_k.bias.data, self.to_v.bias.data])
            out_features, in_features = concatenated_weights.shape
            with torch.device("meta"):
                self.to_kv = nn.Linear(in_features, out_features, bias=True)
            self.to_kv.load_state_dict(
                {"weight": concatenated_weights, "bias": concatenated_bias}, strict=True, assign=True
            )

        if self.added_kv_proj_dim is not None:
            concatenated_weights = torch.cat([self.add_k_proj.weight.data, self.add_v_proj.weight.data])
            concatenated_bias = torch.cat([self.add_k_proj.bias.data, self.add_v_proj.bias.data])
            out_features, in_features = concatenated_weights.shape
            with torch.device("meta"):
                self.to_added_kv = nn.Linear(in_features, out_features, bias=True)
            self.to_added_kv.load_state_dict(
                {"weight": concatenated_weights, "bias": concatenated_bias}, strict=True, assign=True
            )

        self.fused_projections = True

    @torch.no_grad()
    def unfuse_projections(self):
        if not getattr(self, "fused_projections", False):
            return

        if hasattr(self, "to_qkv"):
            delattr(self, "to_qkv")
        if hasattr(self, "to_kv"):
            delattr(self, "to_kv")
        if hasattr(self, "to_added_kv"):
            delattr(self, "to_added_kv")

        self.fused_projections = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        timestep_idx = -1,
        block_idx = -1,
        is_cond = True,
        tokens_per_frame: Optional[int] = None,
        **kwargs,
    ) -> torch.Tensor:
        if os.getenv("COLLECTKVINFO", "0") == "0" and os.getenv("COLLECTATTNSCORE", "0") == "0":
            return self.processor(self, hidden_states, encoder_hidden_states, attention_mask, rotary_emb, **kwargs)
        else:
            return self.processor(
                self,
                hidden_states,
                encoder_hidden_states,
                attention_mask,
                rotary_emb,
                timestep_idx,
                block_idx,
                is_cond,
                tokens_per_frame,
                **kwargs,
            )

class WanImageEmbedding(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, pos_embed_seq_len=None):
        super().__init__()

        self.norm1 = FP32LayerNorm(in_features)
        self.ff = FeedForward(in_features, out_features, mult=1, activation_fn="gelu")
        self.norm2 = FP32LayerNorm(out_features)
        if pos_embed_seq_len is not None:
            self.pos_embed = nn.Parameter(torch.zeros(1, pos_embed_seq_len, in_features))
        else:
            self.pos_embed = None

    def forward(self, encoder_hidden_states_image: torch.Tensor) -> torch.Tensor:
        if self.pos_embed is not None:
            batch_size, seq_len, embed_dim = encoder_hidden_states_image.shape
            encoder_hidden_states_image = encoder_hidden_states_image.view(-1, 2 * seq_len, embed_dim)
            encoder_hidden_states_image = encoder_hidden_states_image + self.pos_embed

        hidden_states = self.norm1(encoder_hidden_states_image)
        hidden_states = self.ff(hidden_states)
        hidden_states = self.norm2(hidden_states)
        return hidden_states


class WanTimeTextImageEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        time_freq_dim: int,
        time_proj_dim: int,
        text_embed_dim: int,
        image_embed_dim: Optional[int] = None,
        pos_embed_seq_len: Optional[int] = None,
    ):
        super().__init__()

        self.timesteps_proj = Timesteps(num_channels=time_freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(in_channels=time_freq_dim, time_embed_dim=dim)
        self.act_fn = nn.SiLU()
        self.time_proj = nn.Linear(dim, time_proj_dim)
        self.text_embedder = PixArtAlphaTextProjection(text_embed_dim, dim, act_fn="gelu_tanh")

        self.image_embedder = None
        if image_embed_dim is not None:
            self.image_embedder = WanImageEmbedding(image_embed_dim, dim, pos_embed_seq_len=pos_embed_seq_len)

    def forward(
        self,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
        timestep_seq_len: Optional[int] = None,
    ):
        timestep = self.timesteps_proj(timestep)
        if timestep_seq_len is not None:
            timestep = timestep.unflatten(0, (-1, timestep_seq_len))

        time_embedder_dtype = next(iter(self.time_embedder.parameters())).dtype
        if timestep.dtype != time_embedder_dtype and time_embedder_dtype != torch.int8:
            timestep = timestep.to(time_embedder_dtype)
        temb = self.time_embedder(timestep).type_as(encoder_hidden_states)
        timestep_proj = self.time_proj(self.act_fn(temb))

        encoder_hidden_states = self.text_embedder(encoder_hidden_states)
        if encoder_hidden_states_image is not None:
            encoder_hidden_states_image = self.image_embedder(encoder_hidden_states_image)

        return temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image


class WanRotaryPosEmbed(nn.Module):
    def __init__(
        self,
        attention_head_dim: int,
        patch_size: Tuple[int, int, int],
        max_seq_len: int,
        theta: float = 10000.0,
    ):
        super().__init__()

        self.attention_head_dim = attention_head_dim
        self.patch_size = patch_size
        self.max_seq_len = max_seq_len

        h_dim = w_dim = 2 * (attention_head_dim // 6)
        t_dim = attention_head_dim - h_dim - w_dim

        self.t_dim = t_dim
        self.h_dim = h_dim
        self.w_dim = w_dim

        freqs_dtype = torch.float32 if torch.backends.mps.is_available() else torch.float64

        freqs_cos = []
        freqs_sin = []

        for dim in [t_dim, h_dim, w_dim]:
            freq_cos, freq_sin = get_1d_rotary_pos_embed(
                dim,
                max_seq_len,
                theta,
                use_real=True,
                repeat_interleave_real=True,
                freqs_dtype=freqs_dtype,
            )
            freqs_cos.append(freq_cos)
            freqs_sin.append(freq_sin)

        self.register_buffer("freqs_cos", torch.cat(freqs_cos, dim=1), persistent=False)
        self.register_buffer("freqs_sin", torch.cat(freqs_sin, dim=1), persistent=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.patch_size
        ppf, pph, ppw = num_frames // p_t, height // p_h, width // p_w

        split_sizes = [self.t_dim, self.h_dim, self.w_dim]

        freqs_cos = self.freqs_cos.split(split_sizes, dim=1)
        freqs_sin = self.freqs_sin.split(split_sizes, dim=1)

        freqs_cos_f = freqs_cos[0][:ppf].view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_cos_h = freqs_cos[1][:pph].view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_cos_w = freqs_cos[2][:ppw].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)

        freqs_sin_f = freqs_sin[0][:ppf].view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_sin_h = freqs_sin[1][:pph].view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_sin_w = freqs_sin[2][:ppw].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)

        freqs_cos = torch.cat([freqs_cos_f, freqs_cos_h, freqs_cos_w], dim=-1).reshape(1, ppf * pph * ppw, 1, -1)
        freqs_sin = torch.cat([freqs_sin_f, freqs_sin_h, freqs_sin_w], dim=-1).reshape(1, ppf * pph * ppw, 1, -1)

        return freqs_cos, freqs_sin


@maybe_allow_in_graph
class WanTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        qk_norm: str = "rms_norm_across_heads",
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        added_kv_proj_dim: Optional[int] = None,
    ):
        super().__init__()

        # 1. Self-attention
        self.norm1 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        self.attn1 = WanAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            cross_attention_dim_head=None,
            processor=WanAttnProcessor(),
        )

        # 2. Cross-attention
        self.attn2 = WanAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            added_kv_proj_dim=added_kv_proj_dim,
            cross_attention_dim_head=dim // num_heads,
            processor=WanAttnProcessor(),
        )
        self.norm2 = FP32LayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()

        # 3. Feed-forward
        self.ffn = FeedForward(dim, inner_dim=ffn_dim, activation_fn="gelu-approximate")
        self.norm3 = FP32LayerNorm(dim, eps, elementwise_affine=False)

        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: torch.Tensor,
        timestep_idx = -1,
        block_idx = -1,
        is_cond = True,
        tokens_per_frame: Optional[int] = None,
    ) -> torch.Tensor:
        if temb.ndim == 4:
            # temb: batch_size, seq_len, 6, inner_dim (wan2.2 ti2v)
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table.unsqueeze(0) + temb.float()
            ).chunk(6, dim=2)
            # batch_size, seq_len, 1, inner_dim
            shift_msa = shift_msa.squeeze(2)
            scale_msa = scale_msa.squeeze(2)
            gate_msa = gate_msa.squeeze(2)
            c_shift_msa = c_shift_msa.squeeze(2)
            c_scale_msa = c_scale_msa.squeeze(2)
            c_gate_msa = c_gate_msa.squeeze(2)
        else:
            # temb: batch_size, 6, inner_dim (wan2.1/wan2.2 14B)
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                self.scale_shift_table + temb.float()
            ).chunk(6, dim=1)

        # 1. Self-attention
        # print(f"Check Hidden States Shape in WanTransformerBlock: {hidden_states.shape}")
        norm_hidden_states = (self.norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(hidden_states)
        if os.getenv("COLLECTKVINFO", "0") == "1":
            save_dir, kvinfo_dir = _get_kvinfo_save_dir()
            cond_tag = "cond" if is_cond else "uncond"
            _maybe_save_kv_tensor2(
                norm_hidden_states, save_dir, "hiddenstates", timestep_idx, block_idx, cond_tag, kvinfo_dir
            )
        if os.getenv("COLLECTKVINFO", "0") == "0" and os.getenv("COLLECTATTNSCORE", "0") == "0":
            attn_output = self.attn1(norm_hidden_states, None, None, rotary_emb)
        else:
            attn_output = self.attn1(
                norm_hidden_states,
                None,
                None,
                rotary_emb,
                timestep_idx,
                block_idx,
                is_cond,
                tokens_per_frame=tokens_per_frame,
            )
        hidden_states = (hidden_states.float() + attn_output * gate_msa).type_as(hidden_states)

        # 2. Cross-attention
        norm_hidden_states = self.norm2(hidden_states.float()).type_as(hidden_states)
        attn_output = self.attn2(norm_hidden_states, encoder_hidden_states, None, None)
        hidden_states = hidden_states + attn_output

        # 3. Feed-forward
        norm_hidden_states = (self.norm3(hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(
            hidden_states
        )
        ff_output = self.ffn(norm_hidden_states)
        hidden_states = (hidden_states.float() + ff_output.float() * c_gate_msa).type_as(hidden_states)

        return hidden_states


class WanTransformer3DModel(
    ModelMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin, CacheMixin, AttentionMixin
):
    r"""
    A Transformer model for video-like data used in the Wan model.

    Args:
        patch_size (`Tuple[int]`, defaults to `(1, 2, 2)`):
            3D patch dimensions for video embedding (t_patch, h_patch, w_patch).
        num_attention_heads (`int`, defaults to `40`):
            Fixed length for text embeddings.
        attention_head_dim (`int`, defaults to `128`):
            The number of channels in each head.
        in_channels (`int`, defaults to `16`):
            The number of channels in the input.
        out_channels (`int`, defaults to `16`):
            The number of channels in the output.
        text_dim (`int`, defaults to `512`):
            Input dimension for text embeddings.
        freq_dim (`int`, defaults to `256`):
            Dimension for sinusoidal time embeddings.
        ffn_dim (`int`, defaults to `13824`):
            Intermediate dimension in feed-forward network.
        num_layers (`int`, defaults to `40`):
            The number of layers of transformer blocks to use.
        window_size (`Tuple[int]`, defaults to `(-1, -1)`):
            Window size for local attention (-1 indicates global attention).
        cross_attn_norm (`bool`, defaults to `True`):
            Enable cross-attention normalization.
        qk_norm (`bool`, defaults to `True`):
            Enable query/key normalization.
        eps (`float`, defaults to `1e-6`):
            Epsilon value for normalization layers.
        add_img_emb (`bool`, defaults to `False`):
            Whether to use img_emb.
        added_kv_proj_dim (`int`, *optional*, defaults to `None`):
            The number of channels to use for the added key and value projections. If `None`, no projection is used.
    """

    _supports_gradient_checkpointing = True
    _skip_layerwise_casting_patterns = ["patch_embedding", "condition_embedder", "norm"]
    _no_split_modules = ["WanTransformerBlock"]
    _keep_in_fp32_modules = ["time_embedder", "scale_shift_table", "norm1", "norm2", "norm3"]
    _keys_to_ignore_on_load_unexpected = ["norm_added_q"]
    _repeated_blocks = ["WanTransformerBlock"]
    _cp_plan = {
        "rope": {
            0: ContextParallelInput(split_dim=1, expected_dims=4, split_output=True),
            1: ContextParallelInput(split_dim=1, expected_dims=4, split_output=True),
        },
        "blocks.0": {
            "hidden_states": ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
        },
        "blocks.*": {
            "encoder_hidden_states": ContextParallelInput(split_dim=1, expected_dims=3, split_output=False),
        },
        "proj_out": ContextParallelOutput(gather_dim=1, expected_dims=3),
        "": {
            "timestep": ContextParallelInput(split_dim=1, expected_dims=2, split_output=False),
        },
    }

    @register_to_config
    def __init__(
        self,
        patch_size: Tuple[int, ...] = (1, 2, 2),
        num_attention_heads: int = 40,
        attention_head_dim: int = 128,
        in_channels: int = 16,
        out_channels: int = 16,
        text_dim: int = 4096,
        freq_dim: int = 256,
        ffn_dim: int = 13824,
        num_layers: int = 40,
        cross_attn_norm: bool = True,
        qk_norm: Optional[str] = "rms_norm_across_heads",
        eps: float = 1e-6,
        image_dim: Optional[int] = None,
        added_kv_proj_dim: Optional[int] = None,
        rope_max_seq_len: int = 1024,
        pos_embed_seq_len: Optional[int] = None,
    ) -> None:
        super().__init__()

        inner_dim = num_attention_heads * attention_head_dim
        out_channels = out_channels or in_channels

        # 1. Patch & position embedding
        self.rope = WanRotaryPosEmbed(attention_head_dim, patch_size, rope_max_seq_len)
        self.patch_embedding = nn.Conv3d(in_channels, inner_dim, kernel_size=patch_size, stride=patch_size)

        # 2. Condition embeddings
        # image_embedding_dim=1280 for I2V model
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=freq_dim,
            time_proj_dim=inner_dim * 6,
            text_embed_dim=text_dim,
            image_embed_dim=image_dim,
            pos_embed_seq_len=pos_embed_seq_len,
        )

        # 3. Transformer blocks
        self.blocks = nn.ModuleList(
            [
                WanTransformerBlock(
                    inner_dim, ffn_dim, num_attention_heads, qk_norm, cross_attn_norm, eps, added_kv_proj_dim
                )
                for _ in range(num_layers)
            ]
        )

        # 4. Output norm & projection
        self.norm_out = FP32LayerNorm(inner_dim, eps, elementwise_affine=False)
        self.proj_out = nn.Linear(inner_dim, out_channels * math.prod(patch_size))
        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, inner_dim) / inner_dim**0.5)

        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        timestep_idx = -1,
        is_cond = True,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                logger.warning(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )

        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.config.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        rotary_emb = self.rope(hidden_states)
        
        # cos, sin = rotary_emb
        # torch.save(
        #     cos.detach().cpu(),
        #     f"/home/lyz/VideoGenerator/xDiT_self/debug/rope/rope_cos_total.pt",
        # )
        # torch.save(
        #     sin.detach().cpu(),
        #     f"/home/lyz/VideoGenerator/xDiT_self/debug/rope/rope_sin_total.pt",
        # )
        # assert 0

        hidden_states = self.patch_embedding(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2)

        # timestep shape: batch_size, or batch_size, seq_len (wan 2.2 ti2v)
        if timestep.ndim == 2:
            ts_seq_len = timestep.shape[1]
            timestep = timestep.flatten()  # batch_size * seq_len
        else:
            ts_seq_len = None

        temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = self.condition_embedder(
            timestep, encoder_hidden_states, encoder_hidden_states_image, timestep_seq_len=ts_seq_len
        )
        if ts_seq_len is not None:
            # batch_size, seq_len, 6, inner_dim
            timestep_proj = timestep_proj.unflatten(2, (6, -1))
        else:
            # batch_size, 6, inner_dim
            timestep_proj = timestep_proj.unflatten(1, (6, -1))

        if encoder_hidden_states_image is not None:
            encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

        # 4. Transformer blocks
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for block in self.blocks:
                hidden_states = self._gradient_checkpointing_func(
                    block, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb
                )
        else:
            # print(f"Check Hidden States Shape: {hidden_states.shape}; Rotary Emb Shape[0]: {rotary_emb[0].shape}; Rotary Emb Shape[1]: {rotary_emb[1].shape}")
            tokens_per_frame = post_patch_height * post_patch_width
            if os.getenv("COLLECTKVINFO", "0") == "0" and os.getenv("COLLECTATTNSCORE", "0") == "0":
                for block in self.blocks:
                    hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)
            else:
                assert timestep_idx != -1
                for block_idx, block in enumerate(self.blocks):
                    hidden_states = block(
                        hidden_states,
                        encoder_hidden_states,
                        timestep_proj,
                        rotary_emb,
                        timestep_idx,
                        block_idx,
                        is_cond,
                        tokens_per_frame=tokens_per_frame,
                    )
            
        # 5. Output norm, projection & unpatchify
        if temb.ndim == 3:
            # batch_size, seq_len, inner_dim (wan 2.2 ti2v)
            shift, scale = (self.scale_shift_table.unsqueeze(0).to(temb.device) + temb.unsqueeze(2)).chunk(2, dim=2)
            shift = shift.squeeze(2)
            scale = scale.squeeze(2)
        else:
            # batch_size, inner_dim
            shift, scale = (self.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)

        # Move the shift and scale tensors to the same device as hidden_states.
        # When using multi-GPU inference via accelerate these will be on the
        # first device rather than the last device, which hidden_states ends up
        # on.
        shift = shift.to(hidden_states.device)
        scale = scale.to(hidden_states.device)

        hidden_states = (self.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
        hidden_states = self.proj_out(hidden_states)

        hidden_states = hidden_states.reshape(
            batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            return (output,)

        return Transformer2DModelOutput(sample=output)
