"""tools/iq_pack.py - plan v0.3 P6: a native pack for any of the model files (Q2_0, IQ2_XS, IQ3_XXS).

    python tools/iq_pack.py --gguf <model>-00001-of-00002.gguf --out pack/iq3_xxs            (standalone)
    python tools/iq_pack.py --gguf <model>-00001-of-00002.gguf --base pack/full --out ...    (share dense.bin)

The i-quant experts cannot be re-expressed in the Q2_0 pack form, so this pack keeps every quantized tensor in
its GGUF form:

  experts.bin          optional (--experts-bin): per layer, 512 blobs of [gate rows | up rows | down rows], the
                       raw GGUF slices.  Blob size is per layer (the files mix IQ1_M ... IQ3_S gate/up and Q2_0 /
                       IQ4_NL down).  experts.bin.src.json says which source it was cut from (the shards' names and
                       sizes, the hash of native_experts.txt); an experts.bin is reused only when that matches.
  native_experts.txt   one line per layer: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard];
                       written last, so a pack without it is not finished
  index.txt            the table the engine loads.  Quantized dense tensors, token_embd and output are served
                       natively from the GGUF by the engine (--native): their rows carry shape only.
  dense.bin            standalone: the BF16/F16/F32 tensors in the form the engine reads them (index kinds 4/5/2;
                       3 = F32 narrowed to F16 by the loader) - as the GGUF stores them, or converted (FORM below).
  conversions.json     every tensor that was converted: shard, source/destination type, method, whether it was
                       exact, the largest absolute error, the source bytes' sha256 (schema 1).
                       With --base: the base (Q2_0) pack's dense.bin, hard-linked - the float tensors are
                       byte-identical in all three model files (checked) - plus extra.bin for tensors that are
                       float here but quantized in the base pack (blk.1.ple_key).
  tokenizer/           exported from the GGUF (tools/strata_tokenizer.py), with the model's chat template.

The fused attn_qkv_gate is split at the width of its own layer type: a GDN (recurrent) layer's is
[qkv(C) | gate(ZV)] and a full-attention layer's is [qkv | gate], and the two layer types' fused tensors are the
same width, so the layer type decides the split point.  The widths come from the model's geometry (its metadata
and its own tensors), never from a number typed into this file.

Split files: every shard of the model is read (<name>-0000N-of-0000M.gguf beside --gguf; a missing shard is an
error), so the layers may be split anyhow (Swift 1.5's GGUFs put layers 13-47 in shard 2 and the PLE table in
shard 1).  A layer whose experts are not in shard 1 names its shard in native_experts.txt (v3).  A shard boundary
may even fall inside a layer (Unsloth's UD-Q4_K_XL: layer 11's down in shard 2, its gate and up in shard 3): that
layer's shard column is per role, `gate,up,down` (an empty field = the --gguf shard), and only then is the file
v4, so an older engine refuses it instead of misreading it.  Every other pack stays v3, byte for byte.  Router
tensors stored as F32 whose values are exactly BF16 (Swift 1.5) are written as BF16, the form the engine's router
takes (so are the other F32 tensors the engine reads as BF16, when exact); anything else is refused.

For ordinary quants, --compat-bf16 dequantizes the small projections that the engine reads as BF16, using
round-to-nearest-even. This introduces BF16 rounding; it does not reconstruct the original full-precision
weights. Experts, native attention projections, token embeddings, a Q2_0/Q8_0 PLE key and the disk-backed PLE
table stay unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gguf_reader as G  # noqa: E402

FLOAT = {"BF16", "F32", "F16"}
ROUTERS = ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight")
NOT_IN_PACK = {"per_layer_token_embd.weight"}      # the 28.8 GB PLE table: read from its GGUF by the engine

# The float form the engine reads each pack tensor in (name without `blk.N.`; from eddoursul/Strata's FORM table).
# The residual, router, GDN, QSA and PLE kernels read these small projections as BF16, the norms as F32 and the PLE
# conv as F16.  GSQ-RCO files already store them that way; other files do not (Unsloth's UD-Q4_K_XL: the routers,
# SSM gates and injections F32, the hyper-connection projections and the PLE value Q8_0, the PLE conv F32), so a
# tensor stored otherwise is converted, and every conversion is recorded in conversions.json:
#   F32 -> BF16 whose values are exactly BF16 (low 16 bits zero)    exact, by default
#   F32 with other values, F16 or a quantized type -> BF16          rounds (nearest-even): only with --compat-bf16
#   F32 -> F16 (ple_conv1d)                                         index kind 3, narrowed by the loader (#255),
#                                                                   by default - the kernel reads nothing else
#   F16 / BF16 -> F32                                               exact widening, by default
# Tensors not named here are written as stored (floats) or served from the GGUF (quantized), as before.
FORM = {
    "ffn_gate_inp.weight": "BF16", "ffn_gate_inp_shexp.weight": "BF16",
    "hc_attn_down.weight": "BF16", "hc_attn_up.weight": "BF16", "hc_attn_inject.weight": "BF16",
    "hc_ffn_down.weight": "BF16", "hc_ffn_up.weight": "BF16", "hc_ffn_inject.weight": "BF16",
    "output_hc_down.weight": "BF16", "output_hc_up.weight": "BF16",
    "indexer.k_proj.weight": "BF16", "indexer.q_proj.weight": "BF16",
    "ssm_alpha.weight": "BF16", "ssm_beta.weight": "BF16",
    "ple_key.weight": "BF16", "ple_value.weight": "BF16", "ple_conv1d.weight": "F16",
    "attn_q_norm.weight": "F32", "attn_k_norm.weight": "F32", "hc_attn_norm.weight": "F32",
    "hc_ffn_norm.weight": "F32", "output_hc_norm.weight": "F32", "indexer.q_norm.weight": "F32",
    "indexer.k_norm.weight": "F32", "ple_norm_conv.weight": "F32", "ple_norm_key.weight": "F32",
    "ple_norm_query.weight": "F32", "ssm_a": "F32", "ssm_conv1d.weight": "F32", "ssm_dt.bias": "F32",
    "ssm_norm.weight": "F32",
}
# PLE key encodings left in the GGUF for the engine's native PLE key: the formats NativeDense serves (Q2_0; Q8_0 in
# UD-Q4_K_XL; IQ3_XXS and IQ4_XS, #381).  Other quantized keys take the BF16 path (--compat-bf16), as before.
NATIVE_PLE_KEY = {"Q2_0", "Q8_0", "IQ3_XXS", "IQ4_XS"}
KIND = {"BF16": "4", "F16": "5", "F32": "2"}


def form_of(name: str):
    return FORM.get(re.sub(r"^blk\.\d+\.", "", name))


def needs_bf16(name: str, type_name: str) -> bool:
    """Whether the engine reads `name` as BF16 from the pack (not natively from the GGUF)."""
    if name == "blk.1.ple_key.weight" and type_name in NATIVE_PLE_KEY:
        return False
    return form_of(name) == "BF16"


def dequantize(raw: np.ndarray, type_name: str) -> np.ndarray:
    """The tensor's values as float32 (float types exactly, quantized ones through gguf-py's dequantizer)."""
    if type_name == "F32":
        return raw.view(np.float32)
    if type_name == "F16":
        return raw.view(np.float16).astype(np.float32)
    if type_name == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    from _paths import add_gguf_py
    add_gguf_py()
    from gguf import GGMLQuantizationType as Q, quants
    return quants.dequantize(raw, Q[type_name]).astype(np.float32).reshape(-1)


def bf16_bytes(raw: np.ndarray, type_name: str) -> bytes:
    from _paths import add_gguf_py
    add_gguf_py()
    from gguf import GGMLQuantizationType as Q, quants
    values = quants.dequantize(raw, Q[type_name])
    if not np.isfinite(values).all():
        raise ValueError("cannot convert non-finite weights to BF16")
    # ggml's round-to-nearest-even conversion, including correct halfway rounding.
    return quants.quantize(values, Q.BF16).tobytes()


def f16_values(values: np.ndarray, name: str) -> np.ndarray:
    """values -> F16, nearest-even (numpy's conversion, which is the engine loader's f16_from_f32); refuses a value
    that is not finite or overflows F16."""
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: cannot convert non-finite weights to F16")
    with np.errstate(over="ignore"):
        h = values.astype(np.float16)
    if not np.isfinite(h).all():
        raise ValueError(f"{name}: a value is beyond F16's range, which the engine reads it as")
    return h


class Model:
    """All shards of one model: name -> (GGUFFile, TensorInfo, memmap, shard path)."""

    def __init__(self, first: pathlib.Path):
        import re
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", first.name)
        paths = [first]
        if m:
            total = int(m.group(2))
            paths = [first.with_name(first.name[:m.start()] + "-%05d-of-%05d.gguf" % (i, total))
                     for i in range(1, total + 1)]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError("missing model shards (wait for the download): " + ", ".join(missing))
        self.paths = paths
        self.files = [G.GGUFFile(p) for p in paths]
        self.sizes = [p.stat().st_size for p in paths]
        check_split(self.files)
        self.where = {}
        for p, g in zip(paths, self.files):
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            for t in g.tensors:
                size = t.expected_bytes()
                if size is None or g.data_start + t.offset + size > mm.size:
                    raise ValueError(f"{p.name}: unsupported or truncated tensor {t.name}")
                if t.name in self.where:
                    raise ValueError(f"{p.name}: duplicate tensor {t.name}")
                self.where[t.name] = (g, t, mm, p)
        self.geometry = Geometry(self)

    def bytes(self, name) -> np.ndarray:
        g, t, mm, _ = self.where[name]
        return tensor_bytes(mm, g, t)


def check_split(files) -> None:
    """The split keys, as the engine checks them (strata::GgufModel): shard 1 carries the metadata, and every shard
    declares split.count / split.no (and split.tensors.count) consistently - a shard of another model, or a shard
    renamed into the family, is refused rather than mixed in."""
    n = len(files)
    meta0 = files[0].metadata
    if n == 1:
        if int(meta0.get("split.count", 1)) > 1:
            raise ValueError(f"{files[0].path.name} is shard 1 of {meta0['split.count']}, but its name has no "
                             "-00001-of-0000N.gguf to find the others by")
        return
    if "general.architecture" not in meta0:
        raise ValueError(f"{files[0].path.name} has no general.architecture; the first shard of a split model "
                         "carries the metadata")
    total = meta0.get("split.tensors.count")
    for i, g in enumerate(files):
        md = g.metadata
        if md.get("split.count") != n or md.get("split.no") != i or \
                (total is not None and md.get("split.tensors.count") != total):
            raise ValueError(f"{g.path.name} does not declare itself shard {i + 1} of {n} of this model "
                             "(split.count / split.no / split.tensors.count)")
    if total is not None and sum(len(g.tensors) for g in files) != total:
        raise ValueError(f"the {n} shards hold {sum(len(g.tensors) for g in files)} tensors, but "
                         f"split.tensors.count is {total}")


ROLES = ("gate", "up", "down")
N_EXPERT = 512
ALIGN = 64


def read_index(path: pathlib.Path):
    rows, header = {}, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            header.append(line)
            continue
        f = line.split()
        rows[f[0]] = f
    return header, rows


def tensor_bytes(mm, g, t) -> np.ndarray:
    n = t.expected_bytes()
    return mm[g.data_start + t.offset: g.data_start + t.offset + n]


def is_expert(name: str) -> bool:
    return name.startswith("blk.") and name.endswith(("_exps.weight",))


HC_FUSED = re.compile(r"^blk\.(\d+)\.hc_(attn|ffn)_down_inject\.weight$")
QKV_GATE_FUSED = re.compile(r"^blk\.(\d+)\.attn_qkv_gate\.weight$")
BETA_ALPHA_FUSED = re.compile(r"^blk\.(\d+)\.ssm_beta_alpha\.weight$")
DT_BIAS = re.compile(r"^blk\.(\d+)\.ssm_dt\.bias$")


def _meta_int(metadata: dict, key: str):
    """The model's own value for a metadata key, or None when it does not declare one."""
    value = metadata.get("qwen4exp." + key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _tensor_width(model: Model, suffix: str, dim: int, rank: int):
    """The width the model's `suffix` tensors have along `dim`, or None when they disagree or are absent."""
    widths = {int(t.shape[dim]) for _, t, _, _ in model.where.values()
              if t.name.endswith("." + suffix) and len(t.shape) == rank}
    return widths.pop() if len(widths) == 1 else None


class Geometry:
    """The model's geometry: the fields the engine's ModelGeometry holds that a fused split needs.

    They are read from the model's own metadata - the keys stratas::read_geometry reads - and, where the file does
    not declare a key, from the file's own tensors, which state the same widths.  The engine refuses a file whose
    geometry differs from the compiled one, so for every file the engine accepts these ARE the compiled geometry's
    numbers; the packer reads them instead of repeating them.
    """

    def __init__(self, model: Model):
        md = model.files[0].metadata
        self.qsa_interval, self.interval_error = self._interval(model, md)
        self.ssm_value_dim, self.value_error = self._value_dim(model, md)
        self.ssm_conv_channels, self.conv_error = self._conv_channels(model, md, self.ssm_value_dim)
        self.attn_widths, self.attn_error = self._attn_widths(model, md)

    # ---- the layer type: the engine's rule (strata::is_qsa_layer), every qsa_interval'th layer is full attention
    @staticmethod
    def _interval(model, md):
        """full_attention_interval: the rule that says which layers are full attention."""
        declared = _meta_int(md, "full_attention_interval")
        if declared is not None:
            if declared < 2:
                return None, "qwen4exp.full_attention_interval is %d; it must be at least 2" % declared
            return declared, None
        # The file does not declare it: the layers that carry the attention projections say which they are.  The
        # rule puts the first full-attention layer at qsa_interval - 1, so the interval follows from it.
        layers = {}
        for name, (_, t, _, _) in model.where.items():
            m = re.match(r"^blk\.(\d+)\.", name)
            if m:
                layers.setdefault(int(m.group(1)), set()).add(t.name)
        mtp = {l for l, names in layers.items() if any(".nextn." in n for n in names)}
        trunk = sorted(l for l in layers if l not in mtp)
        qsa = [l for l in trunk if any(n.endswith(".attn_q.weight") for n in layers[l])]
        if not qsa:
            return None, ("cannot derive the layer split: the model file declares no "
                          "qwen4exp.full_attention_interval and no layer carries attn_q.weight")
        interval = qsa[0] + 1
        if [l for l in trunk if l % interval == interval - 1] != qsa:
            return None, ("cannot derive the layer split: the model file declares no "
                          "qwen4exp.full_attention_interval and its full-attention layers %s do not follow the "
                          "interval rule" % qsa)
        return interval, None

    def is_qsa(self, layer: int) -> bool:
        """The engine's rule: `layer % qsa_interval == qsa_interval - 1` is full attention."""
        return layer % self.qsa_interval == self.qsa_interval - 1

    # ---- the GDN widths: C = ssm_conv_channels, ZV = ssm_value_dim
    @staticmethod
    def _value_dim(model, md):
        """ZV: the GDN gate's width."""
        declared = _meta_int(md, "ssm.inner_size")
        stored = _tensor_width(model, "ssm_out.weight", 0, 2)
        if declared is not None and stored is not None and declared != stored:
            return None, ("qwen4exp.ssm.inner_size is %d but ssm_out.weight is %d columns wide"
                          % (declared, stored))
        value = declared if declared is not None else stored
        if value is None:
            return None, ("cannot derive the split: the model file declares no qwen4exp.ssm.inner_size and has no "
                          "ssm_out.weight")
        return value, None

    @staticmethod
    def _conv_channels(model, md, value_dim):
        """C: the GDN qkv width - 2 * ssm.state_size * ssm.group_count + ZV, the engine's derivation - or the
        file's own ssm_conv1d.weight width."""
        state = _meta_int(md, "ssm.state_size")
        groups = _meta_int(md, "ssm.group_count")
        stored = _tensor_width(model, "ssm_conv1d.weight", 1, 2)
        derived = 2 * state * groups + value_dim if state and groups and value_dim else None
        if derived is not None and stored is not None and derived != stored:
            return None, ("the GDN conv channels disagree: 2 x ssm.state_size (%d) x ssm.group_count (%d) + ZV (%d) "
                          "= %d, but ssm_conv1d.weight is %d columns wide"
                          % (state, groups, value_dim, derived, stored))
        channels = derived if derived is not None else stored
        if channels is None:
            return None, ("cannot derive the split: the model file declares neither ssm.state_size and "
                          "ssm.group_count nor an ssm_conv1d.weight")
        return channels, None

    # ---- the QSA widths: q = 2 * head_count * head_dim (the gated query), k = v = head_count_kv * head_dim
    @staticmethod
    def _attn_widths(model, md):
        """The attention widths of a full-attention layer."""
        heads = _meta_int(md, "attention.head_count")
        kv_heads = _meta_int(md, "attention.head_count_kv")
        head_dim = _meta_int(md, "attention.key_length")
        declared = (2 * heads * head_dim, kv_heads * head_dim, kv_heads * head_dim) if heads and kv_heads and head_dim \
            else None
        stored = tuple(_tensor_width(model, "attn_%s.weight" % r, 1, 2) for r in ("q", "k", "v"))
        if declared is not None and all(s is not None for s in stored) and declared != stored:
            return None, ("the attention widths disagree: head_count %d and head_count_kv %d with a head width of "
                          "%d give %s, but the file's attn_q/attn_k/attn_v are %s"
                          % (heads, kv_heads, head_dim, list(declared), list(stored)))
        widths = declared if declared is not None else stored
        if widths is None or any(w is None for w in widths):
            return None, ("cannot derive the split: the model file declares neither the attention head counts nor "
                          "attn_q/attn_k/attn_v widths")
        return widths, None

    def attn_qkv_width(self) -> int:
        """The Q/K/V width of a full-attention layer: q + k + v."""
        return sum(self.attn_widths)

    def split_attn_qkv_gate(self, layer: int, ne1: int):
        """The fused attn_qkv_gate's split for `layer`: (first, second) columns, or an error string.

        A GDN layer's fused tensor is [qkv(C) | gate(ZV)] - the conv channels and the value gate.  A full-attention
        layer's is [qkv | gate], where the qkv width is the attention widths.  Both compiled geometries give the two
        layer types the same fused width, so the layer type is what says where the split is.
        """
        if self.interval_error is not None:
            return None, self.interval_error
        if self.is_qsa(layer):
            if self.attn_error is not None:
                return None, self.attn_error
            qkv = self.attn_qkv_width()
            if ne1 < qkv:
                return None, ("layer %d: the fused attn_qkv_gate has %d columns, fewer than Q/K/V's %d"
                              % (layer, ne1, qkv))
            if ne1 == qkv:
                return None, ("layer %d: the fused attn_qkv_gate has exactly the Q/K/V widths (%d) and no gate"
                              % (layer, qkv))
            return (qkv, ne1 - qkv), None
        for error in (self.value_error, self.conv_error):
            if error is not None:
                return None, error
        gdn = (self.ssm_conv_channels, self.ssm_value_dim)
        if gdn[0] + gdn[1] != ne1:
            return None, ("layer %d: the fused attn_qkv_gate has %d columns; %s"
                          % (layer, ne1, self._candidates(ne1)))
        return gdn, None

    def _candidates(self, ne1: int) -> str:
        """The two candidate splits, named in the refusal message."""
        parts = []
        if self.ssm_conv_channels is not None and self.ssm_value_dim is not None:
            parts.append("a GDN layer\'s is C + ZV = %d + %d = %d columns"
                         % (self.ssm_conv_channels, self.ssm_value_dim,
                            self.ssm_conv_channels + self.ssm_value_dim))
        if self.attn_widths is not None and all(self.attn_widths):
            qkv = self.attn_qkv_width()
            parts.append("a full-attention layer\'s is the attention widths %d + %d = %d columns"
                         % (qkv, ne1 - qkv, ne1))
        return " and ".join(parts) if parts else "neither split fits"


def _shared_ne1(model: Model, suffix: str, dimension: int = 1, exact: bool = False):
    """A tensor suffix's one shared output width, or a refusal naming the conflict."""
    def has_suffix(name: str) -> bool:
        if exact:
            return name == suffix or name.endswith("." + suffix)
        return name.endswith(suffix)

    values = {int(t.shape[dimension]) for _, t, _, _ in model.where.values()
              if has_suffix(t.name) and len(t.shape) == dimension + 1}
    if not values:
        return None, None, f"cannot derive the split: no {suffix} tensor"
    if len(values) != 1:
        return None, None, f"cannot derive the split: {suffix} has conflicting widths {sorted(values)}"
    return values.pop(), None, None


def split_fused(model: Model, name, g, t, mm, p):
    """Fused or renamed Qwen4 tensors in the Flash-Next names the engine reads.

    GGUF stores [ne0, ne1] with ne0 fastest, so splitting along ne1 preserves each row and puts the
    first engine tensor before the second.  Segment lengths are whole quantization blocks, checked
    before the pack is rewritten.

    The fused attn_qkv_gate is split at ITS layer type's widths, taken from the model's geometry
    (Geometry): a GDN layer's is [qkv(C) | gate(ZV)] and a full-attention layer's is [qkv | gate].
    The two layer types' fused tensors are the same width in both compiled geometries, so the layer
    type - the engine's own rule, `layer % qsa_interval == qsa_interval - 1` - is what says where
    the split is.
    """
    dt_match = DT_BIAS.match(name)
    if dt_match is not None:
        # `ssm_dt.bias` is the engine's own name (src/core/layer.cpp reads "ssm_dt.bias"), and the
        # Flash-Next pack stores it under that name too, so it passes through untouched.
        return [(name, g, t, mm, p, t.shape[0],
                 t.shape[1] if len(t.shape) > 1 else 0, None)], None

    split = None
    match = HC_FUSED.match(name)
    ne0, ne1 = int(t.shape[0]), int(t.shape[1]) if len(t.shape) > 1 else 0

    if match is not None:
        rank = model.files[0].metadata.get("qwen4exp.hyper_connection.low_rank")
        hc = model.files[0].metadata.get("qwen4exp.hyper_connection.count")
        if not isinstance(rank, int) or not isinstance(hc, int):
            return [], f"{name}: missing hyper_connection.low_rank / hyper_connection.count"
        if ne1 != rank + hc:
            return [], f"{name} is [{ne0}, {ne1}], but low_rank {rank} + count {hc} is {rank + hc}"
        split = (rank, hc)

    qkv_match = QKV_GATE_FUSED.match(name)
    beta_match = BETA_ALPHA_FUSED.match(name)
    if (match is not None or qkv_match is not None or beta_match is not None) and len(t.shape) != 2:
        return [], f"{name} has {len(t.shape)} dimensions; a fused split tensor has two"

    if qkv_match is not None:
        # The fused attn_qkv_gate holds two different things, one per layer type: a GDN layer's is
        # [qkv(C) | gate(ZV)] and a full-attention layer's is [qkv | gate].  The two layer types' fused tensors
        # are the same width, so the LAYER TYPE is what says where the split is - and the split point comes from
        # the geometry, not from a number typed here.
        split, error = model.geometry.split_attn_qkv_gate(int(qkv_match.group(1)), ne1)
        if error is not None:
            return [], f"{name}: {error}"

    if beta_match is not None:
        beta_dim, _, error = _shared_ne1(model, "ssm_a", 0, True)
        if error is not None:
            return [], error
        if ne1 != 2 * beta_dim:
            return [], f"{name} is [{ne0}, {ne1}], but two beta widths are {2 * beta_dim}"
        split = (beta_dim, beta_dim)

    if split is None:
        return [(name, g, t, mm, p, ne0, ne1, None)], None

    first_dim, second_dim = split
    if match is not None:
        first_name = f"blk.{match.group(1)}.hc_{match.group(2)}_down.weight"
        second_name = f"blk.{match.group(1)}.hc_{match.group(2)}_inject.weight"
    elif qkv_match is not None:
        first_name = f"blk.{qkv_match.group(1)}.attn_qkv.weight"
        second_name = f"blk.{qkv_match.group(1)}.attn_gate.weight"
    else:
        first_name = f"blk.{beta_match.group(1)}.ssm_beta.weight"
        second_name = f"blk.{beta_match.group(1)}.ssm_alpha.weight"
    geometry = G.BLOCK_GEOMETRY.get(t.type_name)
    if geometry is None:
        return [], f"{name}: unsupported encoding {t.type_name}"
    block_elems, block_bytes = geometry
    first_elements, second_elements = ne0 * first_dim, ne0 * second_dim
    if first_elements % block_elems or second_elements % block_elems:
        return [], (f"{name}: the {first_dim}/{second_dim} split does not align with "
                    f"{t.type_name}'s {block_elems}-element blocks")
    first_bytes = first_elements // block_elems * block_bytes
    raw = tensor_bytes(mm, g, t)
    return [
        (first_name, g, t, mm, p, ne0, first_dim, raw[:first_bytes]),
        (second_name, g, t, mm, p, ne0, second_dim, raw[first_bytes:]),
    ], None


def convert(name: str, type_name: str, raw: np.ndarray, compat_bf16: bool,
            force_bf16: bool = False):
    """The pack form of one tensor the engine reads from dense.bin: (kind, stored bytes, destination bytes,
    record or None), or an error string.  `record` describes a conversion for conversions.json."""
    form = form_of(name)
    if form is None and force_bf16:
        form = "BF16"
    if form is None or form == type_name:
        return KIND[type_name], raw.tobytes(), raw.nbytes, None
    values = dequantize(raw, type_name)
    rec = {"src_type": type_name, "dst_type": form}
    if form == "BF16":
        u = values.view(np.uint32) if type_name == "F32" else None
        if u is not None and not np.count_nonzero(u & 0xFFFF):
            if not np.isfinite(values).all():
                return f"{name} is F32 with non-finite values; refused rather than converted"
            data = (u >> 16).astype("<u2").tobytes()       # the exact BF16 values
            rec.update(method="f32->bf16: the values are BF16's (low 16 bits zero)", exact=True, max_abs_err=0.0)
            return "4", data, len(data), rec
        if not compat_bf16:
            what = "F32 with values that are not BF16" if type_name == "F32" else type_name
            return f"{name} is {what}, but the engine requires BF16; use --compat-bf16 (rounds to nearest-even)"
        data = bf16_bytes(raw, type_name)
        got = (np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        rec.update(method="dequantize->bf16 round-to-nearest-even (--compat-bf16)" if type_name not in FLOAT else
                   "%s->bf16 round-to-nearest-even (--compat-bf16)" % type_name.lower())
        rec.update(exact=bool(np.array_equal(got, values)),
                   max_abs_err=float(np.max(np.abs(got.astype(np.float64) - values))) if values.size else 0.0)
        return "4", data, len(data), rec
    if form == "F16":
        if type_name != "F32" and not compat_bf16:
            return f"{name} is {type_name}, but the engine reads F16; use --compat-bf16 (rounds to nearest-even)"
        h = f16_values(values, name)
        err = float(np.max(np.abs(h.astype(np.float64) - values))) if values.size else 0.0
        rec.update(exact=bool(np.array_equal(h.astype(np.float32), values)), max_abs_err=err)
        if type_name == "F32":
            # The F32 bytes go into dense.bin as index kind 3 and the loader narrows them to F16 (nearest-even), the
            # form the PLE conv kernel reads (#255, gopinath87607): 4 B/elem in, 2 B/elem out.
            rec.update(method="f32->f16 by the loader (index kind 3, round-to-nearest-even)")
            return "3", raw.tobytes(), raw.nbytes // 2, rec
        rec.update(method="%s->f16 round-to-nearest-even (--compat-bf16)" % type_name.lower())
        data = h.astype("<f2").tobytes()
        return "5", data, len(data), rec
    # form == "F32"
    if type_name not in ("F16", "BF16") and not compat_bf16:
        return f"{name} is {type_name}, but the engine reads F32; use --compat-bf16"
    data = values.astype("<f4").tobytes()
    rec.update(method="%s->f32 widening" % type_name.lower(), exact=True, max_abs_err=0.0)
    return "2", data, len(data), rec


def index_standalone(src, out, model: Model, compat_bf16: bool = False) -> int:
    """Every non-expert tensor of the model: the floats the engine reads from the pack into dense.bin in the form it
    reads them (FORM; converted when stored otherwise, see above), quantized ones served natively from the GGUF."""
    todo, problems = [], []
    for name, (g, t, mm, p) in model.where.items():
        if is_expert(t.name) or t.name in NOT_IN_PACK:
            continue
        if len(t.shape) > 2:
            print("tensor %s has %d dimensions; the index holds two" % (t.name, len(t.shape)))
            return 1
        # quantized: served from the GGUF unless the engine reads it from the pack (FORM), which takes
        # --compat-bf16 to dequantize - except the native PLE key encodings
        entries, error = split_fused(model, name, g, t, mm, p)
        if error is not None:
            problems.append(error)
            continue
        for entry_name, _, _, _, _, ne0, ne1, raw in entries:
            form = form_of(entry_name)
            native = raw is None and t.type_name not in FLOAT and (form is None or (
                entry_name == "blk.1.ple_key.weight" and t.type_name in NATIVE_PLE_KEY))
            if raw is None and t.type_name not in FLOAT and not native and not compat_bf16:
                problems.append(f"{entry_name} is {t.type_name}, but the engine requires {form}; use --compat-bf16")
            if raw is not None and t.type_name not in FLOAT and form_of(entry_name) is None and not compat_bf16:
                problems.append(f"{entry_name} is {t.type_name}, but a split output must be packed as BF16; "
                                "use --compat-bf16")
            todo.append((entry_name, g, t, mm, p, native, ne0, ne1, raw))
    # refused before anything is written: the previous pack stays as it was
    if problems:
        for m in problems[:8]:
            print(m)
        if len(problems) > 8:
            print("... and %d more" % (len(problems) - 8))
        return 1
    rows, at = [], 0
    served = 0
    converted, records = [], []
    with open(out / "dense.bin.tmp", "wb") as fo:
        for name, g, t, mm, p, native, ne0, ne1, raw_override in todo:
            if native:
                served += 1
                rows.append([name, "0", "0", "0", "0", "0", "0", str(ne0), str(ne1), "8", "0", "32"] + ["0"] * 7)
                continue
            raw = tensor_bytes(mm, g, t) if raw_override is None else raw_override
            try:
                forced_bf16 = raw_override is not None and t.type_name not in FLOAT and form_of(name) is None
                got = convert(name, t.type_name, raw, compat_bf16, forced_bf16)
            except ValueError as e:
                got = str(e)
            if isinstance(got, str):
                print(got)
                fo.close()
                (out / "dense.bin.tmp").unlink(missing_ok=True)
                return 1
            kind, data, dst_bytes, rec = got
            if rec is not None:
                rec = {"name": name, "shard": p.name, **rec,
                       "source_sha256": hashlib.sha256(raw.tobytes()).hexdigest()}
                records.append(rec)
                if "--compat-bf16" in rec["method"]:          # the rounding the flag allowed
                    converted.append({"name": name, "source_type": t.type_name, "bytes": len(data)})
            rows.append([name, "0", kind, str(at), str(len(data)), "0", str(dst_bytes), str(ne0), str(ne1),
                         "0", "0", "1"] + ["0"] * 7)
            fo.write(data)
            pad = (-len(data)) % ALIGN
            fo.write(b"\0" * pad)
            at += len(data) + pad
    write_index(out, rows, src, served, 0, publish=False)
    conv = out / "conversions.json.tmp"
    conv.write_text(json.dumps({
        "schema": 1, "tool": "tools/iq_pack.py", "compat_bf16": compat_bf16,
        "source_shards": [{"name": q.name, "size": s} for q, s in zip(model.paths, model.sizes)],
        "tensors": records,
    }, indent=1) + "\n", encoding="utf-8")
    # published together, and the completion marker (native_experts.txt, written last by main) goes first: a stop
    # from here on leaves a pack that setup and the engine see as unfinished, never a new dense.bin under an old
    # index or the reverse
    (out / "native_experts.txt").unlink(missing_ok=True)
    (out / "dense.bin.tmp").replace(out / "dense.bin")
    (out / "index.txt.tmp").replace(out / "index.txt")
    conv.replace(out / "conversions.json")
    if records:
        exact = sum(1 for r in records if r["exact"])
        print("conversions.json: %d tensors converted to the engine's form (%d exact, %d rounded; max |err| %.3g)"
              % (len(records), exact, len(records) - exact, max(r["max_abs_err"] for r in records)))
        for r in records:
            if r["dst_type"] == "F16":
                print("narrowed to F16 by the loader: %s (%s, index kind 3)" % (r["name"], r["method"]))
    if compat_bf16:
        (out / "compat-bf16.json").write_text(json.dumps({
            "source": str(src), "rounding": "nearest-even", "tensors": converted,
        }, indent=2) + "\n", encoding="utf-8")
        print("compat-bf16: %d tensors, %.2f GiB; expert and PLE table bytes unchanged"
              % (len(converted), sum(t["bytes"] for t in converted) / 2**30))
    return 0


def write_index(out, rows, src, served, n_extra, publish=True):
    # An in-file MTP block's `nextn.*` tensors belong to the drafter, which the engine only reads with
    # --mtp. They are shape-only in a native pack, so the loader refuses them; drop them here and let
    # a future MTP-enabled pack re-add them.
    rows = [r for r in rows if ".nextn." not in r[0]]
    at = 0
    for r in rows:
        r[5] = str(at)
        at += (int(r[6]) + ALIGN - 1) // ALIGN * ALIGN
    with open(out / "index.txt.tmp", "w", encoding="utf-8", newline="\n") as fo:
        fo.write("# strata pack index v3 -- generated by tools/iq_pack.py (native experts) from %s\n" % src.name)
        fo.write("# align %d pool %d tensors %d\n" % (ALIGN, at, len(rows)))
        for r in rows:
            fo.write(" ".join(r) + "\n")
    if publish:
        (out / "index.txt.tmp").replace(out / "index.txt")
    print("index.txt: %d tensors, %d served natively, %d in extra.bin, arena %.2f GiB"
          % (len(rows), served, n_extra, at / 2**30))


def index_from_base(a, src, base, out, g, T, mm) -> int:
    base_src = pathlib.Path(json.loads((base / "manifest.json").read_text(encoding="utf-8"))["source"]["shard1"])
    if not base_src.exists():
        print("cannot find the base pack's shard 1 from its manifest.json")
        return 1
    bg = G.GGUFFile(base_src)
    BT = {t.name: t for t in bg.tensors}
    bmm = np.memmap(base_src, dtype=np.uint8, mode="r")
    header, rows = read_index(base / "index.txt")
    new_rows, extra = [], []
    served = 0
    for name, f in rows.items():
        t, bt = T.get(name), BT.get(name)
        if t is None or bt is None:
            print("tensor %s missing from one of the models" % name)
            return 1
        if t.type_name in FLOAT and bt.type_name in FLOAT:
            if t.type_name != bt.type_name or t.shape != bt.shape or \
                    not np.array_equal(tensor_bytes(mm, g, t), tensor_bytes(bmm, bg, bt)):
                print("float tensor %s differs from the base model; this pack cannot reuse its dense.bin" % name)
                return 1
            new_rows.append(list(f))
        elif t.type_name in FLOAT:
            if t.type_name != "BF16":
                print("unexpected float type %s for %s" % (t.type_name, name))
                return 1
            nbytes = t.expected_bytes()
            off = sum(len(b) + (-len(b)) % ALIGN for b in extra)
            extra.append(tensor_bytes(mm, g, t).tobytes())
            # file 3 = extra.bin, raw BF16 (index kind 4)
            new_rows.append([name, "3", "4", str(off), str(nbytes), "0", str(nbytes), f[7], f[8]] + ["0"] * 10)
        else:
            served += 1
            new_rows.append([name, f[1], "0", "0", "0", "0", "0", f[7], f[8], "8", "0", "32"] + ["0"] * 7)
    write_index(out, new_rows, src, served, len(extra))
    with open(out / "extra.bin", "wb") as fo:
        for b in extra:
            fo.write(b)
            fo.write(b"\0" * ((-len(b)) % ALIGN))
    dense = out / "dense.bin"
    if not dense.exists():
        try:
            os.link(base / "dense.bin", dense)
        except OSError:
            shutil.copyfile(base / "dense.bin", dense)
    if (base / "tokenizer").exists() and not (out / "tokenizer").exists():
        shutil.copytree(base / "tokenizer", out / "tokenizer")
    return 0


def expert_layout(model: Model, src: pathlib.Path):
    """The pack's expert table: (layout rows, native_experts.txt text, n_expert, total bytes), or an error string.
    Each role is resolved by name in whichever shard holds it, and its offset is absolute in THAT shard: two
    shards do not start their data section at the same byte, so one role's data_start must not be used for
    another's (per-role data_start as in #255, gopinath87607)."""
    T = {n: w[1] for n, w in model.where.items()}
    exps = [n for n in T if n.startswith("blk.") and n.endswith("_exps.weight")]
    if not exps:
        return "the model has no expert tensors (blk.N.ffn_{gate,up,down}_exps.weight)"
    n_layers = 1 + max(int(n.split(".")[1]) for n in exps)
    # An in-file MTP block (qwen4exp with nextn_predict_layers > 0) is not a decoder layer: its experts belong
    # to the drafter, so the native expert table must stop at the trunk or the engine refuses layer n_layers.
    mtp_blocks = {int(n.split(".")[1]) for n in T if n.startswith("blk.") and ".nextn." in n}
    trunk = [l for l in range(n_layers) if l not in mtp_blocks]
    n_expert = int(T["blk.0.ffn_gate_inp.weight"].shape[1])   # router rows = experts kept (pruned models ship < 512)
    if any(int(T["blk.%d.ffn_gate_inp.weight" % l].shape[1]) != n_expert for l in trunk):
        return "the routers disagree on the expert count; a per-layer pruned model cannot be packed"
    layout, lines, offset, n_split = [], [], 0, 0
    for l in trunk:
        names = ["blk.%d.ffn_%s_exps.weight" % (l, r) for r in ROLES]
        if any(n not in T for n in names):
            return "layer %d: missing %s" % (l, ", ".join(n for n in names if n not in T))
        ts = [T[n] for n in names]
        if any(t.expected_bytes() is None or len(t.shape) != 3 or int(t.shape[2]) != n_expert for t in ts):
            return "layer %d: an expert tensor is not [*, *, %d] of whole blocks" % (l, n_expert)
        per = [t.expected_bytes() // n_expert for t in ts]
        if per[0] != per[1] or ts[0].type_name != ts[1].type_name:
            return "layer %d: gate and up differ in type" % l
        blob = per[0] + per[1] + per[2]
        layout.append((l, ts[0].type_id, ts[2].type_id, offset, blob, ts))
        ws = [model.where[n] for n in names]
        files = ["" if w[3] == src else w[3].name for w in ws]
        column = files[0] if len(set(files)) == 1 else ",".join(files)
        n_split += len(set(files)) != 1
        line = "%d %d %d %d %d %d %d %d" % (l, ts[0].type_id, ts[2].type_id, offset, blob,
                                            *[w[0].data_start + w[1].offset for w in ws])
        lines.append(line + ("" if not column else " " + column))
        offset += blob * n_expert
    if n_split:
        head = ("# strata native experts v4: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
                "[shard | gate,up,down] (n_expert %d, total %d; absolute offsets in %s, or in the named shard "
                "beside it - per role where the column is gate,up,down)\n" % (n_expert, offset, src.name))
        print("%d layer(s) have their gate/up/down in different shards: native_experts.txt v4, per-role shard "
              "column for %s" % (n_split, ", ".join(str(l) for l, *_ in layout if "," in lines[l])))
    else:
        head = ("# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] "
                "(n_expert %d, total %d; absolute offsets in %s, or in the named shard beside it)\n"
                % (n_expert, offset, src.name))
    return layout, head + "".join(line + "\n" for line in lines), n_expert, offset


def experts_source(model: Model, text: str, total: int) -> dict:
    """What experts.bin is cut from: the shards (names and sizes) and the hash of native_experts.txt (every
    per-role file and offset, the formats and the blob sizes).  A same-size experts.bin of another model or
    another packing is not this one."""
    return {"schema": 1,
            "shards": [{"name": p.name, "size": s} for p, s in zip(model.paths, model.sizes)],
            "native_experts_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "bytes": total}


def read_json(path: pathlib.Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="the model's shard 1")
    ap.add_argument("--base", help="optional: a Q2_0 canonical pack whose dense.bin holds the shared float tensors")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-experts", action="store_true", help="rewrite the index only")
    ap.add_argument("--compat-bf16", action="store_true",
                    help="dequantize small non-native projections to BF16 for ordinary Qwen4Exp GGUFs "
                         "(rounds weights; leaves experts and the PLE table unchanged)")
    ap.add_argument("--experts-bin", action="store_true",
                    help="also write experts.bin (the engine otherwise reads the experts from the GGUF itself)")
    a = ap.parse_args()
    if a.compat_bf16 and a.base:
        ap.error("--compat-bf16 cannot reuse --base dense weights")
    # HF snapshot files are symlinks to hash-named blobs. Keep the shard filename for discovery: .absolute(), not
    # .resolve(), which would follow the link to the blob and lose the -0000N-of-0000M name.
    src = pathlib.Path(a.gguf).absolute()
    base = pathlib.Path(a.base).resolve() if a.base else None
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    g = G.GGUFFile(src)
    mm = np.memmap(src, dtype=np.uint8, mode="r")
    model = Model(src)
    if len(model.paths) > 1:
        print("model shards: " + ", ".join(p.name for p in model.paths))
    # ---- the expert table first: a model that cannot be packed is refused before any file of the pack changes
    got = expert_layout(model, src)
    if isinstance(got, str):
        print(got)
        return 1
    layout, text, n_expert, offset = got
    path = out / "experts.bin"
    sidecar = out / "experts.bin.src.json"
    want = experts_source(model, text, offset)
    reuse = path.exists() and path.stat().st_size == offset and read_json(sidecar) == want

    def layer_blobs(blob, ts):
        chunk = np.concatenate([model.bytes(t.name).reshape(n_expert, -1) for t in ts], axis=1)
        assert chunk.shape == (n_expert, blob)             # (n_expert, blob): gate | up | down per expert
        return chunk

    if reuse:
        # the sidecar names the shards by name and size, which a re-quantized or fine-tuned checkpoint of the same
        # geometry packed into the same folder can share: compare the first and last blobs of the first, middle and
        # last layers with the GGUF too (six blobs, so an unchanged pack is still reused at once)
        with open(path, "rb") as f:
            for l, gt, dt, off, blob, ts in (layout[0], layout[len(layout) // 2], layout[-1]):
                for e in (0, n_expert - 1):
                    f.seek(off + e * blob)
                    want_blob = b"".join(model.bytes(t.name).reshape(n_expert, -1)[e].tobytes() for t in ts)
                    if f.read(blob) != want_blob:
                        reuse = False
        if not reuse:
            print("%s matches %s but not this GGUF's expert blobs" % (path, sidecar.name))
    if path.exists() and not reuse and not a.experts_bin:
        if sidecar.exists():
            print("%s was cut from another source than this model (%s): the engine would read it instead of "
                  "the GGUF.  Delete it, or rerun with --experts-bin to rewrite it." % (path, sidecar.name))
            return 1
        print("warning: %s has no %s, so nothing says it belongs to this model; the engine reads it instead of "
              "the GGUF (rerun with --experts-bin to rewrite it)" % (path, sidecar.name))
    if a.base:
        if any(w[3] != src for w in model.where.values() if not w[1].name in NOT_IN_PACK):
            print("--base needs a model whose tensors are all in shard 1")
            return 1
        (out / "native_experts.txt").unlink(missing_ok=True)
        rc = index_from_base(a, src, base, out, g, {t.name: t for t in g.tensors}, mm)
    else:
        rc = index_standalone(src, out, model, a.compat_bf16)
    if rc:
        return rc
    if not (out / "tokenizer" / "vocab.json").exists() or not (out / "tokenizer" / "chat_template.jinja").exists():
        subprocess.run([sys.executable, str(HERE / "strata_tokenizer.py"), "--gguf", str(src), "--out", str(out)],
                       check=True)   # writes <out>/tokenizer/

    # ---- the experts.  native_experts.txt is written to a temporary name and renamed only when every layer is
    # in: a stop part-way (a layer split across shards, #171) left a partial native_experts.txt that the next setup
    # run took as a finished pack (#172).  It is the pack's completion marker, so it is published last.
    tmp = out / "native_experts.txt.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fo:
        fo.write(text)
    tmp.replace(out / "native_experts.txt")
    if a.skip_experts or not a.experts_bin:
        if path.exists() and not a.experts_bin:
            print("note: %s/experts.bin exists; the engine reads it instead of the GGUF" % out)
        return 0
    if reuse:
        print("experts.bin was cut from this model's shards (%s); not rewritten" % sidecar.name)
        return 0
    # written under a temporary name and renamed when complete, then the sidecar: an interrupted write leaves no
    # experts.bin, and an experts.bin without its sidecar is never reused
    sidecar.unlink(missing_ok=True)
    part = out / "experts.bin.tmp"
    with open(part, "wb") as fo:
        for l, gt, dt, off, blob, ts in layout:
            fo.write(layer_blobs(blob, ts).tobytes())
            if l % 8 == 0:
                print("  layer %2d  %-8s/%-7s blob %8d  at %.2f GiB" % (l, ts[0].type_name, ts[2].type_name, blob,
                                                                        off / 2**30), flush=True)
    part.replace(path)
    side_tmp = out / "experts.bin.src.json.tmp"
    side_tmp.write_text(json.dumps(want, indent=2) + "\n", encoding="utf-8")
    side_tmp.replace(sidecar)
    print("experts.bin: %d layers, %.2f GiB" % (len(layout), offset / 2**30))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
