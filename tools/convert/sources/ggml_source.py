"""GGML block types the converter reads but never stores, and re-encoding of GGML rows as Q8_0.

Some published GGUFs carry block types the engine has no kernel for: ggml's legacy Q4_0, Q5_0 and
Q5_1 (nokeepai's Qwen4-35B-A3B-Unbound builds store the NextN drafter as Q4_0 and the PLE n-gram
table as Q4_0, Q5_0 or Q5_1). The reader admits them so that their values can be decoded; nothing
stores their blocks. ``as_q8_0`` re-encodes rows of any readable block type as Q8_0, the engine's
general-purpose type:

* Q8_0, Q4_0, Q5_0 and IQ4_NL rows are re-encoded **exactly**: each is ``d * q`` per 32 values with
  an fp16 ``d`` and a small integer (or codebook) ``q``, so the Q8_0 block keeps ``d`` and stores
  ``q`` as its int8 code. Every decoded value is bit-identical.
* Any other type (Q5_1, the K-quants, the IQ types) is decoded exactly and quantized again with
  ggml's reference Q8_0 quantizer (``quantize_row_q8_0_ref``). Q8_0 rounds to 1/254 of a block's
  largest magnitude, so the added error is a few percent of the source type's own.

The decoders reproduce ggml's ``dequantize_row_q4_0/q5_0/q5_1`` (ggml-quants.c): one FP32 product
(and for Q5_1 one FP32 sum) per value, in the C source's order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tools.artifact.codecs import ggml_tables as tables
from tools.artifact.codecs.ggml_blocks import decode_blocks
from tools.artifact.formats import GGML_BLOCK_FORMATS

_F32 = np.float32
QK = 32  # values per block of every type here, Q8_0 included
Q8_0_BLOCK_BYTES = 34


@dataclass(frozen=True, slots=True)
class SourceType:
    """A GGML block type that is read and decoded, never stored."""

    name: str  # "ggml_q4_0"
    ggml_type: int
    block_elems: int
    block_bytes: int


SOURCE_TYPES = {
    item.name: item
    for item in (
        SourceType("ggml_q4_0", 2, QK, 18),
        SourceType("ggml_q5_0", 6, QK, 22),
        SourceType("ggml_q5_1", 7, QK, 24),
    )
}
# Types whose values Q8_0 holds exactly (see the module docstring).
EXACT_AS_Q8_0 = frozenset({"ggml_q8_0", "ggml_q4_0", "ggml_q5_0", "ggml_iq4_nl"})
_KVALUES_IQ4_NL = np.asarray(tables.KVALUES_IQ4NL, dtype=np.int8)


def _fp16(raw: np.ndarray) -> np.ndarray:
    words = raw[..., 0].astype(np.uint16) | (raw[..., 1].astype(np.uint16) << 8)
    return words.view(np.float16).astype(_F32)


def _nibbles(qs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Low and high nibbles of 16 bytes: values 0..15 and 16..31 of the block (not interleaved)."""
    return (qs & 0x0F).astype(np.int32), (qs >> 4).astype(np.int32)


def _high_bits(qh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Q5_0/Q5_1's fifth bits: bit j of the little-endian word for value j, bit j + 16 for j + 16."""
    word = (
        qh[:, 0].astype(np.uint32)
        | (qh[:, 1].astype(np.uint32) << 8)
        | (qh[:, 2].astype(np.uint32) << 16)
        | (qh[:, 3].astype(np.uint32) << 24)
    )
    j = np.arange(16, dtype=np.uint32)
    low = ((word[:, None] >> j) & 1).astype(np.int32) << 4
    high = ((word[:, None] >> (j + 16)) & 1).astype(np.int32) << 4
    return low, high


def _q4_0_codes(b: np.ndarray) -> np.ndarray:
    low, high = _nibbles(b[:, 2:18])
    return np.concatenate((low, high), axis=1) - 8


def _q5_codes(b: np.ndarray, qh_at: int) -> np.ndarray:
    low, high = _nibbles(b[:, qh_at + 4 : qh_at + 20])
    h_low, h_high = _high_bits(b[:, qh_at : qh_at + 4])
    return np.concatenate((low | h_low, high | h_high), axis=1)


def _decode_source(name: str, b: np.ndarray) -> np.ndarray:
    d = _fp16(b[:, 0:2])[:, None]
    if name == "ggml_q4_0":
        return _q4_0_codes(b).astype(_F32) * d
    if name == "ggml_q5_0":
        return (_q5_codes(b, 2) - 16).astype(_F32) * d
    if name == "ggml_q5_1":
        m = _fp16(b[:, 2:4])[:, None]
        return _q5_codes(b, 4).astype(_F32) * d + m
    raise ValueError(f"{name} is not a source-only GGML type")


# Direct word types read as rows of raw bytes (a BF16 or F32 tensor of a GGUF exported with --outtype bf16, such as
# a ModelOpt NVFP4 checkpoint's unquantized parts): one value per "block". F16 is not listed: the GGUF reader names
# F16 tensors "fp32" (they widen exactly), so their bytes could not be told apart here.
DIRECT_TYPES = {"bf16": 2, "fp32": 4}


def _decode_direct(name: str, raw: np.ndarray) -> np.ndarray:
    if name == "bf16":
        words = raw.reshape(-1).view(np.uint16).astype(np.uint32) << 16
        return words.view(_F32)
    return raw.reshape(-1).view(_F32).copy()


def block_spec(name: str) -> tuple[int, int]:
    """(values, bytes) of one block of a readable GGML type (a direct word type: one value)."""
    if name in DIRECT_TYPES:
        return 1, DIRECT_TYPES[name]
    if name in SOURCE_TYPES:
        item = SOURCE_TYPES[name]
        return item.block_elems, item.block_bytes
    spec = GGML_BLOCK_FORMATS.get(name)
    if spec is None:
        raise ValueError(f"{name} is not a GGML block type")
    return spec.block_elems, spec.block_bytes


def decode(name: str, data: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """Whole blocks of any readable GGML type to one flat FP32 array, exactly as ggml decodes them."""
    if name in DIRECT_TYPES:
        raw = data.reshape(-1) if isinstance(data, np.ndarray) else np.frombuffer(data, dtype=np.uint8)
        raw = np.ascontiguousarray(raw, dtype=np.uint8)
        if raw.size % DIRECT_TYPES[name]:
            raise ValueError(f"{name}: {raw.size} bytes is not a whole number of words")
        return _decode_direct(name, raw)
    if name not in SOURCE_TYPES:
        return decode_blocks(name, data)
    raw = data.reshape(-1) if isinstance(data, np.ndarray) else np.frombuffer(data, dtype=np.uint8)
    _, size = block_spec(name)
    if raw.size % size:
        raise ValueError(f"{name}: {raw.size} bytes is not a whole number of {size}-byte blocks")
    with np.errstate(all="ignore"):
        return np.ascontiguousarray(_decode_source(name, raw.reshape(-1, size)), dtype=_F32).reshape(-1)


def _roundf(x: np.ndarray) -> np.ndarray:
    """C ``roundf``: to nearest, halves away from zero (exact for |x| < 2**23)."""
    whole = np.trunc(x)
    return whole + np.where(np.abs(x - whole) >= _F32(0.5), np.sign(x), _F32(0.0)).astype(_F32)


def encode_q8_0(values: np.ndarray) -> np.ndarray:
    """FP32 ``[..., K]`` as Q8_0 blocks ``[..., K / 32 * 34]``: ggml's ``quantize_row_q8_0_ref``."""
    x = np.ascontiguousarray(values, dtype=_F32)
    if x.shape[-1] % QK:
        raise ValueError(f"Q8_0 rows need a multiple of {QK} values, got {x.shape[-1]}")
    lead = x.shape[:-1]
    x = x.reshape(-1, QK)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.abs(x).max(axis=1) / _F32(127)
        inverse = np.where(d != 0, _F32(1) / d, _F32(0)).astype(_F32)
        q = _roundf(x * inverse[:, None]).astype(np.int8)
    out = np.empty((x.shape[0], Q8_0_BLOCK_BYTES), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.reshape(*lead, -1)


def _exact_q8_0(name: str, b: np.ndarray) -> np.ndarray:
    out = np.empty((b.shape[0], Q8_0_BLOCK_BYTES), dtype=np.uint8)
    out[:, 0:2] = b[:, 0:2]
    if name == "ggml_q4_0":
        codes = _q4_0_codes(b)
    elif name == "ggml_q5_0":
        codes = _q5_codes(b, 2) - 16
    elif name == "ggml_iq4_nl":
        low, high = _nibbles(b[:, 2:18])
        codes = _KVALUES_IQ4_NL[np.concatenate((low, high), axis=1)].astype(np.int32)
    else:
        raise ValueError(f"{name} has no exact Q8_0 form")
    out[:, 2:] = codes.astype(np.int8).view(np.uint8)
    return out


def as_q8_0(name: str, rows: np.ndarray) -> np.ndarray:
    """Encoded rows ``[n, row_bytes]`` of type *name* as Q8_0 rows (exact for ``EXACT_AS_Q8_0``)."""
    rows = np.ascontiguousarray(rows, dtype=np.uint8)
    if name == "ggml_q8_0":
        return rows
    values, size = block_spec(name)
    n = rows.shape[0]
    k = rows.shape[1] // size * values
    if name in EXACT_AS_Q8_0:
        return _exact_q8_0(name, rows.reshape(-1, size)).reshape(n, -1)
    return encode_q8_0(decode(name, rows).reshape(n, k))


@dataclass
class ErrorStats:
    """Accumulated error of a re-encoding against the source values."""

    values: int = 0
    signal: float = 0.0  # sum of squared source values
    noise: float = 0.0  # sum of squared differences
    worst: float = 0.0  # largest absolute difference

    def add(self, source: np.ndarray, again: np.ndarray) -> None:
        diff = again.astype(np.float64) - source.astype(np.float64)
        self.values += source.size
        self.signal += float(np.square(source, dtype=np.float64).sum())
        self.noise += float(np.square(diff).sum())
        self.worst = max(self.worst, float(np.abs(diff).max(initial=0.0)))

    def merge(self, other: "ErrorStats") -> None:
        self.values += other.values
        self.signal += other.signal
        self.noise += other.noise
        self.worst = max(self.worst, other.worst)

    @property
    def relative_rms(self) -> float:
        return (self.noise / self.signal) ** 0.5 if self.signal else 0.0

    def describe(self) -> str:
        if not self.noise:
            return "exact"
        return f"relative RMS error {self.relative_rms:.2e}, largest {self.worst:.2e}"
