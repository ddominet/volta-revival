"""Source-only GGML types (Q4_0, Q5_0, Q5_1), Q8_0 re-encoding, and the qwen4exp GGUFs that need them:
layers whose expert types form no record, a Q4_0 NextN drafter, a separate NextN drafter GGUF and a
PLE table in a type the engine does not read (nokeepai's Qwen4-35B-A3B-Unbound builds)."""

from __future__ import annotations

import os
import struct

import numpy as np
import pytest

from tools.artifact import ngram_volume
from tools.artifact.codecs.ggml_blocks import unpack_expert_records
from tools.artifact.layouts import ggml_expert_record_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert import qwen4_exp
from tools.convert.official_recipes import qwen4_exp_gguf
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources import ggml_source
from tools.convert.sources.gguf import GgufError, GgufFile, GgufModel

from . import qwen4_exp_fixture as fixture
from .gguf_writer import write_gguf

Q4_0, Q5_0, Q5_1 = 2, 6, 7
SIZES = {Q4_0: 18, Q5_0: 22, Q5_1: 24, fixture.Q8_0: 34, fixture.Q5_K: 176, fixture.Q6_K: 210, fixture.Q4_K: 144}


# --------------------------------------------------------------------------- scalar references (ggml-quants.c)

def _half(raw: bytes) -> float:
    return float(np.frombuffer(raw, dtype="<f2")[0].astype(np.float32))


def _ref_decode(kind: int, block: bytes) -> list[np.float32]:
    """dequantize_row_q4_0 / q5_0 / q5_1 for one block, one value at a time as the C source."""
    d = np.float32(_half(block[0:2]))
    out = [np.float32(0)] * 32
    if kind == Q4_0:
        qs = block[2:18]
        for j in range(16):
            out[j] = np.float32((qs[j] & 0x0F) - 8) * d
            out[j + 16] = np.float32((qs[j] >> 4) - 8) * d
        return out
    m = np.float32(_half(block[2:4])) if kind == Q5_1 else None
    at = 4 if kind == Q5_1 else 2
    (qh,) = struct.unpack("<I", block[at : at + 4])
    qs = block[at + 4 : at + 20]
    for j in range(16):
        xh_0 = ((qh >> j) << 4) & 0x10
        xh_1 = (qh >> (j + 12)) & 0x10
        if kind == Q5_0:
            out[j] = np.float32(((qs[j] & 0x0F) | xh_0) - 16) * d
            out[j + 16] = np.float32(((qs[j] >> 4) | xh_1) - 16) * d
        else:
            out[j] = np.float32(np.float32((qs[j] & 0x0F) | xh_0) * d) + m
            out[j + 16] = np.float32(np.float32((qs[j] >> 4) | xh_1) * d) + m
    return out


def _ref_q8_0(values: np.ndarray) -> bytes:
    """quantize_row_q8_0_ref for one block of 32 FP32 values."""
    amax = np.float32(0)
    for v in values:
        amax = max(amax, np.float32(abs(v)))
    d = np.float32(amax / np.float32(127))
    inverse = np.float32(1) / d if d else np.float32(0)
    codes = []
    for v in values:
        x = np.float32(v * inverse)
        codes.append(int(np.sign(x) * np.floor(abs(float(x)) + 0.5)))  # roundf, exact in binary64
    return np.float16(d).tobytes() + np.asarray(codes, dtype=np.int8).tobytes()


def _blocks(kind: int, count: int, seed: int) -> np.ndarray:
    """Random blocks with finite fp16 scales (and minimums)."""
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, size=(count, SIZES[kind]), dtype=np.uint8)
    scales = 2 if kind in (Q5_1, fixture.Q4_K, fixture.Q5_K) else 1
    for i in range(scales):
        b[:, 2 * i : 2 * i + 2] = rng.uniform(-2, 2, count).astype("<f2").view(np.uint8).reshape(-1, 2)
    if kind == fixture.Q6_K:
        b[:, 208:210] = rng.uniform(-2, 2, count).astype("<f2").view(np.uint8).reshape(-1, 2)
    if kind in (fixture.Q4_K, fixture.Q5_K):
        b[:, 0:4] = np.abs(rng.uniform(0.01, 1, (count, 2))).astype("<f2").view(np.uint8).reshape(-1, 4)
    return b


def _name(kind: int) -> str:
    return {Q4_0: "ggml_q4_0", Q5_0: "ggml_q5_0", Q5_1: "ggml_q5_1"}[kind]


@pytest.mark.parametrize("kind", [Q4_0, Q5_0, Q5_1])
def test_decoders_match_ggml_reference(kind):
    blocks = _blocks(kind, 64, kind)
    got = ggml_source.decode(_name(kind), blocks).reshape(64, 32)
    for index, block in enumerate(blocks):
        want = np.asarray(_ref_decode(kind, block.tobytes()), dtype=np.float32)
        assert np.array_equal(got[index].view(np.uint32), want.view(np.uint32)), index


def test_q8_0_encoder_matches_ggml_reference():
    rng = np.random.default_rng(7)
    values = rng.standard_normal((40, 32)).astype(np.float32)
    values[0] = 0  # a zero block: d = 0, every code 0
    values[1, :] = np.float32(1.5)  # every value at amax
    values[2] = np.arange(32, dtype=np.float32) - 15.5  # halves after scaling
    got = ggml_source.encode_q8_0(values)
    for index, row in enumerate(values):
        assert got[index].tobytes() == _ref_q8_0(row), index


@pytest.mark.parametrize("name", ["ggml_q4_0", "ggml_q5_0", "ggml_iq4_nl", "ggml_q8_0"])
def test_exact_q8_0_reencodings_keep_every_value_bit_for_bit(name):
    kind = {"ggml_q4_0": Q4_0, "ggml_q5_0": Q5_0, "ggml_iq4_nl": None, "ggml_q8_0": fixture.Q8_0}[name]
    if kind is None:
        rng = np.random.default_rng(3)
        blocks = rng.integers(0, 256, size=(64, 18), dtype=np.uint8)
        blocks[:, 0:2] = rng.uniform(-2, 2, 64).astype("<f2").view(np.uint8).reshape(-1, 2)
    else:
        blocks = _blocks(kind, 64, 11)
    rows = blocks.reshape(8, -1)
    again = ggml_source.as_q8_0(name, rows)
    assert again.shape == (8, 8 * 34)
    source = ggml_source.decode(name, rows)
    stored = ggml_source.decode("ggml_q8_0", again)
    assert np.array_equal(source.view(np.uint32), stored.view(np.uint32))


@pytest.mark.parametrize("kind", [Q5_1, fixture.Q5_K, fixture.Q6_K, fixture.Q4_K])
def test_other_types_reencode_as_q8_0_nearly_exactly(kind):
    name = {Q5_1: "ggml_q5_1", fixture.Q5_K: "ggml_q5_k", fixture.Q6_K: "ggml_q6_k", fixture.Q4_K: "ggml_q4_k"}[kind]
    rows = _blocks(kind, 64, 5).reshape(8, -1)
    source = ggml_source.decode(name, rows)
    stats = ggml_source.ErrorStats()
    stats.add(source, ggml_source.decode("ggml_q8_0", ggml_source.as_q8_0(name, rows)))
    assert 0 < stats.relative_rms < 0.01


def test_the_reader_admits_and_decodes_source_only_types(tmp_path):
    blocks = _blocks(Q5_1, 8, 1)
    path = write_gguf(tmp_path / "t.gguf", [("general.architecture", 8, "x")],
                      [("table", Q5_1, (64, 4), blocks.tobytes())])
    with GgufModel(path) as gguf:
        tensor = gguf.tensor("table")
        assert tensor.type.name == "Q5_1" and tensor.row_bytes == 48
        values = gguf.read_values(tensor, 0, tensor.elements).numpy()
    assert np.array_equal(values, ggml_source.decode("ggml_q5_1", blocks))


# --------------------------------------------------------------------------- qwen4exp GGUFs


def _finite(name, kind, ne, seed):
    count = int(np.prod(ne)) // (256 if kind in (fixture.Q4_K, fixture.Q5_K, fixture.Q6_K) else 32)
    return _blocks(kind, count, seed).tobytes()


def _replace(tensors, changes):
    """Tensors with some (name -> GGML type) changed; block types get finite random blocks."""
    out = []
    for index, (name, kind, ne, data) in enumerate(tensors):
        if name in changes:
            kind = changes[name]
            data = _finite(name, kind, ne, 100 + index)
        out.append((name, kind, ne, data))
    return out


def _mixed_gguf(tmp_path, *, table=None, name="mixed.gguf", nextn=None, nextn_metadata=False):
    """The fixture with layer 0's experts as nokeepai's first layers (Q5_K gate, Q8_0 up and down)."""
    changes = {
        "blk.0.ffn_gate_exps.weight": fixture.Q5_K,
        "blk.0.ffn_up_exps.weight": fixture.Q8_0,
        "blk.0.ffn_down_exps.weight": fixture.Q8_0,
    }
    if table is not None:
        changes[qwen4_exp.PLE_TABLE] = table
    tensors = _replace(fixture.tensors(), changes) + list(nextn or [])
    changes = {}
    if nextn is not None or nextn_metadata:
        changes = {"qwen4exp.block_count": (4, 5), "qwen4exp.nextn_predict_layers": (4, 1),
                   "qwen4exp.attention.compress_ratios": (9, (5, [0, 0, 0, 4, 0]))}
    return write_gguf(tmp_path / name, fixture.metadata(**changes), tensors)


def _convert(gguf, out, **options):
    model = qwen4_exp.build_model(gguf, **options)
    qwen4_exp.bind_ngram_volume(model, os.urandom(16))
    recipe = Recipe(model)
    qwen4_exp_gguf(model, recipe, {"base": gguf})
    convert(model, recipe, out, device="cpu")
    qwen4_exp.write_ngram_volume(gguf, model, str(out) + ".ngram")
    return model


def _bank(path, bank):
    """(format, [gate, up, down] encoded rows [experts * rows, row bytes]) of a stored expert bank."""
    with Artifact(path) as artifact:
        ((object_id, _, _),) = binding_parts(artifact.directory.bindings[bank], artifact.by_id, bank)
        obj = artifact.by_id[object_id]
        g = ggml_expert_record_geometry(obj.format, obj.shape)
        payload = artifact.read_range(obj.offset, g.experts * g.record_stride)
    parts = unpack_expert_records(payload, obj.format, (g.experts, g.hidden, g.intermediate))
    return obj.format, [part.reshape(-1, part.shape[-1]) for part in parts]


def test_a_layer_whose_types_form_no_record_is_refused_on_request(tmp_path):
    with GgufModel(_mixed_gguf(tmp_path)) as gguf, pytest.raises(GgufError, match="gate experts are ggml_q5_k but up"):
        qwen4_exp.build_model(gguf, mixed_experts=qwen4_exp.MixedExperts("refuse"))


def test_a_layer_whose_types_form_no_record_is_stored_as_q8_0(tmp_path, capsys):
    out = tmp_path / "mixed.ninfer"
    with GgufModel(_mixed_gguf(tmp_path)) as gguf:
        _convert(gguf, out)
        gate, up, down = (gguf.tensor(f"blk.0.ffn_{p}_exps.weight") for p in ("gate", "up", "down"))
        sources = [gguf.read_rows(t, 0, t.rows) for t in (gate, up, down)]
        layer1 = [gguf.read_rows(gguf.tensor(f"blk.1.ffn_{p}_exps.weight"), 0, gate.rows) for p in ("gate", "up")]
    log = capsys.readouterr().out
    assert "layer 0 experts Q5_K/Q8_0/Q8_0 (gate/up/down) stored as Q8_0/Q8_0/Q8_0" in log
    assert "gate relative RMS error" in log
    format, (s_gate, s_up, s_down) = _bank(out, "text/layers/0/moe/experts")
    assert format == "ggml_rec_q8_0_q8_0"
    assert np.array_equal(s_up, sources[1]) and np.array_equal(s_down, sources[2])  # already Q8_0: kept
    stats = ggml_source.ErrorStats()
    stats.add(ggml_source.decode("ggml_q5_k", sources[0]), ggml_source.decode("ggml_q8_0", s_gate))
    assert 0 < stats.relative_rms < 0.01
    # Layers that form a record keep their blocks.
    format, (g1, u1, _) = _bank(out, "text/layers/1/moe/experts")
    assert format == "ggml_rec_iq2_xxs_q2_0" and np.array_equal(g1, layer1[0]) and np.array_equal(u1, layer1[1])


def test_dominant_mode_needs_llama_cpp():
    with pytest.raises(ValueError, match="ggml-base"):
        qwen4_exp.MixedExperts("dominant")


def test_dominant_mode_needs_a_record_llama_cpp_can_encode(tmp_path):
    # The fixture's layers form only IQ2/IQ1 records with Q2_0 downs.
    policy = qwen4_exp.MixedExperts("dominant", ggml=object())
    with GgufModel(_mixed_gguf(tmp_path)) as gguf, pytest.raises(GgufError, match="use --mixed-experts q8_0"):
        qwen4_exp.build_model(gguf, mixed_experts=policy)


@pytest.mark.skipif(not os.environ.get("NINFER_GGML_BASE_DLL"), reason="needs llama.cpp's ggml-base library")
def test_dominant_mode_reencodes_parts_with_llama_cpp():
    from tools.convert.requant_experts import Ggml

    ggml = Ggml(os.environ["NINFER_GGML_BASE_DLL"])
    plan = qwen4_exp.RecordPlan(
        "ggml_rec_q6_k_q6_k", 0, ("ggml_q5_k", "ggml_q8_0", "ggml_q6_k"), ("ggml_q6_k",) * 3, "dominant",
        qwen4_exp.MixedExperts("dominant", ggml=ggml),
    )
    gate = _blocks(fixture.Q5_K, 4 * 8, 1).reshape(4, 8, -1)  # 4 experts, 8 rows of 256 values
    up = _blocks(fixture.Q8_0, 4 * 8 * 8, 2).reshape(4, 8, -1)
    down = _blocks(fixture.Q6_K, 4 * 8, 3).reshape(4, 8, -1)
    out = [plan.recode(i, 0, part) for i, part in enumerate((gate, up, down))]
    assert all(o.shape == (4, 8, 210) for o in out)
    assert np.array_equal(out[2], down)  # already the target type: unchanged
    for part, source, name in ((0, gate, "ggml_q5_k"), (1, up, "ggml_q8_0")):
        stats = ggml_source.ErrorStats()
        stats.add(ggml_source.decode(name, source.reshape(-1)), ggml_source.decode("ggml_q6_k", out[part].reshape(-1)))
        assert 0 < stats.relative_rms < 0.05
    assert set(plan.errors) == {"gate", "up"} and "re-encoded (dominant)" in plan.report()


# --------------------------------------------------------------------------- NextN drafter


def _nextn_tensors(gguf_path, kind):
    """A NextN drafter block 4 for the fixture model, its matrices and experts of type *kind*."""
    with GgufModel(gguf_path) as gguf:
        config = qwen4_exp.text_config(gguf.metadata, gguf.tensor(qwen4_exp.PLE_TABLE).rows)
    shapes = qwen4_exp._mtp_shapes(config)
    h = config["hidden_size"]
    specs = []
    for suffix, hf in qwen4_exp._NEXTN_NAMES.items():
        shape = shapes[hf]
        if hf in qwen4_exp._MTP_NORMS:
            rng = np.random.default_rng(len(specs))
            words = rng.uniform(-0.5, 0.5, int(np.prod(shape))).astype(np.float32)
            words = ((words.view(np.uint32) >> 16) << 16).view(np.float32)
            if qwen4_exp._MTP_NORMS[hf][1] == "words":
                words = np.float32(1.0) + words
            specs.append((suffix, fixture.F32, tuple(reversed(shape)), words.astype("<f4").tobytes()))
        elif suffix in ("ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"):
            ne = (h,) if suffix == "ffn_gate_inp_shexp.weight" else tuple(reversed(shape))
            from .gguf_writer import tensor_bytes
            specs.append((suffix, fixture.BF16, ne, tensor_bytes(fixture.BF16, ne, seed=len(specs))))
        else:
            ne = tuple(reversed(shape))
            if ne[0] % 32:  # the tiny model's low-rank width: no 32-value blocks
                from .gguf_writer import tensor_bytes
                specs.append((suffix, fixture.BF16, ne, tensor_bytes(fixture.BF16, ne, seed=len(specs))))
            else:
                specs.append((suffix, kind, ne, _finite(suffix, kind, ne, 300 + len(specs))))
    iq = config["indexer_n_heads"] * config["indexer_head_dim"]
    ik = config["indexer_kv_heads"] * config["indexer_head_dim"]
    e, i = config["num_experts"], config["moe_intermediate_size"]
    for suffix, ne in (
        ("nextn.eh_proj.weight", (2 * h, h)),
        ("indexer.q_proj.weight", (h, iq)),
        ("indexer.k_proj.weight", (h, ik)),
        ("ffn_gate_exps.weight", (h, i, e)),
        ("ffn_up_exps.weight", (h, i, e)),
        ("ffn_down_exps.weight", (i, h, e)),
    ):
        specs.append((suffix, kind, ne, _finite(suffix, kind, ne, 400 + len(specs))))
    return [("blk.4." + suffix, kind_, ne, data) for suffix, kind_, ne, data in specs]


def test_a_q4_0_nextn_drafter_is_stored_exactly(tmp_path, capsys):
    plain = _mixed_gguf(tmp_path, name="plain.gguf")
    path = _mixed_gguf(tmp_path, nextn=_nextn_tensors(plain, Q4_0))
    out = tmp_path / "nextn.ninfer"
    with GgufModel(path) as gguf:
        model = _convert(gguf, out)
        sources = [gguf.read_rows(gguf.tensor(f"blk.4.ffn_{p}_exps.weight"), 0, gguf.tensor(f"blk.4.ffn_{p}_exps.weight").rows)
                   for p in ("gate", "up", "down")]
    assert "mtp" in model.components
    assert "MTP drafter: layer 4 experts Q4_0/Q4_0/Q4_0 (gate/up/down) stored as Q8_0/Q8_0/Q8_0 (exact)" in capsys.readouterr().out
    format, stored = _bank(out, "mtp/layers/0/moe/experts")
    assert format == "ggml_rec_q8_0_q8_0"
    for source, again in zip(sources, stored):
        a, b = ggml_source.decode("ggml_q4_0", source), ggml_source.decode("ggml_q8_0", again)
        assert np.array_equal(a.view(np.uint32), b.view(np.uint32))


def test_a_separate_nextn_gguf_replaces_the_models_own_drafter(tmp_path):
    plain = _mixed_gguf(tmp_path, name="plain.gguf")
    path = _mixed_gguf(tmp_path, nextn=_nextn_tensors(plain, Q4_0))
    meta = fixture.metadata(**{"qwen4exp.block_count": (4, 5), "qwen4exp.nextn_predict_layers": (4, 1),
                               "qwen4exp.attention.compress_ratios": (9, (5, [0, 0, 0, 4, 0]))})
    drafter = write_gguf(tmp_path / "mtp-q8_0.gguf", meta, _nextn_tensors(plain, fixture.Q8_0))
    out = tmp_path / "separate.ninfer"
    with GgufModel(path) as gguf, GgufModel(drafter) as mtp:
        _convert(gguf, out, mtp=mtp)
        down = mtp.read_rows(mtp.tensor("blk.4.ffn_down_exps.weight"), 0, mtp.tensor("blk.4.ffn_down_exps.weight").rows)
    format, (_, _, stored_down) = _bank(out, "mtp/layers/0/moe/experts")
    assert format == "ggml_rec_q8_0_q8_0" and np.array_equal(stored_down, down)  # the Q8_0 file's blocks, unchanged


def test_a_nextn_gguf_of_another_model_is_refused(tmp_path):
    plain = _mixed_gguf(tmp_path, name="plain.gguf")
    meta = fixture.metadata(**{"qwen4exp.block_count": (4, 5), "qwen4exp.nextn_predict_layers": (4, 1),
                               "qwen4exp.attention.compress_ratios": (9, (5, [0, 0, 0, 4, 0])),
                               "qwen4exp.expert_count": (4, 8)})
    drafter = write_gguf(tmp_path / "other.gguf", meta, _nextn_tensors(plain, fixture.Q8_0))
    with GgufModel(plain) as gguf, GgufModel(drafter) as mtp, pytest.raises(GgufError, match="expert_count"):
        qwen4_exp.build_model(gguf, mtp=mtp)


# --------------------------------------------------------------------------- PLE table


@pytest.mark.parametrize(("kind", "exact"), [(Q4_0, True), (Q5_0, True), (Q5_1, False)])
def test_a_table_the_engine_cannot_read_is_written_as_q8_0_rows(tmp_path, kind, exact):
    out = tmp_path / "table.ninfer"
    with GgufModel(_mixed_gguf(tmp_path, table=kind)) as gguf:
        model = _convert(gguf, out)
        table = gguf.tensor(qwen4_exp.PLE_TABLE)
        source = ggml_source.decode(table.type.format, gguf.read_rows(table, 0, table.rows))
        volume_id = qwen4_exp.read_ngram_volume_id(gguf, model, str(out) + ".ngram")  # the reuse check agrees
    header = ngram_volume.read_header(str(out) + ".ngram")
    assert header.geometry.format == "ggml_q8_0" and header.volume_id == volume_id
    g = header.geometry
    with open(str(out) + ".ngram", "rb") as stream:
        stream.seek(ngram_volume.BLOCK_BYTES)
        rows = ngram_volume.unpack_blocks(g, stream.read(g.blocks * ngram_volume.BLOCK_BYTES), 0)
    stored = ggml_source.decode("ggml_q8_0", rows)
    if exact:
        assert np.array_equal(source.view(np.uint32), stored.view(np.uint32))
    else:
        stats = ggml_source.ErrorStats()
        stats.add(source, stored)
        assert 0 < stats.relative_rms < 0.01


def test_the_table_can_come_from_another_gguf(tmp_path):
    q8 = _mixed_gguf(tmp_path, name="q8.gguf")  # the fixture's IQ4_NL table
    path = _mixed_gguf(tmp_path, table=Q5_1)
    with GgufModel(path) as gguf, GgufModel(q8) as other:
        old = gguf.replace_tensor(GgufFile(q8).tensors[qwen4_exp.PLE_TABLE])
        assert old.type.name == "Q5_1"
        out = tmp_path / "other.ninfer"
        _convert(gguf, out)
        expected = other.read_rows(other.tensor(qwen4_exp.PLE_TABLE), 0, other.tensor(qwen4_exp.PLE_TABLE).rows)
    header = ngram_volume.read_header(str(out) + ".ngram")
    assert header.geometry.format == "ggml_iq4_nl"
    with open(str(out) + ".ngram", "rb") as stream:
        stream.seek(ngram_volume.BLOCK_BYTES)
        rows = ngram_volume.unpack_blocks(header.geometry, stream.read(header.geometry.blocks * 4096), 0)
    assert np.array_equal(rows, expected)


@pytest.mark.skipif(not os.environ.get("NINFER_GGML_BASE_DLL"), reason="needs llama.cpp's ggml-base library")
def test_q8_0_encoder_matches_llama_cpp():
    from tools.convert.requant_experts import Ggml

    ggml = Ggml(os.environ["NINFER_GGML_BASE_DLL"])
    rng = np.random.default_rng(9)
    values = (rng.standard_normal((64, 512)) * rng.uniform(1e-3, 10, (64, 1))).astype(np.float32)
    values[0] = 0
    assert np.array_equal(ggml_source.encode_q8_0(values), ggml.quantize("ggml_q8_0", values, None))
