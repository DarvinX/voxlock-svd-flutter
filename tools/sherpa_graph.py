"""Package the released streaming ONNX pair for stock Sherpa 2.0.1.

Preserves existing low-rank weights and math. Sherpa transports the enrollment
cues opaquely, so pack key/value as a single context tensor and unpack in ONNX.
"""
import math
from collections import Counter

import numpy as np
import onnx
from onnx import TensorProto, helper as H, numpy_helper as NH


def shape(value):
    return tuple(d.dim_value for d in value.type.tensor_type.shape.dim)


def metadata(model, role, model_id, **extra):
    props = {p.key: p.value for p in model.metadata_props}
    props.update(model_type="voxlock", model_role=role, version="1",
                 model_version=f"svd-{model_id}", precision="fp32",
                 sample_rate="16000", n_fft="512", hop_length="128",
                 window_length="512", window_type="hann", voice_sample_seconds="3")
    props.update({k: str(v) for k, v in extra.items()})
    H.set_model_props(model, props)


def wrap_pair(source, dest, model_id):
    blocks = {"7.49m": 3, "11.34m": 6}[model_id]
    enroll, chunk = (onnx.load(source / f"{x}.onnx") for x in ("enroll", "chunk"))
    e, c = enroll.graph, chunk.graph
    assert [x.name for x in e.output] == ["enroll_n", "k", "v"]
    assert [x.name for x in c.input] == ["wav", "enroll_n", "k", "v", "h", "c"]
    assert [x.name for x in c.output] == ["frames", "h_out", "c_out"]
    assert shape(e.input[0]) == (1, 48000)
    assert shape(c.input[1]) == (257, 376)
    ks, vs = map(shape, e.output[1:])
    assert (ks, vs) == ((32, 2, 64, 298), (32, 2, 298, 64))
    assert shape(c.input[2]) == ks and shape(c.input[3]) == vs
    assert shape(c.input[4]) == shape(c.input[5]) == (blocks, 32, 256)
    sizes = [math.prod(ks), math.prod(vs)]
    context = H.make_tensor_value_info("context", TensorProto.FLOAT, [sum(sizes)])
    def const(name, values):
        return NH.from_array(np.asarray(values, dtype=np.int64), name)
    e.initializer.append(const("sherpa_flat_shape", [-1]))
    e.node.extend([
        H.make_node("Reshape", ["k", "sherpa_flat_shape"], ["sherpa_k_flat"]),
        H.make_node("Reshape", ["v", "sherpa_flat_shape"], ["sherpa_v_flat"]),
        H.make_node("Concat", ["sherpa_k_flat", "sherpa_v_flat"], ["context"], axis=0),
    ])
    del e.output[1:]
    e.output.append(context)
    c.initializer.extend([const("sherpa_split", sizes),
                          const("sherpa_k_shape", ks), const("sherpa_v_shape", vs)])
    decode = [
        H.make_node("Split", ["context", "sherpa_split"], ["sherpa_k_flat", "sherpa_v_flat"], axis=0),
        H.make_node("Reshape", ["sherpa_k_flat", "sherpa_k_shape"], ["k"]),
        H.make_node("Reshape", ["sherpa_v_flat", "sherpa_v_shape"], ["v"]),
    ]
    for node in reversed(decode):
        c.node.insert(0, node)
    del c.input[2:4]
    c.input.insert(2, context)
    metadata(enroll, "enroll", model_id)
    metadata(chunk, "chunk", model_id, state_shape=f"{blocks},32,256", frames_per_chunk=100, output_gain=-0.5)
    dest.mkdir(parents=True, exist_ok=True)
    for name, model in (("enroll", enroll), ("chunk", chunk)):
        onnx.checker.check_model(model)
        onnx.save(model, dest / f"voxlock_{name}.onnx")


def half(name):
    return f"mixed_fp16/{name}"


def cast(source, dest, dtype):
    return H.make_node("Cast", [source], [dest], to=dtype, name=f"Cast/{dest}")


def selective(model, role):
    g = model.graph
    tensors = {t.name: t for t in g.initializer}
    rounded_weights = {}
    report = {"half_ops": [], "half_tensors": [], "storage_only_tensors": []}
    nodes = []
    for node in g.node:
        names = list(node.input)
        learned = (
            node.op_type in ("MatMul", "Gemm", "Conv")
            and names[1] in tensors
            and not node.name.startswith(("/stft/", "/fbank/", "/istft/"))
        )
        enrollment_packing = role == "enroll" and any(
            name in {"sherpa_k_flat", "sherpa_v_flat", "context"} for name in node.output
        )
        if node.op_type == "LSTM":
            for idx in (1, 2, 3):  # ONNX W, R and B. Initial and final h/c stay float32.
                source = names[idx]
                if source not in rounded_weights:
                    original = tensors[source]
                    value = NH.to_array(original).astype(np.float16)
                    assert np.all(np.isfinite(value)), source
                    rounded_weights[source] = half(source)
                    original.CopyFrom(NH.from_array(value, half(source)))
                    nodes.append(cast(half(source), source, TensorProto.FLOAT))
                    report["storage_only_tensors"].append(half(source))
        if not (learned or enrollment_packing):
            nodes.append(node)
            continue

        if node.op_type == "Reshape":
            indices = (0,)  # Its shape argument stays int64.
        else:
            indices = range(len(names))
        for idx in indices:
            source = names[idx]
            if not source or source.startswith("mixed_fp16/"):
                continue
            narrowed = half(source)
            if learned and source in tensors and tensors[source].data_type == TensorProto.FLOAT:
                if source not in rounded_weights:
                    tensor = tensors[source]
                    value = NH.to_array(tensor).astype(np.float16)
                    assert np.all(np.isfinite(value)), source
                    # Leave originals until we know whether other consumers use them.
                    g.initializer.append(NH.from_array(value, narrowed))
                    rounded_weights[source] = narrowed
                    report["half_tensors"].append(narrowed)
                node.input[idx] = rounded_weights[source]
            elif source in {"sherpa_k_flat", "sherpa_v_flat"}:
                node.input[idx] = narrowed
            else:
                boundary = f"{narrowed}/for{node.name or node.output[0]}"
                nodes.append(cast(source, boundary, TensorProto.FLOAT16))
                node.input[idx] = boundary
                report["half_tensors"].append(boundary)

        original_outputs = list(node.output)
        assert len(original_outputs) == 1
        output = original_outputs[0]
        node.output[0] = half(output)
        report["half_ops"].append({"name": node.name, "op": node.op_type})
        report["half_tensors"].append(half(output))
        nodes.append(node)
        if output not in {"sherpa_k_flat", "sherpa_v_flat"}:
            nodes.append(cast(half(output), output, TensorProto.FLOAT))

    used = {name for node in nodes for name in node.input}
    for i in reversed(range(len(g.initializer))):
        if g.initializer[i].name not in used:
            del g.initializer[i]
    del g.node[:]
    g.node.extend(nodes)
    del g.value_info[:]
    report["half_op_counts"] = dict(Counter(v["op"] for v in report["half_ops"]))
    return onnx.shape_inference.infer_shapes(model), report
