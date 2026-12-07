"""Export the public 11.34M PyTorch student as two local streaming ONNX graphs."""

import argparse
from pathlib import Path
import sys

import onnx
import torch
from torch import nn

class GroupedProjection(nn.Module):
    """Apply equal-shape per-band projections with one batched matmul per rank factor."""

    def __init__(self, layers):
        super().__init__()
        stages = [tuple(layer) if isinstance(layer, nn.Sequential) else (layer,) for layer in layers]
        assert len({len(group) for group in stages}) == 1
        stages = list(zip(*stages, strict=True))
        self.stages = len(stages)
        for index, group in enumerate(stages):
            weight = torch.stack([layer.weight.detach().reshape(layer.weight.shape[:2]) for layer in group])
            self.register_buffer(f'weight{index}', weight)
            if group[0].bias is not None:
                bias = torch.stack([layer.bias.detach() for layer in group])[:, :, None]
                self.register_buffer(f'bias{index}', bias)

    def forward(self, frames):
        for index in range(self.stages):
            frames = getattr(self, f'weight{index}') @ frames
            bias = getattr(self, f'bias{index}', None)
            if bias is not None:
                frames = frames + bias
        return frames


def load_exporter(upstream):
    """Reuse the pinned exporter with only the enrollment and mask projection sites changed."""
    src=upstream.read_text()
    # The CLI-only import belongs to the upstream checkpoint loader. Here
    # the released VoxLockSVD loader owns the model implementation.
    src=src.replace("import wesep\n", "", 1)
    changes=[
        ('        self.register_buffer("lw", torch.stack([l.weight for l in af.Linear]))         # (nband, d, 512)\n'
         '        self.register_buffer("lb", torch.stack([l.bias for l in af.Linear])[:, None])  # (nband, 1, d)',
         '        self.enroll_projection = GroupedProjection(af.Linear)'),
        ('        nb, d = self.lw.shape[:2]\n'
         '        kv = (torch.matmul(e, self.lw.transpose(1, 2)) + self.lb) @ self.wkv.T + self.bkv   # (nband, Fc, 2d)',
         '        nb, d = self.enroll_projection.weight0.shape[0], self.wkv.shape[1]\n'
         '        kv = self.enroll_projection(e.T).transpose(1, 2) @ self.wkv.T + self.bkv'),
        ('            self.register_buffer(f"mk_w{L}", torch.stack([m[L].weight[:, :, 0] for m in mk]))\n'
         '            self.register_buffer(f"mk_c{L}", torch.stack([m[L].bias for m in mk])[:, :, None])',
         '            self.add_module(f"mask_projection{L}", GroupedProjection([m[L] for m in mk]))'),
        ('            self.register_buffer(f"mk_w5_{g}", torch.stack([mk[j][5].weight[:, :, 0] for j in range(i, i + n)]))\n'
         '            self.register_buffer(f"mk_c5_{g}", torch.stack([mk[j][5].bias for j in range(i, i + n)])[:, :, None])',
         '            self.add_module(f"mask_projection5_{g}", GroupedProjection([mk[j][5] for j in range(i, i+n)]))'),
        ('        y = torch.tanh(self.mk_w3 @ torch.tanh(self.mk_w1 @ y + self.mk_c1) + self.mk_c3)  # (nband, 512, K)',
         '        y = torch.tanh(self.mask_projection3(torch.tanh(self.mask_projection1(y))))'),
        ('            o = (getattr(self, f"mk_w5_{g}") @ y[i: i + n] + getattr(self, f"mk_c5_{g}")).view(n, 2, 2, bw, K)',
         '            o = getattr(self, f"mask_projection5_{g}")(y[i: i+n]).view(n, 2, 2, bw, K)'),
    ]
    for previous,new in changes:
        if src.count(previous)!=1:
            raise ValueError(f'Unexpected upstream exporter at {upstream}: {previous}')
        src=src.replace(previous,new)
    namespace={'__file__':str(upstream),'__name__':'voxlock_bench_export','GroupedProjection':GroupedProjection}
    exec(compile(src,str(upstream),'exec'),namespace)
    return namespace['Enroll'],namespace['Chunk']



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--upstream-exporter", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.release.resolve()))
    from voxlock_svd.model import VoxLockSVD

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = VoxLockSVD.from_directory(args.release, "cpu")
    assert sum(p.numel() for p in model.parameters()) == 11_340_146
    Enroll, Chunk = load_exporter(args.upstream_exporter)
    enroll, chunk = Enroll(model).eval(), Chunk(model).eval()
    voice = torch.sin(torch.arange(48000, dtype=torch.float32) * 0.013)[None] * 0.1
    audio = voice[:, :1024]
    state = torch.zeros(6, 32, 256)
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        cue = enroll(voice)
        torch.onnx.export(
            enroll, (voice,), args.output / "enroll.onnx",
            input_names=["enroll"], output_names=["enroll_n", "k", "v"],
            opset_version=17, dynamo=False,
        )
        torch.onnx.export(
            chunk, (audio, *cue, state, state.clone()), args.output / "chunk.onnx",
            input_names=["wav", "enroll_n", "k", "v", "h", "c"],
            output_names=["frames", "h_out", "c_out"],
            dynamic_axes={"wav": {1: "S"}, "frames": {1: "K"}},
            opset_version=17, dynamo=False,
        )
    for name in ("enroll", "chunk"):
        onnx.checker.check_model(str(args.output / f"{name}.onnx"))


if __name__ == "__main__":
    main()
