# Prepare the model pairs

The Flutter demo uses the stock [Sherpa ONNX Flutter 2.0.1 package](https://pub.dev/packages/sherpa_onnx/versions/2.0.1).
Its VoxLock model expects enrollment and chunk graphs plus an independent
speaker reference WAV. The raw VoxLock release API exposes attention keys and
values as two tensors. The preparation tool packs them as the Sherpa
`context` during enrollment and unpacks them in the chunk graph. It adds the
VoxLock metadata and preserves the FP32 recurrent state shape for each student.
This context contract is already supported in 2.0.1.

## 7.49M quick start

From the repository root, using Python 3.11 or newer in a virtual environment:

```bash
python -m pip install -r tools/requirements.txt
python tools/prepare_models.py
```

This downloads the raw FP32 graphs from the public, [revision-pinned 7.49M release](https://huggingface.co/Hansda/VoxLock-SVD-7.49M/tree/040b0072f336cbfec20795ed09e3a31bc3fdc6a1/onnx/fp32).
The tool validates the two source SHA-256 hashes. It produces both the wrapped
FP32 pair and the selective FP16/FP32 pair, then validates each asset against
the benchmark SHA-256 in [the preparation script](../tools/prepare_models.py).
If you already downloaded the two raw files, pass `--raw path/to/fp32`.

## Add 11.34M

The [pinned 11.34M release](https://huggingface.co/Hansda/VoxLock-SVD-11.34M/tree/6ec07240630e5e4ac8562efb40e7355907e0ae36)
publishes PyTorch source and safetensors. The optional export below prepares
its ONNX pair locally. Use matching PyTorch and TorchAudio builds suitable
for your platform. The release specifies 2.11.0 for both.

```bash
python -m pip install 'torch==2.11.0' 'torchaudio==2.11.0' 'safetensors>=0.6.2,<1'
python tools/fetch_six_block.py
python tools/export_six_block.py \
  --release .model-cache/pytorch-11.34m \
  --upstream-exporter .model-cache/upstream-export_onnx.py \
  --output .model-cache/raw-11.34m
python tools/prepare_models.py --model 11.34m --raw .model-cache/raw-11.34m
```

The fetcher pins the model source and the original VoxLock exporter commit.
It checks the safetensors, config, and upstream exporter hashes. The local
export applies grouped low-rank projections using the released model weights,
then validates the whole ONNX protobuf against the benchmark source and
prepared checksums. The comparison allows a difference in the PyTorch
producer-version field and keeps the actual version in the generated files.
An existing verified six-block raw ONNX pair can be supplied with `--raw`
instead of running the export. Both pairs become selectable in the demo after
rebuilding it.

## Precision and deployment

The selective variant stores selected weights in FP16, keeps sensitive
normalization, LSTM state and waveform boundaries in FP32, and rounds the
packed enrollment context through FP16. The tested x86_64 runtime ran
convolution, matrix multiplications and LSTMs in FP32. The broad diagnostic
conversion failed on silence and is excluded from the demo. Measure actual
kernel dtypes before calling a deployment FP16 compute.

Package both files from the same model and variant. Preserve their license
and notice, verify their integrity, and use a new stream when the pair or
enrollment changes. Generated model binaries are ignored in Git. The
public release licenses and attribution are collected under [licenses](../licenses/README.md).
