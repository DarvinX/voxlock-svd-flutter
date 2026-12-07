# VoxLock with Flutter

Run target-speaker extraction on a recording with Flutter and
Sherpa ONNX 2.0.1. The demo has a bundled English example and accepts
your own mixture and enrollment WAVs. Choose a student, precision, and packet
size, then play or save the result.

VoxLock is by **Arbaz Siddiqui**. This guide uses the **7.49M** and **11.34M**
SVD students released by Hansda. [Original model](https://github.com/arbazsiddiqui/voxlock) ·
[Model terms and notices](licenses/README.md)

## Latency and quality drop

**7.49M uses less processing time and leaves more interference on this clip.**
The comparison used a single 44.86-second LibriSpeech mixture on an Android 14
x86_64 KVM emulator, with four Sherpa CPU threads. Each cell shows
**7.49M / 11.34M**. The p95 is the median of three per-run p95 values.
A deadline miss means a call took longer than the audio duration of its packet.

| Variant | Packet | p95 call time | Call deadline misses |
|---|---:|---:|---:|
| FP32 | 20 ms | 10.45 / 16.14 ms | 19 / 157 of 6,129 |
| FP32 | 40 ms | 14.89 / 21.82 ms | 1 / 6 of 3,066 |
| FP32 | 80 ms | 20.70 / 35.20 ms | 0 / 0 of 1,533 |
| Selective FP16 | 20 ms | 10.33 / 14.41 ms | 23 / 84 of 6,129 |
| Selective FP16 | 40 ms | 13.47 / 22.20 ms | 0 / 12 of 3,066 |
| Selective FP16 | 80 ms | 21.02 / 34.54 ms | 0 / 0 of 1,533 |

Target **SI-SDR was 8.19 dB for 7.49M and 11.83 dB for 11.34M**, a **3.64 dB
drop**. SI-SDR compares the estimate with the clean target after matching
scale and counts both interference and distortion. The projected
target-to-interferer ratio was **20.45 / 46.09 dB**. This compares the energy
assigned to the two known speech stems in the output. Whisper made **4 / 5
target-word edits out of 98**. That one-word difference describes this recording.

**Listen at the original gains** · [Input mixture](demo/assets/samples/mixture.wav) ·
[7.49M FP32 output](demo/assets/samples/7.49m-fp32-40ms.wav) ·
[11.34M FP32 output](demo/assets/samples/11.34m-fp32-40ms.wav)

40 ms is the demo default. On this replay it gave the smaller student more
per-call budget than 20 ms while filling a packet sooner than 80 ms. At
80 ms both students had zero measured call misses, with a longer packet fill
time. Emulator replay measures compute. End-to-end live and phone latency
require their own tests. The selective graph used FP32 arithmetic on this
runtime. [RTF, paced deadline estimates, and methodology](benchmark/README.md)

## Run the Flutter demo

Use Flutter 3.50.2 with the Android SDK and a Python 3.11+ virtual environment.
For the x86_64 emulator build, use an Android 14 or compatible emulator and
identify its serial from `adb devices`.

```bash
python -m pip install -r tools/requirements.txt
python tools/prepare_models.py
cd demo
flutter pub get --enforce-lockfile
flutter run -d <emulator-serial>
```

The default command downloads and checks the public 7.49M raw FP32 release
and prepares both compatible variants locally. [Add the 11.34M student](docs/models.md#add-1134m)
by exporting its public PyTorch weights or supplying the verified raw
streaming pair, then rebuild. The repository contains the scripts rather
than model or APK binaries.

In the app, keep the example mixture and enrollment selected for the first
run. Tap **Isolate target**, then **Play output** or **Save WAV**. To use your
own recordings, choose a **16 kHz mono PCM16 WAV** for the mixture and one
with at least three seconds of clean target speech for enrollment.

- [Flutter streaming code and integration example](docs/integration.md)
- [Demo source](demo/lib/main.dart) and [worker isolate](demo/lib/streaming.dart)
- [Benchmark CSV](benchmark/comparison.csv) and [all 36 long-run summaries](benchmark/runs.csv)
- [Audio credits and source utterances](docs/audio-credits.md)

## Android builds and portability

The demo uses an Android file-picker and playback bridge. Minimum Android SDK
is **24** (Android 7.0). The tested build used compile/target SDK 36.

| Target | Verification |
|---|---|
| Android 14 x86_64 KVM | Emulator startup, both students and precisions, audio extraction, playback, and WAV export |
| Android arm64-v8a | Release build and native library packaging checked |
| Android universal (arm64-v8a + x86_64) | Release build and both ABIs checked |
| iOS, desktop and web | The upstream Flutter package has additional targets. This demo includes an Android bridge. |

From `demo/`, after installing the models and resolving packages:

```bash
# Separate APKs for emulator and ARM64 Android
flutter build apk --release --split-per-abi --target-platform android-x64,android-arm64
# One APK with both ABIs
flutter build apk --release --target-platform android-x64,android-arm64
# Launch on a selected Android emulator
flutter run -d <emulator-serial>
```

Use the Android APK matching the target's ABI. ARM64 device runtime and
performance need separate testing. For your own app, configure production
signing and package the appropriate Sherpa native libraries.
