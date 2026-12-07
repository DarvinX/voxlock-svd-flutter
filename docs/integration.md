# Flutter integration

Pin the actual package in `pubspec.yaml`:

```yaml
dependencies:
  sherpa_onnx: 2.0.1
  sherpa_onnx_android_x86_64: 2.0.1 # Android x86_64 emulator
```

Add the ABI packages needed by your targets and verify the resolved native
library version on each target. The included demo exercises Android x86_64.
It loads local filesystem paths for the matched model pair and the reference.
Flutter assets need to be copied out of the asset bundle before calling the
native constructor.

### Packet loop

Use signed mono PCM16 at 16 kHz for WAV input. Convert it to normalized
`Float32List` before calling Sherpa. A 20, 40, or 80 ms input packet carries
320, 640, or 1,280 samples. Supply a recording with at least three seconds of
clean target speech. This example explicitly chooses the first three seconds.

```dart
import 'dart:math' as math;
import 'dart:typed_data';
import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa;

Float32List extract(
  Float32List input, {
  required String enrollPath,
  required String chunkPath,
  required String referenceWav,
  int packetMs = 40,
}) {
  if (![20, 40, 80].contains(packetMs)) throw ArgumentError.value(packetMs);
  sherpa.initBindings(); // Run inside the isolate that owns the engine.
  final stream = sherpa.OnlineSpeechDenoiser(
    sherpa.OnlineSpeechDenoiserConfig(
      model: sherpa.OfflineSpeechDenoiserModelConfig(
        voxlock: sherpa.OfflineSpeechDenoiserVoxLockModelConfig(
          enrollModel: enrollPath,
          chunkModel: chunkPath,
          voiceSample: referenceWav,
        ),
        provider: 'cpu',
        numThreads: 4,
        debug: false,
      ),
    ),
  );

  try {
    final result = BytesBuilder(copy: false);
    void append(sherpa.DenoisedAudio block) {
      final samples = block.samples;
      if (samples.isEmpty) return;
      if (block.sampleRate != 16000 || samples.any((x) => !x.isFinite)) {
        throw StateError('Invalid denoiser output');
      }
      result.add(Uint8List.view(
        samples.buffer, samples.offsetInBytes, samples.lengthInBytes,
      ));
    }

    final packetSamples = 16 * packetMs;
    for (var i = 0; i < input.length; i += packetSamples) {
      final packet = Float32List.sublistView(
        input, i, math.min(i + packetSamples, input.length),
      );
      append(stream.run(samples: packet, sampleRate: 16000));
    }
    append(stream.flush());
    final bytes = result.takeBytes();
    final output = Float32List.view(bytes.buffer, bytes.offsetInBytes, bytes.lengthInBytes ~/ 4);
    if (output.length != input.length) throw StateError('Unexpected output length');
    return output;
  } finally {
    stream.free();
  }
}
```

Each `run()` call can return zero or a variable number of output samples.
Send the actual returned length to playback or your next stage. Keep packet
order and one denoiser instance per stream. Use `flush()` once to finish a
recording and retain its output. In this Sherpa version, `flush()` resets the
native stream after returning the tail. For cancellation or restart, call
`reset()` to discard buffered audio, or dispose the engine before starting a
new speaker or switching model pairs.

Use a worker isolate for native initialization and streaming. Transfer the
input samples or file paths and keep native pointers in that worker. For live
audio, use a long-lived worker and bound the capture queue. Handle absent or
incompatible models, invalid WAVs, short or silent enrollment, non-finite
output, and export errors in application state. The demo checks both model
assets before enabling extraction and rejects invalid WAVs before native
initialization.

At 16 kHz, measured 40 ms input packets contain 640 samples and the first
output arrived after two 20 ms input packets or one 40 ms packet in the
benchmark. Packet fill time, compute time, output buffering, microphone and
playback all contribute to interactive latency. Use the [benchmark](../benchmark/README.md)
to understand the measured compute margin before tuning a real capture path.

[Demo worker](../demo/lib/streaming.dart) ·
[Tagged upstream streaming example](https://github.com/k2-fsa/sherpa-onnx/blob/v2.0.1/dart-api-examples/streaming-speech-enhancement-voxlock-with-voice-sample/bin/streaming_speech_enhancement_voxlock_with_voice_sample.dart)
