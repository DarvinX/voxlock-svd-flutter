import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:sherpa_onnx/sherpa_onnx.dart' as sherpa;

import 'wav.dart';

const packetSizesMs = [20, 40, 80];
const enrollmentSamples = 3 * sampleRate;

class ModelPair {
  const ModelPair(this.enroll, this.chunk);
  final String enroll;
  final String chunk;
}

typedef ExtractionRequest = ({
  ModelPair pair,
  String mixture,
  String voice,
  String output,
  int packetMs,
});

typedef ExtractionResult = ({String path, int samples, int packets});

/// Worker isolate entry point. Native pointers belong to this isolate.
ExtractionResult extractRecording(ExtractionRequest request) {
  final mixture = decodePcm16(File(request.mixture).readAsBytesSync());
  final voice = decodePcm16(File(request.voice).readAsBytesSync());
  if (voice.length < enrollmentSamples ||
      !voice.take(enrollmentSamples).any((value) => value != 0)) {
    throw const FormatException(
      'Supply at least three seconds of clean target speech.',
    );
  }
  if (!packetSizesMs.contains(request.packetMs)) {
    throw ArgumentError.value(request.packetMs, 'packetMs');
  }
  // Use exactly three seconds so the speaker reference is explicit and repeatable.
  final reference = File('${request.output}.enroll.wav');
  reference.writeAsBytesSync(
    encodePcm16(Float32List.sublistView(voice, 0, enrollmentSamples)),
  );
  try {
    sherpa.initBindings();
    final engine = openStream(request.pair, reference.path);
    try {
      final output = Float32List(mixture.length);
      var offset = 0;
      var packets = 0;
      void append(sherpa.DenoisedAudio block) {
        final n = block.samples.length;
        if (n == 0) return;
        if (block.sampleRate != sampleRate ||
            offset + n > output.length ||
            block.samples.any((x) => !x.isFinite)) {
          throw StateError('VoxLock returned invalid audio.');
        }
        output.setRange(offset, offset + n, block.samples);
        offset += n;
      }

      final packet = request.packetMs * sampleRate ~/ 1000;
      for (var index = 0; index < mixture.length; index += packet) {
        final samples = Float32List.sublistView(
          mixture,
          index,
          math.min(index + packet, mixture.length),
        );
        append(engine.run(samples: samples, sampleRate: sampleRate));
        packets++;
      }
      append(engine.flush());
      if (offset != mixture.length) {
        throw StateError(
          'Expected ${mixture.length} samples, received $offset.',
        );
      }
      File(request.output).writeAsBytesSync(encodePcm16(output));
      return (path: request.output, samples: offset, packets: packets);
    } finally {
      engine.free();
    }
  } finally {
    reference.deleteSync();
  }
}

sherpa.OnlineSpeechDenoiser openStream(ModelPair pair, String voicePath) {
  final config = sherpa.OfflineSpeechDenoiserModelConfig(
    voxlock: sherpa.OfflineSpeechDenoiserVoxLockModelConfig(
      enrollModel: pair.enroll,
      chunkModel: pair.chunk,
      voiceSample: voicePath,
    ),
    numThreads: 4,
    provider: 'cpu',
    debug: false,
  );
  final engine = sherpa.OnlineSpeechDenoiser(
    sherpa.OnlineSpeechDenoiserConfig(model: config),
  );
  if (engine.sampleRate != sampleRate) {
    engine.free();
    throw StateError('Expected a 16 kHz Sherpa VoxLock model pair.');
  }
  return engine;
}
