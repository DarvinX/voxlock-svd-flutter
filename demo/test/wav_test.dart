import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:voxlock_flutter_demo/wav.dart';

void main() {
  test('PCM16 WAV round-trips with the original sample count', () {
    final input = Float32List.fromList([-1, -0.25, 0, 0.25, 32767 / 32768]);
    expect(decodePcm16(encodePcm16(input)), input);
  });

  test('invalid sample format and truncated files are reported', () {
    final wav = encodePcm16(Float32List.fromList([0, 1]));
    expect(
      () => decodePcm16(wav.sublist(0, wav.length - 1)),
      throwsFormatException,
    );
    ByteData.sublistView(wav).setUint16(22, 2, Endian.little);
    expect(() => decodePcm16(wav), throwsFormatException);
  });

  test('PCM16 clips full-scale peaks and rejects non-finite output', () {
    expect(decodePcm16(encodePcm16(Float32List.fromList([-2, 2]))), [
      -1,
      32767 / 32768,
    ]);
    expect(
      () => encodePcm16(Float32List.fromList([double.nan])),
      throwsFormatException,
    );
  });
}
