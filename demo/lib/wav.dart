import 'dart:typed_data';

const sampleRate = 16000;

bool _hasTag(Uint8List bytes, int offset, String tag) {
  if (offset + tag.length > bytes.length) return false;
  for (var i = 0; i < tag.length; i++) {
    if (bytes[offset + i] != tag.codeUnitAt(i)) return false;
  }
  return true;
}

/// Reads mono, 16 kHz, 16-bit PCM from a RIFF WAVE container.
Float32List decodePcm16(Uint8List bytes) {
  if (bytes.length < 12 ||
      !_hasTag(bytes, 0, 'RIFF') ||
      !_hasTag(bytes, 8, 'WAVE')) {
    throw const FormatException('Choose a 16 kHz mono PCM16 WAV file.');
  }
  final data = ByteData.sublistView(bytes);
  final end = 8 + data.getUint32(4, Endian.little);
  if (end < 12 || end > bytes.length) {
    throw const FormatException('The WAV container is truncated.');
  }
  var validFormat = false;
  int? start;
  var length = 0;
  for (var at = 12; at + 8 <= end;) {
    final size = data.getUint32(at + 4, Endian.little);
    final body = at + 8;
    final next = body + size + (size.isOdd ? 1 : 0);
    if (next > end) throw const FormatException('A WAV chunk is truncated.');
    if (_hasTag(bytes, at, 'fmt ')) {
      validFormat =
          size >= 16 &&
          data.getUint16(body, Endian.little) == 1 &&
          data.getUint16(body + 2, Endian.little) == 1 &&
          data.getUint32(body + 4, Endian.little) == sampleRate &&
          data.getUint16(body + 12, Endian.little) == 2 &&
          data.getUint16(body + 14, Endian.little) == 16;
    }
    if (_hasTag(bytes, at, 'data') && start == null) {
      start = body;
      length = size;
    }
    at = next;
  }
  if (!validFormat || start == null || length == 0 || length.isOdd) {
    throw const FormatException(
      'Choose a nonempty 16 kHz mono PCM16 WAV file.',
    );
  }
  final samples = Float32List(length ~/ 2);
  for (var i = 0; i < samples.length; i++) {
    samples[i] = data.getInt16(start + 2 * i, Endian.little) / 32768;
  }
  return samples;
}

Uint8List encodePcm16(Float32List samples) {
  final byteCount = samples.length * 2;
  final bytes = Uint8List(44 + byteCount);
  final header = ByteData.sublistView(bytes);
  bytes.setAll(0, 'RIFF'.codeUnits);
  header.setUint32(4, 36 + byteCount, Endian.little);
  bytes.setAll(8, 'WAVEfmt '.codeUnits);
  header.setUint32(16, 16, Endian.little);
  header.setUint16(20, 1, Endian.little);
  header.setUint16(22, 1, Endian.little);
  header.setUint32(24, sampleRate, Endian.little);
  header.setUint32(28, sampleRate * 2, Endian.little);
  header.setUint16(32, 2, Endian.little);
  header.setUint16(34, 16, Endian.little);
  bytes.setAll(36, 'data'.codeUnits);
  header.setUint32(40, byteCount, Endian.little);
  for (var i = 0; i < samples.length; i++) {
    final x = samples[i];
    if (!x.isFinite) throw const FormatException('Non-finite output sample.');
    header.setInt16(
      44 + 2 * i,
      (x * 32768).round().clamp(-32768, 32767),
      Endian.little,
    );
  }
  return bytes;
}
