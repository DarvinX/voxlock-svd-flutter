# Android emulator benchmark

The [comparison CSV](comparison.csv) combines the two SVD students measured
with the same Flutter replay protocol in separate sessions on the same
Android 14 x86_64 KVM emulator. Each session used four virtual CPUs,
Sherpa ONNX Dart/native 2.0.1 and ONNX Runtime 1.28.2 with four CPU threads.

## Inputs and procedure

- `fixture.json` records the LibriSpeech source utterances, the independent
  enrollment, the exact offsets and the mixing gains. The scored mixture has
  717,760 mono samples at 16 kHz. The included PCM16 WAVs are copies for
  listening and the demo. The benchmark fed the original float samples.
- For each student, the worker replayed 20, 40, and 80 ms packets through
  each precision on the real Sherpa Dart stream API. The three repeats per
  setting alternated the order of precisions. Each recorded output included
  `flush()` and was checked for finite values and exact sample count.
- A fresh stream produced the first capture. In repeats two and three, the
  worker first submitted a different 18,531-sample section without flushing,
  called `reset()`, then replayed the clip. All 12 dirty-state replays per
  student were bit-identical to their respective clean-start WAVs.
- The results also passed a separate short regression. This public repository
  includes the scored English mixture and its provenance.

## Timing

The Dart stopwatch covered the synchronous `OnlineSpeechDenoiser.run()`
call, including FFI copies. The first four seconds of each recording were
excluded from warm timing. Model creation, packet slicing, flush and
WAV writing are reported separately where measured. The capture was
replayed without sleeping between packets.

- **p95 call time** is a per-run 95th percentile. The comparison CSV gives
  the median, minimum and maximum of the three per-run p95 values.
- **Call RTF** is summed call time divided by input audio time. A value below
  one indicates aggregate processing is faster than the audio duration.
- **Call deadline misses** count warm packets whose call duration exceeded
  their own audio duration. **Estimated paced misses** additionally carry
  backlog through the recorded call durations at a simulated capture cadence.
  This estimate has no microphone, speaker, operating-system scheduling, or
  device latency measurement.

### FP32 results

| Input packet | p95 ms, 7.49M / 11.34M | RTF, 7.49M / 11.34M | Call misses, 7.49M / 11.34M | Estimated paced misses |
|---|---:|---:|---:|---:|
| 20 ms | 10.45 / 16.14 | 0.412 / 0.647 | 19 / 157 of 6,129 | 27 / 297 of 6,129 |
| 40 ms | 14.89 / 21.82 | 0.283 / 0.445 | 1 / 6 of 3,066 | 2 / 6 of 3,066 |
| 80 ms | 20.70 / 35.20 | 0.215 / 0.359 | 0 / 0 of 1,533 | 0 / 0 of 1,533 |

### Selective FP16 graph results

| Input packet | p95 ms, 7.49M / 11.34M | RTF, 7.49M / 11.34M | Call misses, 7.49M / 11.34M | Estimated paced misses |
|---|---:|---:|---:|---:|
| 20 ms | 10.33 / 14.41 | 0.410 / 0.601 | 23 / 84 of 6,129 | 26 / 106 of 6,129 |
| 40 ms | 13.47 / 22.20 | 0.284 / 0.467 | 0 / 12 of 3,066 | 0 / 19 of 3,066 |
| 80 ms | 21.02 / 34.54 | 0.221 / 0.361 | 0 / 0 of 1,533 | 0 / 0 of 1,533 |

The selective model files store narrower weights. The profile of the packaged
CPU runtime showed FP16 only in enrollment context casts and packing.
The model arithmetic ran in FP32. The broadly converted diagnostic graph
rounded a normalization floor to zero and emitted non-finite output on
silence. The demo offers the validated selective graph.

## Separation quality

| FP32 output at 40 ms | Target SI-SDR | Projected SIR | Target gain | Interferer gain | Target ASR edits |
|---|---:|---:|---:|---:|---:|
| Mixture | −0.10 dB | −0.05 dB | 0.00 dB | 0.00 dB | 81/98 |
| 7.49M | 8.19 dB | 20.45 dB | −1.13 dB | −21.62 dB | 4/98 |
| 11.34M | 11.83 dB | 46.09 dB | −0.07 dB | −46.20 dB | 5/98 |

Target SI-SDR compares each estimate with its scale-matched clean target.
Projected SIR comes from a joint least-squares fit to the target and
interferer stems. It compares the fitted source energies. The residual
component is included in SI-SDR. The smaller student's SI-SDR is **3.64 dB
lower** here and its residual interference projection is higher. Within
each student, selective precision kept SI-SDR within 0.001 dB of FP32.
The 7.49M and 11.34M selective waveforms differed from their matched FP32
outputs by at most 0.0166% and 0.0073% relative RMS, respectively.

Target edits are word-level edit distances against the 98-word LibriSpeech
script using Whisper small.en. The clean target had two edits, and all
packet sizes and precisions gave the same edit count within each student.
The one-word difference between students is a result on this clip.

**Listen at the original gains** · [Mixture](../demo/assets/samples/mixture.wav) ·
[7.49M](../demo/assets/samples/7.49m-fp32-40ms.wav) ·
[11.34M](../demo/assets/samples/11.34m-fp32-40ms.wav)

[Recording credits](../docs/audio-credits.md) · [Summary CSV](comparison.csv) · [Per-run CSV](runs.csv)
