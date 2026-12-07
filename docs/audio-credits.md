# Listening sample credits

The source recordings are from **LibriSpeech ASR corpus, SLR12, test-clean**,
compiled by Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur
from LibriVox recordings. The corpus and these audio adaptations are available
under **CC BY 4.0**. [Corpus, archive and license declaration](https://www.openslr.org/12/) ·
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Role | Reader credited in LibriSpeech `SPEAKERS.TXT` | Source utterances |
|---|---|---|
| Target speech | Nathan Markham, reader 4077 | `4077-13751-0011`, `4077-13751-0012`, `4077-13751-0013`, `4077-13751-0014` |
| Interfering speech | LadyBug, reader 6829 | `6829-68771-0001`, `6829-68771-0002`, `6829-68771-0004`, `6829-68771-0005`, `6829-68771-0006` |
| Target enrollment | Nathan Markham, reader 4077 | `4077-13754-0006`, starting at sample 103,499 at 16 kHz, 48,000 samples |

Source FLACs are under `LibriSpeech/test-clean/<reader>/<chapter>/<utterance>.flac`
in the official archive. [Sample offsets, gain factors, and transcripts](../benchmark/fixture.json)

Hansda trimmed the independent enrollment excerpt, faded the ends of source
utterances, and placed the utterances into a staged 44.86-second overlap.
The two mixed stems have equal total energy after applying the documented
interferer gain. Both stems then share the same mixture headroom gain.
The student outputs are unnormalized FP32 captures from the 40 ms runs
described in [the benchmark](../benchmark/README.md). These public listening
copies are encoded as 16 kHz mono PCM16 using the same full-scale mapping.
The 11.34M and 7.49M outputs retain their measured playback gains.

| File | Adaptation |
|---|---|
| [Mixture](../demo/assets/samples/mixture.wav) | Sum of the two scheduled source tracks |
| [Enrollment](../demo/assets/samples/enrollment.wav) | Separate three-second target utterance |
| [Target](../demo/assets/samples/target.wav) and [interferer](../demo/assets/samples/interferer.wav) | Clean scheduled tracks at their mixture gains |
| [7.49M](../demo/assets/samples/7.49m-fp32-40ms.wav) and [11.34M](../demo/assets/samples/11.34m-fp32-40ms.wav) | Target-speaker extracts made with the two VoxLock SVD students |

VoxLock is by Arbaz Siddiqui. Hansda released the SVD students and produced
this comparison. [Original VoxLock](https://github.com/arbazsiddiqui/voxlock)
