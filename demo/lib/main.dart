// This SDK still ships Flutter Material widgets.
import 'dart:io';

import 'package:flutter/foundation.dart' show compute;
// ignore: deprecated_member_use
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'streaming.dart';

const _platform = MethodChannel('voxlock_guide/files');
const _models = {'7.49m': '7.49M', '11.34m': '11.34M'};
const _precisions = {'fp32': 'FP32', 'selective': 'Selective FP16'};

void main() => runApp(const VoxLockDemo());

class VoxLockDemo extends StatelessWidget {
  const VoxLockDemo({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'VoxLock Flutter Demo',
    theme: ThemeData(
      colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xff227467)),
      useMaterial3: true,
    ),
    home: const Workbench(),
  );
}

class Workbench extends StatefulWidget {
  const Workbench({super.key});

  @override
  State<Workbench> createState() => _WorkbenchState();
}

class _WorkbenchState extends State<Workbench> {
  final _pairs = <(String, String)>[];
  String _model = '7.49m';
  String _precision = 'fp32';
  int _packetMs = 40;
  String? _directory;
  String? _mixture;
  String? _voice;
  String? _message;
  ExtractionResult? _output;
  bool _busy = false;
  int _nextRun = 0;

  @override
  void initState() {
    super.initState();
    _initialize();
  }

  Future<void> _initialize() async {
    try {
      final directory = await _platform.invokeMethod<String>('workspace');
      final manifest = await AssetManifest.loadFromAssetBundle(rootBundle);
      final files = manifest.listAssets().toSet();
      final pairs = [
        for (final model in _models.keys)
          for (final variant in _precisions.keys)
            if (files.contains('assets/models/$model-$variant-enroll.onnx') &&
                files.contains('assets/models/$model-$variant-chunk.onnx'))
              (model, variant),
      ];
      if (!mounted) return;
      setState(() {
        _directory = directory;
        _pairs.addAll(pairs);
        if (_pairs.isNotEmpty) {
          _model = _pairs.first.$1;
          _precision = _pairs.first.$2;
        }
      });
    } catch (error) {
      if (mounted) setState(() => _message = '$error');
    }
  }

  Future<String> _stage(String asset) async {
    final path = '${_directory!}/${asset.split('/').last}';
    final file = File(path);
    if (!await file.exists()) {
      final bytes = await rootBundle.load(asset);
      final temporary = File('$path.tmp');
      await temporary.writeAsBytes(
        bytes.buffer.asUint8List(bytes.offsetInBytes, bytes.lengthInBytes),
      );
      await temporary.rename(path);
    }
    return path;
  }

  Future<void> _action(Future<void> Function() block) async {
    try {
      await block();
    } catch (error) {
      if (mounted) setState(() => _message = '$error');
    }
  }

  Future<void> _pick(bool enrollment) async {
    await _action(() async {
      final path = await _platform.invokeMethod<String>(
        'pickWav',
        enrollment ? 'enrollment' : 'mixture',
      );
      if (!mounted || path == null) return;
      setState(() {
        if (enrollment) {
          _voice = path;
        } else {
          _mixture = path;
        }
        _output = null;
        _message = null;
      });
    });
  }

  Future<void> _playInput() async {
    await _action(() async {
      final path = _mixture ?? await _stage('assets/samples/mixture.wav');
      await _platform.invokeMethod<void>('play', path);
    });
  }

  Future<void> _isolate() async {
    setState(() {
      _busy = true;
      _output = null;
      _message = 'Isolating the enrolled speaker…';
    });
    try {
      await _platform.invokeMethod<void>('stop');
      final model = 'assets/models/$_model-$_precision';
      final result = await compute(extractRecording, (
        pair: ModelPair(
          await _stage('$model-enroll.onnx'),
          await _stage('$model-chunk.onnx'),
        ),
        mixture: _mixture ?? await _stage('assets/samples/mixture.wav'),
        voice: _voice ?? await _stage('assets/samples/enrollment.wav'),
        output: '${_directory!}/isolation-${++_nextRun}.wav',
        packetMs: _packetMs,
      ));
      if (!mounted) return;
      setState(() {
        _output = result;
        _message =
            'Output ready · ${result.samples} samples · ${result.packets} packets';
      });
    } catch (error) {
      if (mounted) setState(() => _message = '$error');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  void _selectModel(String model) {
    setState(() {
      _model = model;
      if (!_pairs.contains((model, _precision))) {
        _precision = _pairs.firstWhere((p) => p.$1 == model).$2;
      }
      _output = null;
      _message = null;
    });
  }

  Future<void> _save(String path) async {
    await _action(() async {
      final saved = await _platform.invokeMethod<bool>('saveWav', path);
      if (mounted && saved == true) setState(() => _message = 'WAV saved.');
    });
  }

  @override
  Widget build(BuildContext context) {
    final ready = _directory != null && !_busy;
    final output = _output;
    return Scaffold(
      appBar: AppBar(title: const Text('VoxLock Flutter Demo')),
      body: ListView(
        padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
        children: [
          Text(
            'Isolate an enrolled voice',
            style: Theme.of(context).textTheme.headlineSmall,
          ),
          const Text('Recorded WAV replay · Sherpa ONNX 2.0.1'),
          const SizedBox(height: 16),
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    _mixture == null
                        ? 'Mixture · LibriSpeech demo'
                        : 'Mixture · Imported WAV',
                  ),
                  Text(
                    _voice == null
                        ? 'Enrollment · Bundled target'
                        : 'Enrollment · Imported WAV',
                  ),
                  Wrap(
                    spacing: 6,
                    children: [
                      TextButton(
                        onPressed: ready ? () => _pick(false) : null,
                        child: const Text('Choose mixture'),
                      ),
                      TextButton(
                        onPressed: ready ? () => _pick(true) : null,
                        child: const Text('Choose enrollment'),
                      ),
                      TextButton(
                        onPressed: ready ? _playInput : null,
                        child: const Text('Play input'),
                      ),
                      if (_mixture != null || _voice != null)
                        TextButton(
                          onPressed: ready
                              ? () => setState(() {
                                  _mixture = null;
                                  _voice = null;
                                  _output = null;
                                  _message = null;
                                })
                              : null,
                          child: const Text('Use demo'),
                        ),
                    ],
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 8),
          if (_pairs.isEmpty)
            const Text(
              'Prepare a model pair with tools/prepare_models.py and rebuild to enable extraction.',
            )
          else ...[
            _choice(
              'Model',
              _model,
              _models,
              _pairs.map((p) => p.$1).toSet(),
              ready ? _selectModel : null,
            ),
            _choice(
              'Precision',
              _precision,
              _precisions,
              _pairs.where((p) => p.$1 == _model).map((p) => p.$2).toSet(),
              ready
                  ? (value) => setState(() {
                      _precision = value;
                      _output = null;
                      _message = null;
                    })
                  : null,
            ),
          ],
          _choice(
            'Packet size',
            '$_packetMs',
            {for (final ms in packetSizesMs) '$ms': '$ms ms'},
            packetSizesMs.map((ms) => '$ms').toSet(),
            ready
                ? (value) => setState(() {
                    _packetMs = int.parse(value);
                    _output = null;
                    _message = null;
                  })
                : null,
          ),
          const SizedBox(height: 12),
          FilledButton(
            onPressed: ready && _pairs.isNotEmpty ? _isolate : null,
            child: const Text('Isolate target'),
          ),
          if (_busy) const LinearProgressIndicator(),
          if (_message case final text?)
            Padding(
              padding: const EdgeInsets.only(top: 10),
              child: Semantics(liveRegion: true, child: Text(text)),
            ),
          Wrap(
            spacing: 8,
            children: [
              OutlinedButton(
                onPressed: output == null
                    ? null
                    : () => _action(
                        () => _platform.invokeMethod<void>('play', output.path),
                      ),
                child: const Text('Play output'),
              ),
              OutlinedButton(
                onPressed: output == null ? null : () => _save(output.path),
                child: const Text('Save WAV'),
              ),
              TextButton(
                onPressed: ready
                    ? () => _action(() => _platform.invokeMethod<void>('stop'))
                    : null,
                child: const Text('Stop playback'),
              ),
            ],
          ),
          const ExpansionTile(
            title: Text('Latency and quality'),
            children: [
              Text(
                'On one 44.86 s emulator fixture, 7.49M FP32 gave 8.19 dB target SI-SDR versus 11.83 dB for 11.34M. '
                'At 40 ms, p95 calls took 14.89 ms versus 21.82 ms. An 80 ms packet gives more deadline margin and takes longer to fill. '
                'The selective graph used FP32 arithmetic on the emulator. See the benchmark guide for all sizes.',
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _choice(
    String title,
    String value,
    Map<String, String> labels,
    Set<String> available,
    ValueChanged<String>? onChanged,
  ) {
    return ListTile(
      dense: true,
      contentPadding: const EdgeInsets.symmetric(horizontal: 8),
      title: Text(title),
      trailing: DropdownButton<String>(
        value: value,
        items: [
          for (final id in available)
            DropdownMenuItem(value: id, child: Text(labels[id]!)),
        ],
        onChanged: onChanged == null
            ? null
            : (choice) {
                if (choice != null) onChanged(choice);
              },
      ),
    );
  }
}
