import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';

void main() {
  runApp(const YoloOfflineApp());
}

class YoloOfflineApp extends StatelessWidget {
  const YoloOfflineApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'YOLO Offline AI',
      theme: ThemeData.dark(useMaterial3: true),
      home: const HomePage(),
    );
  }
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  int _index = 0;

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: IndexedStack(
        index: _index,
        children: const [CameraPage(), GalleryPage()],
      ),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _index,
        onDestinationSelected: (value) => setState(() => _index = value),
        destinations: const [
          NavigationDestination(
            icon: Icon(Icons.photo_camera_outlined),
            selectedIcon: Icon(Icons.photo_camera),
            label: 'Kamera',
          ),
          NavigationDestination(
            icon: Icon(Icons.photo_library_outlined),
            selectedIcon: Icon(Icons.photo_library),
            label: 'Galeri',
          ),
        ],
      ),
    );
  }
}

class CameraPage extends StatefulWidget {
  const CameraPage({super.key});

  @override
  State<CameraPage> createState() => _CameraPageState();
}

class _CameraPageState extends State<CameraPage> {
  static const _modelPath = 'assets/models/yolo11n_int8.tflite';

  final YOLOViewController _controller = YOLOViewController();

  List<YOLOResult> _detections = [];
  double _fps = 0;
  bool _capturing = false;

  Future<void> _captureImage() async {
    setState(() => _capturing = true);
    final imageBytes = await _controller.captureFrame();
    if (!mounted) return;
    setState(() => _capturing = false);

    if (imageBytes == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Gagal mengambil gambar kamera.')),
      );
      return;
    }

    await showModalBottomSheet<void>(
      context: context,
      showDragHandle: true,
      isScrollControlled: true,
      builder: (context) =>
          _CapturedResultSheet(imageBytes: imageBytes, detections: _detections),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('${_detections.length} objects'),
        actions: [
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16),
            child: Center(
              child: Text(
                '${_fps.toStringAsFixed(1)} FPS',
                style: const TextStyle(color: Colors.greenAccent),
              ),
            ),
          ),
        ],
      ),
      body: YOLOView(
        controller: _controller,
        modelPath: _modelPath,
        task: YOLOTask.detect,
        confidenceThreshold: 0.55,
        iouThreshold: 0.45,
        lensFacing: LensFacing.back,
        showOverlays: true,
        onResult: (results) {
          if (!mounted) return;
          setState(() => _detections = results);
        },
        onPerformanceMetrics: (metrics) {
          if (!mounted) return;
          setState(() => _fps = metrics.fps);
        },
      ),
      bottomNavigationBar: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: FilledButton.icon(
            onPressed: _capturing ? null : _captureImage,
            icon: const Icon(Icons.camera),
            label: Text(_capturing ? 'Mengambil...' : 'Ambil Gambar'),
          ),
        ),
      ),
    );
  }
}

class GalleryPage extends StatefulWidget {
  const GalleryPage({super.key});

  @override
  State<GalleryPage> createState() => _GalleryPageState();
}

class _GalleryPageState extends State<GalleryPage> {
  static const _modelPath = 'assets/models/yolo11n_int8.tflite';

  final ImagePicker _picker = ImagePicker();
  late final YOLO _yolo;

  Uint8List? _imageBytes;
  ui.Image? _decodedImage;
  List<YOLOResult> _detections = [];
  bool _loadingModel = true;
  bool _detecting = false;
  String? _message;

  @override
  void initState() {
    super.initState();
    _yolo = YOLO(
      modelPath: _modelPath,
      task: YOLOTask.detect,
      useGpu: false,
      numItemsThreshold: 8,
    );
    _loadModel();
  }

  @override
  void dispose() {
    _decodedImage?.dispose();
    super.dispose();
  }

  Future<void> _loadModel() async {
    try {
      await _yolo.loadModel();
      if (!mounted) return;
      setState(() => _loadingModel = false);
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _loadingModel = false;
        _message = 'Model gagal dimuat: $error';
      });
    }
  }

  Future<void> _pickFromGallery() async {
    final file = await _picker.pickImage(
      source: ImageSource.gallery,
    );
    if (file == null) return;

    final bytes = await file.readAsBytes();
    
    try {
      // Decode untuk ui.Image display saja
      final decoded = await decodeImageFromList(bytes);
      
      if (!mounted) {
        decoded.dispose();
        return;
      }

      _decodedImage?.dispose();
      setState(() {
        _imageBytes = bytes;
        _decodedImage = decoded;
        _detections = [];
        _message = null;
        _detecting = true;
      });

      // Gunakan bytes langsung untuk deteksi (biarkan plugin handle EXIF)
      final result = await _yolo.predict(
        bytes,
        confidenceThreshold: 0.55,
        iouThreshold: 0.45,
      );
      final parsed = YOLODetectionResults.fromMap(result);
      final detections =
          parsed.detections
              .where((detection) => detection.confidence >= 0.55)
              .toList()
            ..sort((a, b) => b.confidence.compareTo(a.confidence));

      if (!mounted) return;
      setState(() {
        _detections = detections.take(8).toList();
        _detecting = false;
      });
    } catch (error) {
      if (!mounted) return;
      setState(() {
        _detecting = false;
        _message = 'Deteksi gambar gagal: $error';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final canPick = !_loadingModel && !_detecting;

    return Scaffold(
      appBar: AppBar(title: Text('${_detections.length} objects')),
      body: Column(
        children: [
          Expanded(
            child: Center(
              child: _imageBytes == null || _decodedImage == null
                  ? const Padding(
                      padding: EdgeInsets.all(24),
                      child: Text(
                        'Pilih gambar dari galeri untuk deteksi offline.\n\nImage akan diproses dengan proper EXIF orientation handling untuk hasil yang akurat.',
                        textAlign: TextAlign.center,
                      ),
                    )
                  : InteractiveViewer(
                      minScale: 0.5,
                      maxScale: 4,
                      child: _DetectedImage(
                        imageBytes: _imageBytes!,
                        imageSize: Size(
                          _decodedImage!.width.toDouble(),
                          _decodedImage!.height.toDouble(),
                        ),
                        detections: _detections,
                      ),
                    ),
            ),
          ),
          SafeArea(
            top: false,
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  FilledButton.icon(
                    onPressed: canPick ? _pickFromGallery : null,
                    icon: const Icon(Icons.photo_library),
                    label: Text(
                      _loadingModel
                          ? 'Loading model...'
                          : _detecting
                          ? 'Detecting...'
                          : 'Pilih Gambar',
                    ),
                  ),
                  if (_message != null) ...[
                    const SizedBox(height: 8),
                    Text(_message!, textAlign: TextAlign.center),
                  ],
                  if (_detections.isNotEmpty) ...[
                    const SizedBox(height: 8),
                    SizedBox(
                      height: 110,
                      child: _DetectionList(detections: _detections),
                    ),
                  ],
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _CapturedResultSheet extends StatelessWidget {
  const _CapturedResultSheet({
    required this.imageBytes,
    required this.detections,
  });

  final Uint8List imageBytes;
  final List<YOLOResult> detections;

  @override
  Widget build(BuildContext context) {
    return SafeArea(
      child: Padding(
        padding: const EdgeInsets.fromLTRB(16, 0, 16, 16),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            ClipRRect(
              borderRadius: BorderRadius.circular(8),
              child: Image.memory(imageBytes, height: 260, fit: BoxFit.contain),
            ),
            const SizedBox(height: 12),
            Text(
              '${detections.length} objects detected',
              style: Theme.of(context).textTheme.titleMedium,
            ),
            if (detections.isNotEmpty) ...[
              const SizedBox(height: 8),
              SizedBox(
                height: 130,
                child: _DetectionList(detections: detections),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _DetectedImage extends StatelessWidget {
  const _DetectedImage({
    required this.imageBytes,
    required this.imageSize,
    required this.detections,
  });

  final Uint8List imageBytes;
  final Size imageSize;
  final List<YOLOResult> detections;

  @override
  Widget build(BuildContext context) {
    return AspectRatio(
      aspectRatio: imageSize.width / imageSize.height,
      child: Stack(
        fit: StackFit.expand,
        children: [
          Image.memory(imageBytes, fit: BoxFit.contain),
          CustomPaint(
            painter: _DetectionPainter(
              detections: detections,
              imageSize: imageSize,
            ),
          ),
        ],
      ),
    );
  }
}

class _DetectionPainter extends CustomPainter {
  _DetectionPainter({required this.detections, required this.imageSize});

  final List<YOLOResult> detections;
  final Size imageSize;

  static const _colors = [
    Color(0xFF26E6C8),
    Color(0xFFFF6B8A),
    Color(0xFFFFC857),
    Color(0xFF7D8CFF),
    Color(0xFFB86BFF),
  ];

  @override
  void paint(Canvas canvas, Size size) {
    final imageRect = _containRect(imageSize, size);

    for (var index = 0; index < detections.length; index++) {
      final detection = detections[index];
      final color = _colors[index % _colors.length];
      final box = detection.normalizedBox == Rect.zero
          ? _absoluteBox(detection.boundingBox, imageRect)
          : _normalizedBox(detection.normalizedBox, imageRect);

      canvas.drawRect(
        box,
        Paint()
          ..color = color
          ..style = PaintingStyle.stroke
          ..strokeWidth = 3,
      );
      _drawLabel(
        canvas,
        box,
        '${detection.className} ${(detection.confidence * 100).toStringAsFixed(0)}%',
        color,
      );
    }
  }

  Rect _containRect(Size input, Size output) {
    final scale = math.min(
      output.width / input.width,
      output.height / input.height,
    );
    final width = input.width * scale;
    final height = input.height * scale;
    return Rect.fromLTWH(
      (output.width - width) / 2,
      (output.height - height) / 2,
      width,
      height,
    );
  }

  Rect _normalizedBox(Rect box, Rect imageRect) {
    return Rect.fromLTRB(
      imageRect.left + box.left.clamp(0.0, 1.0) * imageRect.width,
      imageRect.top + box.top.clamp(0.0, 1.0) * imageRect.height,
      imageRect.left + box.right.clamp(0.0, 1.0) * imageRect.width,
      imageRect.top + box.bottom.clamp(0.0, 1.0) * imageRect.height,
    );
  }

  Rect _absoluteBox(Rect box, Rect imageRect) {
    return Rect.fromLTRB(
      imageRect.left + (box.left / imageSize.width) * imageRect.width,
      imageRect.top + (box.top / imageSize.height) * imageRect.height,
      imageRect.left + (box.right / imageSize.width) * imageRect.width,
      imageRect.top + (box.bottom / imageSize.height) * imageRect.height,
    );
  }

  void _drawLabel(Canvas canvas, Rect box, String label, Color color) {
    final textPainter = TextPainter(
      text: TextSpan(
        text: label,
        style: const TextStyle(
          color: Colors.white,
          fontSize: 13,
          fontWeight: FontWeight.w700,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout(maxWidth: 180);

    final labelRect = Rect.fromLTWH(
      box.left,
      math.max(0, box.top - textPainter.height - 6),
      textPainter.width + 10,
      textPainter.height + 6,
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(labelRect, const Radius.circular(4)),
      Paint()..color = color.withValues(alpha: 0.9),
    );
    textPainter.paint(canvas, labelRect.topLeft + const Offset(5, 3));
  }

  @override
  bool shouldRepaint(covariant _DetectionPainter oldDelegate) {
    return oldDelegate.detections != detections ||
        oldDelegate.imageSize != imageSize;
  }
}

class _DetectionList extends StatelessWidget {
  const _DetectionList({required this.detections});

  final List<YOLOResult> detections;

  @override
  Widget build(BuildContext context) {
    return ListView.separated(
      itemCount: detections.length,
      separatorBuilder: (_, _) => const Divider(height: 1),
      itemBuilder: (context, index) {
        final detection = detections[index];
        return ListTile(
          dense: true,
          contentPadding: EdgeInsets.zero,
          leading: CircleAvatar(child: Text('${index + 1}')),
          title: Text(detection.className),
          trailing: Text('${(detection.confidence * 100).toStringAsFixed(1)}%'),
        );
      },
    );
  }
}
