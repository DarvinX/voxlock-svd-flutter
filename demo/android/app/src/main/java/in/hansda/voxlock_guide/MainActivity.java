package in.hansda.voxlock_guide;

import android.app.Activity;
import android.content.Intent;
import android.media.AudioAttributes;
import android.media.MediaPlayer;
import android.net.Uri;
import android.util.Log;
import io.flutter.embedding.android.FlutterActivity;
import io.flutter.embedding.engine.FlutterEngine;
import io.flutter.plugin.common.MethodCall;
import io.flutter.plugin.common.MethodChannel;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class MainActivity extends FlutterActivity {
    private static final int PICK = 41;
    private static final int SAVE = 42;
    private final ExecutorService io = Executors.newSingleThreadExecutor();
    private MethodChannel.Result pending;
    private File saveSource;
    private MediaPlayer player;

    @Override public void configureFlutterEngine(FlutterEngine engine) {
        super.configureFlutterEngine(engine);
        new MethodChannel(engine.getDartExecutor().getBinaryMessenger(), "voxlock_guide/files")
            .setMethodCallHandler(this::handle);
    }

    private File workspace() throws Exception {
        long install = getPackageManager().getPackageInfo(getPackageName(), 0).lastUpdateTime;
        File folder = new File(getCacheDir(), "voxlock-" + install);
        if (!folder.isDirectory() && !folder.mkdirs()) {
            throw new IOException("Unable to create audio workspace.");
        }
        return folder;
    }

    private File workspaceFile(String path) throws Exception {
        File file = new File(path).getCanonicalFile();
        if (!workspace().getCanonicalFile().equals(file.getParentFile()) || !file.isFile()) {
            throw new IOException("Audio file is unavailable.");
        }
        return file;
    }

    private void handle(MethodCall call, MethodChannel.Result result) {
        try {
            switch (call.method) {
                case "workspace":
                    result.success(workspace().getAbsolutePath());
                    break;
                case "pickWav":
                    select(new Intent(Intent.ACTION_OPEN_DOCUMENT)
                        .addCategory(Intent.CATEGORY_OPENABLE).setType("audio/*"), PICK, result);
                    break;
                case "saveWav":
                    File source = workspaceFile((String) call.arguments);
                    if (select(new Intent(Intent.ACTION_CREATE_DOCUMENT)
                        .addCategory(Intent.CATEGORY_OPENABLE).setType("audio/wav")
                        .putExtra(Intent.EXTRA_TITLE, "voxlock-isolated.wav"), SAVE, result)) {
                        saveSource = source;
                    }
                    break;
                case "play":
                    play(workspaceFile((String) call.arguments));
                    result.success(null);
                    break;
                case "stop":
                    stop();
                    result.success(null);
                    break;
                default:
                    result.notImplemented();
            }
        } catch (Exception error) {
            result.error("audio", error.getMessage(), null);
        }
    }

    private boolean select(Intent intent, int action, MethodChannel.Result result) {
        if (pending != null) {
            result.error("busy", "Finish the current file picker first.", null);
            return false;
        }
        startActivityForResult(intent, action);
        pending = result;
        return true;
    }

    private void play(File file) throws IOException {
        stop();
        MediaPlayer session = new MediaPlayer();
        player = session;
        try {
            session.setAudioAttributes(new AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_MEDIA)
                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build());
            session.setDataSource(file.getAbsolutePath());
            session.setOnPreparedListener(ready -> {
                if (player == ready) {
                    ready.start();
                    Log.i("VoxLockDemo", "WAV playback started");
                }
            });
            session.setOnErrorListener((failed, what, extra) -> {
                if (player == failed) stop();
                Log.e("VoxLockDemo", "WAV playback failed: " + what + "/" + extra);
                return true;
            });
            session.prepareAsync();
        } catch (IOException | RuntimeException error) {
            stop();
            throw error;
        }
    }

    private void stop() {
        if (player != null) {
            player.release();
            player = null;
        }
    }

    @Override protected void onActivityResult(int request, int code, Intent data) {
        super.onActivityResult(request, code, data);
        if (request != PICK && request != SAVE) return;
        MethodChannel.Result result = pending;
        File source = saveSource;
        pending = null;
        saveSource = null;
        if (result == null) return;
        Uri uri = data == null ? null : data.getData();
        if (code != Activity.RESULT_OK || uri == null) {
            result.success(null);
            return;
        }
        io.execute(() -> {
            try {
                Object value;
                if (request == PICK) {
                    File local = File.createTempFile("input-", ".wav", workspace());
                    try (InputStream input = getContentResolver().openInputStream(uri);
                         OutputStream output = new FileOutputStream(local)) {
                        if (input == null) throw new IOException("Unable to read the selected WAV.");
                        copy(input, output);
                    }
                    value = local.getAbsolutePath();
                } else {
                    if (source == null) throw new IOException("The extracted WAV is unavailable.");
                    try (InputStream input = new FileInputStream(source);
                         OutputStream output = getContentResolver().openOutputStream(uri, "wt")) {
                        if (output == null) throw new IOException("Unable to write the selected document.");
                        copy(input, output);
                    }
                    value = true;
                }
                runOnUiThread(() -> result.success(value));
            } catch (Exception error) {
                runOnUiThread(() -> result.error("audio", error.getMessage(), null));
            }
        });
    }

    private static void copy(InputStream input, OutputStream output) throws IOException {
        byte[] buffer = new byte[65536];
        for (int read; (read = input.read(buffer)) != -1;) {
            output.write(buffer, 0, read);
        }
    }

    @Override protected void onDestroy() {
        stop();
        io.shutdown();
        super.onDestroy();
    }
}
