package com.falsepositive.shooter;

import android.annotation.SuppressLint;
import android.app.Activity;
import android.content.Intent;
import android.content.res.AssetManager;
import android.graphics.Color;
import android.media.AudioManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.SystemClock;
import android.util.Log;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowManager;
import android.webkit.ConsoleMessage;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.core.view.WindowInsetsControllerCompat;
import androidx.webkit.WebViewAssetLoader;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

public class MainActivity extends Activity {

    private static final String TAG = "FalsePositiveAPK";
    private static final String APP_HOST = "appassets.androidplatform.net";
    private static final String ENTRY_URL = "https://" + APP_HOST + "/index.html";
    private static final long BACK_EXIT_WINDOW_MS = 2200L;

    private WebView webView;
    private WebViewAssetLoader assetLoader;
    private long lastBackPromptMs = 0L;

    @SuppressLint("SetJavaScriptEnabled")
    @Override
    protected void onCreate(@Nullable Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        // Route hardware volume keys directly to game audio stream
        setVolumeControlStream(AudioManager.STREAM_MUSIC);

        configureImmersiveWindow();

        // Serve bundled dist/ offline from assets/www over a secure HTTPS origin
        // with strict MIME types required by ES Modules, WebAssembly.instantiateStreaming,
        // GLTFLoader, KTX2/Basis, and Web Audio API.
        assetLoader = new WebViewAssetLoader.Builder()
                .setDomain(APP_HOST)
                .addPathHandler("/", new LocalWwwPathHandler(getAssets()))
                .build();

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.parseColor("#0B0E11"));
        root.setLayoutParams(new ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
        ));

        webView = new WebView(this);
        webView.setLayoutParams(new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
        ));
        webView.setBackgroundColor(Color.parseColor("#0B0E11"));
        webView.setOverScrollMode(View.OVER_SCROLL_NEVER);
        webView.setVerticalScrollBarEnabled(false);
        webView.setHorizontalScrollBarEnabled(false);
        webView.setLongClickable(false);
        webView.setOnLongClickListener(v -> true);
        webView.setHapticFeedbackEnabled(false);
        webView.setFocusable(true);
        webView.setFocusableInTouchMode(true);
        // NOTE: Do NOT call setLayerType(LAYER_TYPE_HARDWARE) — android:hardwareAccelerated="true"
        // already renders Chromium WebView on GPU; forcing an extra HWUI hardware layer causes a
        // redundant full-screen FBO copy on every 60fps WebGL frame (major Adreno/Mali bottleneck).
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            // Keep Android System WebView renderer process at top foreground priority
            // so the OS never deprioritizes or throttles game JS/WebGL onto efficiency cores!
            webView.setRendererPriorityPolicy(WebView.RENDERER_PRIORITY_IMPORTANT, false);
        }

        WebSettings settings = webView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setDatabaseEnabled(true);
        settings.setMediaPlaybackRequiresUserGesture(false);
        settings.setUseWideViewPort(true);
        settings.setLoadWithOverviewMode(true);
        settings.setSupportZoom(false);
        settings.setBuiltInZoomControls(false);
        settings.setDisplayZoomControls(false);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        settings.setCacheMode(WebSettings.LOAD_DEFAULT);

        webView.setWebViewClient(new WebViewClient() {
            @Nullable
            @Override
            public WebResourceResponse shouldInterceptRequest(
                    @NonNull WebView view,
                    @NonNull WebResourceRequest request
            ) {
                Uri uri = request.getUrl();
                if (uri != null && APP_HOST.equalsIgnoreCase(uri.getHost())) {
                    return assetLoader.shouldInterceptRequest(uri);
                }
                return null;
            }

            @Override
            public boolean shouldOverrideUrlLoading(
                    @NonNull WebView view,
                    @NonNull WebResourceRequest request
            ) {
                Uri uri = request.getUrl();
                if (uri == null) return false;
                if (APP_HOST.equalsIgnoreCase(uri.getHost())) {
                    return false;
                }
                try {
                    Intent intent = new Intent(Intent.ACTION_VIEW, uri);
                    startActivity(intent);
                } catch (Exception e) {
                    Log.w(TAG, "Unable to open external URI: " + uri, e);
                }
                return true;
            }
        });

        webView.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onConsoleMessage(ConsoleMessage consoleMessage) {
                if (consoleMessage != null) {
                    ConsoleMessage.MessageLevel level = consoleMessage.messageLevel();
                    if (level == ConsoleMessage.MessageLevel.ERROR) {
                        Log.e(TAG, "[Web] " + consoleMessage.message()
                                + " (" + consoleMessage.sourceId() + ":" + consoleMessage.lineNumber() + ")");
                    } else if (level == ConsoleMessage.MessageLevel.WARNING) {
                        Log.w(TAG, "[Web] " + consoleMessage.message());
                    }
                }
                return false;
            }
        });

        root.addView(webView);
        setContentView(root);
        webView.requestFocus();
        applyImmersiveBars();

        if (savedInstanceState != null) {
            webView.restoreState(savedInstanceState);
        } else {
            webView.loadUrl(ENTRY_URL);
        }
    }

    private void configureImmersiveWindow() {
        Window window = getWindow();
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            WindowManager.LayoutParams lp = window.getAttributes();
            lp.layoutInDisplayCutoutMode =
                    WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
            window.setAttributes(lp);
        }
        WindowCompat.setDecorFitsSystemWindows(window, false);
    }

    private void applyImmersiveBars() {
        Window window = getWindow();
        View decor = window.getDecorView();
        WindowInsetsControllerCompat controller =
                WindowCompat.getInsetsController(window, decor);
        if (controller != null) {
            controller.setSystemBarsBehavior(
                    WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            );
            controller.hide(WindowInsetsCompat.Type.systemBars());
        }
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) {
            applyImmersiveBars();
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        applyImmersiveBars();
        if (webView != null) {
            webView.onResume();
            webView.requestFocus();
            webView.evaluateJavascript(
                    "(() => {" +
                    "  try {" +
                    "    const st = window.__FP_DEBUG__?.getStats?.()?.appState;" +
                    "    if (st === 'playing') window.__FALSE_POSITIVE__?.audio?.setPaused?.(false);" +
                    "  } catch (_) {}" +
                    "})();",
                    null
            );
        }
    }

    @Override
    protected void onPause() {
        if (webView != null) {
            webView.evaluateJavascript(
                    "(() => { try { window.__FALSE_POSITIVE__?.audio?.setPaused?.(true); } catch (_) {} })();",
                    null
            );
            webView.onPause();
        }
        super.onPause();
    }

    @Override
    protected void onSaveInstanceState(@NonNull Bundle outState) {
        super.onSaveInstanceState(outState);
        if (webView != null) {
            webView.saveState(outState);
        }
    }

    @Override
    protected void onDestroy() {
        if (webView != null) {
            ViewGroup parent = (ViewGroup) webView.getParent();
            if (parent != null) {
                parent.removeView(webView);
            }
            webView.stopLoading();
            webView.destroy();
            webView = null;
        }
        super.onDestroy();
    }

    @SuppressWarnings("deprecation")
    @Override
    public void onBackPressed() {
        if (webView == null) {
            super.onBackPressed();
            return;
        }
        // Smart game-aware Back navigation: skip cutscene -> close HUD editor ->
        // toggle Pause modal during combat -> double-tap to exit on Start/Deploy menus.
        webView.evaluateJavascript(
                "(() => {" +
                "  try {" +
                "    const fp = window.__FALSE_POSITIVE__;" +
                "    const dbg = window.__FP_DEBUG__;" +
                "    if (fp?.cinematics?.isActive?.()) { dbg?.skipCinematic?.(); return 'handled'; }" +
                "    if (document.body.classList.contains('hud-editing')) { dbg?.openHudEditor?.(false); return 'handled'; }" +
                "    const pauseModal = document.getElementById('pause-modal');" +
                "    if (pauseModal && pauseModal.classList.contains('visible')) { dbg?.togglePause?.(false); return 'handled'; }" +
                "    const st = dbg?.getStats?.()?.appState;" +
                "    if (st === 'playing') { dbg?.togglePause?.(true); return 'handled'; }" +
                "  } catch (_) {}" +
                "  return 'exit_prompt';" +
                "})();",
                value -> {
                    if (value != null && value.contains("handled")) {
                        return;
                    }
                    long now = SystemClock.uptimeMillis();
                    if (now - lastBackPromptMs <= BACK_EXIT_WINDOW_MS) {
                        finish();
                    } else {
                        lastBackPromptMs = now;
                        Toast.makeText(
                                MainActivity.this,
                                "Press Back again to exit FALSE POSITIVE",
                                Toast.LENGTH_SHORT
                        ).show();
                    }
                }
        );
    }

    private static final class LocalWwwPathHandler implements WebViewAssetLoader.PathHandler {
        private final AssetManager assets;

        LocalWwwPathHandler(AssetManager assets) {
            this.assets = assets;
        }

        @Nullable
        @Override
        public WebResourceResponse handle(@NonNull String path) {
            String clean = path;
            while (clean.startsWith("/")) {
                clean = clean.substring(1);
            }
            if (clean.isEmpty()) {
                clean = "index.html";
            }
            if (clean.contains("..")) {
                return buildError(403, "Forbidden");
            }

            String assetPath = "www/" + clean;
            try {
                InputStream stream = assets.open(assetPath);
                String mime = resolveMimeType(clean);
                String encoding = isTextMime(mime) ? "UTF-8" : null;
                Map<String, String> headers = new HashMap<>();
                headers.put("Access-Control-Allow-Origin", "*");
                if (clean.startsWith("assets/") || clean.startsWith("decoders/")) {
                    headers.put("Cache-Control", "public, max-age=31536000, immutable");
                } else {
                    headers.put("Cache-Control", "no-cache");
                }
                headers.put("X-Content-Type-Options", "nosniff");
                return new WebResourceResponse(mime, encoding, 200, "OK", headers, stream);
            } catch (IOException e) {
                Log.w(TAG, "Asset not found: " + assetPath);
                return buildError(404, "Not Found");
            }
        }

        private static WebResourceResponse buildError(int code, String reason) {
            Map<String, String> headers = new HashMap<>();
            headers.put("Access-Control-Allow-Origin", "*");
            return new WebResourceResponse(
                    "text/plain",
                    "UTF-8",
                    code,
                    reason,
                    headers,
                    new ByteArrayInputStream(reason.getBytes(StandardCharsets.UTF_8))
            );
        }

        private static String resolveMimeType(String filename) {
            String lower = filename.toLowerCase(Locale.US);
            if (lower.endsWith(".html") || lower.endsWith(".htm")) return "text/html";
            if (lower.endsWith(".js") || lower.endsWith(".mjs")) return "application/javascript";
            if (lower.endsWith(".css")) return "text/css";
            if (lower.endsWith(".json")) return "application/json";
            if (lower.endsWith(".wasm")) return "application/wasm";
            if (lower.endsWith(".glb")) return "model/gltf-binary";
            if (lower.endsWith(".gltf")) return "model/gltf+json";
            if (lower.endsWith(".ktx2")) return "image/ktx2";
            if (lower.endsWith(".hdr")) return "application/octet-stream";
            if (lower.endsWith(".mp3")) return "audio/mpeg";
            if (lower.endsWith(".ogg")) return "audio/ogg";
            if (lower.endsWith(".wav")) return "audio/wav";
            if (lower.endsWith(".jpg") || lower.endsWith(".jpeg")) return "image/jpeg";
            if (lower.endsWith(".png")) return "image/png";
            if (lower.endsWith(".webp")) return "image/webp";
            if (lower.endsWith(".svg")) return "image/svg+xml";
            if (lower.endsWith(".woff2")) return "font/woff2";
            if (lower.endsWith(".woff")) return "font/woff";
            return "application/octet-stream";
        }

        private static boolean isTextMime(String mime) {
            return mime.startsWith("text/")
                    || "application/javascript".equals(mime)
                    || "application/json".equals(mime)
                    || "image/svg+xml".equals(mime);
        }
    }
}
