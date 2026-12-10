# FALSE POSITIVE — Release R8 / ProGuard Rules
# Keeps launcher Activity, WebViewAssetLoader, and any JS bridge intact while
# stripping unused AndroidX / Kotlin stdlib bytecode (classes.dex 4.29 MB -> < 400 KB).

-keep class com.falsepositive.shooter.MainActivity { *; }
-keep class com.falsepositive.shooter.MainActivity$* { *; }

-keepclassmembers class * {
    @android.webkit.JavascriptInterface <methods>;
}

-keep class androidx.webkit.** { *; }
-dontwarn androidx.webkit.**
-dontwarn org.chromium.support_lib_boundary.**
