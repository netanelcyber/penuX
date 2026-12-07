# PenuX Call Notes — Android
Dedicated Android-only branch, not intended for merge into the PenuX research branch.

## Samsung Galaxy A24
This arm64 Android 8+ prototype transcribes call recordings locally with multilingual Whisper base-q5_1, explicitly supporting Hebrew (he), English (en), and automatic language selection. The model is bundled; no internet permission, no API key, no cloud uploads. There is no direct access to cellular call audio, background capture, accessibility service or automatic recording. If Samsung Phone supports call recording on the device's firmware/region, obtain participant consent, record using the system dialer, then share the recording to this app or import it through the file picker. Call recording availability is not guaranteed.

Input formats depend on Android's MediaExtractor/MediaCodec. Limit: 15 minutes per input; split longer recordings manually. Export editable UTF-8 TXT. No speaker diarization, translation or AI summary in this first prototype. Verify Hebrew and medical terminology against the original audio. Do not process patient data without appropriate authorization.

## Build
GitHub Actions downloads pinned multilingual model bytes and verifies SHA-256; builds an arm64 debug APK with Java 17, Gradle 8.9, AGP 8.7.3, NDK 27.2 and SDK 35. Download the PenuX-CallNotes-APK artifact after a successful workflow run. Debug signed, not a Play Store release. Test on the target device before relying on it. Whisper.cpp and model weights are MIT licensed. Upstream: https://github.com/ggml-org/whisper.cpp and https://huggingface.co/ggerganov/whisper.cpp.
