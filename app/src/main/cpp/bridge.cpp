#include <jni.h>
#include <string>
#include <vector>
#include <algorithm>
#include "whisper.h"

extern "C" JNIEXPORT jbyteArray JNICALL
Java_org_penux_callnotes_MainActivity_transcribeNative(JNIEnv *env, jclass,
    jstring model, jfloatArray samples, jstring language, jint threads) {
    const char *path = env->GetStringUTFChars(model, nullptr);
    if (!path) return nullptr;
    auto cp = whisper_context_default_params();
    cp.use_gpu = false;
    whisper_context *ctx = whisper_init_from_file_with_params(path, cp);
    env->ReleaseStringUTFChars(model, path);
    if (!ctx) return nullptr;
    const char *lang = env->GetStringUTFChars(language, nullptr);
    if (!lang) { whisper_free(ctx); return nullptr; }
    auto p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    p.n_threads = std::max(1, std::min((int)threads, 6));
    p.language = lang;
    p.translate = false;
    p.print_progress = false;
    p.print_realtime = false;
    p.print_timestamps = false;
    p.print_special = false;
    p.no_context = true;
    jsize n = env->GetArrayLength(samples);
    std::vector<float> audio(n);
    env->GetFloatArrayRegion(samples, 0, n, audio.data());
    int result = whisper_full(ctx, p, audio.data(), n);
    std::string text;
    if (result == 0) {
        int count = whisper_full_n_segments(ctx);
        for (int i = 0; i < count; ++i) {
            const char *s = whisper_full_get_segment_text(ctx, i);
            if (s) { text += s; text += "\n"; }
        }
    }
    env->ReleaseStringUTFChars(language, lang);
    whisper_free(ctx);
    if (result != 0) return nullptr;
    jbyteArray out = env->NewByteArray((jsize)text.size());
    if (out && !text.empty()) env->SetByteArrayRegion(out, 0, (jsize)text.size(), reinterpret_cast<const jbyte*>(text.data()));
    return out;
}
