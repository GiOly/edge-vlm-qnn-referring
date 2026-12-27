// Copyright (c) Edge-VLM Project Contributors 2026. All rights reserved.
// edge_vlm_jni.cpp - Optional thin Android JNI bridge over libEdgeVLM.so (calls ONLY EdgeVlmInterface.h).
//
// Java class binding: com.edgevlm.EdgeVlmNative
//   public static native String nativeGetVersion();
//   public static native long   nativeCreate(String runtimeDir, String binsSubdir, String assetsSubdir,
//                                            String tokenizerPath, int lmHeadMode, int embedMode,
//                                            int outputFormat, boolean enableCoordFsm,
//                                            boolean enableSharedBuffer, boolean enablePromptCache,
//                                            int numThreads);
//   public static native int    nativeProcessRgb(long handle, byte[] rgbData, int width, int height,
//                                                int strideWidth, int rotation, String query,
//                                                int outputFormat, int maxNewTokens, float[] outResult);
//   public static native int    nativeProcessNv21(long handle, byte[] nv21Data, int width, int height,
//                                                 int strideWidth, int strideHeight, int rotation,
//                                                 String query, int outputFormat, int maxNewTokens,
//                                                 float[] outResult);
//   public static native int    nativeReset(long handle);
//   public static native void   nativeDestroy(long handle);
//
// outResult float[>=7] (optional extended metrics if length >= 14):
//   [0]=left, [1]=top, [2]=right, [3]=bottom, [4]=conf, [5]=valid, [6]=strictValid,
//   [7]=preprocessMs, [8]=tokenizeMs, [9]=vitMs, [10]=prefillMs, [11]=decodeTps,
//   [12]=e2eMs, [13]=promptCacheHitTokens.

#include <jni.h>

#include <cstdint>
#include <cstring>
#include <string>

#include "include/EdgeVlmInterface.h"

namespace {

struct JniUtfGuard {
  JNIEnv* env = nullptr;
  jstring jstr = nullptr;
  const char* chars = nullptr;

  JniUtfGuard(JNIEnv* e, jstring s) : env(e), jstr(s) {
    if (env && jstr) {
      chars = env->GetStringUTFChars(jstr, nullptr);
    }
  }
  ~JniUtfGuard() {
    if (env && jstr && chars) {
      env->ReleaseStringUTFChars(jstr, chars);
    }
  }
  const char* c_str() const { return chars; }
};

int run_process_common(JNIEnv* env, jlong handle_val, jbyteArray img_bytes, int img_format,
                       jint width, jint height, jint stride_width, jint stride_height,
                       jint rotation, jstring query_str, jint output_format, jint max_new_tokens,
                       jfloatArray out_result) {
  if (!env || handle_val == 0) return VLM_ERR_NULL_HANDLE;
  if (!img_bytes || !query_str || width <= 0 || height <= 0 || stride_width < 0 || stride_height < 0) {
    return VLM_ERR_INVALID_PARAM;
  }

  JniUtfGuard q_guard(env, query_str);
  if (!q_guard.c_str()) return VLM_ERR_INVALID_PARAM;

  const jsize byte_len = env->GetArrayLength(img_bytes);
  if (byte_len <= 0) return VLM_ERR_INVALID_PARAM;

  jbyte* ptr = env->GetByteArrayElements(img_bytes, nullptr);
  if (!ptr) return VLM_ERR_OUT_OF_MEMORY;

  VlmImageParams img{};
  img.data = ptr;
  img.dataSize = static_cast<size_t>(byte_len);
  img.imgWidth = static_cast<uint32_t>(width);
  img.imgHeight = static_cast<uint32_t>(height);
  img.strideWidth = static_cast<uint32_t>(stride_width);
  img.strideHeight = static_cast<uint32_t>(stride_height);
  img.channel = (img_format == VLM_IMG_FORMAT_RGB || img_format == VLM_IMG_FORMAT_BGR) ? 3u : 1u;
  img.imgFormat = img_format;

  VlmObjectInfo obj{};
  VlmMetrics metrics{};
  VlmProcessParams pp{};
  pp.img = &img;
  pp.queryText = q_guard.c_str();
  pp.rotation = static_cast<int32_t>(rotation);
  pp.outputFormat = static_cast<int32_t>(output_format);
  pp.maxNewTokens = static_cast<int32_t>(max_new_tokens);
  pp.objOut = &obj;
  pp.metricsOut = &metrics;

  const int rc = VlmAlgoProcess(reinterpret_cast<void*>(static_cast<intptr_t>(handle_val)), &pp, sizeof(pp));
  env->ReleaseByteArrayElements(img_bytes, ptr, JNI_ABORT);

  if (rc == VLM_OK && out_result != nullptr) {
    const jsize out_len = env->GetArrayLength(out_result);
    if (out_len >= 7) {
      jfloat vals[14] = {
          static_cast<jfloat>(obj.objRect.left),
          static_cast<jfloat>(obj.objRect.top),
          static_cast<jfloat>(obj.objRect.right),
          static_cast<jfloat>(obj.objRect.bottom),
          static_cast<jfloat>(obj.conf),
          static_cast<jfloat>(obj.valid),
          static_cast<jfloat>(obj.strictValid),
          static_cast<jfloat>(metrics.preprocessMs),
          static_cast<jfloat>(metrics.tokenizeMs),
          static_cast<jfloat>(metrics.vitMs),
          static_cast<jfloat>(metrics.prefillMs),
          static_cast<jfloat>(metrics.decodeTps),
          static_cast<jfloat>(metrics.e2eMs),
          static_cast<jfloat>(metrics.promptCacheHitTokens),
      };
      const jsize copy_n = (out_len >= 14) ? 14 : 7;
      env->SetFloatArrayRegion(out_result, 0, copy_n, vals);
    }
  }
  return rc;
}

}  // namespace

extern "C" {

JNIEXPORT jstring JNICALL Java_com_edgevlm_EdgeVlmNative_nativeGetVersion(JNIEnv* env, jclass /*clazz*/) {
  if (!env) return nullptr;
  return env->NewStringUTF(VlmGetVersion());
}

JNIEXPORT jlong JNICALL Java_com_edgevlm_EdgeVlmNative_nativeCreate(
    JNIEnv* env, jclass /*clazz*/,
    jstring runtime_dir, jstring bins_subdir, jstring assets_subdir, jstring tokenizer_path,
    jint lm_head_mode, jint embed_mode, jint output_format,
    jboolean enable_coord_fsm, jboolean enable_shared_buffer, jboolean enable_prompt_cache,
    jint num_threads) {
  if (!env || !runtime_dir) return 0;
  JniUtfGuard rt_g(env, runtime_dir);
  JniUtfGuard bins_g(env, bins_subdir);
  JniUtfGuard assets_g(env, assets_subdir);
  JniUtfGuard tok_g(env, tokenizer_path);

  VlmInitParams p{};
  p.runtimeDir = rt_g.c_str();
  p.binsSubdir = bins_g.c_str();
  p.assetsSubdir = assets_g.c_str();
  p.tokenizerPath = tok_g.c_str();
  p.lmHeadMode = static_cast<int32_t>(lm_head_mode);
  p.embedMode = static_cast<int32_t>(embed_mode);
  p.outputFormat = static_cast<int32_t>(output_format);
  p.enableCoordFsm = enable_coord_fsm ? 1 : 0;
  p.disableSharedBuffer = enable_shared_buffer ? 0 : 1;
  p.disablePromptCache = enable_prompt_cache ? 0 : 1;
  p.numThreads = static_cast<int32_t>(num_threads);

  void* handle = nullptr;
  if (VlmAlgoInit(&handle, &p, sizeof(p)) != VLM_OK || !handle) {
    return 0;
  }
  return static_cast<jlong>(reinterpret_cast<intptr_t>(handle));
}

JNIEXPORT jint JNICALL Java_com_edgevlm_EdgeVlmNative_nativeProcessRgb(
    JNIEnv* env, jclass /*clazz*/, jlong handle,
    jbyteArray rgb_data, jint width, jint height, jint stride_width, jint rotation,
    jstring query, jint output_format, jint max_new_tokens, jfloatArray out_result) {
  return run_process_common(env, handle, rgb_data, VLM_IMG_FORMAT_RGB,
                            width, height, stride_width, 0, rotation,
                            query, output_format, max_new_tokens, out_result);
}

JNIEXPORT jint JNICALL Java_com_edgevlm_EdgeVlmNative_nativeProcessNv21(
    JNIEnv* env, jclass /*clazz*/, jlong handle,
    jbyteArray nv21_data, jint width, jint height, jint stride_width, jint stride_height,
    jint rotation, jstring query, jint output_format, jint max_new_tokens, jfloatArray out_result) {
  return run_process_common(env, handle, nv21_data, VLM_IMG_FORMAT_NV21,
                            width, height, stride_width, stride_height, rotation,
                            query, output_format, max_new_tokens, out_result);
}

JNIEXPORT jint JNICALL Java_com_edgevlm_EdgeVlmNative_nativeReset(
    JNIEnv* /*env*/, jclass /*clazz*/, jlong handle) {
  if (handle == 0) return VLM_ERR_NULL_HANDLE;
  return VlmAlgoReset(reinterpret_cast<void*>(static_cast<intptr_t>(handle)));
}

JNIEXPORT void JNICALL Java_com_edgevlm_EdgeVlmNative_nativeDestroy(
    JNIEnv* /*env*/, jclass /*clazz*/, jlong handle) {
  if (handle == 0) return;
  void* ptr = reinterpret_cast<void*>(static_cast<intptr_t>(handle));
  VlmAlgoDeinit(&ptr);
}

}  // extern "C"
