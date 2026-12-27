cmake_minimum_required(VERSION 3.18)
project(edgevlm_qnn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(EDGEVLM_BUILD_SDK "Build Python-free libEdgeVLM.so shared library and test_edge_vlm_sdk" ON)
option(EDGEVLM_BUILD_JNI "Build optional thin Android JNI bridge libEdgeVLM_jni.so" OFF)

if(NOT DEFINED QAIRT_ROOT)
  if(DEFINED ENV{QAIRT_ROOT})
    set(QAIRT_ROOT "$ENV{QAIRT_ROOT}")
  elseif(EXISTS "/path/to/qairt/2.48.1/include/QNN")
    set(QAIRT_ROOT "/path/to/qairt/2.48.1")
  else()
    message(FATAL_ERROR "Please set QAIRT_ROOT (env or -DQAIRT_ROOT=...) pointing to Qualcomm QAIRT SDK root.")
  endif()
endif()

if(ANDROID OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(EDGEVLM_ARCH_FLAGS -O3 -march=armv8.2-a+dotprod+fp16)
else()
  set(EDGEVLM_ARCH_FLAGS -O3)
endif()

if(NOT ANDROID)
  find_package(Threads REQUIRED)
endif()

# ---------------- 1. Legacy/Benchmark Standalone CLI Binary (100% backward-compatible) ----------------
add_executable(edgevlm_qnn edgevlm_qnn.cpp)
target_include_directories(edgevlm_qnn PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${QAIRT_ROOT}/include/QNN")
target_compile_options(edgevlm_qnn PRIVATE ${EDGEVLM_ARCH_FLAGS})

if(ANDROID)
  # Android bionic bundles pthreads in libc; linking -lpthread fails under NDK ld.lld.
  target_compile_options(edgevlm_qnn PRIVATE -pthread)
  target_link_libraries(edgevlm_qnn PRIVATE dl m)
  target_link_options(edgevlm_qnn PRIVATE -static-libstdc++ -Wl,-z,max-page-size=16384)
else()
  target_link_libraries(edgevlm_qnn PRIVATE dl m Threads::Threads)
endif()

# ---------------- 2. Production Python-Free C ABI Shared Library: libEdgeVLM.so ----------------
if(EDGEVLM_BUILD_SDK)
  add_library(EdgeVLM SHARED edgevlm_qnn.cpp edge_vlm_api.cpp)
  target_compile_definitions(EdgeVLM PRIVATE EDGEVLM_NO_MAIN VLM_ALGO_EXPORT)
  target_include_directories(EdgeVLM
    PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${QAIRT_ROOT}/include/QNN"
  )
  target_compile_options(EdgeVLM PRIVATE
    ${EDGEVLM_ARCH_FLAGS}
    -fPIC
    -fvisibility=hidden
    -fvisibility-inlines-hidden
  )
  target_link_options(EdgeVLM PRIVATE
    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/ExportApi.map"
    -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack
  )
  if(ANDROID)
    target_compile_options(EdgeVLM PRIVATE -pthread)
    target_link_libraries(EdgeVLM PRIVATE dl m)
    target_link_options(EdgeVLM PRIVATE -static-libstdc++ -Wl,-z,max-page-size=16384)
  else()
    target_link_libraries(EdgeVLM PRIVATE dl m Threads::Threads)
  endif()

  # ---------------- 3. Standalone Python-Free SDK Test & Benchmark Runner ----------------
  add_executable(test_edge_vlm_sdk test_edge_vlm_sdk.cpp)
  target_include_directories(test_edge_vlm_sdk PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_options(test_edge_vlm_sdk PRIVATE ${EDGEVLM_ARCH_FLAGS})
  target_link_libraries(test_edge_vlm_sdk PRIVATE EdgeVLM)
  if(ANDROID)
    target_compile_options(test_edge_vlm_sdk PRIVATE -pthread)
    target_link_libraries(test_edge_vlm_sdk PRIVATE dl m)
    target_link_options(test_edge_vlm_sdk PRIVATE -static-libstdc++ -Wl,-z,max-page-size=16384)
  else()
    target_link_libraries(test_edge_vlm_sdk PRIVATE dl m Threads::Threads)
  endif()

  # ---------------- 4. Optional Thin Android JNI Bridge: libEdgeVLM_jni.so ----------------
  if(EDGEVLM_BUILD_JNI)
    add_library(EdgeVLM_jni SHARED edge_vlm_jni.cpp)
    target_include_directories(EdgeVLM_jni PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_options(EdgeVLM_jni PRIVATE ${EDGEVLM_ARCH_FLAGS} -fPIC -fvisibility=hidden)
    target_link_libraries(EdgeVLM_jni PRIVATE EdgeVLM)
    if(ANDROID)
      target_link_libraries(EdgeVLM_jni PRIVATE dl m)
      target_link_options(EdgeVLM_jni PRIVATE -static-libstdc++ -Wl,-z,max-page-size=16384 -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack)
    else()
      find_package(JNI REQUIRED)
      target_include_directories(EdgeVLM_jni PRIVATE ${JNI_INCLUDE_DIRS})
      target_link_libraries(EdgeVLM_jni PRIVATE dl m Threads::Threads)
    endif()
  endif()
endif()
