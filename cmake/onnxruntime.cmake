# Included at the end of the plugin template's CMakeLists.txt (scripts/setup.ps1 adds it).
# Links ONNX Runtime (DirectML build) and ships its DLLs next to the plugin.

set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/deps/onnxruntime" CACHE PATH "Extracted Microsoft.ML.OnnxRuntime.DirectML NuGet")
set(DML_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/deps/directml" CACHE PATH "Extracted Microsoft.AI.DirectML NuGet")

set(ORT_DLL "${ORT_ROOT}/runtimes/win-x64/native/onnxruntime.dll")
set(DML_DLL "${DML_ROOT}/bin/x64-win/DirectML.dll")

if(NOT EXISTS "${ORT_DLL}")
  message(FATAL_ERROR "ONNX Runtime not found in ${ORT_ROOT}. Run scripts/setup.ps1 first.")
endif()

add_library(onnxruntime SHARED IMPORTED)
set_target_properties(
  onnxruntime
  PROPERTIES IMPORTED_LOCATION "${ORT_DLL}"
             IMPORTED_IMPLIB "${ORT_ROOT}/runtimes/win-x64/native/onnxruntime.lib"
             INTERFACE_INCLUDE_DIRECTORIES "${ORT_ROOT}/build/native/include")

target_sources(${CMAKE_PROJECT_NAME} PRIVATE src/bg-filter.cpp src/segmenter.cpp src/segmenter.hpp)
target_compile_features(${CMAKE_PROJECT_NAME} PRIVATE cxx_std_17)
target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE onnxruntime)

set(BGR_RUNTIME_DLLS "${ORT_DLL}" "${DML_DLL}")
add_custom_command(
  TARGET ${CMAKE_PROJECT_NAME}
  POST_BUILD
  COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${BGR_RUNTIME_DLLS} "$<TARGET_FILE_DIR:${CMAKE_PROJECT_NAME}>")
# Same folder as the plugin DLL (template layout: <plugin>/bin/64bit).
install(FILES ${BGR_RUNTIME_DLLS} DESTINATION ${CMAKE_PROJECT_NAME}/bin/64bit)
