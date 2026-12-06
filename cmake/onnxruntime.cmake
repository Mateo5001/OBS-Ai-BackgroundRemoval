# Links ONNX Runtime (DirectML build) and ships its DLLs next to the plugin.
# The dependencies are downloaded by scripts/setup.ps1.

set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/deps/onnxruntime" CACHE PATH "ONNX Runtime DirectML NuGet")
set(DML_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/deps/directml" CACHE PATH "DirectML NuGet")

set(ORT_LIB_DIR "${ORT_ROOT}/runtimes/win-x64/native")
set(ORT_DLL "${ORT_LIB_DIR}/onnxruntime.dll")
set(DML_DLL "${DML_ROOT}/bin/x64-win/DirectML.dll")

if(NOT EXISTS "${ORT_DLL}")
  message(FATAL_ERROR "ONNX Runtime not found in ${ORT_ROOT}. Run scripts/setup.ps1 first.")
endif()

add_library(onnxruntime SHARED IMPORTED)
set_property(TARGET onnxruntime PROPERTY IMPORTED_LOCATION "${ORT_DLL}")
set_property(TARGET onnxruntime PROPERTY IMPORTED_IMPLIB "${ORT_LIB_DIR}/onnxruntime.lib")
set_property(TARGET onnxruntime PROPERTY INTERFACE_INCLUDE_DIRECTORIES "${ORT_ROOT}/build/native/include")

target_sources(${CMAKE_PROJECT_NAME} PRIVATE src/bg-filter.cpp src/segmenter.cpp src/segmenter.hpp)
target_compile_features(${CMAKE_PROJECT_NAME} PRIVATE cxx_std_17)
target_link_libraries(${CMAKE_PROJECT_NAME} PRIVATE onnxruntime)

# Copy the runtime DLLs next to the built plugin and into the package
# (template layout: <plugin>/bin/64bit).
set(BGR_DLLS "${ORT_DLL}" "${DML_DLL}")
set(BGR_OUT "$<TARGET_FILE_DIR:${CMAKE_PROJECT_NAME}>")
add_custom_command(TARGET ${CMAKE_PROJECT_NAME} POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy ${BGR_DLLS} ${BGR_OUT})
install(FILES ${BGR_DLLS} DESTINATION ${CMAKE_PROJECT_NAME}/bin/64bit)
