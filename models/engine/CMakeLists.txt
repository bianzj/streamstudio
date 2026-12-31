# 原生引擎的构建入口：先声明共享库和运行依赖，再组合像元与三维求解器。
# 启用三维时由 histream 子目录创建可执行文件，否则只链接像元库。
cmake_minimum_required(VERSION 3.20)
project(StreamStudioNativeEngine LANGUAGES C CXX)

set(ENGINE_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(BASE_DIRECTORY "${ENGINE_SOURCE_DIR}/.." CACHE PATH "Directory containing nvpro_core")
set(OUTPUT_PATH "${ENGINE_SOURCE_DIR}/../bin_x64" CACHE PATH "Native engine runtime output root")

# 新选项未设置时才沿用旧缓存值；两者都未提供时使用 default。
function(engine_option name previous help default)
    if (NOT DEFINED ${name} AND DEFINED ${previous})
        set(${name} "${${previous}}" CACHE BOOL "${help}")
    endif ()
    option(${name} "${help}" ${default})
endfunction()

engine_option(ENGINE_BUILD_3D ENGINE_BUILD_HISTREAM "Build the 3D solver modes" ON)
option(ENGINE_BUILD_STREAM "Build the native PixelRT and PixelEB modes" ON)
if (NOT ENGINE_BUILD_3D AND NOT ENGINE_BUILD_STREAM)
    message(FATAL_ERROR "Enable at least one native solver family")
endif ()

add_library(engine_leaf_optics STATIC shared/optics/leaf_optics.cpp shared/optics/liberty.cpp)
target_compile_features(engine_leaf_optics PUBLIC cxx_std_17)
target_include_directories(engine_leaf_optics PUBLIC "${ENGINE_SOURCE_DIR}/shared/optics")
if (MSVC)
    target_compile_options(engine_leaf_optics PRIVATE /utf-8)
endif ()

add_library(engine_solar STATIC shared/imaging/physics/spa.cpp)
target_compile_features(engine_solar PRIVATE cxx_std_17)
find_package(GDAL CONFIG QUIET)
if (NOT TARGET GDAL::GDAL)
    find_package(GDAL REQUIRED)
endif ()
add_library(engine_project STATIC shared/io/seproject.cpp)
target_compile_features(engine_project PRIVATE cxx_std_17)
target_link_libraries(engine_project PUBLIC GDAL::GDAL)
if (MSVC)
    target_compile_options(engine_solar PRIVATE /utf-8)
    # 2026-12-15：seproject.cpp 也按 UTF-8 编译（原按代码页 936，中文注释行尾会吞掉换行，致下一行声明丢失）。
    target_compile_options(engine_project PRIVATE /utf-8)
endif ()

# 按构建配置选择 vcpkg 运行库；有 PROJ 数据时一并部署供像元入口定位。
add_custom_target(engine_runtime_dependencies)
if (WIN32 AND DEFINED VCPKG_INSTALLED_DIR)
    set(engine_triplet x64-windows)
    if (VCPKG_TARGET_TRIPLET)
        set(engine_triplet "${VCPKG_TARGET_TRIPLET}")
    endif ()
    set(engine_packages "${VCPKG_INSTALLED_DIR}/${engine_triplet}")
    add_custom_command(TARGET engine_runtime_dependencies POST_BUILD
        COMMAND ${CMAKE_COMMAND}
            "-DSOURCE_DIR=$<IF:$<CONFIG:Debug>,${engine_packages}/debug/bin,${engine_packages}/bin>"
            "-DDESTINATION_DIR=${OUTPUT_PATH}/$<CONFIG>"
            "-DLOCK_PATH=${CMAKE_BINARY_DIR}/copy-runtime-dependencies.lock"
            -P "${ENGINE_SOURCE_DIR}/cmake/copy-runtime-dependencies.cmake"
        VERBATIM)
    if (EXISTS "${engine_packages}/share/proj")
        add_custom_command(TARGET engine_runtime_dependencies POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${engine_packages}/share/proj" "${OUTPUT_PATH}/$<CONFIG>/proj"
            VERBATIM)
    endif ()
endif ()

if (ENGINE_BUILD_STREAM)
    add_subdirectory(cmake/stream)
endif ()
if (ENGINE_BUILD_3D)
    add_subdirectory(cmake/histream)
else ()
    add_executable(stream-engine cli/engine_main.cpp)
    target_compile_features(stream-engine PRIVATE cxx_std_17)
    target_compile_definitions(stream-engine PRIVATE STREAM_ENGINE_PIXEL=1)
    target_link_libraries(stream-engine PRIVATE stream_pixel engine_project)
    set_target_properties(stream-engine PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${OUTPUT_PATH}/$<CONFIG>")
endif ()
add_dependencies(stream-engine engine_runtime_dependencies)
