# 构建带三维入口的 stream-engine；按配置接入面元、像元、OpenUSD 和外部扩展。
# 着色器按部署布局编译，运行时资源由依赖目标单独复制到程序目录。
cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

#--------------------------------------------------------------------------------------------------
# Project setting
set(PROJNAME stream-engine)
project(${PROJNAME} LANGUAGES C CXX)
message(STATUS "-------------------------------")

engine_option(ENGINE_ENABLE_FACET HISTREAM_ENABLE_FACET "Build integrated FacetRT and FacetEB backends" ON)
if (ENGINE_ENABLE_FACET)
    find_package(Vulkan REQUIRED)
endif()
message(STATUS "Processing Project ${PROJNAME}:")


#--------------------------------------------------------------------------------------------------
# C++ target and defines
set(CMAKE_CXX_STANDARD 17)
add_executable(${PROJNAME}
        "${ENGINE_SOURCE_DIR}/cli/engine_main.cpp"
        "${ENGINE_SOURCE_DIR}/cli/scene_main.cpp")
target_compile_definitions(${PROJNAME} PRIVATE STREAM_ENGINE_SCENE=1)
if (TARGET stream_pixel)
    target_compile_definitions(${PROJNAME} PRIVATE STREAM_ENGINE_PIXEL=1)
    target_link_libraries(${PROJNAME} stream_pixel)
endif ()
target_link_libraries(${PROJNAME} engine_solar engine_project engine_leaf_optics)



if (MSVC)
    add_definitions(/wd26812)  # 'enum class' over 'enum'
    add_definitions(/wd26451)  # Arithmetic overflow, casting 4 byte value to 8 byte value
    target_compile_options(${PROJNAME} PRIVATE /utf-8)
endif ()

# find_package(LibLZMA REQUIRED)
# find_package(Eigen3 CONFIG REQUIRED)
# find_package(Boost REQUIRED)


#--------------------------------------------------------------------------------------------------
# look for nvpro_core 1) as a sub-folder 2) at some other locations
# this cannot be put anywhere else since we still didn't find setup.cmake yet
if (NOT BASE_DIRECTORY)
    find_path(BASE_DIRECTORY
            NAMES nvpro_core/cmake/setup.cmake
            PATHS ${ENGINE_SOURCE_DIR} ${ENGINE_SOURCE_DIR}/.. ${ENGINE_SOURCE_DIR}/../..
            REQUIRED
            DOC "Directory containing nvpro_core"
    )
endif ()


# Include customized C++ headers of the project
include_directories("${ENGINE_SOURCE_DIR}" "${ENGINE_SOURCE_DIR}/shared/histream" "${ENGINE_SOURCE_DIR}/thirdparty/histream/src")

## Various functions and macros REQUIRED
if (EXISTS ${BASE_DIRECTORY}/nvpro_core/cmake/setup.cmake)
    include(${BASE_DIRECTORY}/nvpro_core/cmake/setup.cmake)
    include(${BASE_DIRECTORY}/nvpro_core/cmake/utilities.cmake)
else ()
    message(FATAL_ERROR "could not find base directory, please set BASE_DIRECTORY to folder containing nvpro_core")
endif ()

#--------------------------------------------------------------------------------------------------
# Package shared by all projects
_add_package_VulkanSDK()
_add_package_ImGUI()
#_add_package_FreeImage()

# nvpro_core ships the Windows NVML SDK supplement, but its FindNVML module
# only searches CUDA Toolkit directories for the import library.
if (WIN32)
    set(NVML_BUNDLED_DIR "${BASE_DIRECTORY}/nvpro_core/third_party/binaries/nvml")
    if (EXISTS "${NVML_BUNDLED_DIR}/nvml.h"
            AND EXISTS "${NVML_BUNDLED_DIR}/lib/x64/nvml.lib")
        set(NVML_LOCATION "${NVML_BUNDLED_DIR}" CACHE PATH
                "Directory containing the bundled NVML headers")
        set(NVML_LIBRARIES "${NVML_BUNDLED_DIR}/lib/x64/nvml.lib" CACHE FILEPATH
                "Bundled NVML import library" FORCE)
    endif ()
endif ()

# Add the following for GPU load and memory
_add_package_NVML()
# This should be added after all packages
_add_nvpro_core_lib()
# Check if using new verion nvpro_core

add_definitions(-DUSE_NEW_NVPRO_CORE)
message(STATUS "Use new nvpro_core")


#--------------------------------------------------------------------------------------------------
# Memory Allocation
#   Forcing to use our memory allocator DMA (similar to Vulkan Memory Allocator (VMA))
#target_compile_definitions(${PROJNAME} PUBLIC ALLOC_VMA)
target_compile_definitions(${PROJNAME} PUBLIC ALLOC_DMA)
#target_compile_definitions(${PROJNAME} PUBLIC ALLOC_DEDICATED)


#--------------------------------------------------------------------------------------------------
# Default definitions: PROJECT_RELDIRECTORY, ...
_add_project_definitions(${PROJNAME})

#--------------------------------------------------------------------------------------------------
# For NVML, the DLL is loaded by the application
#if(MSVC)
#  set_target_properties(${PROJNAME} PROPERTIES LINK_FLAGS "/DELAYLOAD:nvml.dll")
#endif()


#--------------------------------------------------------------------------------------------------
# Source files for this project
set(HISTREAM_SOURCE_DIRS shared/histream shared/geometry shared/compute thirdparty/histream/src raytracing voxeleb voxelrt)
foreach (DIR IN LISTS HISTREAM_SOURCE_DIRS)
    file(GLOB PART_SOURCES CONFIGURE_DEPENDS "${ENGINE_SOURCE_DIR}/${DIR}/*.cpp")
    file(GLOB PART_HEADERS CONFIGURE_DEPENDS "${ENGINE_SOURCE_DIR}/${DIR}/*.h")
    list(APPEND SOURCE_FILES ${PART_SOURCES})
    list(APPEND HEADER_FILES ${PART_HEADERS})
endforeach ()
# 2026-12-08 公式统一（规范 §1.20）：thirdparty/histream/src/spa.* 已删除，唯一的 SPA 在 engine_solar（shared/imaging/physics/spa.cpp）。
list(APPEND SOURCE_FILES
    "${ENGINE_SOURCE_DIR}/shared/io/fileio.cpp"
    "${ENGINE_SOURCE_DIR}/shared/io/fileio_json.cpp"
    "${ENGINE_SOURCE_DIR}/shared/io/gridio.cpp"
    "${ENGINE_SOURCE_DIR}/shared/io/projectjson.cpp"
    "${ENGINE_SOURCE_DIR}/shared/physics/cpu_voxel_ray.cpp"
    "${ENGINE_SOURCE_DIR}/shared/physics/lidar.cpp"
    "${ENGINE_SOURCE_DIR}/shared/physics/mmwave_radar.cpp"
    "${ENGINE_SOURCE_DIR}/shared/physics/pointcloud_io.cpp"
    "${ENGINE_SOURCE_DIR}/shared/physics/ray_scene.cpp"
    "${ENGINE_SOURCE_DIR}/shared/physics/voxel_active.cpp"
    "${ENGINE_SOURCE_DIR}/shared/physics/voxel_microwave.cpp")

if (ENGINE_ENABLE_FACET)
    file(GLOB FACET_SOURCE_FILES CONFIGURE_DEPENDS
        "${ENGINE_SOURCE_DIR}/facetrt/*.cpp" "${ENGINE_SOURCE_DIR}/faceteb/*.cpp")
    file(GLOB FACET_HEADER_FILES CONFIGURE_DEPENDS
        "${ENGINE_SOURCE_DIR}/facetrt/*.h" "${ENGINE_SOURCE_DIR}/faceteb/*.h")
    list(APPEND SOURCE_FILES ${FACET_SOURCE_FILES}
        "${ENGINE_SOURCE_DIR}/shared/physics/facetrtcore.cpp"
        "${ENGINE_SOURCE_DIR}/shared/physics/facetrt_vulkan.cpp"
        "${ENGINE_SOURCE_DIR}/shared/physics/facet_image.cpp")
    list(APPEND HEADER_FILES ${FACET_HEADER_FILES})
else()
    # base/appsetting.cpp (--list-devices) ranks devices with facetvk::rankDevices,
    # which lives in this self-contained Vulkan helper; keep it in Facet-free builds.
    list(APPEND SOURCE_FILES ${ENGINE_SOURCE_DIR}/shared/physics/facetrt_vulkan.cpp)
    list(APPEND HEADER_FILES ${ENGINE_SOURCE_DIR}/shared/physics/facetrt_vulkan.h)
endif()
# engine.h/.cpp compile the eFacetRT/eFacetEB dispatch only when the backends are built.
if (ENGINE_ENABLE_FACET)
    target_compile_definitions(${PROJNAME} PRIVATE STREAM_ENGINE_ENABLE_FACET=1)
else()
    target_compile_definitions(${PROJNAME} PRIVATE STREAM_ENGINE_ENABLE_FACET=0)
endif()

#--------------------------------------------------------------------------------------------------
# GLSL to SPIR-V custom build
#compile_glsl_directory(
#	SRC "${HISTREAM_SHADER_SOURCE_DIR}/VoxelTracing"
#	DST "${HISTREAM_SHADER_SOURCE_DIR}/VoxelTracing"
#	VULKAN_TARGET "vulkan1.3"
#	DEPENDENCY ${VULKAN_BUILD_DEPENDENCIES}
#	)


#--------------------------------------------------------------------------------------------------
# Sources
target_sources(${PROJNAME} PUBLIC ${SOURCE_FILES} ${HEADER_FILES})
target_sources(${PROJNAME} PUBLIC ${COMMON_SOURCE_FILES})
target_sources(${PROJNAME} PUBLIC ${PACKAGE_SOURCE_FILES})
target_sources(${PROJNAME} PUBLIC ${GLSL_SOURCES})
target_sources(${PROJNAME} PUBLIC ${GLSL_HEADERS})

include("${ENGINE_SOURCE_DIR}/cmake/stage-histream-shaders.cmake")

find_program(HISTREAM_GLSLC
        NAMES glslc
        HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/Bin32"
        REQUIRED)

# Rebuild every affected SPIR-V module when a shared include changes. Runtime
# copies must never pair a new C++/GLSL layout with an old compiled shader.
file(GLOB_RECURSE HISTREAM_SHARED_SHADER_DEPENDENCIES CONFIGURE_DEPENDS
        "${HISTREAM_SHADER_SOURCE_DIR}/*.glsl"
        "${HISTREAM_SHADER_SOURCE_DIR}/*.h")

set(HISTREAM_RAYTRACING_SHADER_FILES
        offline.rgen
        closestHit.rchit
        rmiss.rmiss
        shadow.rmiss)
set(HISTREAM_RAYTRACING_SHADER_BINARY_DIR
        "${CMAKE_CURRENT_BINARY_DIR}/shader/raytracing")
set(HISTREAM_RAYTRACING_SHADER_OUTPUTS)
foreach (RAYTRACING_SHADER_FILE IN LISTS HISTREAM_RAYTRACING_SHADER_FILES)
    set(RAYTRACING_SHADER_OUTPUT
            "${HISTREAM_RAYTRACING_SHADER_BINARY_DIR}/${RAYTRACING_SHADER_FILE}.spv")
    add_custom_command(
            OUTPUT "${RAYTRACING_SHADER_OUTPUT}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory
                    "${HISTREAM_RAYTRACING_SHADER_BINARY_DIR}"
            COMMAND "${HISTREAM_GLSLC}" --target-env=vulkan1.2
                    "${HISTREAM_SHADER_SOURCE_DIR}/raytracing/${RAYTRACING_SHADER_FILE}"
                    -o "${RAYTRACING_SHADER_OUTPUT}"
            DEPENDS
                    "${HISTREAM_SHADER_SOURCE_DIR}/raytracing/${RAYTRACING_SHADER_FILE}"
                    ${HISTREAM_SHARED_SHADER_DEPENDENCIES}
                    "${HISTREAM_SHADER_SOURCE_DIR}/global.glsl"
                    "${HISTREAM_SHADER_SOURCE_DIR}/functions.glsl"
                    "${HISTREAM_SHADER_SOURCE_DIR}/bsdf.glsl"
            VERBATIM)
    list(APPEND HISTREAM_RAYTRACING_SHADER_OUTPUTS "${RAYTRACING_SHADER_OUTPUT}")
endforeach()
add_custom_target(histream_raytracing_shaders ALL
        DEPENDS ${HISTREAM_RAYTRACING_SHADER_OUTPUTS})
add_dependencies(${PROJNAME} histream_raytracing_shaders)

if (ENGINE_ENABLE_FACET)
    target_link_libraries(${PROJNAME} Vulkan::Vulkan)

    # 两模式用独立入口引用共享 GLSL；另各自编译能量平衡或光谱求解入口。
    set(HISTREAM_FACET_SHADER_FILES
            visibility.vert
            visibility.frag
            visibility_resolve.comp
            direct_resolve.comp
            radiosity.comp
            ground_mean.comp
            incident.comp
            visibility_rayquery.comp
            direct_rayquery.comp
            graph_build.comp
            image.comp)
    foreach (FACET_KIND IN ITEMS facetrt faceteb)
        set(FACET_KIND_SHADER_FILES ${HISTREAM_FACET_SHADER_FILES})
        if(FACET_KIND STREQUAL "faceteb")
            list(APPEND FACET_KIND_SHADER_FILES energy.comp)
        else()
            list(APPEND FACET_KIND_SHADER_FILES spectral.comp)
        endif()
        set(FACET_SHADER_SOURCE_DIR
                "${HISTREAM_SHADER_SOURCE_DIR}/${FACET_KIND}")
        set(FACET_SHADER_BINARY_DIR
                "${CMAKE_CURRENT_BINARY_DIR}/shader/${FACET_KIND}")
        set(FACET_SHADER_OUTPUTS)
        foreach (FACET_SHADER_FILE IN LISTS FACET_KIND_SHADER_FILES)
            set(FACET_SHADER_OUTPUT
                    "${FACET_SHADER_BINARY_DIR}/${FACET_SHADER_FILE}.spv")
            add_custom_command(
                    OUTPUT "${FACET_SHADER_OUTPUT}"
                    COMMAND "${CMAKE_COMMAND}" -E make_directory
                            "${FACET_SHADER_BINARY_DIR}"
                    COMMAND "${HISTREAM_GLSLC}" --target-env=vulkan1.2
                            "${FACET_SHADER_SOURCE_DIR}/${FACET_SHADER_FILE}"
                            -o "${FACET_SHADER_OUTPUT}"
                    DEPENDS "${FACET_SHADER_SOURCE_DIR}/${FACET_SHADER_FILE}"
                            ${HISTREAM_SHARED_SHADER_DEPENDENCIES}
                    VERBATIM)
            list(APPEND FACET_SHADER_OUTPUTS "${FACET_SHADER_OUTPUT}")
        endforeach()
        add_custom_target(histream_${FACET_KIND}_shaders ALL
                DEPENDS ${FACET_SHADER_OUTPUTS})
        add_dependencies(${PROJNAME} histream_${FACET_KIND}_shaders)
    endforeach()
endif()

file(GLOB HISTREAM_VOXELEB_SHADER_FILES CONFIGURE_DEPENDS
        "${HISTREAM_SHADER_SOURCE_DIR}/voxeleb/*.comp")
set(HISTREAM_VOXELEB_SHADER_OUTPUTS)
set(HISTREAM_VOXELEB_SHADER_BINARY_DIR
        "${CMAKE_CURRENT_BINARY_DIR}/shader/voxeleb")
foreach (VOXELEB_SHADER_SOURCE IN LISTS HISTREAM_VOXELEB_SHADER_FILES)
    get_filename_component(VOXELEB_SHADER_FILE "${VOXELEB_SHADER_SOURCE}" NAME)
    set(VOXELEB_SHADER_OUTPUT
            "${HISTREAM_VOXELEB_SHADER_BINARY_DIR}/${VOXELEB_SHADER_FILE}.spv")
    add_custom_command(
            OUTPUT "${VOXELEB_SHADER_OUTPUT}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory
                    "${HISTREAM_VOXELEB_SHADER_BINARY_DIR}"
            COMMAND "${HISTREAM_GLSLC}" --target-env=vulkan1.2
                    "${VOXELEB_SHADER_SOURCE}"
                    -o "${VOXELEB_SHADER_OUTPUT}"
            DEPENDS "${VOXELEB_SHADER_SOURCE}"
                    ${HISTREAM_SHARED_SHADER_DEPENDENCIES}
                    "${HISTREAM_SHADER_SOURCE_DIR}/shade_state_voxel.glsl"
                    "${HISTREAM_SHADER_SOURCE_DIR}/parameters.h"
                    "${HISTREAM_SHADER_SOURCE_DIR}/bindingLayout.h"
                    "${HISTREAM_SHADER_SOURCE_DIR}/settings.h"
                    "${HISTREAM_SHADER_SOURCE_DIR}/global.glsl"
                    "${HISTREAM_SHADER_SOURCE_DIR}/functions.glsl"
                    "${HISTREAM_SHADER_SOURCE_DIR}/voxeleb/fluid_common.glsl"
                    "${HISTREAM_SHADER_SOURCE_DIR}/voxeleb/fluid_coupling.glsl"
            VERBATIM)
    list(APPEND HISTREAM_VOXELEB_SHADER_OUTPUTS "${VOXELEB_SHADER_OUTPUT}")
    # Monin-Obukhov variants (control.stabilityCorrection): the same source
    # compiled with -DVOXELEB_MOST, so the neutral modules stay unchanged.
    if (VOXELEB_SHADER_FILE MATCHES "^(aeresist|budget|evapo)\\.comp$")
        string(REPLACE ".comp" "_most.comp.spv" VOXELEB_MOST_OUTPUT_NAME "${VOXELEB_SHADER_FILE}")
        set(VOXELEB_MOST_OUTPUT "${HISTREAM_VOXELEB_SHADER_BINARY_DIR}/${VOXELEB_MOST_OUTPUT_NAME}")
        add_custom_command(
                OUTPUT "${VOXELEB_MOST_OUTPUT}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory
                        "${HISTREAM_VOXELEB_SHADER_BINARY_DIR}"
                COMMAND "${HISTREAM_GLSLC}" --target-env=vulkan1.2 -DVOXELEB_MOST=1
                        "${VOXELEB_SHADER_SOURCE}"
                        -o "${VOXELEB_MOST_OUTPUT}"
                DEPENDS "${VOXELEB_SHADER_SOURCE}"
                        ${HISTREAM_SHARED_SHADER_DEPENDENCIES}
                        "${HISTREAM_SHADER_SOURCE_DIR}/parameters.h"
                        "${HISTREAM_SHADER_SOURCE_DIR}/bindingLayout.h"
                        "${HISTREAM_SHADER_SOURCE_DIR}/settings.h"
                        "${HISTREAM_SHADER_SOURCE_DIR}/global.glsl"
                        "${HISTREAM_SHADER_SOURCE_DIR}/functions.glsl"
                        "${HISTREAM_SHADER_SOURCE_DIR}/voxeleb/fluid_coupling.glsl"
                VERBATIM)
        list(APPEND HISTREAM_VOXELEB_SHADER_OUTPUTS "${VOXELEB_MOST_OUTPUT}")
    endif()
    # Scattering ray tracing stages (0, 1, 3, 4): the same file with
    # -DSCATTER_TRACE_STAGE, without the stage 2 source build (its arrays and shared memory would limit the occupancy of the tracing stages).
    if (VOXELEB_SHADER_FILE STREQUAL "voxelrad_scattering_VNIR.comp")
        set(VOXELEB_TRACE_OUTPUT
                "${HISTREAM_VOXELEB_SHADER_BINARY_DIR}/voxelrad_scattering_trace.comp.spv")
        add_custom_command(
                OUTPUT "${VOXELEB_TRACE_OUTPUT}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory
                        "${HISTREAM_VOXELEB_SHADER_BINARY_DIR}"
                COMMAND "${HISTREAM_GLSLC}" --target-env=vulkan1.2 -DSCATTER_TRACE_STAGE=1
                        "${VOXELEB_SHADER_SOURCE}"
                        -o "${VOXELEB_TRACE_OUTPUT}"
                DEPENDS "${VOXELEB_SHADER_SOURCE}"
                        ${HISTREAM_SHARED_SHADER_DEPENDENCIES}
                        "${HISTREAM_SHADER_SOURCE_DIR}/shade_state_voxel.glsl"
                        "${HISTREAM_SHADER_SOURCE_DIR}/parameters.h"
                        "${HISTREAM_SHADER_SOURCE_DIR}/bindingLayout.h"
                        "${HISTREAM_SHADER_SOURCE_DIR}/settings.h"
                        "${HISTREAM_SHADER_SOURCE_DIR}/global.glsl"
                        "${HISTREAM_SHADER_SOURCE_DIR}/functions.glsl"
                VERBATIM)
        list(APPEND HISTREAM_VOXELEB_SHADER_OUTPUTS "${VOXELEB_TRACE_OUTPUT}")
    endif()
endforeach()
add_custom_target(histream_voxeleb_shaders ALL
        DEPENDS ${HISTREAM_VOXELEB_SHADER_OUTPUTS})
add_dependencies(${PROJNAME} histream_voxeleb_shaders)

file(GLOB HISTREAM_VOXELRT_SHADER_FILES CONFIGURE_DEPENDS
        "${HISTREAM_SHADER_SOURCE_DIR}/voxelrt/*.comp")
set(HISTREAM_VOXELRT_SHADER_OUTPUTS)
set(HISTREAM_VOXELRT_SHADER_BINARY_DIR
        "${CMAKE_CURRENT_BINARY_DIR}/shader/voxelrt")
foreach (VOXELRT_SHADER_SOURCE IN LISTS HISTREAM_VOXELRT_SHADER_FILES)
    get_filename_component(VOXELRT_SHADER_FILE "${VOXELRT_SHADER_SOURCE}" NAME)
    set(VOXELRT_SHADER_OUTPUT
            "${HISTREAM_VOXELRT_SHADER_BINARY_DIR}/${VOXELRT_SHADER_FILE}.spv")
    add_custom_command(
            OUTPUT "${VOXELRT_SHADER_OUTPUT}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory
                    "${HISTREAM_VOXELRT_SHADER_BINARY_DIR}"
            COMMAND "${HISTREAM_GLSLC}" --target-env=vulkan1.2
                    "${VOXELRT_SHADER_SOURCE}"
                    -o "${VOXELRT_SHADER_OUTPUT}"
            DEPENDS "${VOXELRT_SHADER_SOURCE}"
                    ${HISTREAM_SHARED_SHADER_DEPENDENCIES}
                    "${HISTREAM_SHADER_SOURCE_DIR}/shade_state_voxel.glsl"
                    "${HISTREAM_SHADER_SOURCE_DIR}/parameters.h"
                    "${HISTREAM_SHADER_SOURCE_DIR}/functions.glsl"
            VERBATIM)
    list(APPEND HISTREAM_VOXELRT_SHADER_OUTPUTS "${VOXELRT_SHADER_OUTPUT}")
endforeach()
add_custom_target(histream_voxelrt_shaders ALL
        DEPENDS ${HISTREAM_VOXELRT_SHADER_OUTPUTS})
add_dependencies(${PROJNAME} histream_voxelrt_shaders)

#-------------------------------------------------------------------------------------------------
# Sub-folders in Visual Studio
#
source_group("Common" FILES ${COMMON_SOURCE_FILES} ${PACKAGE_SOURCE_FILES})
source_group("Sources" FILES ${SOURCE_FILES})
source_group("Header Files" FILES ${HEADER_FILES})
source_group("Shader Sources" FILES ${GLSL_SOURCES})
source_group("Shader Headers" FILES ${GLSL_HEADERS})


#####################################################################################
# Linkage
#

#set(Boost_USE_STATIC_LIBS ON)
#find_package(Boost COMPONENTS filesystem iostreams REQUIRED)
#if (Boost_FOUND)
#    include_directories(${Boost_INCLUDE_DIRS})
#    link_directories(${Boost_LIBRARY_DIRS})
#endif ()

##########################################################
### external libararies
target_link_libraries(${PROJNAME} ${PLATFORM_LIBRARIES} nvpro_core)

find_package(GDAL REQUIRED)
target_include_directories(${PROJNAME} PUBLIC ${GDAL_INCLUDE_DIRS})
target_link_libraries(${PROJNAME} ${GDAL_LIBRARIES})

find_package(Eigen3 CONFIG REQUIRED)
target_link_libraries(${PROJNAME}  Eigen3::Eigen)

set(OpenCV_DIR "${VCPKG_INSTALLED_DIR}/x64-windows/share/opencv2")
find_package(OpenCV REQUIRED)
target_link_libraries(${PROJNAME} ${OpenCV_LIBS})

# The heterogeneous-voxel preprocessor and the Facet CPU backend are written for
# OpenMP. Scope the flag to those files so Eigen elsewhere is not implicitly parallelised.
# facetrt_vulkan.cpp 的缺采样补算（completeMissingVisibility）用 cpu::parallelRanges 多线程追踪 CPU 射线；
# 不带 /openmp 时 #pragma omp 被静默忽略、整段退化为单线程（森林 2590 万侧约需数小时，2026-12-09）。
find_package(OpenMP REQUIRED COMPONENTS CXX)
set_source_files_properties("${ENGINE_SOURCE_DIR}/shared/compute/cpu_executor.cpp" "${ENGINE_SOURCE_DIR}/shared/geometry/hexvoxel.cpp" "${ENGINE_SOURCE_DIR}/shared/physics/facetrtcore.cpp"
    "${ENGINE_SOURCE_DIR}/shared/physics/facetrt_vulkan.cpp"
    "${ENGINE_SOURCE_DIR}/shared/physics/facet_image.cpp"
    "${ENGINE_SOURCE_DIR}/shared/physics/voxel_microwave.cpp"
    "${ENGINE_SOURCE_DIR}/voxelrt/cpu_voxelrt.cpp" "${ENGINE_SOURCE_DIR}/voxeleb/cpu_voxeleb.cpp" "${ENGINE_SOURCE_DIR}/voxeleb/cpu_fluid_lbm.cpp" "${ENGINE_SOURCE_DIR}/raytracing/cpu_raytracing.cpp"
    "${ENGINE_SOURCE_DIR}/voxeleb/voxeleb.cpp"
    "${ENGINE_SOURCE_DIR}/shared/geometry/scene.cpp"
    "${ENGINE_SOURCE_DIR}/raytracing/raytracing_microwave.cpp"
    "${ENGINE_SOURCE_DIR}/shared/physics/lidar.cpp"
    "${ENGINE_SOURCE_DIR}/shared/physics/mmwave_radar.cpp"
    PROPERTIES COMPILE_OPTIONS "${OpenMP_CXX_FLAGS}")
target_link_libraries(${PROJNAME} ${OpenMP_CXX_LIBRARIES})

add_executable(histream_cpu_executor_test EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/histream/cpu_executor_test.cpp" "${ENGINE_SOURCE_DIR}/shared/compute/cpu_executor.cpp")
target_include_directories(histream_cpu_executor_test PRIVATE "${ENGINE_SOURCE_DIR}/shared/compute")
target_link_libraries(histream_cpu_executor_test PRIVATE OpenMP::OpenMP_CXX)

add_executable(histream_cpu_voxel_ray_test EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/histream/cpu_voxel_ray_test.cpp" "${ENGINE_SOURCE_DIR}/shared/physics/cpu_voxel_ray.cpp")
find_package(Threads REQUIRED)
target_link_libraries(histream_cpu_voxel_ray_test PRIVATE Threads::Threads)
target_include_directories(histream_cpu_voxel_ray_test PRIVATE "${BASE_DIRECTORY}/nvpro_core/third_party/glm" "${Vulkan_INCLUDE_DIR}")
add_executable(histream_cpu_voxel_soil_test EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/histream/cpu_voxel_soil_test.cpp" "${ENGINE_SOURCE_DIR}/voxeleb/cpu_soil_energy.cpp")
add_executable(histream_cpu_voxel_fluid_test EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/histream/cpu_voxel_fluid_test.cpp" "${ENGINE_SOURCE_DIR}/voxeleb/cpu_fluid_lbm.cpp")
target_link_libraries(histream_cpu_voxel_fluid_test PRIVATE OpenMP::OpenMP_CXX)
add_executable(histream_cpu_ray_bvh_test EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/histream/cpu_ray_bvh_test.cpp" "${ENGINE_SOURCE_DIR}/raytracing/cpu_ray_bvh.cpp")
add_executable(histream_facet_backend_test EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/histream/facet_backend_test.cpp")
add_executable(stream_facet_missing_visibility_test EXCLUDE_FROM_ALL
    "${ENGINE_SOURCE_DIR}/tests/histream/facet_missing_visibility_test.cpp"
    "${ENGINE_SOURCE_DIR}/shared/physics/facetrt_vulkan.cpp"
    "${ENGINE_SOURCE_DIR}/raytracing/cpu_ray_bvh.cpp")
target_include_directories(stream_facet_missing_visibility_test PRIVATE "${ENGINE_SOURCE_DIR}/shared/physics")
target_link_libraries(stream_facet_missing_visibility_test PRIVATE Vulkan::Vulkan OpenMP::OpenMP_CXX)
if (MSVC)
    target_compile_options(stream_facet_missing_visibility_test PRIVATE /utf-8)
endif ()
add_executable(histream_liberty_test EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/histream/liberty_test.cpp")
target_link_libraries(histream_liberty_test PRIVATE engine_leaf_optics)
# 2026-12-05：这些测试编译的是引擎同一份源文件（含中文注释），必须与引擎一样按 UTF-8 编译；
# 否则 MSVC 按本地代码页读源码，以中文结尾的注释行可能吞掉下一行代码（C4819），测试的程序与引擎不同。
if (MSVC)
    foreach (utf8_test histream_cpu_executor_test histream_cpu_voxel_ray_test histream_cpu_voxel_soil_test
             histream_cpu_voxel_fluid_test histream_cpu_ray_bvh_test histream_facet_backend_test histream_liberty_test)
        target_compile_options(${utf8_test} PRIVATE /utf-8)
    endforeach ()
endif ()

add_executable(stream_voxel_placement_check EXCLUDE_FROM_ALL
    "${ENGINE_SOURCE_DIR}/tests/geometry/voxel_placement_check.cpp"
    "${ENGINE_SOURCE_DIR}/shared/geometry/hexvoxel.cpp")
target_include_directories(stream_voxel_placement_check PRIVATE "${ENGINE_SOURCE_DIR}")
target_compile_features(stream_voxel_placement_check PRIVATE cxx_std_17)
target_link_libraries(stream_voxel_placement_check PRIVATE OpenMP::OpenMP_CXX)
if(MSVC)
    target_compile_options(stream_voxel_placement_check PRIVATE /utf-8)
endif()

# Optional OpenUSD reader behind the GUI's "导入 USD" (vcpkg port `usd`).
engine_option(ENGINE_REQUIRE_USD HISTREAM_REQUIRE_USD "Fail configuration when OpenUSD is missing (release builds)" OFF)
find_package(pxr CONFIG QUIET)
if (NOT pxr_FOUND AND ENGINE_REQUIRE_USD)
    message(FATAL_ERROR "ENGINE_REQUIRE_USD is ON but OpenUSD (vcpkg port usd) was not found")
endif ()
if (pxr_FOUND)
    target_sources(${PROJNAME} PRIVATE "${ENGINE_SOURCE_DIR}/tools/usd/usd_import.cpp")
    target_compile_definitions(${PROJNAME} PRIVATE STREAM_ENGINE_USD=1 NOMINMAX)
    if (MSVC)
        set_source_files_properties("${ENGINE_SOURCE_DIR}/tools/usd/usd_import.cpp" PROPERTIES COMPILE_OPTIONS /bigobj)
    endif ()
    target_link_libraries(${PROJNAME} usd usdGeom usdShade plug)
else ()
    message(STATUS "OpenUSD not found; the usd subcommand is unavailable")
endif ()


foreach (DEBUGLIB ${LIBRARIES_DEBUG})
    target_link_libraries(${PROJNAME} debug ${DEBUGLIB})
endforeach (DEBUGLIB)

foreach (RELEASELIB ${LIBRARIES_OPTIMIZED})
    target_link_libraries(${PROJNAME} optimized ${RELEASELIB})
endforeach (RELEASELIB)

#####################################################################################
# copies binaries that need to be put next to the exe files (ZLib, etc.)
#


#####################################################################################
# Each extension directory may add targets and register modes through stream-engine-extension.cmake.
if (NOT DEFINED STREAM_ENGINE_EXTENSION_DIRS AND DEFINED HISTREAM_EXTENSION_DIRS)
    set(STREAM_ENGINE_EXTENSION_DIRS "${HISTREAM_EXTENSION_DIRS}")
endif ()
set(STREAM_ENGINE_EXTENSION_DIRS "${STREAM_ENGINE_EXTENSION_DIRS}" CACHE STRING "Out-of-tree stream-engine extension directories")
set(STREAM_ENGINE_CORE_SOURCE_DIR "${ENGINE_SOURCE_DIR}")
set(STREAM_ENGINE_EXTENSION_REGISTRARS)
set(STREAM_ENGINE_EXTENSION_RUNTIME_COPY)
set(HISTREAM_CORE_SOURCE_DIR "${ENGINE_SOURCE_DIR}")
set(HISTREAM_EXTENSION_REGISTRARS)
set(HISTREAM_EXTENSION_RUNTIME_COPY)
foreach(ENGINE_EXTENSION IN LISTS STREAM_ENGINE_EXTENSION_DIRS)
    get_filename_component(ENGINE_EXTENSION "${ENGINE_EXTENSION}" ABSOLUTE)
    set(ENGINE_EXTENSION_CONFIG "${ENGINE_EXTENSION}/stream-engine-extension.cmake")
    if (NOT EXISTS "${ENGINE_EXTENSION_CONFIG}")
        set(ENGINE_EXTENSION_CONFIG "${ENGINE_EXTENSION}/histream-extension.cmake")
    endif()
    if (NOT EXISTS "${ENGINE_EXTENSION_CONFIG}")
        message(FATAL_ERROR "Missing stream-engine-extension.cmake in ${ENGINE_EXTENSION}")
    endif()
    message(STATUS "stream-engine extension: ${ENGINE_EXTENSION}")
    include("${ENGINE_EXTENSION_CONFIG}")
endforeach()
list(APPEND STREAM_ENGINE_EXTENSION_REGISTRARS ${HISTREAM_EXTENSION_REGISTRARS})
list(REMOVE_DUPLICATES STREAM_ENGINE_EXTENSION_REGISTRARS)
list(APPEND STREAM_ENGINE_EXTENSION_RUNTIME_COPY ${HISTREAM_EXTENSION_RUNTIME_COPY})
set(HISTREAM_EXTENSION_DECLARATIONS "")
set(HISTREAM_EXTENSION_CALLS "")
foreach(ENGINE_EXTENSION_REGISTRAR IN LISTS STREAM_ENGINE_EXTENSION_REGISTRARS)
    string(APPEND HISTREAM_EXTENSION_DECLARATIONS "void ${ENGINE_EXTENSION_REGISTRAR}(stream_engine::ExtensionRegistry&);\n")
    string(APPEND HISTREAM_EXTENSION_CALLS "    ${ENGINE_EXTENSION_REGISTRAR}(registry);\n")
endforeach()
if(STREAM_ENGINE_EXTENSION_REGISTRARS)
    string(REPLACE ";" ", " HISTREAM_EXTENSION_SUMMARY "${STREAM_ENGINE_EXTENSION_REGISTRARS}")
else()
    set(HISTREAM_EXTENSION_SUMMARY "none")
endif()
configure_file("${ENGINE_SOURCE_DIR}/cmake/extensions.cpp.in"
    "${CMAKE_CURRENT_BINARY_DIR}/generated/engine_extensions.cpp" @ONLY)
target_sources(${PROJNAME} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated/engine_extensions.cpp")

# Deploy 3D runtime resources next to stream-engine so XML-driven projects use the same
# shader and predefined-data layout as the built-in configurations.
set(HISTREAM_OBSOLETE_FLUID_CLEANUP)
foreach(OBSOLETE_FLUID IN ITEMS fluid_advect fluid_divergence
        fluid_pressure_ab fluid_pressure_ba fluid_project)
    list(APPEND HISTREAM_OBSOLETE_FLUID_CLEANUP
        COMMAND ${CMAKE_COMMAND} -E rm -f
            "${CMAKE_CURRENT_BINARY_DIR}/shader/voxeleb/${OBSOLETE_FLUID}.comp"
            "${CMAKE_CURRENT_BINARY_DIR}/shader/voxeleb/${OBSOLETE_FLUID}.comp.spv"
            "$<TARGET_FILE_DIR:${PROJNAME}>/shader/voxeleb/${OBSOLETE_FLUID}.comp"
            "$<TARGET_FILE_DIR:${PROJNAME}>/shader/voxeleb/${OBSOLETE_FLUID}.comp.spv")
endforeach()
set(HISTREAM_FACET_RUNTIME_COPY)
if (ENGINE_ENABLE_FACET)
    foreach(FACET_KIND IN ITEMS facetrt faceteb)
        list(APPEND HISTREAM_FACET_RUNTIME_COPY
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${CMAKE_CURRENT_BINARY_DIR}/shader/${FACET_KIND}"
                "$<TARGET_FILE_DIR:${PROJNAME}>/shader/${FACET_KIND}")
    endforeach()
endif()
add_custom_target(histream_core_resources
    ${HISTREAM_OBSOLETE_FLUID_CLEANUP}
    COMMAND ${CMAKE_COMMAND}
            "-DSOURCE=${HISTREAM_SHADER_SOURCE_DIR}"
            "-DDESTINATION=$<TARGET_FILE_DIR:${PROJNAME}>/shader"
            -P "${ENGINE_SOURCE_DIR}/cmake/copy-core-shaders.cmake"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${ENGINE_SOURCE_DIR}/resources/shared"
            "$<TARGET_FILE_DIR:${PROJNAME}>/defined"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ENGINE_SOURCE_DIR}/../../tests/003-urban/urban_block/meteorology/meteo_default.txt"
            "$<TARGET_FILE_DIR:${PROJNAME}>/defined/meteo.txt"
    COMMAND ${CMAKE_COMMAND}
            "-DSOURCE=${ENGINE_SOURCE_DIR}/shared/optics/optipar_new.csv"
            "-DDESTINATION=$<TARGET_FILE_DIR:${PROJNAME}>/defined/optipar.txt"
            -P "${ENGINE_SOURCE_DIR}/cmake/ensure-optipar.cmake"
    ${HISTREAM_FACET_RUNTIME_COPY}
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_BINARY_DIR}/shader/voxeleb"
            "$<TARGET_FILE_DIR:${PROJNAME}>/shader/voxeleb"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_BINARY_DIR}/shader/voxelrt"
            "$<TARGET_FILE_DIR:${PROJNAME}>/shader/voxelrt"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_BINARY_DIR}/shader/raytracing"
            "$<TARGET_FILE_DIR:${PROJNAME}>/shader/raytracing"
    # Mesa lavapipe CPU Vulkan driver for the computeBackend=cpu/auto paths.
    COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${ENGINE_SOURCE_DIR}/thirdparty/histream/lavapipe"
            "$<TARGET_FILE_DIR:${PROJNAME}>/lavapipe"
    COMMENT "Deploying stream-engine 3D shaders and runtime resources"
    DEPENDS histream_voxelrt_shaders histream_voxeleb_shaders histream_raytracing_shaders
)
if (ENGINE_ENABLE_FACET)
    add_dependencies(histream_core_resources histream_facetrt_shaders histream_faceteb_shaders)
endif ()
add_dependencies(${PROJNAME} histream_core_resources)
# Extensions may stage from files generated by their own linked build targets.
add_custom_target(histream_runtime_resources ALL
    ${STREAM_ENGINE_EXTENSION_RUNTIME_COPY}
    DEPENDS ${PROJNAME})

_finalize_target(${PROJNAME})
if (UNIX)
    set_target_properties(${PROJNAME} PROPERTIES SUFFIX "")
endif ()
