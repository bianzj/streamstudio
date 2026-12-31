# 构建 PixelRT/PixelEB 静态库，可选嵌入 Vulkan 成像和能量核；系数与地类表另部署至 stream-defined。
cmake_minimum_required(VERSION 3.20)
project(stream LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Pixel solvers link into stream-engine. Their input tables deploy to stream-defined/.


add_library(stream_pixel STATIC
        "${ENGINE_SOURCE_DIR}/pixelrt/pixelrtio.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/pixeleb.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/pixelebio.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/energy.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/heat_conduction.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/shortwave.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/structured_shortwave.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/urban_energy.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/cone_energy.cpp"
        "${ENGINE_SOURCE_DIR}/cli/stream_main.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/assimilation.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/config.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/image.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/inversion.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/thermal_view.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/pixel_vulkan.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/vulkan_compute.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/energy_gpu.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/energy_validate.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/forcing/era5.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/forcing/forcing_metadata.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/forcing/forcing_resample.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/forcing/forcing_source.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/forcing/pixel_forcing.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/forcing/station_source.cpp"
        "${ENGINE_SOURCE_DIR}/shared/io/utc.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/canopy.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/optics.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/radiosity.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/structured_canopy.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/urban.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/terrain_cones.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/urban_scene.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/classes.cpp"
        "${ENGINE_SOURCE_DIR}/shared/io/raster.cpp")

# GPU 版像元成像（2026-12-11 像元引擎完整 GPU 版本）：pixel_imaging.comp 在 GPU 上算逐像元物理（单源核 pixel_canopy.h），
# CPU（OpenMP）为回退。缺省编译进引擎；-DSTREAM_ENABLE_VULKAN=OFF 为显式关闭（只剩 CPU）。
option(STREAM_ENABLE_VULKAN "Build the Vulkan (GPU) pixel imaging stage" ON)
if (STREAM_ENABLE_VULKAN)
    message(STATUS "STREAM pixel Vulkan: ON (STREAM_ENABLE_VULKAN=OFF to opt out)")
    find_package(Vulkan REQUIRED)
    find_program(STREAM_GLSLC NAMES glslc HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin" REQUIRED)
    set(STREAM_VULKAN_GENERATED "${CMAKE_CURRENT_BINARY_DIR}/generated")
    # 四个管线（PX_KERNEL 0 均质、1 垄行 / 树冠、2 城市、3 统计锥），都用 -O（-O0 的 SPIR-V 驱动编译慢到不可用）。
    set(STREAM_PIXEL_SPIRV "")
    foreach (kernel 0 1 2 3)
        set(level -O)
        set(output "${STREAM_VULKAN_GENERATED}/pixel_imaging_${kernel}_spv.inc")
        add_custom_command(OUTPUT "${output}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${STREAM_VULKAN_GENERATED}"
            COMMAND "${STREAM_GLSLC}" --target-env=vulkan1.1 ${level} -mfmt=c -DPX_KERNEL=${kernel}
                    "${ENGINE_SOURCE_DIR}/shared/shader/stream/pixel_imaging.comp" -o "${output}"
            DEPENDS "${ENGINE_SOURCE_DIR}/shared/shader/stream/pixel_imaging.comp"
                    "${ENGINE_SOURCE_DIR}/shared/shader/stream/pixel_canopy.h"
                    "${ENGINE_SOURCE_DIR}/shared/shader/stream/pixel_structured.h"
                    "${ENGINE_SOURCE_DIR}/shared/shader/stream/pixel_urban.h"
                    "${ENGINE_SOURCE_DIR}/shared/shader/stream/pixel_cones.h"
            VERBATIM)
        list(APPEND STREAM_PIXEL_SPIRV "${output}")
    endforeach ()
    add_custom_target(stream_pixel_shader DEPENDS ${STREAM_PIXEL_SPIRV})
    # 像元 EB 的 GPU 核（2026-12-12：单精度，单源核 pixel_energy.h 以 GLSL float 实例化）。
    # 四组分与城市能量核，以及输入准备和气象处理核，分别生成可内嵌的 SPIR-V 数组。
    set(STREAM_ENERGY_SPIRV "")
    foreach (shader pixel_energy pixel_urban_energy pixel_energy_prep pixel_energy_meteo)
        set(output "${STREAM_VULKAN_GENERATED}/${shader}_spv.inc")
        add_custom_command(OUTPUT "${output}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${STREAM_VULKAN_GENERATED}"
            COMMAND "${STREAM_GLSLC}" --target-env=vulkan1.1 -O -mfmt=c
                    "${ENGINE_SOURCE_DIR}/shared/shader/stream/${shader}.comp" -o "${output}"
            DEPENDS "${ENGINE_SOURCE_DIR}/shared/shader/stream/${shader}.comp"
                    "${ENGINE_SOURCE_DIR}/shared/shader/stream/pixel_canopy.h"
                    "${ENGINE_SOURCE_DIR}/shared/shader/stream/pixel_energy.h"
                    "${ENGINE_SOURCE_DIR}/shared/shader/physical_budget.h"
                    "${ENGINE_SOURCE_DIR}/shared/shader/stream/pixel_structured.h"
                    "${ENGINE_SOURCE_DIR}/shared/shader/stream/pixel_shortwave.h"
                    "${ENGINE_SOURCE_DIR}/shared/shader/stream/pixel_solar.h"
                    "${ENGINE_SOURCE_DIR}/shared/shader/stream/pixel_meteo.h"
            VERBATIM)
        list(APPEND STREAM_ENERGY_SPIRV "${output}")
    endforeach ()
    add_custom_target(stream_energy_shader DEPENDS ${STREAM_ENERGY_SPIRV})
    add_dependencies(stream_pixel stream_energy_shader)
    # 像元 EB 的 GPU 核（float）与单源核 C++ double 实例化的对照 / 基准：stream_pixel_energy_gpu_check [像元数]。
    add_executable(stream_pixel_energy_gpu_check EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/stream/pixel_energy_gpu_check.cpp")
    target_include_directories(stream_pixel_energy_gpu_check PRIVATE "${ENGINE_SOURCE_DIR}")
    target_link_libraries(stream_pixel_energy_gpu_check PRIVATE stream_pixel GDAL::GDAL)
    set_target_properties(stream_pixel_energy_gpu_check PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/$<CONFIG>/")
    if (MSVC)
        target_compile_options(stream_pixel_energy_gpu_check PRIVATE /utf-8 /bigobj /openmp /wd4244 /wd4267 /wd4305 /wd4996)
        target_compile_definitions(stream_pixel_energy_gpu_check PRIVATE NOMINMAX _USE_MATH_DEFINES)
    endif ()
    # GPU 成像与单源核 double 实例化的对照（合成记录覆盖各分支）：stream_pixel_gpu_check [记录数]；退出码 = 超容差项数。
    add_executable(stream_pixel_gpu_check EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/stream/pixel_gpu_check.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/pixel_vulkan.cpp")
    target_include_directories(stream_pixel_gpu_check PRIVATE "${ENGINE_SOURCE_DIR}")
    if (MSVC)
        target_compile_options(stream_pixel_gpu_check PRIVATE /utf-8 /wd4244 /wd4267 /wd4305 /wd4996)
    endif ()
    set_target_properties(stream_pixel_gpu_check PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/$<CONFIG>/")
    foreach (target stream_pixel stream_pixel_gpu_check)
        add_dependencies(${target} stream_pixel_shader)
        target_include_directories(${target} PRIVATE "${STREAM_VULKAN_GENERATED}" ${Vulkan_INCLUDE_DIRS})
        target_compile_definitions(${target} PRIVATE STREAM_PIXEL_VULKAN=1 NOMINMAX _USE_MATH_DEFINES)
        if (CMAKE_DL_LIBS)
            target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
        endif ()
    endforeach ()
else ()
    message(STATUS "STREAM pixel Vulkan: OFF (explicit opt-out)")
    target_compile_definitions(stream_pixel PRIVATE STREAM_PIXEL_VULKAN=0)
endif ()
if (MSVC)
    target_compile_options(stream_pixel PRIVATE /utf-8 /bigobj /openmp /wd4244 /wd4267 /wd4305 /wd4996)
    target_compile_definitions(stream_pixel PRIVATE NOMINMAX _USE_MATH_DEFINES)
else ()
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(stream_pixel PRIVATE OpenMP::OpenMP_CXX)
endif ()

# Gradient regression test of the assimilation EB Jacobian (FIX 2026-11-24 M3): Ad dR/dLAI against finite differences.
# Not part of the default build; build it explicitly and run: stream_jacobian_check <stream-defined dir>.
add_executable(stream_jacobian_check EXCLUDE_FROM_ALL
        "${ENGINE_SOURCE_DIR}/tests/stream/jacobian_check.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/canopy.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/energy.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/heat_conduction.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/radiosity.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/structured_canopy.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/shortwave.cpp")
target_include_directories(stream_jacobian_check PRIVATE "${ENGINE_SOURCE_DIR}")
target_compile_features(stream_jacobian_check PRIVATE cxx_std_20)
set_target_properties(stream_jacobian_check PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/$<CONFIG>/")
if (MSVC)
    target_compile_options(stream_jacobian_check PRIVATE /utf-8 /bigobj /wd4244 /wd4267 /wd4305 /wd4996)
    target_compile_definitions(stream_jacobian_check PRIVATE NOMINMAX _USE_MATH_DEFINES)
endif ()

# TiRT parity (2026-12-06): every TiRT batch ported to the engine (T1 plane rows / crowns, T2 their energy-balance
# radiation budget, T3 rows / crowns on a slope, T3b statistical cone terrain, T4 urban optics and thermal, T5 urban
# energy balance) against reference values generated from the TiRT Python code (tools/tirt-parity/generate_t*.py ->
# tests/stream/data/tirt_parity_t*.txt; file headers record the TiRT commit and the SHA-256 of every TiRT file read).
# Not part of the default build. Run: stream_tirt_parity_check <tirt_parity_t*.txt>... [tolerance]; exit code = number of
# failed checks (unknown / malformed reference rows and reference files with no checked row count as failures).
# tools/tirt-parity/build-check.ps1 builds and runs the same physics sources without CMake.
add_executable(stream_tirt_parity_check EXCLUDE_FROM_ALL
        "${ENGINE_SOURCE_DIR}/tests/stream/tirt_parity_check.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/structured_canopy.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/canopy.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/radiosity.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/shortwave.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/structured_shortwave.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/urban.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/urban_energy.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/cone_energy.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/terrain_cones.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/energy.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/heat_conduction.cpp")
target_include_directories(stream_tirt_parity_check PRIVATE "${ENGINE_SOURCE_DIR}")
target_compile_features(stream_tirt_parity_check PRIVATE cxx_std_20)
set_target_properties(stream_tirt_parity_check PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/$<CONFIG>/")
if (MSVC)
    target_compile_options(stream_tirt_parity_check PRIVATE /utf-8 /openmp /wd4244 /wd4267 /wd4305 /wd4996)
    target_compile_definitions(stream_tirt_parity_check PRIVATE NOMINMAX _USE_MATH_DEFINES)
endif ()

# FIX(2026-11-21 B-S5): GDAL / netCDF are found through their CMake package configs on every platform (vcpkg on
# Windows, the system packages on Linux, e.g. Ubuntu libgdal-dev / libnetcdf-dev); a module / pkg-config fallback
# covers distributions that ship no config file.
find_package(GDAL CONFIG QUIET)
if (NOT TARGET GDAL::GDAL)
    find_package(GDAL REQUIRED)
endif ()
find_package(netCDF CONFIG QUIET)
if (TARGET netCDF::netcdf)
    set(STREAM_NETCDF_TARGET netCDF::netcdf)
else ()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(STREAM_NETCDF REQUIRED IMPORTED_TARGET netcdf)
    set(STREAM_NETCDF_TARGET PkgConfig::STREAM_NETCDF)
endif ()
target_link_libraries(stream_pixel PRIVATE GDAL::GDAL ${STREAM_NETCDF_TARGET} engine_solar engine_project engine_leaf_optics)

add_executable(stream_audit_numeric_check EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/stream/audit_numeric_check.cpp")
target_include_directories(stream_audit_numeric_check PRIVATE "${ENGINE_SOURCE_DIR}")
target_link_libraries(stream_audit_numeric_check PRIVATE stream_pixel GDAL::GDAL)
if (MSVC)
    target_compile_options(stream_audit_numeric_check PRIVATE /utf-8)
    target_compile_definitions(stream_audit_numeric_check PRIVATE NOMINMAX)
endif ()

# 2026-12-11 像元引擎完整 GPU 版本：单源核 pixel_canopy.h 的 C++ 实例化（pxd double、pxad Ad）与原实现逐位对照。
# 运行：stream_pixel_kernel_check [样本数]；退出码 = 不一致项数。
add_executable(stream_pixel_kernel_check EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/stream/pixel_kernel_check.cpp")
target_include_directories(stream_pixel_kernel_check PRIVATE "${ENGINE_SOURCE_DIR}")
target_link_libraries(stream_pixel_kernel_check PRIVATE stream_pixel GDAL::GDAL)
set_target_properties(stream_pixel_kernel_check PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/$<CONFIG>/")
if (MSVC)
    target_compile_options(stream_pixel_kernel_check PRIVATE /utf-8 /wd4244 /wd4267 /wd4305 /wd4996)
    target_compile_definitions(stream_pixel_kernel_check PRIVATE NOMINMAX _USE_MATH_DEFINES)
endif ()

# 2026-12-11 像元 EB 的 GPU 版本：单源核 pixel_energy.h 的 C++ double 实例化与 energy.cpp 逐位对照。
add_executable(stream_pixel_energy_check EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/stream/pixel_energy_check.cpp")
target_include_directories(stream_pixel_energy_check PRIVATE "${ENGINE_SOURCE_DIR}")
target_link_libraries(stream_pixel_energy_check PRIVATE stream_pixel GDAL::GDAL)
set_target_properties(stream_pixel_energy_check PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/$<CONFIG>/")
if (MSVC)
    target_compile_options(stream_pixel_energy_check PRIVATE /utf-8 /bigobj /wd4244 /wd4267 /wd4305 /wd4996)
    target_compile_definitions(stream_pixel_energy_check PRIVATE NOMINMAX _USE_MATH_DEFINES)
endif ()

# 2026-12-12 像元 EB 前置计算上 GPU：单源核 pixel_shortwave.h 的 C++ double 实例化与原短波实现逐位对照。
add_executable(stream_pixel_shortwave_check EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/stream/pixel_shortwave_check.cpp")
target_include_directories(stream_pixel_shortwave_check PRIVATE "${ENGINE_SOURCE_DIR}")
target_link_libraries(stream_pixel_shortwave_check PRIVATE stream_pixel GDAL::GDAL)
set_target_properties(stream_pixel_shortwave_check PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/$<CONFIG>/")
if (MSVC)
    target_compile_options(stream_pixel_shortwave_check PRIVATE /utf-8 /bigobj /wd4244 /wd4267 /wd4305 /wd4996)
    target_compile_definitions(stream_pixel_shortwave_check PRIVATE NOMINMAX _USE_MATH_DEFINES)
endif ()

# 基准：统计锥 EB 每像元时次的 CPU 准备耗时（几何、短波、长波算子；2026-12-12）。
add_executable(stream_cone_prep_bench EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/stream/cone_prep_bench.cpp")
target_include_directories(stream_cone_prep_bench PRIVATE "${ENGINE_SOURCE_DIR}")
target_link_libraries(stream_cone_prep_bench PRIVATE stream_pixel GDAL::GDAL)
set_target_properties(stream_cone_prep_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/$<CONFIG>/")
if (MSVC)
    target_compile_options(stream_cone_prep_bench PRIVATE /utf-8 /bigobj /wd4244 /wd4267 /wd4305 /wd4996)
    target_compile_definitions(stream_cone_prep_bench PRIVATE NOMINMAX _USE_MATH_DEFINES)
endif ()

# 单源核对照程序的 CPU 输出指纹（tests/stream/reference_record.h）：缺省放在源码的 tests/stream/data。
foreach (check stream_pixel_kernel_check stream_pixel_energy_check stream_pixel_shortwave_check)
    target_compile_definitions(${check} PRIVATE STREAM_CHECK_DATA_DIR="${ENGINE_SOURCE_DIR}/tests/stream/data")
endforeach ()

add_custom_target(stream_runtime_resources
        COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${ENGINE_SOURCE_DIR}/resources/stream"
                "${OUTPUT_PATH}/$<CONFIG>/stream-defined"
        COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${ENGINE_SOURCE_DIR}/resources/shared"
                "${OUTPUT_PATH}/$<CONFIG>/stream-defined"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ENGINE_SOURCE_DIR}/shared/optics/optipar_new.csv"
                "${OUTPUT_PATH}/$<CONFIG>/stream-defined/optipar_new.csv"
        # 沙漠（IGBP 16）与冰雪（15）的地面波谱取自波谱库，classes.json 的 ground.spectrum 引用 spectra/ 下的同名文件。
        COMMAND ${CMAKE_COMMAND} -E make_directory "${OUTPUT_PATH}/$<CONFIG>/stream-defined/spectra"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ENGINE_SOURCE_DIR}/../../assets/spectral-library/sand_desert_dune.txt"
                "${ENGINE_SOURCE_DIR}/../../assets/spectral-library/sand_desert_dark.txt"
                "${ENGINE_SOURCE_DIR}/../../assets/spectral-library/snow_medium_grain.txt"
                "${OUTPUT_PATH}/$<CONFIG>/stream-defined/spectra"
        COMMENT "Deploying STREAM coefficients and class table"
        VERBATIM)
add_dependencies(stream_pixel stream_runtime_resources)
