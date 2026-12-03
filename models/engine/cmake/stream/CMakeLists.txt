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
        "${ENGINE_SOURCE_DIR}/cli/stream_main.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/assimilation.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/config.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/image.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/inversion.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/thermal_view.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/thermal_vulkan.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/forcing/era5.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/forcing/forcing_metadata.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/forcing/forcing_resample.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/forcing/forcing_source.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/forcing/pixel_forcing.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/forcing/station_source.cpp"
        "${ENGINE_SOURCE_DIR}/shared/io/utc.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/canopy.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/effective_lai.cpp"        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/optics.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/radiosity.cpp"        "${ENGINE_SOURCE_DIR}/shared/imaging/classes.cpp"
        "${ENGINE_SOURCE_DIR}/shared/io/raster.cpp")

# Vulkan accelerator for the pixel imaging stage. It is band-driven: bands in 3-20 um are synthesised on the GPU,
# every other band (and the energy balance, inversion and assimilation) stays on the CPU. On by default so a
# release build never silently loses it; -DSTREAM_ENABLE_VULKAN=OFF is the explicit opt-out.
option(STREAM_ENABLE_VULKAN "Build the Vulkan accelerator of the pixel imaging stage (bands 3-20 um)" ON)
if (STREAM_ENABLE_VULKAN)
    message(STATUS "STREAM pixel Vulkan accelerator: ON (STREAM_ENABLE_VULKAN=OFF to opt out)")
    find_package(Vulkan REQUIRED)
    find_program(STREAM_GLSLC NAMES glslc HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin" REQUIRED)
    set(STREAM_VULKAN_GENERATED "${CMAKE_CURRENT_BINARY_DIR}/generated")
    set(STREAM_THERMAL_SPIRV "${STREAM_VULKAN_GENERATED}/thermal_observation_spv.inc")
    add_custom_command(OUTPUT "${STREAM_THERMAL_SPIRV}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${STREAM_VULKAN_GENERATED}"
        COMMAND "${STREAM_GLSLC}" --target-env=vulkan1.1 -O -mfmt=c
                "${ENGINE_SOURCE_DIR}/shared/shader/stream/thermal_observation.comp" -o "${STREAM_THERMAL_SPIRV}"
        DEPENDS "${ENGINE_SOURCE_DIR}/shared/shader/stream/thermal_observation.comp"
        VERBATIM)
    add_custom_target(stream_thermal_shader DEPENDS "${STREAM_THERMAL_SPIRV}")
    add_executable(stream_thermal_vulkan_check EXCLUDE_FROM_ALL "${ENGINE_SOURCE_DIR}/tests/stream/thermal_vulkan_check.cpp" "${ENGINE_SOURCE_DIR}/shared/imaging/thermal_vulkan.cpp")
    if (MSVC)
        target_compile_options(stream_thermal_vulkan_check PRIVATE /utf-8)
    endif ()
    set_target_properties(stream_thermal_vulkan_check PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/$<CONFIG>/")
    foreach (target stream_pixel stream_thermal_vulkan_check)
        add_dependencies(${target} stream_thermal_shader)
        target_include_directories(${target} PRIVATE "${STREAM_VULKAN_GENERATED}" ${Vulkan_INCLUDE_DIRS})
        target_compile_definitions(${target} PRIVATE STREAM_PIXEL_VULKAN=1 NOMINMAX)
        if (CMAKE_DL_LIBS)
            target_link_libraries(${target} PRIVATE ${CMAKE_DL_LIBS})
        endif ()
    endforeach ()
else ()
    message(STATUS "STREAM pixel Vulkan accelerator: OFF (explicit opt-out)")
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
# Not part of the default build; tools/test-stream-jacobian.py builds and runs it.
add_executable(stream_jacobian_check EXCLUDE_FROM_ALL
        "${ENGINE_SOURCE_DIR}/tests/stream/jacobian_check.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/canopy.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/energy.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/heat_conduction.cpp"
        "${ENGINE_SOURCE_DIR}/shared/imaging/physics/radiosity.cpp"
        "${ENGINE_SOURCE_DIR}/pixeleb/shortwave.cpp")
target_include_directories(stream_jacobian_check PRIVATE "${ENGINE_SOURCE_DIR}")
target_compile_features(stream_jacobian_check PRIVATE cxx_std_20)
set_target_properties(stream_jacobian_check PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tests/$<CONFIG>/")
if (MSVC)
    target_compile_options(stream_jacobian_check PRIVATE /utf-8 /bigobj /wd4244 /wd4267 /wd4305 /wd4996)
    target_compile_definitions(stream_jacobian_check PRIVATE NOMINMAX _USE_MATH_DEFINES)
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
        COMMENT "Deploying STREAM coefficients and class table"
        VERBATIM)
add_dependencies(stream_pixel stream_runtime_resources)
