# 按运行时布局暂存着色器：共享文件位于根目录，各模型入口位于同名子目录，保证相对包含路径一致。

# 递归收集源路径及带 PREFIX 的部署名，按相同顺序追加到父作用域的两张列表。
function(histream_shader_files SOURCE PREFIX)
    file(GLOB_RECURSE FILES CONFIGURE_DEPENDS LIST_DIRECTORIES false
         RELATIVE "${SOURCE}" "${SOURCE}/*")
    foreach (FILE IN LISTS FILES)
        list(APPEND HISTREAM_SHADER_INPUTS "${SOURCE}/${FILE}")
        list(APPEND HISTREAM_SHADER_NAMES "${PREFIX}${FILE}")
    endforeach ()
    set(HISTREAM_SHADER_INPUTS "${HISTREAM_SHADER_INPUTS}" PARENT_SCOPE)
    set(HISTREAM_SHADER_NAMES "${HISTREAM_SHADER_NAMES}" PARENT_SCOPE)
endfunction()

histream_shader_files("${ENGINE_SOURCE_DIR}/shared/shader/histream" "")
# Cross-scale single-source headers share the staged include root with HiStream.
list(APPEND HISTREAM_SHADER_INPUTS "${ENGINE_SOURCE_DIR}/shared/shader/physical_budget.h")
list(APPEND HISTREAM_SHADER_NAMES "physical_budget.h")
foreach (MODE IN ITEMS facetrt faceteb voxelrt voxeleb raytracing)
    histream_shader_files("${ENGINE_SOURCE_DIR}/${MODE}/shader" "${MODE}/")
endforeach ()
histream_shader_files("${ENGINE_SOURCE_DIR}/examples/histream/shader" "cases/")

# The list of relative filenames identifies the staging layout. configure_file
# makes CMake automatically restage edited files before compiling their SPIR-V.
string(SHA256 HISTREAM_SHADER_LAYOUT "${HISTREAM_SHADER_NAMES}")
set(HISTREAM_SHADER_SOURCE_DIR "${CMAKE_CURRENT_BINARY_DIR}/shader-source/${HISTREAM_SHADER_LAYOUT}")
foreach (INPUT NAME IN ZIP_LISTS HISTREAM_SHADER_INPUTS HISTREAM_SHADER_NAMES)
    configure_file("${INPUT}" "${HISTREAM_SHADER_SOURCE_DIR}/${NAME}" COPYONLY)
endforeach ()
