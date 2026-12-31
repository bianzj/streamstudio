# 按相对路径覆盖部署树中的同名着色器，保留源目录中不存在的其他部署文件。
file(GLOB_RECURSE SOURCES LIST_DIRECTORIES false RELATIVE "${SOURCE}" "${SOURCE}/*")
foreach(FILE IN LISTS SOURCES)
    get_filename_component(DIRECTORY "${DESTINATION}/${FILE}" DIRECTORY)
    file(MAKE_DIRECTORY "${DIRECTORY}")
    configure_file("${SOURCE}/${FILE}" "${DESTINATION}/${FILE}" COPYONLY)
endforeach()
