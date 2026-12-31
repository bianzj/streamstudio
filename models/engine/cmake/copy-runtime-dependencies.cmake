# 将运行依赖复制到绝对路径，排除符号与链接中间文件；指定锁路径时串行化复制。
if(NOT DEFINED SOURCE_DIR OR NOT IS_DIRECTORY "${SOURCE_DIR}")
    message(FATAL_ERROR "Runtime dependency source directory is missing: ${SOURCE_DIR}")
endif()
if(NOT DEFINED DESTINATION_DIR OR NOT IS_ABSOLUTE "${DESTINATION_DIR}")
    message(FATAL_ERROR "Runtime dependency destination must be an absolute path")
endif()

if(DEFINED LOCK_PATH)
    file(LOCK "${LOCK_PATH}" GUARD PROCESS TIMEOUT 300)
endif()

file(COPY "${SOURCE_DIR}/" DESTINATION "${DESTINATION_DIR}"
    PATTERN "*.pdb" EXCLUDE
    PATTERN "*.lib" EXCLUDE
    PATTERN "*.exp" EXCLUDE
    PATTERN "*.ilk" EXCLUDE)
