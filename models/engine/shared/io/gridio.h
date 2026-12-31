// ==========================================================================
// 文件：gridio.h
// 功能：GridIO 类的声明。当前仅是一个空类（仅保留构造函数），只包含 structs.h
// 主要模块：
//   1. GridIO：仅保留默认构造接口，不提供网格读写方法，当前引擎内未见实例化。
// 与其他文件的关系：gridio.cpp 仅包含本头文件；其余 IO 类见 raytracing/voxelrt/voxeleb 的 *io.h
// ==========================================================================

//
// Created by admin on 2024/1/28.
//

#ifndef FIELD_GRIDIO_H
#define FIELD_GRIDIO_H

#include "../histream/structs.h"

class GridIO {

public:
    // 保留旧网格接口的构造方式，不分配栅格数据。
    GridIO(){};


};


#endif //FIELD_GRIDIO_H
