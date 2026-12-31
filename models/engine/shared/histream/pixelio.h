// ==========================================================================
// 文件：pixelio.h
// 功能：Pixelio —— 像元级数据容器的占位类，仅保留空构造函数。
// 与其他文件：仅被 pixelio.cpp 包含，工程中没有其他引用（InstanceIO / MeshIO 才是实际使用的
//   数据容器）；Pixelio 类体未使用所包含的 structs_cg.h 和 structs.h 中的类型。
// ==========================================================================

//
// Created by admin on 2024/1/28.
//

#ifndef FIELD_PIXELIO_H
#define FIELD_PIXELIO_H


#include "structs_cg.h"
#include "structs.h"

class Pixelio {
public:
// 允许实例化旧接口的占位类型，不分配像元存储。
Pixelio(){};





};


#endif //FIELD_PIXELIO_H
