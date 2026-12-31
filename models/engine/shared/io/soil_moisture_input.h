// 三维 JSON/XML 工程导入边界。物理模块只接收体积分数，不根据数值大小推断单位。
#pragma once

#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace stream_engine::soil_input {

// 仅缺失标记的历史工程允许迁移材料和光谱中的百分数；空标记不是缺失。
inline bool legacy(const char* unit)
{
    if (!unit) return true;
    if (std::string(unit) != "m3/m3")
        throw std::runtime_error("soilMoistureUnit must be m3/m3 (e.g. SMC=0.25)");
    return false;
}

// 旧工程也可能以字符串存数值。要求整串都是数字，不能把带 % 的文本当成体积分数。
inline double parse(const std::string& text, const std::string& field)
{
    std::istringstream input(text);
    double value{};
    if (!(input >> value) || !(input >> std::ws).eof())
        throw std::runtime_error(field + " must be a numeric volumetric fraction in m3/m3");
    return value;
}

// 0 和 1 都是合法体积分数。旧数据迁移只在导入时进行，并留下原值与字段位置。
inline double fraction(double value, bool allowLegacy, const std::string& field)
{
    if (value >= 0.0 && value <= 1.0) return value;
    if (allowLegacy && value > 1.0 && value <= 100.0) {
        const double converted = value / 100.0;
        std::cerr << "warning: legacy " << field << '=' << value << "% imported as "
                  << converted << " m3/m3; save with soilMoistureUnit=m3/m3\n";
        return converted;
    }
    throw std::runtime_error(field + " must be in [0,1] m3/m3 (e.g. 0.25)");
}

} // namespace stream_engine::soil_input
