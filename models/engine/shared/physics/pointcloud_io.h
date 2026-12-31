// ==========================================================================
// 文件：pointcloud_io.h
// 功能：主动传感器（激光雷达、毫米波雷达）共用的产品写出：LAS 1.2 点云（点格式 1，可选 EPSG GeoKey）、
//   单波段 float32 TIFF（距离–方位图等栅格）、JSON 字符串转义与 UTF-8 路径字符串。
// 约定：LAS 坐标为绝对坐标（X = 东、Y = 北、Z = 高，m），量化 1 mm，偏移取 origin 的整数米。
// 调用方：shared/physics/lidar.cpp、shared/physics/mmwave_radar.cpp。
// ==========================================================================

#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace histream::pointcloud {

struct LasPoint {
    double x{0.0}, y{0.0}, z{0.0};  // 东、北、高（绝对坐标，m）
    double gpsTime{0.0};
    std::uint16_t intensity{0};
    std::uint8_t returnNumber{1}, returnCount{1};
    std::uint8_t scanDirection{1}, edge{0};
    std::uint8_t classification{1};
    std::int8_t scanAngleRank{0};
    std::uint8_t userData{0};
    std::uint16_t source{1};
};

class LasWriter {
public:
    // origin：坐标偏移基准（取整数米）；epsg > 0 时写 GeoKeyDirectoryTag（米制投影坐标系）。
    // systemId：头文件 System Identifier（≤31 字节）。errorPrefix：异常信息前缀。
    LasWriter(const std::filesystem::path& path, const std::array<double, 3>& origin, int epsg,
              const std::string& systemId, const std::string& errorPrefix);
    void write(const std::vector<LasPoint>& points);
    void close();

    // 返回当前已写入的点记录总数。
    long long count() const { return static_cast<long long>(m_count); }
    // 读取按回波序号累计的五档点数。
    const std::array<std::uint64_t, 5>& byReturn() const { return m_byReturn; }
    // 读取按 LAS 分类码累计的 256 档点数。
    const std::array<std::uint64_t, 256>& byClass() const { return m_byClass; }
    // 返回各坐标轴最小值，空点云以原点代替。
    std::array<double, 3> minimum() const { return m_count ? m_min : std::array<double, 3>{0, 0, 0}; }
    // 返回各坐标轴最大值，空点云以原点代替。
    std::array<double, 3> maximum() const { return m_count ? m_max : std::array<double, 3>{0, 0, 0}; }

private:
    void writeHeader();

    std::filesystem::path m_path;
    std::string m_systemId;
    std::string m_errorPrefix;
    std::ofstream m_file;
    std::vector<char> m_vlr;
    std::uint32_t m_vlrCount{0};
    std::array<double, 3> m_offset{};
    std::array<double, 3> m_min{1e300, 1e300, 1e300}, m_max{-1e300, -1e300, -1e300};
    std::array<std::uint64_t, 5> m_byReturn{};
    std::array<std::uint64_t, 256> m_byClass{};
    std::uint64_t m_count{0};
};

// 写单波段 float32 TIFF（无压缩、单条带、行主序，第 0 行在图像顶部）。失败抛异常。
void writeFloatTiff(const std::filesystem::path& path, int width, int height, const std::vector<float>& data);

std::string jsonString(const std::string& text);
std::string pathString(const std::filesystem::path& p);

// ASPRS 分类（LAS 1.2）：表面类别（mw3d::SurfaceKind 编码：0 土壤 1 植被 2 水 3 建筑 4 木质 5 金属 6 其他）
// → 9 水体、2 地面（地面网格或土壤）、3/4/5 低/中/高植被（离地 <0.5 / <2 / ≥2 m）、6 建筑、1 其他。
inline std::uint8_t asprsClass(int kind, bool ground, double heightAboveGround)
{
    if (kind == 2) return 9;
    if (ground || kind == 0) return 2;
    if (kind == 1 || kind == 4) return heightAboveGround < 0.5 ? 3 : (heightAboveGround < 2.0 ? 4 : 5);
    if (kind == 3) return 6;
    return 1;
}

// 将单个字段的内存字节顺序追加到二进制记录缓冲。
template <class T>
void appendBytes(std::vector<char>& out, const T& value)
{
    const char* p = reinterpret_cast<const char*>(&value);
    out.insert(out.end(), p, p + sizeof(T));
}

}  // namespace histream::pointcloud
