// ==========================================================================
// 文件：pointcloud_io.cpp
// 功能：主动传感器共用产品写出实现，见 pointcloud_io.h。
// ==========================================================================

#include "pointcloud_io.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <stdexcept>

namespace histream::pointcloud {
namespace {
constexpr double kScale = 0.001;
}

// 打开二进制点云文件，设置坐标偏移和可选的投影参考。
LasWriter::LasWriter(const std::filesystem::path& path, const std::array<double, 3>& origin, int epsg,
                     const std::string& systemId, const std::string& errorPrefix)
    : m_path(path), m_systemId(systemId), m_errorPrefix(errorPrefix)
{
    m_file.open(path, std::ios::binary | std::ios::trunc);
    if (!m_file) throw std::runtime_error(m_errorPrefix + ": cannot write " + pathString(path));
    m_offset = {std::round(origin[0]), std::round(origin[1]), std::round(origin[2])};
    if (epsg > 0) {
        // GeoKeyDirectoryTag（LASF_Projection / 34735）：投影坐标系 EPSG + 米。
        const std::uint16_t keys[] = {1, 1, 0, 4,
                                      1024, 0, 1, 1,                                    // GTModelType = projected
                                      1025, 0, 1, 1,                                    // GTRasterType = PixelIsArea
                                      3072, 0, 1, static_cast<std::uint16_t>(epsg),    // ProjectedCSType
                                      3076, 0, 1, 9001};                                // ProjLinearUnits = metre
        appendBytes(m_vlr, static_cast<std::uint16_t>(0));
        char user[16] = "LASF_Projection";
        m_vlr.insert(m_vlr.end(), user, user + 16);
        appendBytes(m_vlr, static_cast<std::uint16_t>(34735));
        appendBytes(m_vlr, static_cast<std::uint16_t>(sizeof(keys)));
        char description[32] = "GeoKeyDirectoryTag";
        m_vlr.insert(m_vlr.end(), description, description + 32);
        for (std::uint16_t k : keys) appendBytes(m_vlr, k);
        m_vlrCount = 1;
    }
    writeHeader();
    if (!m_vlr.empty()) m_file.write(m_vlr.data(), static_cast<std::streamsize>(m_vlr.size()));
}

// 按 LAS 点记录格式量化坐标并累计分类、回波和范围统计。
void LasWriter::write(const std::vector<LasPoint>& points)
{
    std::vector<char> buffer;
    buffer.reserve(points.size() * 28U);
    const auto quant = [](double value, double offset) {
        return static_cast<std::int32_t>(std::clamp(std::llround((value - offset) / kScale),
            static_cast<long long>(std::numeric_limits<std::int32_t>::min()),
            static_cast<long long>(std::numeric_limits<std::int32_t>::max())));
    };
    for (const auto& p : points) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        appendBytes(buffer, quant(p.x, m_offset[0]));
        appendBytes(buffer, quant(p.y, m_offset[1]));
        appendBytes(buffer, quant(p.z, m_offset[2]));
        appendBytes(buffer, p.intensity);
        const std::uint8_t bits = static_cast<std::uint8_t>((p.returnNumber & 7U) | ((p.returnCount & 7U) << 3U) |
                                                            ((p.scanDirection & 1U) << 6U) | ((p.edge & 1U) << 7U));
        appendBytes(buffer, bits);
        appendBytes(buffer, p.classification);
        appendBytes(buffer, p.scanAngleRank);
        appendBytes(buffer, p.userData);
        appendBytes(buffer, p.source);
        appendBytes(buffer, p.gpsTime);
        m_min = {std::min(m_min[0], p.x), std::min(m_min[1], p.y), std::min(m_min[2], p.z)};
        m_max = {std::max(m_max[0], p.x), std::max(m_max[1], p.y), std::max(m_max[2], p.z)};
        if (p.returnNumber >= 1 && p.returnNumber <= 5) ++m_byReturn[p.returnNumber - 1U];
        ++m_byClass[p.classification];
        ++m_count;
    }
    m_file.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    if (!m_file) throw std::runtime_error(m_errorPrefix + ": failed writing " + pathString(m_path));
}

// 回到文件起点更新最终头信息，关闭后检查写入是否成功。
void LasWriter::close()
{
    m_file.seekp(0);
    writeHeader();
    m_file.close();
    if (m_file.fail()) throw std::runtime_error(m_errorPrefix + ": failed to finalise " + pathString(m_path));
}

// 将点数、比例、偏移和包围盒编码为 LAS 文件头。
void LasWriter::writeHeader()
{
    std::vector<char> h;
    h.reserve(227);
    h.insert(h.end(), {'L', 'A', 'S', 'F'});
    appendBytes(h, static_cast<std::uint16_t>(0));  // file source ID
    appendBytes(h, static_cast<std::uint16_t>(0));  // global encoding（GPS 周内秒）
    h.insert(h.end(), 16, '\0');                    // GUID
    appendBytes(h, static_cast<std::uint8_t>(1));
    appendBytes(h, static_cast<std::uint8_t>(2));
    char system[32] = {};
    char software[32] = "stream-engine";
    std::snprintf(system, sizeof(system), "%s", m_systemId.c_str());
    h.insert(h.end(), system, system + 32);
    h.insert(h.end(), software, software + 32);
    // 2026-12-17：可复现构建约定 SOURCE_DATE_EPOCH（整数秒，存在且合法时取它的 UTC 日期），否则为当前日期（原行为）。
    std::time_t now = std::time(nullptr);
    if (const char* epoch = std::getenv("SOURCE_DATE_EPOCH"); epoch && *epoch) {
        char* end = nullptr;
        errno = 0;
        const long long seconds = std::strtoll(epoch, &end, 10);
        if (errno == 0 && end && *end == '\0' && seconds >= 0 && seconds <= 253402300799LL)  // ≤ 9999-12-31
            now = static_cast<std::time_t>(seconds);
    }
    std::tm utc{};
#if defined(_WIN32)
    gmtime_s(&utc, &now);
#else
    gmtime_r(&now, &utc);
#endif
    appendBytes(h, static_cast<std::uint16_t>(utc.tm_yday + 1));
    appendBytes(h, static_cast<std::uint16_t>(utc.tm_year + 1900));
    appendBytes(h, static_cast<std::uint16_t>(227));
    appendBytes(h, static_cast<std::uint32_t>(227 + m_vlr.size()));
    appendBytes(h, static_cast<std::uint32_t>(m_vlrCount));
    appendBytes(h, static_cast<std::uint8_t>(1));  // point data format 1
    appendBytes(h, static_cast<std::uint16_t>(28));
    appendBytes(h, static_cast<std::uint32_t>(std::min<std::uint64_t>(m_count, 0xffffffffULL)));
    for (auto n : m_byReturn) appendBytes(h, static_cast<std::uint32_t>(std::min<std::uint64_t>(n, 0xffffffffULL)));
    for (int k = 0; k < 3; ++k) appendBytes(h, kScale);
    for (int k = 0; k < 3; ++k) appendBytes(h, m_offset[k]);
    const auto lo = minimum(), hi = maximum();
    for (int k = 0; k < 3; ++k) { appendBytes(h, hi[k]); appendBytes(h, lo[k]); }
    m_file.write(h.data(), static_cast<std::streamsize>(h.size()));
}

// 校验影像尺寸与样本数量，将浮点产品写成 TIFF。
void writeFloatTiff(const std::filesystem::path& path, int width, int height, const std::vector<float>& data)
{
    if (width <= 0 || height <= 0 || data.size() < static_cast<std::size_t>(width) * static_cast<std::size_t>(height))
        throw std::runtime_error("TIFF: invalid raster size for " + pathString(path));
    const std::uint32_t imageBytes = static_cast<std::uint32_t>(static_cast<std::uint64_t>(width) * height * 4U);
    std::vector<char> out;
    // 头：II*\0 + IFD 偏移（紧跟图像数据之后）。
    out.insert(out.end(), {'I', 'I', 42, 0});
    const std::uint32_t ifdOffset = 8U + imageBytes;
    appendBytes(out, ifdOffset);
    const char* raw = reinterpret_cast<const char*>(data.data());
    out.insert(out.end(), raw, raw + imageBytes);
    struct Entry { std::uint16_t tag, type; std::uint32_t count, value; };
    const Entry entries[] = {
        {256, 4, 1, static_cast<std::uint32_t>(width)},   // ImageWidth
        {257, 4, 1, static_cast<std::uint32_t>(height)},  // ImageLength
        {258, 3, 1, 32},                                  // BitsPerSample
        {259, 3, 1, 1},                                   // Compression = none
        {262, 3, 1, 1},                                   // Photometric = BlackIsZero
        {273, 4, 1, 8},                                   // StripOffsets
        {277, 3, 1, 1},                                   // SamplesPerPixel
        {278, 4, 1, static_cast<std::uint32_t>(height)},  // RowsPerStrip
        {279, 4, 1, imageBytes},                          // StripByteCounts
        {284, 3, 1, 1},                                   // PlanarConfiguration = chunky
        {339, 3, 1, 3},                                   // SampleFormat = IEEE float
    };
    appendBytes(out, static_cast<std::uint16_t>(sizeof(entries) / sizeof(entries[0])));
    for (const auto& e : entries) {
        appendBytes(out, e.tag);
        appendBytes(out, e.type);
        appendBytes(out, e.count);
        if (e.type == 3) {  // SHORT：左对齐到 4 字节值域
            appendBytes(out, static_cast<std::uint16_t>(e.value));
            appendBytes(out, static_cast<std::uint16_t>(0));
        } else {
            appendBytes(out, e.value);
        }
    }
    appendBytes(out, static_cast<std::uint32_t>(0));  // 无下一个 IFD
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) throw std::runtime_error("TIFF: cannot write " + pathString(path));
    file.write(out.data(), static_cast<std::streamsize>(out.size()));
    file.close();
    if (file.fail()) throw std::runtime_error("TIFF: failed writing " + pathString(path));
}

// 为 JSON 字符串添加引号并转义控制字符与特殊字符。
std::string jsonString(const std::string& text)
{
    std::string out = "\"";
    for (unsigned char c : text) {
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
            else out += static_cast<char>(c);
        }
    }
    return out + "\"";
}

// 导出 UTF-8 路径文本，供产品清单和错误诊断使用。
std::string pathString(const std::filesystem::path& p)
{
    const auto u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

}  // namespace histream::pointcloud
