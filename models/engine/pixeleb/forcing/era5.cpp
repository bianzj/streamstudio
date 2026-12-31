// ==========================================================================
// 文件：era5.cpp
// 功能：气象强迫网格数据包（ERA5 / ERA5-Land 及其他规则经纬网 NetCDF）的登记、读取与插值
// 主要模块：
//   1. NetCDF 访问封装：NcFile（RAII）、时间单位解析、规则坐标轴 Axis、文件扫描 scanFile、
//      变量布局 layoutOf、按窗口读帧 readFrame
//   2. 数据包登记：registerPack（ERA5，kind=stream-era5-pack）、
//      registerForcingPack（元数据驱动，kind=stream-forcing-pack），写索引 JSON
//   3. Pack::open：读索引、确定元数据、校验文件并建立“变量 → 时刻 → 文件/时间下标”表
//   4. 覆盖检查：covers / channelCovers / leadHours / available
//   5. 加载：load（行/列窗口）→ ERA5 原路径逐帧读入，或 loadGeneric 按元数据换算、重采样、标准化
//   6. 取值：weights（双线性权重）、sample / at（NaN 感知加权）、hourlyFlux（累积通量 → W m-2）
// 数据流：NetCDF + 索引 JSON → Pack.load 读入窗口内逐小时场（float，NaN=缺测）→
//   pixel_forcing 用 weights/at/hourlyFlux 取像元强迫 → EB 能量平衡求解
// 约定：时间为自 1970-01-01 UTC 起的整小时数；标准量为 ERA5 命名、SI 单位；
//   ERA5 的 ssrd/strd 是逐小时累积（J m-2），ERA5-Land 自 00 UTC 累积，hourlyFlux 统一转为 W m-2
// 注意：恒等 ERA5 布局（generic_=false）走原读取路径，结果与引入元数据层前逐位一致；
//   元数据路径要求记录在整点（亚小时数据需先重采样）
// 与其他文件：forcing_metadata.h（元数据与标准化）、forcing_resample.h（通量重采样）、
//   forcing_source.h（接口）、utc.h（时间换算）、pixel_forcing.cpp（调用方）
// ==========================================================================

#include "era5.h"
#include "../../shared/imaging/physics/pixel_kernels.h"
#include "forcing_resample.h"
#include "../../shared/io/utc.h"
#include "../../shared/io/raster.h"

#include <cpl_json.h>
#include <netcdf.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace stream::era5 {
namespace {

namespace fs = std::filesystem;
constexpr float kMissing = std::numeric_limits<float>::quiet_NaN();

// 作用：把 fs::path 转成 netCDF 能打开的本地路径字符串。
// 说明：Windows 下 netCDF 走 ANSI 代码页，含非 ASCII 字符的路径改用 8.3 短文件名；
// 拿不到纯 ASCII 短名时直接报错，提示用户把数据移到英文路径。其余平台原样返回。
std::string nativePath(const fs::path& path)
{
#ifdef _WIN32
    // netCDF opens files through the ANSI code page; non-ASCII paths go through their 8.3 short name.
    const std::wstring wide = path.wstring();
    if (std::all_of(wide.begin(), wide.end(), [](wchar_t c) { return c < 128; })) return path.string();
    const DWORD length = GetShortPathNameW(wide.c_str(), nullptr, 0);
    if (length > 0) {
        std::wstring shortPath(length, L'\0');
        const DWORD written = GetShortPathNameW(wide.c_str(), shortPath.data(), length);
        shortPath.resize(written);
        if (written > 0 && std::all_of(shortPath.begin(), shortPath.end(), [](wchar_t c) { return c < 128; }))
            return fs::path(shortPath).string();
    }
    throw std::runtime_error("ERA5 文件路径含非 ASCII 字符且系统未提供短文件名，请移到英文路径下：" + utf8FromPath(path));
#else
    return path.string();
#endif
}

// 模块：netCDF 文件的 RAII 封装（打开即校验，析构时关闭）。
// 提供：按名字/别名列表找变量、整变量读 double、读文本/数值属性、取维度名。
// 所有 nc_* 返回码在此处理：打开失败抛 runtime_error（提示 GRIB 需先转换）。
class NcFile {
public:
    // 以只读方式打开 NetCDF，记录原路径，便于后续错误定位。
    explicit NcFile(const fs::path& path) : path_(path)
    {
        const int status = nc_open(nativePath(path).c_str(), NC_NOWRITE, &id_);
        if (status != NC_NOERR)
            throw std::runtime_error("无法打开 ERA5 NetCDF（" + std::string(nc_strerror(status)) + "；GRIB 请先转换为 NetCDF）：" + utf8FromPath(path));
    }
    // 只关闭成功打开的文件，避免把无效句柄交给 NetCDF。
    ~NcFile() { if (id_ >= 0) nc_close(id_); }
    // 文件句柄独占；禁止拷贝构造以免重复关闭。
    NcFile(const NcFile&) = delete;
    // 禁止用其他文件对象覆盖当前持有的句柄。
    NcFile& operator=(const NcFile&) = delete;
    // 返回借用的文件编号，所有权仍在本对象。
    int id() const { return id_; }
    // 返回打开文件时记录的路径，用于诊断消息。
    const fs::path& path() const { return path_; }

    // 查找指定名称对应的变量编号，未命中时返回负值。
    int variable(const char* name) const
    {
        int varid = -1;
        return nc_inq_varid(id_, name, &varid) == NC_NOERR ? varid : -1;
    }
    // 按候选名的给定顺序匹配变量，优先采用首个存在的别名。
    template <size_t N>
    int firstVariable(const char* const (&names)[N]) const
    {
        for (const char* name : names) if (int varid = variable(name); varid >= 0) return varid;
        return -1;
    }
    // 按元数据中的名称顺序定位首个存在的 NetCDF 变量。
    int firstVariable(const std::vector<std::string>& names) const
    {
        for (const auto& name : names) if (int varid = variable(name.c_str()); varid >= 0) return varid;
        return -1;
    }
    // 枚举当前文件的变量名，以检查强迫映射是否有可用数据源。
    std::vector<std::string> allVariableNames() const
    {
        std::vector<std::string> names;
        int count = 0;
        nc_inq_nvars(id_, &count);
        for (int varid = 0; varid < count; ++varid) {
            char name[NC_MAX_NAME + 1] = {};
            nc_inq_varname(id_, varid, name);
            names.push_back(name);
        }
        return names;
    }
    // 由变量各维长度确定总元素数，将整个变量读取为连续数组。
    std::vector<double> readAll(int varid) const
    {
        int dimensions = 0;
        nc_inq_varndims(id_, varid, &dimensions);
        std::vector<int> dims(dimensions);
        nc_inq_vardimid(id_, varid, dims.data());
        size_t total = 1;
        for (int dim : dims) {
            size_t length = 0;
            nc_inq_dimlen(id_, dim, &length);
            total *= length;
        }
        std::vector<double> values(total);
        if (total && nc_get_var_double(id_, varid, values.data()) != NC_NOERR)
            throw std::runtime_error("读取 ERA5 坐标失败：" + utf8FromPath(path_));
        return values;
    }
    // 读取文本属性并区分字符数组和字符串类型，供时间单位等字段解析。
    std::string textAttribute(int varid, const char* name) const
    {
        nc_type type = NC_NAT;
        size_t length = 0;
        // 记录失败的时间属性名和文件路径，区分同一数据包中的不同来源。
        const auto attrError = [&] { return std::runtime_error("读取 NetCDF 时间属性 " + std::string(name) + " 失败：" + utf8FromPath(path_)); };
        const int status = nc_inq_att(id_, varid, name, &type, &length);
        if (status == NC_ENOTATT) return "";
        if (status != NC_NOERR) throw attrError();
        std::string text;
        if (type == NC_CHAR) {
            text.resize(length);
            if (nc_get_att_text(id_, varid, name, text.data()) != NC_NOERR) throw attrError();
        } else if (type == NC_STRING && length == 1) {
            char* value = nullptr;
            if (nc_get_att_string(id_, varid, name, &value) != NC_NOERR) throw attrError();
            if (value) text = value;
            nc_free_string(1, &value);
        } else throw attrError();
        while (!text.empty() && text.back() == '\0') text.pop_back();
        return text;
    }
    // 将数值属性读入 double；返回值表示 NetCDF 调用是否成功。
    bool numberAttribute(int varid, const char* name, double& value) const
    {
        return nc_get_att_double(id_, varid, name, &value) == NC_NOERR;
    }
    // 用维度编号取得名称，供坐标轴与变量布局匹配。
    std::string dimensionName(int dim) const
    {
        char name[NC_MAX_NAME + 1] = {};
        nc_inq_dimname(id_, dim, name);
        return name;
    }

private:
    fs::path path_;
    int id_ = -1;
};

// "hours since 1900-01-01 00:00:00.0" -> seconds per unit and Unix epoch offset.
// A11-3（2026-12-14）：offsetHours = 元数据 time.utcOffsetHours（本地时间 = UTC + offset，与站点源 parseTime 同一语义：
// 时间原点无时区时按本地时间解析，再减去偏移得 UTC）。原来固定传 0，网格数据的 utcOffsetHours 被静默忽略。
// 单位字符串自带时区（Z / UTC / GMT / ±hh[:mm]）时 parseForcingTimestamp 以显式时区为准，偏移不叠加。
// 返回：offsetHours 非 0 且单位字符串自带时区（偏移未生效）时为 true。offsetHours = 0 时与原来逐位相同。
bool timeUnits(const std::string& units, double& scale, double& epoch, double offsetHours = 0.0)
{
    const auto since = units.find(" since ");
    if (since == std::string::npos) throw std::runtime_error("无法识别 ERA5 时间单位：" + units);
    const std::string name = units.substr(0, since);
    scale = name.rfind("second", 0) == 0 ? 1.0 : name.rfind("minute", 0) == 0 ? 60.0 : name.rfind("hour", 0) == 0 ? 3600.0
          : name.rfind("day", 0) == 0 ? 86400.0 : 0.0;
    if (!scale) throw std::runtime_error("无法识别 ERA5 时间单位：" + units);
    const std::string_view reference = std::string_view(units).substr(since + 7);
    if (!parseForcingTimestamp(reference, offsetHours, true, epoch))
        throw std::runtime_error("无法识别 ERA5 时间单位：" + units);
    if (offsetHours == 0.0) return false;
    // 换一个缺省偏移（0）再解析：结果相同说明字符串自带时区。
    double plain = 0.0;
    return parseForcingTimestamp(reference, 0.0, true, plain) && plain == epoch;
}

// 模块：规则坐标轴（经度或纬度）。first 为首格点坐标（度），step 为间隔（度，纬度可为负，
// 即北→南存储），count 为格点数。
struct Axis {
    double first = 0, step = 0;
    int count = 0;
};

// 作用：由坐标变量的取值构造 Axis，并要求等间距（容差 1e-4 × max(1, |step|)）。
// 说明：规则经纬网是双线性插值与按下标取窗口的前提，不等间距直接报错。
Axis regularAxis(const std::vector<double>& values, const std::string& label, const fs::path& file)
{
    if (values.size() < 2) throw std::runtime_error("ERA5 " + label + " 至少需要 2 个格点：" + utf8FromPath(file));
    Axis axis{values[0], values[1] - values[0], static_cast<int>(values.size())};
    for (size_t index = 1; index < values.size(); ++index)
        if (std::abs(values[index] - values[index - 1] - axis.step) > 1e-4 * std::max(1.0, std::abs(axis.step)))
            throw std::runtime_error("ERA5 " + label + " 不是等间距网格：" + utf8FromPath(file));
    return axis;
}

// 比较轴长度、起点与步长，容许坐标元数据的微小舍入误差。
bool sameAxis(const Axis& a, const Axis& b) { return a.count == b.count && std::abs(a.first - b.first) < 1e-6 && std::abs(a.step - b.step) < 1e-6; }

// 模块：单个 NetCDF 文件的扫描结果（坐标轴、时间序列、包含的目标变量）。
// invariant：不随时间变化的变量（如地形位势 z），登记/读取时不按小时检查覆盖。
struct FileScan {
    Axis latitude, longitude;
    std::vector<int64_t> hours;  // per time index, hours since epoch
    std::vector<std::string> variables;
    std::vector<std::string> allNames;  // every variable of the file (for messages)
    std::set<std::string> invariant;
    // A11-3（2026-12-14）：utcOffsetHours 的处理：0 未用（偏移为 0 或无时间轴），1 已按偏移换算为 UTC，2 单位自带时区、偏移未叠加。
    int offsetUse = 0;
};

// 模块说明：Names 的缺省值就是 ERA5 的命名；元数据驱动的数据包用元数据中的别名覆盖。
// Coordinate names and the reading rules of one pack: the ERA5 defaults, or what the forcing metadata declares.
struct Names {
    std::vector<std::string> time{"valid_time", "time"}, latitude{"latitude", "lat"}, longitude{"longitude", "lon"};
    std::string timeUnits;       // overrides the units attribute
    double utcOffsetHours = 0.0;  // A11-3（2026-12-14）：元数据 time.utcOffsetHours（本地时间 = UTC + offset），见 timeUnits
    std::set<std::string> orography{"z"};
};

// 作用：读取文件的经纬度轴与时间轴，并找出 wanted 中实际存在的变量。
// 输入：文件、坐标命名规则 names、需要的变量名列表；输出：FileScan（时间为自 1970-01-01 UTC 的整小时数）。
// 步骤 1：读经纬度轴并校验等间距；步骤 2：读时间变量（必须一维），按 units 换算为小时；
// 步骤 3：逐个目标变量判断是否含时间维，不含者记为 invariant。
FileScan scanFile(const NcFile& file, const Names& names, const std::vector<std::string>& wanted)
{
    FileScan scan;
    scan.allNames = file.allVariableNames();
    const int latitude = file.firstVariable(names.latitude);
    const int longitude = file.firstVariable(names.longitude);
    if (latitude < 0 || longitude < 0) throw std::runtime_error("ERA5 文件缺少 latitude/longitude：" + utf8FromPath(file.path()));
    // 步骤 1：读取并校验纬度/经度轴。
    scan.latitude = regularAxis(file.readAll(latitude), "纬度", file.path());
    scan.longitude = regularAxis(file.readAll(longitude), "经度", file.path());
    // 步骤 2：解析时间轴。ERA5 新版文件用 valid_time，旧版用 time；单位来自 units 属性，
    // 元数据可通过 names.timeUnits 覆盖。
    const int time = file.firstVariable(names.time);
    int timeDimension = -1;
    if (time >= 0) {
        int timeDimensions = 0;
        if (nc_inq_varndims(file.id(), time, &timeDimensions) != NC_NOERR || timeDimensions != 1)
            throw std::runtime_error("ERA5 时间变量必须是一维 time/valid_time（来自 GRIB 的 (time, step) 请先展开 step）：" + utf8FromPath(file.path()));
        if (nc_inq_vardimid(file.id(), time, &timeDimension) != NC_NOERR)
            throw std::runtime_error("无法读取 ERA5 时间变量的维度：" + utf8FromPath(file.path()));
        double scale = 0, epoch = 0;
        const bool explicitZone =
            timeUnits(names.timeUnits.empty() ? file.textAttribute(time, "units") : names.timeUnits, scale, epoch, names.utcOffsetHours);
        if (names.utcOffsetHours != 0.0) scan.offsetUse = explicitZone ? 2 : 1;  // A11-3
        const std::string calendar = file.textAttribute(time, "calendar");
        const bool mixedCalendar = calendar.empty() || calendar == "standard" || calendar == "gregorian";
        if (!mixedCalendar && calendar != "proleptic_gregorian")
            throw std::runtime_error("不支持 NetCDF 日历 " + calendar + "：" + utf8FromPath(file.path()));
        const double gregorianStart = secondsFromUtc({1582, 10, 15});
        const double firstSupported = mixedCalendar ? gregorianStart : secondsFromUtc({1, 1, 1});
        const double endSupported = secondsFromUtc({9999, 12, 31, 24});
        if (mixedCalendar && epoch < gregorianStart)
            throw std::runtime_error("standard/gregorian 日历的时间原点早于 1582-10-15：" + utf8FromPath(file.path()));
        for (const double value : file.readAll(time)) {
            const double seconds = epoch + value * scale;
            if (!(seconds >= firstSupported && seconds < endSupported))
                throw std::runtime_error("NetCDF 时间坐标超出支持范围：" + utf8FromPath(file.path()));
            const double hours = seconds / 3600.0;
            if (std::abs(hours - std::round(hours)) > 1e-3)
                throw std::runtime_error("气象强迫数据的时刻必须是整点（收到 " + formatUtc(hours * 3600.0) + "）；非整点或亚小时数据请先重采样：" + utf8FromPath(file.path()));
            scan.hours.push_back(static_cast<int64_t>(std::llround(hours)));
        }
    }
    // 步骤 3：逐个目标变量判断是否随时间变化。只有 1 个时刻的地形变量（names.orography）
    // 也按不随时间变化处理。
    for (const auto& name : wanted) {
        const int varid = file.variable(name.c_str());
        if (varid < 0) continue;
        int dimensions = 0;
        nc_inq_varndims(file.id(), varid, &dimensions);
        std::vector<int> dims(dimensions);
        nc_inq_vardimid(file.id(), varid, dims.data());
        const bool timed = timeDimension >= 0 && std::find(dims.begin(), dims.end(), timeDimension) != dims.end();
        scan.variables.push_back(name);
        if (!timed || (scan.hours.size() == 1 && names.orography.count(name))) scan.invariant.insert(name);
    }
    return scan;
}

// 模块：单个变量的维度布局（各维长度、时间/纬度/经度所在轴号）与打包参数
// （scale_factor、add_offset、_FillValue、missing_value）。
struct Layout {
    int varid = -1;
    std::vector<size_t> lengths;
    int timeAxis = -1, latitudeAxis = -1, longitudeAxis = -1;
    double scale = 1, offset = 0, fill = 0, missing = 0;
    bool hasFill = false, hasMissing = false;
};

// 作用：查询变量 name 的维度顺序，按维度名识别经/纬度轴（须与别名同名），并读取打包属性。
// 说明：维度名不在 names 别名列表中时报“缺少经纬度维”；时间维取自时间变量的维度。
Layout layoutOf(const NcFile& file, const std::string& name, const Names& names)
{
    Layout layout;
    layout.varid = file.variable(name.c_str());
    if (layout.varid < 0) throw std::runtime_error("ERA5 文件缺少变量 " + name + "：" + utf8FromPath(file.path()));
    int dimensions = 0;
    nc_inq_varndims(file.id(), layout.varid, &dimensions);
    std::vector<int> dims(dimensions);
    nc_inq_vardimid(file.id(), layout.varid, dims.data());
    int timeDimension = -1;
    const int timeVariable = file.firstVariable(names.time);
    if (timeVariable >= 0) nc_inq_vardimid(file.id(), timeVariable, &timeDimension);
    for (int axis = 0; axis < dimensions; ++axis) {
        size_t length = 0;
        nc_inq_dimlen(file.id(), dims[axis], &length);
        layout.lengths.push_back(length);
        const auto dimension = file.dimensionName(dims[axis]);
        if (dims[axis] == timeDimension) layout.timeAxis = axis;
        else if (std::find(names.latitude.begin(), names.latitude.end(), dimension) != names.latitude.end()) layout.latitudeAxis = axis;
        else if (std::find(names.longitude.begin(), names.longitude.end(), dimension) != names.longitude.end()) layout.longitudeAxis = axis;
    }
    if (layout.latitudeAxis < 0 || layout.longitudeAxis < 0)
        throw std::runtime_error("ERA5 变量 " + name + " 缺少经纬度维：" + utf8FromPath(file.path()));
    file.numberAttribute(layout.varid, "scale_factor", layout.scale);
    file.numberAttribute(layout.varid, "add_offset", layout.offset);
    layout.hasFill = file.numberAttribute(layout.varid, "_FillValue", layout.fill);
    layout.hasMissing = file.numberAttribute(layout.varid, "missing_value", layout.missing);
    return layout;
}

// Reads one time step over the window; extra axes (expver, number) keep the first valid member.
// 作用：读取一个时间索引在 [row0, row0+rows) × [column0, column0+columns) 窗口内的二维场。
// 输出：out 按 [行][列] 排列的 float（NaN 表示缺测）；已应用 scale_factor/add_offset。
// 说明：多出的维度（如 ERA5 的 expver、number）取第一个有效成员——先出现的有效值不被覆盖；
// _FillValue、missing_value 与 |值|>1e30 均视为缺测。
void readFrame(const NcFile& file, const Layout& layout, size_t timeIndex, int row0, int rows, int column0, int columns, float* out)
{
    const size_t axes = layout.lengths.size();
    std::vector<size_t> start(axes, 0), count(layout.lengths);
    if (layout.timeAxis >= 0) { start[layout.timeAxis] = timeIndex; count[layout.timeAxis] = 1; }
    start[layout.latitudeAxis] = static_cast<size_t>(row0);
    count[layout.latitudeAxis] = static_cast<size_t>(rows);
    start[layout.longitudeAxis] = static_cast<size_t>(column0);
    count[layout.longitudeAxis] = static_cast<size_t>(columns);
    size_t total = 1;
    for (const size_t length : count) total *= length;
    // 步骤：一次读入窗口内所有维度（含多余维度），再按多维下标折回到 [行][列] 二维。
    std::vector<double> raw(total);
    if (nc_get_vara_double(file.id(), layout.varid, start.data(), count.data(), raw.data()) != NC_NOERR)
        throw std::runtime_error("读取 ERA5 数据失败：" + utf8FromPath(file.path()));
    std::fill(out, out + static_cast<size_t>(rows) * columns, kMissing);
    std::vector<size_t> index(axes, 0);
    for (size_t element = 0; element < total; ++element) {
        size_t remainder = element;
        for (size_t axis = axes; axis-- > 0;) {
            index[axis] = remainder % count[axis];
            remainder /= count[axis];
        }
        const size_t cell = index[layout.latitudeAxis] * columns + index[layout.longitudeAxis];
        if (std::isfinite(out[cell])) continue;
        const double value = raw[element];
        if (!std::isfinite(value) || (layout.hasFill && value == layout.fill) || (layout.hasMissing && value == layout.missing) ||
            std::abs(value) > 1e30)
            continue;
        out[cell] = static_cast<float>(value * layout.scale + layout.offset);
    }
}

// 将系统时钟转换成数据包索引使用的 UTC 时间文本。
std::string isoNow()
{
    const auto now = std::chrono::system_clock::now();
    return formatUtc(static_cast<double>(std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count()));
}

}  // namespace

// 作用：EB 运行必需的标准量（ERA5 短名）：风分量、气温、露点、气压、向下短波与长波。
const std::vector<std::string>& requiredVariables()
{
    // FIX(2026-11-24): skt and stl1 are no longer required. The EB initial values come from the 2 m air temperature; skt is
    // read only for water pixels (surface skin temperature), stl1/stl2 are not used by the model any more.
    static const std::vector<std::string> names{"u10", "v10", "t2m", "d2m", "sp", "ssrd", "strd"};
    return names;
}

// 作用：可选标准量：地表温度 skt（仅水体像元用）、土壤温度 stl1/stl2（模型已不再使用，仅保留兼容）、
// 表层土壤水分 swvl1、地表位势 z（用于 DEM 高程订正）。
// 2026-12-09 方法选项（决定 #7）：stl4（第 4 层土温，100–289 cm）用作土柱固定温度下边界的深层温度（soilBottomBoundary = fixedTemperature）。
const std::vector<std::string>& optionalVariables()
{
    static const std::vector<std::string> names{"skt", "stl1", "stl2", "stl4", "swvl1", "z"};
    return names;
}

// 模块：登记 ERA5 / ERA5-Land 数据包（stream era5-register）。
// 输入：NetCDF 文件列表、索引 JSON 输出路径、产品名（空或 auto 时按网格间距判断）。
// 输出：写出 kind=stream-era5-pack 的索引（网格、公共时段、逐变量完整性、文件清单）；
// 返回值为“必需变量在公共时段内逐小时连续”。
// 步骤 1：逐文件扫描，校验网格一致并统计各变量的整点集合；步骤 2：确定产品与公共时段；
// 步骤 3：逐变量检查完整性；步骤 4：写索引并在日志里汇总。
bool registerPack(const std::vector<std::string>& files, const fs::path& index, const std::string& requestedProduct)
{
    if (files.empty()) throw std::runtime_error("请提供 ERA5 NetCDF 文件");
    Axis latitude, longitude;
    std::map<std::string, std::set<int64_t>> hours;
    std::set<std::string> invariant;
    std::map<int, size_t> yearCounts;
    CPLJSONArray fileList;
    // 步骤 1：扫描所有文件。各文件须共用同一经纬网；不随时间变化的变量记入 invariant，
    // 其余变量记录每个整点；以 t2m 的时刻按年计数（用于判断数据是否含小时记录）。
    for (size_t position = 0; position < files.size(); ++position) {
        const fs::path path = pathFromUtf8(files[position]);
        if (!fs::is_regular_file(path)) throw std::runtime_error("ERA5 文件不存在：" + files[position]);
        const NcFile file(path);
        const FileScan scan = scanFile(file, Names{}, [] { auto w = requiredVariables(); w.insert(w.end(), optionalVariables().begin(), optionalVariables().end()); return w; }());
        if (position == 0) { latitude = scan.latitude; longitude = scan.longitude; }
        else if (!sameAxis(latitude, scan.latitude) || !sameAxis(longitude, scan.longitude))
            throw std::runtime_error("ERA5 文件的经纬度网格不一致：" + files[position]);
        for (const auto& name : scan.variables) {
            if (scan.invariant.count(name)) { invariant.insert(name); continue; }
            for (const int64_t hour : scan.hours) {
                hours[name].insert(hour);
                if (name == "t2m") {
                    int year; unsigned month, day;
                    civilFromDays(hour >= 0 ? hour / 24 : (hour - 23) / 24, year, month, day);
                    ++yearCounts[year];
                }
            }
        }
        // 文件清单项：索引同目录内的文件写相对路径（数据包连同工程拷贝后仍有效），否则写绝对路径；
        // 同时记录字节数，供 Pack::open 检测登记后文件是否被改动。
        CPLJSONObject entry;
        const fs::path absolute = fs::absolute(path);
        const fs::path local = absolute.lexically_relative(fs::absolute(index).parent_path());
        const bool inside = !local.empty() && *local.begin() != "..";
        entry.Add("path", utf8FromPath(inside ? local : absolute));
        entry.Add("bytes", static_cast<GInt64>(fs::file_size(path)));
        CPLJSONArray names;
        for (const auto& name : scan.variables) names.Add(name);
        entry.Add("variables", names);
        entry.Add("timeSteps", static_cast<GInt64>(scan.hours.size()));
        fileList.Add(entry);
        std::cout << "STREAM\tprogress\t" << (100.0 * (position + 1) / files.size()) << "\t扫描 ERA5 文件\n";
    }
    if (yearCounts.empty()) throw std::runtime_error("ERA5 文件中没有逐小时的 2 m 气温 t2m");
    // 步骤 2：确定产品。auto 时按纬向步长判断：小于 0.15° 视为 ERA5-Land（0.1° 网格），
    // 否则 ERA5（0.25° 网格）；两者的辐射累积方式不同（见 Pack::hourlyFlux）。
    const std::string product = !requestedProduct.empty() && requestedProduct != "auto" ? requestedProduct
                              : std::abs(latitude.step) < 0.15 ? "era5-land" : "era5";
    if (product != "era5" && product != "era5-land") throw std::runtime_error("ERA5 产品须为 era5 或 era5-land");

    // Common period: the hours every present required variable spans. A pack may cover one day or a whole year.
    int64_t periodFirst = std::numeric_limits<int64_t>::min(), periodLast = std::numeric_limits<int64_t>::max();
    for (const auto& name : requiredVariables()) {
        const auto found = hours.find(name);
        if (found == hours.end() || found->second.empty()) continue;
        periodFirst = std::max(periodFirst, *found->second.begin());
        periodLast = std::min(periodLast, *found->second.rbegin());
    }
    if (periodFirst > periodLast) throw std::runtime_error("ERA5 必需变量的时间范围没有重叠");
    const int64_t expected = periodLast - periodFirst + 1;
    int year; unsigned month, day;
    civilFromDays(periodFirst >= 0 ? periodFirst / 24 : (periodFirst - 23) / 24, year, month, day);
    const int64_t yearFirst = daysFromCivil(year, 1, 1) * 24;
    const bool fullYear = periodFirst <= yearFirst && periodLast >= yearFirst + (isLeapYear(year) ? 366 : 365) * 24 - 1;

    // 步骤 3：逐个变量统计公共时段内的小时数。不随时间变化的变量直接记完整；
    // 必需变量缺失或小时数不等于期望值时 complete=false，并列入 missing / incomplete。
    CPLJSONObject variables;
    CPLJSONArray missing, incomplete;
    bool complete = true;
    std::vector<std::string> names = requiredVariables();
    names.insert(names.end(), optionalVariables().begin(), optionalVariables().end());
    for (const auto& name : names) {
        const bool required = std::find(requiredVariables().begin(), requiredVariables().end(), name) != requiredVariables().end();
        CPLJSONObject item;
        if (invariant.count(name)) {
            item.Add("invariant", true);
            item.Add("complete", true);
            variables.Add(name, item);
            continue;
        }
        const auto found = hours.find(name);
        if (found == hours.end()) {
            if (required) { missing.Add(name); complete = false; }
            continue;
        }
        GInt64 count = 0;
        for (const int64_t hour : found->second) if (hour >= periodFirst && hour <= periodLast) ++count;
        item.Add("hours", count);
        item.Add("expected", static_cast<GInt64>(expected));
        item.Add("complete", count == expected);
        variables.Add(name, item);
        if (count != expected && required) { incomplete.Add(name); complete = false; }
    }
    CPLJSONObject period;
    period.Add("start", formatUtc(static_cast<double>(periodFirst) * 3600.0));
    period.Add("end", formatUtc(static_cast<double>(periodLast) * 3600.0));
    period.Add("hours", static_cast<GInt64>(expected));

    // 步骤 4：组装并保存索引 JSON（schemaVersion 1）。year 取公共时段起始所在年份；
    // fullYear 表示公共时段覆盖整个日历年。
    CPLJSONObject grid, latitudeItem, longitudeItem;
    latitudeItem.Add("first", latitude.first); latitudeItem.Add("step", latitude.step); latitudeItem.Add("count", latitude.count);
    longitudeItem.Add("first", longitude.first); longitudeItem.Add("step", longitude.step); longitudeItem.Add("count", longitude.count);
    grid.Add("latitude", latitudeItem);
    grid.Add("longitude", longitudeItem);
    CPLJSONObject root;
    root.Add("kind", "stream-era5-pack");
    root.Add("schemaVersion", 1);
    root.Add("product", product);
    root.Add("year", year);
    root.Add("period", period);
    root.Add("fullYear", fullYear);
    root.Add("createdAt", isoNow());
    root.Add("grid", grid);
    root.Add("variables", variables);
    root.Add("files", fileList);
    root.Add("complete", complete);
    root.Add("missingVariables", missing);
    root.Add("incompleteVariables", incomplete);
    CPLJSONDocument document;
    document.SetRoot(root);
    if (!document.Save(utf8FromPath(index))) throw std::runtime_error("无法写出气象数据包索引：" + utf8FromPath(index));
    std::cout << "[STREAM] 气象数据包：" << product << " " << formatUtc(static_cast<double>(periodFirst) * 3600.0) << " – "
              << formatUtc(static_cast<double>(periodLast) * 3600.0) << "（" << expected << " 个时次" << (fullYear ? "，整年" : "") << "），"
              << files.size() << " 个文件，" << (complete ? "必需变量逐小时连续" : "必需变量缺失或不连续") << "\n";
    return complete;
}

namespace {

// 作用：ERA5 原路径需要扫描的变量名（必需 + 可选）。
std::vector<std::string> legacyWanted()
{
    std::vector<std::string> wanted = requiredVariables();
    wanted.insert(wanted.end(), optionalVariables().begin(), optionalVariables().end());
    return wanted;
}

// 作用：把元数据里声明的时间/经纬度变量别名、时间单位覆盖和地形变量名转成扫描规则 Names。
// 说明：网格数据包的记录要求落在 UTC 整点。
Names namesOf(const ForcingMetadata& meta)
{
    Names names;
    names.time = meta.timeVariables;
    names.latitude = meta.latitudeNames;
    names.longitude = meta.longitudeNames;
    names.timeUnits = meta.timeUnits;
    names.utcOffsetHours = meta.utcOffsetHours;  // A11-3（2026-12-14）：网格路径也应用时区偏移（原来只有站点源应用）
    names.orography.clear();
    for (const auto& name : meta.orography.source) names.orography.insert(name);
    return names;
}

// 作用：收集元数据所有已声明通道的源变量名（含别名），作为需要扫描的变量清单。
std::vector<std::string> wantedOf(const ForcingMetadata& meta)
{
    std::vector<std::string> wanted;
    for (const ForcingChannel* c : {&meta.airTemperature, &meta.humidity, &meta.pressure, &meta.windU, &meta.windV, &meta.windSpeed,
                                    &meta.windDirection, &meta.shortwaveDown, &meta.longwaveDown, &meta.skinTemperature,
                                    &meta.soilMoisture, &meta.orography})
        for (const auto& name : c->source) wanted.push_back(name);
    return wanted;
}

// 作用：由一组时刻（小时）求相邻间隔的中位数（小时）；少于 2 个时刻返回 1。
// 说明：键为 int64 最小值的条目是“不随时间变化”的占位，不参与间隔统计。
double medianStep(const std::map<int64_t, int>& hours)
{
    std::vector<double> steps;
    int64_t previous = 0;
    bool first = true;
    for (const auto& item : hours) {
        if (item.first == std::numeric_limits<int64_t>::min()) continue;
        if (!first) steps.push_back(static_cast<double>(item.first - previous));
        previous = item.first;
        first = false;
    }
    if (steps.empty()) return 1.0;
    std::sort(steps.begin(), steps.end());
    return steps[steps.size() / 2];
}

}  // namespace

// 作用：打开数据包索引，确定元数据与读取路径，校验各文件并建立“变量 → 时刻 → 文件/时间索引”的表。
// 输入：索引 JSON（kind 为 stream-era5-pack 或 stream-forcing-pack，schemaVersion 1）、
// 可选元数据（缺省时依次取索引中的 metadata 键、产品对应的预设）。
// 步骤 1：读索引并决定元数据；步骤 2：读网格并判断经度是否全球环绕/0–360；
// 步骤 3：逐文件校验（存在、字节数未变）并扫描；
// 步骤 4：ERA5 原路径校验必需变量并计算 fullYear_；元数据路径校验变量名、记录间隔须为整小时。
void Pack::open(const fs::path& index, const ForcingMetadata* metadata, const std::string& longwaveFallback)
{
    CPLJSONDocument document;
    if (!document.Load(utf8FromPath(index))) throw std::runtime_error("无法读取气象数据包索引：" + utf8FromPath(index));
    const auto root = document.GetRoot();
    const std::string kind = root.GetString("kind", "");
    if ((kind != "stream-era5-pack" && kind != "stream-forcing-pack") || root.GetInteger("schemaVersion", 0) != 1)
        throw std::runtime_error("不是气象数据包索引：" + utf8FromPath(index));
    // 步骤 1：缺省产品为 era5（兼容旧索引）。元数据优先级：调用方传入 > 索引 metadata 键 > 产品预设。
    indexProduct_ = root.GetString("product", "era5");
    year_ = root.GetInteger("year", 0);
    if (metadata) meta_ = *metadata;
    else if (const std::string spec = root.GetString("metadata", ""); !spec.empty()) {
        meta_ = resolveForcingMetadata(spec, fs::absolute(index).parent_path());
        meta_.origin = "pack";
    } else meta_ = forcingMetadataForProduct(indexProduct_);
    {
        // 2026-12-09 方法选项（决定 #4）：确定缺长波时的晴空式（运行配置优先，其次元数据旧键，缺省 prata）；none 且没有长波 → 报错。
        // 调用方传入的元数据已按同一规则处理过时再调用一次结果相同。
        ForcingIssues longwaveIssues;
        applyLongwaveFallback(meta_, longwaveFallback, longwaveIssues);
        if (!longwaveIssues.ok()) throw std::runtime_error(longwaveIssues.errorText() + "：" + utf8FromPath(index));
    }
    if (meta_.station()) throw std::runtime_error("气象强迫元数据 \"" + meta_.name + "\" 是站点形态，不能用于网格数据包：" + utf8FromPath(index));
    // generic_：元数据不是恒等的 ERA5 布局时走标准化路径；ERA5-Land 仅在原路径下由
    // “短波为累计量（cumulative）”识别。
    generic_ = !meta_.era5Layout();
    land_ = !generic_ && meta_.shortwaveDown.kind == "cumulative";
    product_ = generic_ ? meta_.name : indexProduct_;
    for (const auto& text : meta_.warnings) report_.warn(text);
    for (const auto& text : meta_.notes) report_.info(text);
    for (const auto& name : meta_.ignored) report_.ignored.push_back(name);
    // 步骤 2：读网格。globalLongitude_：经度范围覆盖约 360°，插值时允许东西向环绕；
    // longitude360_：经度以 0–360 存储（最大值超过 180°），取值前需把查询经度折算过来。
    const auto grid = root.GetObj("grid");
    latitude0_ = grid.GetObj("latitude").GetDouble("first", 0);
    latitudeStep_ = grid.GetObj("latitude").GetDouble("step", 0);
    latitudeCount_ = grid.GetObj("latitude").GetInteger("count", 0);
    longitude0_ = grid.GetObj("longitude").GetDouble("first", 0);
    longitudeStep_ = grid.GetObj("longitude").GetDouble("step", 0);
    longitudeCount_ = grid.GetObj("longitude").GetInteger("count", 0);
    if (!latitudeStep_ || !longitudeStep_ || latitudeCount_ < 2 || longitudeCount_ < 2) throw std::runtime_error("气象数据包网格无效");
    globalLongitude_ = std::abs(std::abs(longitudeStep_) * longitudeCount_ - 360.0) < std::abs(longitudeStep_) * 0.5;
    const double lastLongitude = longitude0_ + longitudeStep_ * (longitudeCount_ - 1);
    longitude360_ = std::max(longitude0_, lastLongitude) > 180.0 + 1e-6;

    // 步骤 3：逐文件扫描并登记。不随时间变化的变量以 int64 最小值作时刻键，便于任意小时共用。
    Names names = generic_ ? namesOf(meta_) : Names{};
    names.utcOffsetHours = meta_.utcOffsetHours;  // A11-3：ERA5 原布局的元数据若写了偏移也同样应用（预设为 0，逐位不变）
    const std::vector<std::string> wanted = generic_ ? wantedOf(meta_) : legacyWanted();
    std::vector<std::string> dataNames;
    int offsetApplied = 0, offsetExplicit = 0;  // A11-3：按文件统计偏移是否生效
    const auto list = root.GetArray("files");
    for (int position = 0; position < list.Size(); ++position) {
        const auto item = list[position];
        fs::path path = pathFromUtf8(item.GetString("path", ""));
        // 说明：登记后文件字节数变化视为被修改，要求重新登记，避免用到与索引不符的数据。
        // Relative entries belong to the index's folder, so a pack shipped inside a project stays valid when copied.
        if (path.is_relative()) path = fs::absolute(index).parent_path() / path;
        if (!fs::is_regular_file(path)) throw std::runtime_error("气象数据包中的文件不存在：" + utf8FromPath(path));
        if (static_cast<GInt64>(fs::file_size(path)) != item.GetLong("bytes", -1))
            throw std::runtime_error("气象强迫文件在登记后被修改，请重新登记数据包：" + utf8FromPath(path));
        files_.push_back(utf8FromPath(path));
        const NcFile file(path);
        const FileScan scan = scanFile(file, names, wanted);
        if (scan.offsetUse == 1) ++offsetApplied;
        if (scan.offsetUse == 2) ++offsetExplicit;
        for (const auto& name : scan.allNames) if (std::find(dataNames.begin(), dataNames.end(), name) == dataNames.end()) dataNames.push_back(name);
        for (const auto& name : scan.variables) {
            if (scan.invariant.count(name)) { sources_[name][std::numeric_limits<int64_t>::min()] = Source{position, 0}; continue; }
            auto& map = sources_[name];
            for (size_t time = 0; time < scan.hours.size(); ++time) map.emplace(scan.hours[time], Source{position, time});
        }
    }
    // A11-3（2026-12-14）：说明 time.utcOffsetHours 在网格数据上是否生效（站点源同一语义：本地时间 = UTC + offset）。
    char offsetText[32];
    std::snprintf(offsetText, sizeof offsetText, "%g", meta_.utcOffsetHours);
    if (offsetApplied > 0)
        report_.info("time.utcOffsetHours = " + std::string(offsetText) + " h 已应用于 " + std::to_string(offsetApplied) +
                     " 个网格文件的 NetCDF 时间原点（按本地时间解析后减去偏移换算为 UTC）");
    if (offsetExplicit > 0)
        report_.warn("time.utcOffsetHours = " + std::string(offsetText) + " h 未用于 " + std::to_string(offsetExplicit) +
                     " 个网格文件：其 NetCDF 时间单位已自带时区（以单位里的时区为准，不重复叠加）");
    // 步骤 4a：ERA5 原路径。必需变量必须全部存在；fullYear_ 由 covers() 检查全年 8760/8784 小时得到。
    if (!generic_) {
        std::string absent;
        for (const auto& name : requiredVariables()) if (!sources_.count(name)) absent += (absent.empty() ? "" : "、") + name;
        if (!absent.empty()) throw std::runtime_error("气象数据包缺少必需变量 " + absent + "：" + utf8FromPath(index));
        const int64_t yearFirst = daysFromCivil(year_, 1, 1) * 24;
        std::string gap;
        fullYear_ = covers(requiredVariables(), yearFirst, yearFirst + (isLeapYear(year_) ? 366 : 365) * 24 - 1, gap);
        return;
    }
    // 步骤 4b：元数据路径。按元数据核对数据里的变量名，报错则中止，警告写入 report_；
    // 再核对声明步长与检测到的间隔，并要求各通道间隔为整数小时（亚小时数据请先重采样）。
    ForcingIssues issues;
    checkForcingAgainstNames(meta_, dataNames, issues);
    if (!issues.ok()) throw std::runtime_error(issues.errorText() + "：" + utf8FromPath(index));
    for (const auto& text : issues.warnings) report_.warn(text);
    // record spacing: declared step against the data
    const std::string swRaw = rawName("sw");
    if (!swRaw.empty() && meta_.stepHours > 0) {
        std::map<int64_t, int> hours;
        for (const auto& item : sources_[swRaw]) hours[item.first] = 0;
        const double detected = medianStep(hours);
        if (hours.size() > 1 && std::abs(detected - meta_.stepHours) > 0.01 * meta_.stepHours)
            report_.warn("time.stepHours = " + std::to_string(meta_.stepHours) + " 与数据检测到的间隔 " + std::to_string(detected) + " h 不一致，按声明处理");
    }
    for (const char* key : {"ta", "hum", "p", "u", "v", "speed", "dir", "sw", "lw", "skt", "swvl", "z"}) {
        if (rawName(key).empty()) continue;
        const double step = stepOf(key);
        if (!(step >= 1.0) || std::abs(step - std::round(step)) > 1e-6)
            throw std::runtime_error("网格数据的记录间隔须为整数小时（" + std::string(key) + " 间隔 " + std::to_string(step) + " h），亚小时数据请先重采样");
    }
    fullYear_ = false;
}

// 作用：把内部通道键（ta 气温、hum 湿度、p 气压、u/v/speed/dir 风、sw/lw 短/长波、
// skt、swvl 土壤水分、z 地形）映射到元数据中的通道声明；未知键返回 nullptr。
const ForcingChannel* Pack::channelOf(const std::string& key) const
{
    if (key == "ta") return &meta_.airTemperature;
    if (key == "hum") return &meta_.humidity;
    if (key == "p") return &meta_.pressure;
    if (key == "u") return &meta_.windU;
    if (key == "v") return &meta_.windV;
    if (key == "speed") return &meta_.windSpeed;
    if (key == "dir") return &meta_.windDirection;
    if (key == "sw") return &meta_.shortwaveDown;
    if (key == "lw") return &meta_.longwaveDown;
    if (key == "skt") return &meta_.skinTemperature;
    if (key == "swvl") return &meta_.soilMoisture;
    if (key == "z") return &meta_.orography;
    return nullptr;
}

// 作用：返回该通道在数据包中实际存在的第一个源变量名（别名按声明顺序）；未声明或不存在返回空串。
std::string Pack::rawName(const std::string& key) const
{
    const ForcingChannel* channel = channelOf(key);
    if (!channel || !channel->declared) return "";
    for (const auto& name : channel->source) if (sources_.count(name)) return name;
    return "";
}

// 作用：该通道的记录间隔（小时）。优先级：通道自身 stepHours > 元数据 time.stepHours > 由数据中位间隔检测。
double Pack::stepOf(const std::string& key) const
{
    const ForcingChannel* channel = channelOf(key);
    if (channel && channel->stepHours > 0) return channel->stepHours;
    if (meta_.stepHours > 0) return meta_.stepHours;
    const auto found = sources_.find(rawName(key));
    if (found == sources_.end()) return 1.0;
    std::map<int64_t, int> hours;
    for (const auto& item : found->second) hours[item.first] = 0;
    return medianStep(hours);
}

// 作用：由需要的标准量（t2m、d2m 等）推出必须读取的通道键集合，只保留数据包里存在的通道。
// 说明：d2m 依湿度类型可能还需要 ta 与气压；气压为海平面或无气压时需要地形 z；
// strd 没有长波数据时退回 ta + 湿度（晴空长波参数化的输入，2026-12-08 起 Prata）。
std::vector<std::string> Pack::channelsFor(const std::vector<std::string>& variables) const
{
    // 映射规则与站点源共用 forcingChannelKeys（forcing_resample.cpp）；这里只定义“通道存在”= 能解析到原始变量名。
    return forcingChannelKeys(meta_, variables, [&](const std::string& key) { return !rawName(key).empty(); });
}

// 作用：检查通道 key 的原始记录能否覆盖 [firstHour, lastHour]；不能时 gap 写出第一处缺口。
// 不随时间变化的通道恒覆盖。通量需连续覆盖各小时，瞬时辐射按前一小时中点检查。
bool Pack::channelCovers(const std::string& key, int64_t firstHour, int64_t lastHour, std::string& gap) const
{
    const std::string raw = rawName(key);
    const ForcingChannel* channel = channelOf(key);
    const auto found = sources_.find(raw);
    if (found == sources_.end()) { gap = key + " 不在数据包中"; return false; }
    if (found->second.count(std::numeric_limits<int64_t>::min())) return true;
    const double step = stepOf(key);
    const bool radiation = key == "sw" || key == "lw";
    const bool flux = radiation && channel->kind != "instant";
    const double shift = radiation && !flux ? kInstantRadiationShiftHours : 0.0;
    std::vector<double> times;
    for (const auto& item : found->second) times.push_back(static_cast<double>(item.first));
    // 将缺测小时换回源数据的时间基准，方便用户定位缺失记录。
    const auto describe = [&](int64_t hour) { return raw + " 缺少 " + formatUtc((static_cast<double>(hour) - shift) * 3600.0) + "（原始记录需包住该时段，记录间隔 " + std::to_string(step) + " h）"; };
    const double maxGap = forcingMaxGap(meta_.maxGapHours, step);
    // 判定规则与站点源共用 checkRecordsCover；这里只负责把结果写成带原始变量名的提示。
    const RecordsCoverResult result = checkRecordsCover(*channel, step, times, flux, maxGap, firstHour, lastHour, shift);
    using Kind = RecordsCoverResult::Kind;
    switch (result.kind) {
    case Kind::Covered: return true;
    case Kind::FluxHourUncovered: gap = describe(result.hour); return false;
    case Kind::NoRecordBefore: gap = describe(firstHour); return false;
    case Kind::NoRecordAfter: gap = describe(lastHour); return false;
    case Kind::GapTooLarge:
        gap = raw + " 在 " + formatUtc(result.from * 3600.0) + " 到 " + formatUtc(result.to * 3600.0) + " 之间缺测超过 " + std::to_string(maxGap) + " h";
        return false;
    }
    return true;
}

// 作用：检查 variables 中每个标准量在 [firstHour, lastHour]（自 1970-01-01 UTC 的小时数）是否都能构造。
// 元数据路径：逐个标准量展开为所需通道，用 channelCovers 判断；ERA5 原路径：要求每个整点都有记录
// （不随时间变化的变量除外）。不满足时 gap 给出第一个缺口的描述。
bool Pack::covers(const std::vector<std::string>& variables, int64_t firstHour, int64_t lastHour, std::string& gap) const
{
    if (generic_) {
        for (const auto& name : variables) {
            if (!available(name)) { gap = name + " 不在数据包中"; return false; }
            for (const auto& key : channelsFor({name}))
                if (!channelCovers(key, firstHour, lastHour, gap)) return false;
        }
        return true;
    }
    for (const auto& name : variables) {
        const auto found = sources_.find(name);
        if (found == sources_.end()) { gap = name + " 不在数据包中"; return false; }
        if (found->second.count(std::numeric_limits<int64_t>::min())) continue;
        for (int64_t hour = firstHour; hour <= lastHour; ++hour)
            if (!found->second.count(hour)) { gap = name + " 缺少 " + formatUtc(static_cast<double>(hour) * 3600.0); return false; }
    }
    return true;
}

// 作用：首个所需小时之前还要多覆盖的小时数。累积通量要逐时差分，故需要前一条记录：
// ERA5-Land（自 00 UTC 累积）为 1；元数据路径中 cumulative 通道取记录间隔向上取整；其余为 0。
int64_t Pack::leadHours() const
{
    if (!generic_) return land_ ? 1 : 0;
    int64_t lead = 0;
    for (const char* key : {"sw", "lw"})
        if (channelOf(key)->kind == "cumulative" && !rawName(key).empty()) lead = std::max<int64_t>(lead, static_cast<int64_t>(std::ceil(stepOf(key))));
    return lead;
}

// 作用：标准量 variable 在该数据包中能否得到。元数据路径下按通道声明判断：
// 气压类型为 none 时 sp 由海拔估算，恒可得；长波缺失时按晴空式回退（longwaveFallback 不是 none）strd 也可得。
bool Pack::available(const std::string& variable) const
{
    if (!generic_) return sources_.count(variable) > 0;
    if (variable == "t2m") return !rawName("ta").empty();
    if (variable == "d2m") return !rawName("hum").empty();
    if (variable == "sp") return meta_.pressureType == "none" || !rawName("p").empty();
    if (variable == "u10" || variable == "v10") return meta_.windType == "components" ? !rawName("u").empty() && !rawName("v").empty() : !rawName("speed").empty();
    if (variable == "ssrd") return !rawName("sw").empty();
    // 2026-12-09 方法选项（决定 #4）：任一晴空式（prata / brutsaert / swinbank）都可补长波；none 时必须有数据。
    if (variable == "strd") return !rawName("lw").empty() || meta_.longwaveFallback != "none";
    if (variable == "skt") return !rawName("skt").empty();
    if (variable == "swvl1") return !rawName("swvl").empty();
    if (variable == "z") return !rawName("z").empty();
    return false;
}

// 作用：把 variables 在经纬度窗口与 [firstHour, lastHour] 内读入内存 data_（ERA5 原路径或元数据路径）。
// 步骤 1：由窗口换算行/列范围，两侧各多取 2 格以保证双线性插值的邻点；
// 全球经度包（globalLongitude_）窗口越界或跨度过半时取全部经度；窗口完全在数据包外则报错。
// 步骤 2：元数据路径转 loadGeneric；ERA5 原路径逐变量读帧。
// 输出布局：随时间变化的变量为 [小时][行][列]（float，NaN 缺测）；不随时间变化者仅一帧。
void Pack::load(const std::vector<std::string>& variables, double latitudeMin, double latitudeMax, double longitudeMin,
                double longitudeMax, int64_t firstHour, int64_t lastHour)
{
    // 数据包采用 0–360° 经度时，将西经负值移入同一范围。
    const auto toPack = [this](double longitude) { return longitude360_ && longitude < 0 ? longitude + 360.0 : longitude; };
    const double r0 = (latitudeMin - latitude0_) / latitudeStep_, r1 = (latitudeMax - latitude0_) / latitudeStep_;
    row0_ = std::max(0, static_cast<int>(std::floor(std::min(r0, r1))) - 2);
    const int rowLast = std::min(latitudeCount_ - 1, static_cast<int>(std::ceil(std::max(r0, r1))) + 2);
    rows_ = rowLast - row0_ + 1;
    const double c0 = (toPack(longitudeMin) - longitude0_) / longitudeStep_, c1 = (toPack(longitudeMax) - longitude0_) / longitudeStep_;
    int columnFirst = static_cast<int>(std::floor(std::min(c0, c1))) - 2;
    int columnLast = static_cast<int>(std::ceil(std::max(c0, c1))) + 2;
    if (globalLongitude_ && (columnFirst < 0 || columnLast >= longitudeCount_ || std::abs(c1 - c0) > longitudeCount_ / 2.0)) {
        columnFirst = 0;
        columnLast = longitudeCount_ - 1;
    }
    column0_ = std::max(0, columnFirst);
    columns_ = std::min(longitudeCount_ - 1, columnLast) - column0_ + 1;
    if (rows_ < 1 || columns_ < 1 || std::min(r0, r1) > latitudeCount_ + 1 || std::max(r0, r1) < -2 ||
        (!globalLongitude_ && (std::min(c0, c1) > longitudeCount_ + 1 || std::max(c0, c1) < -2)))
        throw std::runtime_error("影像范围不在气象数据包的覆盖范围内");
    const bool latOutOfBounds = std::min(r0, r1) < -1e-6 || std::max(r0, r1) > static_cast<double>(latitudeCount_ - 1) + 1e-6;
    const bool lonOutOfBounds = !globalLongitude_ &&
        (std::min(c0, c1) < -1e-6 || std::max(c0, c1) > static_cast<double>(longitudeCount_ - 1) + 1e-6);
    if (latOutOfBounds || lonOutOfBounds) {
        const std::string warning = "影像部分范围超出气象数据包空间边界，越界像元已夹到数据包边缘格点";
        report_.warn(warning);
        notes_.push_back(warning);
    }
    firstHour_ = firstHour;
    lastHour_ = lastHour;
    if (generic_) { loadGeneric(variables, firstHour, lastHour); return; }

    const size_t frame = static_cast<size_t>(rows_) * columns_;
    // 步骤 2：ERA5 原路径。逐变量：不随时间变化者读一帧；其余按小时逐帧读入。
    const Names names;
    std::map<int, std::unique_ptr<NcFile>> opened;
    // 按文件下标延迟打开 NetCDF，连续帧共用一个只读句柄。
    const auto file = [&](int position) -> const NcFile& {
        auto& slot = opened[position];
        if (!slot) slot = std::make_unique<NcFile>(pathFromUtf8(files_[position]));
        return *slot;
    };
    for (const auto& name : variables) {
        const auto found = sources_.find(name);
        if (found == sources_.end()) throw std::runtime_error("气象数据包缺少变量 " + name);
        const auto& map = found->second;
        auto invariantSource = map.find(std::numeric_limits<int64_t>::min());
        if (invariantSource != map.end()) {
            auto& values = data_[name];
            values.assign(frame, kMissing);
            const NcFile& nc = file(invariantSource->second.file);
            readFrame(nc, layoutOf(nc, name, names), invariantSource->second.time, row0_, rows_, column0_, columns_, values.data());
            continue;
        }
        auto& values = data_[name];
        values.assign(static_cast<size_t>(lastHour - firstHour + 1) * frame, kMissing);
        auto& exact = exact_[name];
        exact.assign(static_cast<size_t>(lastHour - firstHour + 1), 1);
        std::map<int, Layout> layouts;
        for (int64_t hour = firstHour; hour <= lastHour; ++hour) {
            auto source = map.find(hour);
            if (source == map.end()) {
                exact[static_cast<size_t>(hour - firstHour)] = 0;
                // 该小时没有记录时，在 ±72 h 内取最近的记录代替（前后等距时取后者），并记入 notes_；
                // exact_ 置 0 以标记“非原始记录”。超出 72 h 仍无数据则报错。
                auto next = map.lower_bound(hour);
                auto best = map.end();
                if (next != map.end() && next->first - hour <= 72) best = next;
                if (next != map.begin()) {
                    auto previous = std::prev(next);
                    if (previous->first != std::numeric_limits<int64_t>::min() && hour - previous->first <= 72 &&
                        (best == map.end() || hour - previous->first < best->first - hour))
                        best = previous;
                }
                if (best == map.end()) throw std::runtime_error("气象数据包缺少 " + name + " 在 " + formatUtc(hour * 3600.0) + " 附近的数据");
                notes_.push_back(name + " 在 " + formatUtc(hour * 3600.0) + " 使用相邻时次 " + formatUtc(best->first * 3600.0));
                source = best;
            }
            const NcFile& nc = file(source->second.file);
            auto layout = layouts.find(source->second.file);
            if (layout == layouts.end()) layout = layouts.emplace(source->second.file, layoutOf(nc, name, names)).first;
            readFrame(nc, layout->second, source->second.time, row0_, rows_, column0_, columns_,
                      values.data() + static_cast<size_t>(hour - firstHour) * frame);
        }
    }
}

// 作用：元数据路径的加载：把各原始通道读入、换算、重采样到逐小时，再由 standardiseQuantities
// 合成标准量（t2m、d2m、sp、u10、v10、ssrd、strd 等）写入 data_。
// 步骤 1：对每个所需通道读取相关时间范围的原始帧，并做缺测标记、scale/offset、range、单位换算（convert）；
// 步骤 2：按通道类型逐格点重采样到整点——时段通量用 distributeFlux、瞬时辐照度平移半小时后插值、
// previous 零阶保持、其余瞬时量线性插值；步骤 3：标准化为标准量。
// 单位：通量通道输出为该小时平均通量 W m-2，其他为 SI 单位。
void Pack::loadGeneric(const std::vector<std::string>& variables, int64_t firstHour, int64_t lastHour)
{
    constexpr double kNotANumber = std::numeric_limits<double>::quiet_NaN();
    const Names names = namesOf(meta_);
    const size_t frame = static_cast<size_t>(rows_) * columns_;
    const size_t hours = static_cast<size_t>(lastHour - firstHour + 1);
    std::map<int, std::unique_ptr<NcFile>> opened;
    // 在本次通用加载过程中跨通道复用打开的源文件。
    const auto file = [&](int position) -> const NcFile& {
        auto& slot = opened[position];
        if (!slot) slot = std::make_unique<NcFile>(pathFromUtf8(files_[position]));
        return *slot;
    };
    // 从窗口内线性下标恢复全网格行列，再按坐标轴步长计算经纬度。
    const auto cellPosition = [&](size_t cell, double& latitude, double& longitude) {
        latitude = latitude0_ + (row0_ + static_cast<double>(cell / columns_)) * latitudeStep_;
        longitude = longitude0_ + (column0_ + static_cast<double>(cell % columns_)) * longitudeStep_;
        while (longitude > 180.0) longitude -= 360.0;
        while (longitude < -180.0) longitude += 360.0;
    };
    std::map<std::string, std::vector<double>> hourly;    // key -> [hour][cell] SI (fluxes: W m-2 of the hour)
    std::map<std::string, std::vector<double>> constant;  // key -> [cell]
    for (const auto& key : channelsFor(variables)) {
        const ForcingChannel& channel = *channelOf(key);
        const std::string raw = rawName(key);
        const auto& map = sources_.at(raw);
        long long removed = 0;
        // 单点换算：缺测标记 → NaN；value = 原始值 × scale + offset；超出声明范围的值 → NaN；
        // 最后做单位换算到 SI。被 missing / range 剔除的个数累计到 removed，写入运行报告。
        const auto convert = [&](float input) {
            if (!std::isfinite(input)) return kNotANumber;
            double value = input;
            for (const double marker : channel.missing)
                if (std::abs(value - marker) <= 1e-9 * std::max(1.0, std::abs(marker))) { ++removed; return kNotANumber; }
            value = value * channel.scale + channel.offset;
            if (channel.hasRange && (value < channel.rangeMin || value > channel.rangeMax)) { ++removed; return kNotANumber; }
            return value * channel.unitFactor + channel.unitOffset;
        };
        std::map<int, Layout> layouts;
        // 按源文件复用变量布局，读取目标空间窗口内的当前帧。
        const auto read = [&](const Source& source, std::vector<float>& out) {
            const NcFile& nc = file(source.file);
            auto layout = layouts.find(source.file);
            if (layout == layouts.end()) layout = layouts.emplace(source.file, layoutOf(nc, raw, names)).first;
            out.assign(frame, kMissing);
            readFrame(nc, layout->second, source.time, row0_, rows_, column0_, columns_, out.data());
        };
        if (const auto invariant = map.find(std::numeric_limits<int64_t>::min()); invariant != map.end()) {
            std::vector<float> frameValues;
            read(invariant->second, frameValues);
            auto& values = constant[key];
            values.resize(frame);
            for (size_t cell = 0; cell < frame; ++cell) values[cell] = convert(frameValues[cell]);
            if (removed) report_.removed[key] += removed;
            continue;
        }
        const double step = stepOf(key);
        const double maxGap = forcingMaxGap(meta_.maxGapHours, step);
        // 只读取窗口前后各 pad 小时内的记录：足以覆盖允许插值的最大缺口与相邻时段，避免读整个数据包。
        const double pad = std::max(maxGap, 2.0 * step) + 1.0;
        std::vector<double> times;
        std::vector<std::vector<float>> frames;
        for (const auto& item : map) {
            if (item.first == std::numeric_limits<int64_t>::min()) continue;
            if (item.first < firstHour - pad || item.first > lastHour + pad) continue;
            times.push_back(static_cast<double>(item.first));
            frames.emplace_back();
            read(item.second, frames.back());
        }
        // 逐格点重采样（下面的 if 链）：时段通量（intervals）按太阳（短波）或平滑（长波）形状分配到小时；
        // 瞬时辐照度把时刻平移 +0.5 h 使 (h−1, h] 取 h−0.5 处的值；通量结果截断为不小于 0。
        const bool fluxChannel = key == "sw" || key == "lw";
        const bool intervals = fluxChannel && channel.kind != "instant";
        auto& output = hourly[key];
        output.assign(hours * frame, kNotANumber);
        std::vector<double> series(times.size()), shifted(times.size()), result;
        if (fluxChannel && !intervals)
            std::transform(times.begin(), times.end(), shifted.begin(), [](double hour) { return hour + kInstantRadiationShiftHours; });
        for (size_t cell = 0; cell < frame; ++cell) {
            bool any = false;
            for (size_t r = 0; r < times.size(); ++r) { series[r] = convert(frames[r][cell]); any = any || std::isfinite(series[r]); }
            if (!any) continue;
            if (intervals) {
                double latitude, longitude;
                cellPosition(cell, latitude, longitude);
                distributeFlux(fluxRecordsFrom(channel, step, times, series), key == "sw" ? FluxShape::Solar : FluxShape::Smooth, latitude, longitude,
                               firstHour, lastHour, result);
            } else if (fluxChannel) {  // instantaneous irradiance: the hour (h - 1, h] takes the value at h - 0.5
                resampleInstant(shifted, series, firstHour, lastHour, maxGap, result);
            } else if (channel.kind == "previous") {  // zero-order hold
                result.assign(hours, kNotANumber);
                for (int64_t hour = firstHour; hour <= lastHour; ++hour) {
                    for (size_t r = times.size(); r-- > 0;)
                        if (times[r] <= hour + 1e-9) { if (hour - times[r] <= maxGap + 1e-9) result[hour - firstHour] = series[r]; break; }
                }
            } else resampleInstant(times, series, firstHour, lastHour, maxGap, result);
            for (size_t h = 0; h < hours; ++h) {
                double value = result[h];
                if (intervals || fluxChannel) value = std::isfinite(value) ? std::max(value, 0.0) : kNotANumber;
                output[h * frame + cell] = value;
            }
        }
        if (removed) report_.removed[key] += removed;
    }
    // 步骤 3：由逐小时通道数据合成标准量。地形 z 不随时间变化，故不设逐小时的“原始记录”标记。
    std::map<std::string, std::vector<float>> standard;
    standardiseQuantities(meta_, hourly, constant, hours, frame, variables, report_, standard);
    for (auto& item : standard) {
        data_[item.first] = std::move(item.second);
        if (item.first != "z") exact_[item.first].assign(hours, 1);
    }
}
// 作用：计算位置 (latitude, longitude)（度）在已加载窗口内的双线性插值权重。
// 说明：index 为窗口内 行×列数+列 的一维偏移；纬度越界夹到窗口边缘；
// 全球经度包且窗口含全部经度时经度环绕，否则夹到边缘；0–360 存储的数据先折算负经度。
Weights Pack::weights(double latitude, double longitude) const
{
    if (longitude360_ && longitude < 0) longitude += 360.0;
    double fr = (latitude - latitude0_) / latitudeStep_ - row0_;
    double fc = (longitude - longitude0_) / longitudeStep_ - column0_;
    const bool wrap = globalLongitude_ && columns_ == longitudeCount_;
    if (wrap) fc = std::fmod(std::fmod(fc, columns_) + columns_, columns_);
    fr = std::clamp(fr, 0.0, static_cast<double>(rows_ - 1));
    if (!wrap) fc = std::clamp(fc, 0.0, static_cast<double>(columns_ - 1));
    const int r = std::min(static_cast<int>(std::floor(fr)), rows_ - 1), c = std::min(static_cast<int>(std::floor(fc)), columns_ - 1);
    const int r1 = std::min(r + 1, rows_ - 1);
    const int c1 = wrap ? (c + 1) % columns_ : std::min(c + 1, columns_ - 1);
    const float dr = static_cast<float>(fr - r), dc = static_cast<float>(fc - c);
    Weights w;
    w.index[0] = r * columns_ + c;   w.weight[0] = (1 - dr) * (1 - dc);
    w.index[1] = r * columns_ + c1;  w.weight[1] = (1 - dr) * dc;
    w.index[2] = r1 * columns_ + c;  w.weight[2] = dr * (1 - dc);
    w.index[3] = r1 * columns_ + c1; w.weight[3] = dr * dc;
    return w;
}

// 作用：对 values 中偏移 offset 起的一帧，按 4 个权重做 NaN 感知的加权平均。
// 说明：缺测（非有限）格点的权重被剔除并重新归一；权重和过小（<1e-6）时退而取第一个有效格点；
// 全部缺测返回 NaN。
float Pack::sample(const std::vector<float>& values, size_t offset, const Weights& weights) const
{
    // 2026-12-12：规则在单源核 pixel_meteo.h（pxm_sample4 的网格分支，GPU 气象前置核同一份源码）。
    const float corner[4] = {values[offset + weights.index[0]], values[offset + weights.index[1]], values[offset + weights.index[2]],
                             values[offset + weights.index[3]]};
    return stream::pxd::pxm_sample4(corner, weights.weight, false);
}

// 作用：取标准量 variable 在整点 hour 的插值值。hour 超出已加载范围时夹到端点；
// 不随时间变化的变量（只有一帧）忽略 hour。变量未加载返回 NaN。
float Pack::at(const std::string& variable, int64_t hour, const Weights& weights) const
{
    const auto found = data_.find(variable);
    if (found == data_.end()) return kMissing;
    const size_t frame = static_cast<size_t>(rows_) * columns_;
    if (found->second.size() == frame) return sample(found->second, 0, weights);
    const int64_t clamped = std::clamp(hour, firstHour_, lastHour_);
    return sample(found->second, static_cast<size_t>(clamped - firstHour_) * frame, weights);
}

// 作用：返回截至 hour 的前一小时平均向下通量（W m-2），variable 为 ssrd 或 strd；结果不小于 0。
// 三种情形：元数据路径已是 W m-2，仅截断；ERA5 为逐小时累积（J m-2），除以 3600；
// ERA5-Land 为自 00 UTC 累积，需与前一小时差分（01 UTC 时的累积本身即首小时通量）。
float Pack::hourlyFlux(const std::string& variable, int64_t hour, const Weights& weights) const
{
    hour = std::clamp(hour, firstHour_, lastHour_);
    if (generic_) {
        const float value = at(variable, hour, weights);
        return std::isfinite(value) ? std::max(0.0f, value) : kMissing;
    }
    if (!land_) {
        const float current = at(variable, hour, weights);
        if (!std::isfinite(current)) return kMissing;
        return std::max(0.0f, current / 3600.0f);
    }
    // 说明：差分需要连续两个来自数据包的小时；落在补全小时（exact_=0）旁边的小时不可差分，
    // 此时由近及远改用最近的可差分小时（先向前后向，距离相等时取前者）。
    // ERA5-Land accumulates from 00 UTC: the hour ending at 01 UTC is the accumulation itself, every other
    // hour the difference to the previous one. Differences need two hours read from the pack, so hours
    // next to filled-in ones (outside the pack's period) use the nearest hour that can be de-accumulated.
    const auto found = exact_.find(variable);
    // 双重取模保证 Unix 纪元之前的 UTC 小时也落在 0–23。
    const auto hourOfDay = [](int64_t h) { return ((h % 24) + 24) % 24; };
    // 先检查缓存时间边界，再根据可用的原始记录标记判断该小时是否可用。
    const auto usable = [&](int64_t h) {
        if (h < firstHour_ || h > lastHour_) return false;
        if (found == exact_.end()) return true;
        if (!found->second[static_cast<size_t>(h - firstHour_)]) return false;
        return hourOfDay(h) == 1 || (h - 1 >= firstHour_ && found->second[static_cast<size_t>(h - 1 - firstHour_)]);
    };
    int64_t chosen = hour;
    for (int64_t distance = 1; !usable(chosen) && distance <= lastHour_ - firstHour_; ++distance) {
        if (usable(hour - distance)) chosen = hour - distance;
        else if (usable(hour + distance)) chosen = hour + distance;
    }
    const float current = at(variable, chosen, weights);
    if (!std::isfinite(current)) return kMissing;
    if (hourOfDay(chosen) == 1) return std::max(0.0f, current / 3600.0f);
    const float previous = at(variable, chosen - 1, weights);
    if (!std::isfinite(previous)) return kMissing;
    return std::max(0.0f, (current - previous) / 3600.0f);
}

// 模块：登记元数据驱动的网格数据包（stream forcing-register）。写出 kind=stream-forcing-pack 的索引，
// 其中保存 metadataSpec（预设名或元数据 JSON），之后 Pack::open 会据此还原元数据。
// 步骤 1：逐文件扫描，校验经纬网一致、收集文件内全部变量名与各变量时刻；
// 步骤 2：按元数据核对变量名，错误中止，警告打印；
// 步骤 3：以气温、湿度、短波三个必需通道的时刻交集作为公共时段；步骤 4：写索引。
// 与 registerPack 的差别：不判断逐小时连续，因为原始记录间隔可大于 1 h，覆盖检查推迟到运行时。
bool registerForcingPack(const std::vector<std::string>& files, const fs::path& index, const ForcingMetadata& meta, const std::string& metadataSpec)
{
    if (files.empty()) throw std::runtime_error("请提供气象强迫 NetCDF 文件");
    if (meta.station()) throw std::runtime_error("气象强迫元数据 \"" + meta.name + "\" 是站点形态，站点 CSV 无需登记，直接写进 temperature.forcing.files");
    const Names names = namesOf(meta);
    const std::vector<std::string> wanted = wantedOf(meta);
    Axis latitude, longitude;
    std::map<std::string, std::set<int64_t>> hours;
    std::vector<std::string> dataNames;
    CPLJSONArray fileList;
    for (size_t position = 0; position < files.size(); ++position) {
        const fs::path path = pathFromUtf8(files[position]);
        if (!fs::is_regular_file(path)) throw std::runtime_error("气象强迫文件不存在：" + files[position]);
        const NcFile file(path);
        const FileScan scan = scanFile(file, names, wanted);
        if (scan.offsetUse == 1)  // A11-3（2026-12-14）：登记时同样按 utcOffsetHours 换算公共时段
            std::cout << "[STREAM] 气象强迫：" << files[position] << " 的时间原点按 time.utcOffsetHours = " << meta.utcOffsetHours
                      << " h 换算为 UTC\n";
        else if (scan.offsetUse == 2)
            std::cout << "[STREAM] 警告：" << files[position] << " 的 NetCDF 时间单位自带时区，time.utcOffsetHours = " << meta.utcOffsetHours
                      << " h 未叠加\n";
        if (position == 0) { latitude = scan.latitude; longitude = scan.longitude; }
        else if (!sameAxis(latitude, scan.latitude) || !sameAxis(longitude, scan.longitude))
            throw std::runtime_error("气象强迫文件的经纬度网格不一致：" + files[position]);
        for (const auto& name : scan.allNames) if (std::find(dataNames.begin(), dataNames.end(), name) == dataNames.end()) dataNames.push_back(name);
        for (const auto& name : scan.variables) if (!scan.invariant.count(name)) for (const int64_t hour : scan.hours) hours[name].insert(hour);
        CPLJSONObject entry;
        const fs::path absolute = fs::absolute(path);
        const fs::path local = absolute.lexically_relative(fs::absolute(index).parent_path());
        const bool inside = !local.empty() && *local.begin() != "..";
        entry.Add("path", utf8FromPath(inside ? local : absolute));
        entry.Add("bytes", static_cast<GInt64>(fs::file_size(path)));
        CPLJSONArray variableNames;
        for (const auto& name : scan.variables) variableNames.Add(name);
        entry.Add("variables", variableNames);
        entry.Add("timeSteps", static_cast<GInt64>(scan.hours.size()));
        fileList.Add(entry);
        std::cout << "STREAM\tprogress\t" << (100.0 * (position + 1) / files.size()) << "\t扫描气象强迫文件\n";
    }
    ForcingIssues issues;
    checkForcingAgainstNames(meta, dataNames, issues);
    if (!issues.ok()) throw std::runtime_error(issues.errorText());
    for (const auto& text : issues.warnings) std::cout << "[STREAM] 警告：" << text << "\n";
    // 步骤 3：公共时段只取气温、湿度、短波三个通道（每个通道取第一个存在的源变量名）的时刻交集；
    // 长波可有 Brutsaert 回退，其余量可选，故不参与。
    int64_t periodFirst = std::numeric_limits<int64_t>::min(), periodLast = std::numeric_limits<int64_t>::max();
    for (const ForcingChannel* c : {&meta.airTemperature, &meta.humidity, &meta.shortwaveDown}) {
        for (const auto& name : c->source) {
            const auto found = hours.find(name);
            if (found == hours.end() || found->second.empty()) continue;
            periodFirst = std::max(periodFirst, *found->second.begin());
            periodLast = std::min(periodLast, *found->second.rbegin());
            break;
        }
    }
    if (periodFirst > periodLast || periodFirst == std::numeric_limits<int64_t>::min()) throw std::runtime_error("气象强迫必需变量的时间范围没有重叠");
    int year; unsigned month, day;
    civilFromDays(periodFirst >= 0 ? periodFirst / 24 : (periodFirst - 23) / 24, year, month, day);
    CPLJSONObject root, grid, latitudeItem, longitudeItem, period;
    root.Add("kind", "stream-forcing-pack");
    root.Add("schemaVersion", 1);
    root.Add("product", meta.name);
    root.Add("metadata", metadataSpec);
    root.Add("stepHours", meta.stepHours);
    root.Add("year", year);
    root.Add("created", isoNow());
    latitudeItem.Add("first", latitude.first); latitudeItem.Add("step", latitude.step); latitudeItem.Add("count", latitude.count);
    longitudeItem.Add("first", longitude.first); longitudeItem.Add("step", longitude.step); longitudeItem.Add("count", longitude.count);
    grid.Add("latitude", latitudeItem);
    grid.Add("longitude", longitudeItem);
    root.Add("grid", grid);
    period.Add("start", formatUtc(static_cast<double>(periodFirst) * 3600.0));
    period.Add("end", formatUtc(static_cast<double>(periodLast) * 3600.0));
    period.Add("hours", static_cast<GInt64>(periodLast - periodFirst + 1));
    root.Add("period", period);
    root.Add("complete", true);
    root.Add("files", fileList);
    CPLJSONDocument document;
    document.SetRoot(root);
    if (!document.Save(utf8FromPath(index))) throw std::runtime_error("无法写出气象数据包索引：" + utf8FromPath(index));
    std::cout << "[STREAM] 气象数据包：" << meta.name << " " << formatUtc(static_cast<double>(periodFirst) * 3600.0) << " – "
              << formatUtc(static_cast<double>(periodLast) * 3600.0) << "（原始记录），" << files.size() << " 个文件\n";
    return true;
}

}  // namespace stream::era5
