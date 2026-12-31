// ==========================================================================
// 文件：reference_record.h（像元单源核对照程序共用，2026-12-12）
// 功能：把对照程序里 CPU 侧（原实现 / 去重后的包装）每一项输出按名称累积成 64 位指纹（FNV-1a，按调用顺序，NaN 统一），
//   以便原实现删除、改为调用单源核之后，仍能确认 CPU 结果与删除前逐位相同。
// 用法：环境变量 STREAM_CHECK_REFERENCE=record|verify，STREAM_CHECK_REFERENCE_FILE=<文件>（缺省 tests/stream/data/<程序名>.reference）。
//   record：运行结束写出 “样本数 / 名称 计数 指纹”；verify：读入并逐名比较（样本数取文件里的值），不一致的名称计入失败。
//   不设环境变量时不做任何事（原来的逐位对照照常进行）。
// ==========================================================================
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

// 对照程序共享记录格式，但每次运行独立保存统计。
namespace stream_check {

// 按字段名称累积样本序列指纹，支持关闭、记录和复核三种模式。
class Reference {
public:
    // 从环境变量确定模式和路径，只有复核模式会在启动时读取参考文件。
    explicit Reference(const char* program)
    {
        const char* mode = std::getenv("STREAM_CHECK_REFERENCE");
        if (mode && std::strcmp(mode, "record") == 0) mode_ = Mode::Record;
        else if (mode && std::strcmp(mode, "verify") == 0) mode_ = Mode::Verify;
        const char* file = std::getenv("STREAM_CHECK_REFERENCE_FILE");
        path_ = file && *file ? file : std::string(STREAM_CHECK_DATA_DIR) + "/" + program + ".reference";
        if (mode_ == Mode::Verify) load();
    }

    // 记录和复核都需要采集输出，关闭时可跳过。
    bool active() const { return mode_ != Mode::Off; }
    // 仅复核模式需要以已经保存的记录为基准。
    bool verifying() const { return mode_ == Mode::Verify; }
    // 记录时用命令行的样本数；核对时用文件里的样本数（两次运行的输入序列必须相同）。
    int samples(int requested)
    {
        if (mode_ == Mode::Verify && storedSamples_ > 0) return storedSamples_;
        samples_ = requested;
        return requested;
    }

    // 先统一 NaN 位型，再按低字节到高字节的固定顺序更新字段指纹与计数。
    void observe(const char* name, double value)
    {
        if (mode_ == Mode::Off) return;
        if (std::isnan(value)) value = std::numeric_limits<double>::quiet_NaN();
        std::uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        if (std::isnan(value)) bits = 0x7ff8000000000000ull;
        Entry& entry = entries_[name];
        for (int k = 0; k < 8; ++k) {
            entry.hash ^= (bits >> (8 * k)) & 0xffu;
            entry.hash *= 1099511628211ull;
        }
        ++entry.count;
    }

    // 运行结束：record 写文件；verify 比较。返回不一致的名称数。
    int finish()
    {
        if (mode_ == Mode::Record) {
            std::ofstream out(path_, std::ios::trunc);
            out << "samples " << samples_ << "\n";
            for (const auto& [name, entry] : entries_) out << name << " " << entry.count << " " << entry.hash << "\n";
            std::printf("reference recorded: %s (%zu names)\n", path_.c_str(), entries_.size());
            return out ? 0 : 1;
        }
        if (mode_ != Mode::Verify) return 0;
        int bad = 0;
        for (const auto& [name, stored] : stored_) {
            const auto found = entries_.find(name);
            if (found == entries_.end() || found->second.count != stored.count || found->second.hash != stored.hash) {
                if (bad < 20)
                    std::printf("REFERENCE MISMATCH %s: stored %llu values, now %llu\n", name.c_str(),
                                static_cast<unsigned long long>(stored.count),
                                static_cast<unsigned long long>(found == entries_.end() ? 0 : found->second.count));
                ++bad;
            }
        }
        for (const auto& [name, entry] : entries_)
            if (!stored_.count(name)) {
                if (bad < 20) std::printf("REFERENCE NEW NAME %s (%llu values)\n", name.c_str(), static_cast<unsigned long long>(entry.count));
                ++bad;
            }
        std::printf("reference verify: %s, %zu names, %d mismatching\n", path_.c_str(), stored_.size(), bad);
        return bad;
    }

private:
    enum class Mode { Off, Record, Verify };
    // 单个字段的样本总数与顺序相关的滚动指纹。
    struct Entry {
        std::uint64_t hash = 1469598103934665603ull;
        std::uint64_t count = 0;
    };

    // 读取参考样本数及各字段的计数和指纹，供结束时比对。
    void load()
    {
        std::ifstream in(path_);
        if (!in) {
            std::printf("reference file missing: %s\n", path_.c_str());
            stored_["<missing file>"] = Entry{};
            return;
        }
        std::string line;
        while (std::getline(in, line)) {
            std::istringstream fields(line);
            std::string name;
            fields >> name;
            if (name == "samples") { fields >> storedSamples_; continue; }
            Entry entry;
            fields >> entry.count >> entry.hash;
            if (!name.empty()) stored_[name] = entry;
        }
    }

    Mode mode_ = Mode::Off;
    std::string path_;
    int samples_ = 0, storedSamples_ = 0;
    std::map<std::string, Entry> entries_, stored_;
};

}  // namespace stream_check
