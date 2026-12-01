#pragma once

#include <filesystem>
#include <iosfwd>
#include <string>
#include <vector>

#ifndef STREAM_ENGINE_PIXEL
#define STREAM_ENGINE_PIXEL 0
#endif
#ifndef STREAM_ENGINE_SCENE
#define STREAM_ENGINE_SCENE 0
#endif
#ifndef STREAM_ENGINE_USD
#define STREAM_ENGINE_USD 0
#endif

namespace stream_engine {

int runPixel(const std::vector<std::string>& args);
void writePixelCapabilities(std::ostream& output);
int runScene(int argc, char** argv);
const char* sceneModes();
void writeSceneCapabilities(std::ostream& output);
int runUsd(const std::vector<std::string>& args, const std::filesystem::path& runtimeDirectory);

} // namespace stream_engine
