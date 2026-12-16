#pragma once

// Optional full-model observer. Keep device readback and file I/O outside
// the timed generation. Only save scores for the serial greedy reference.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <vector>

class Continuations {
    struct Close { void operator()(std::FILE* file) const { std::fclose(file); } };
    using File = std::unique_ptr<std::FILE, Close>;
    File scores_;
    File ids_;
    int width_;
    int rows_ = 0;
public:
    using Row = std::vector<int32_t>;
    Continuations(const std::filesystem::path& dir, int width) : width_(width) {
        if (std::filesystem::exists(dir / "serial.decode") || std::filesystem::exists(dir / "runs.txt"))
            throw std::runtime_error("Refusing to overwrite a previous capture");
        scores_.reset(std::fopen((dir / "serial.decode").c_str(), "wbx"));
        ids_.reset(std::fopen((dir / "runs.txt").c_str(), "wx"));
        if (!scores_ || !ids_) throw std::runtime_error("Expected a fresh writable capture directory");
    }
    void scores(const float* values, int width, int32_t selected) {
        if (width != width_ || !std::all_of(values, values + width, [](float v) { return std::isfinite(v); }) ||
            std::max_element(values, values + width) - values != selected)
            throw std::runtime_error("Serial greedy score or ID mismatch");
        if (std::fwrite(values, sizeof(float), width, scores_.get()) != size_t(width))
            throw std::runtime_error("Failed to record serial scores");
        ++rows_;
    }
    void record(const char* trial, const char* mode, const Row& ids) {
        std::fprintf(ids_.get(), "%s %s", trial, mode);
        for (int32_t id : ids) std::fprintf(ids_.get(), " %d", id);
        std::fputc('\n', ids_.get());
        if (std::ferror(ids_.get())) throw std::runtime_error("Failed to record tokens");
    }
    void finish(int count) {
        if (rows_ != count || std::fclose(scores_.release()) || std::fclose(ids_.release()))
            throw std::runtime_error("Incomplete serial capture");
    }
};
