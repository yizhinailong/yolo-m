module;

#include <stdint.h>

export module yolo.core.utils;

import std;

export import yolo.core.status;

export namespace yolo::utils {

    std::string trim_string(std::string_view text)
    {
        auto const is_space = [](unsigned char c) { return std::isspace(c) != 0; };
        auto const first = std::ranges::find_if_not(text, is_space);
        auto const last = std::ranges::find_if_not(text | std::views::reverse, is_space).base();
        return (first < last) ? std::string(first, last) : std::string{};
    }

    template <typename T>
    requires std::is_arithmetic_v<T>
    constexpr T clamp(T value, T low, T high)
    {
        T const validLow = std::min(low, high);
        T const validHigh = std::max(low, high);
        return std::clamp(value, validLow, validHigh);
    }

    size_t vector_product(std::span<int64_t const> shape)
    {
        if (shape.empty()) {
            return 0;
        }
        return std::accumulate(shape.begin(), shape.end(), size_t{ 1 }, std::multiplies<>{});
    }

    Result<std::vector<std::string>> get_class_names(std::string const& path)
    {
        std::vector<std::string> classNames;
        std::string const p = trim_string(path);
        if (p.empty()) {
            return classNames;
        }
        std::ifstream infile(p);

        if (!infile) {
            return std::unexpected{ Status::IOError("failed to open class names file", p) };
        }

        std::string line;
        while (std::getline(infile, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (!line.empty()) {
                classNames.emplace_back(line);
            }
        }

        if (infile.bad()) {
            return std::unexpected{ Status::IOError("failed to read class names file", p) };
        }

        return classNames;
    }

    Result<std::vector<uint8_t>> read_file_bytes(std::string const& path)
    {
        std::ifstream file(path, std::ios::binary | std::ios::ate);

        if (!file) {
            return std::unexpected{ Status::IOError("failed to open file", path) };
        }

        std::streamsize const size = file.tellg();
        if (size <= 0) {
            return std::unexpected{ Status::Corruption("file is empty", path) };
        }

        file.seekg(0, std::ios::beg);
        std::vector<uint8_t> bytes(static_cast<size_t>(size));

        if (!file.read(reinterpret_cast<char*>(bytes.data()), size)) {
            return std::unexpected{ Status::IOError("failed to read file", path) };
        }

        return bytes;
    }

    float sigmoid(float x)
    {
        return 1.0f / (1.0f + std::exp(-x));
    }

    void sigmoid_inplace(std::vector<float>& values)
    {
        for (auto& v : values) {
            v = sigmoid(v);
        }
    }

}
