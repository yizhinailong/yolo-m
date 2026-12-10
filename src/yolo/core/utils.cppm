module;

#include <stdint.h>

export module yolo.core.utils;

import std;

export import yolo.core.status;

// ============================================================================
// YOLO Core Utilities
// ============================================================================
// Common utility functions used across all YOLO tasks.
// All functions are marked inline to prevent ODR violations.
//
// Author: YOLOs-CPP Team, https://github.com/Geekgineer/YOLOs-CPP
// ============================================================================

export namespace yolo::utils {

    /// @brief Trim leading/trailing ASCII whitespace (for optional label paths)
    inline std::string trim_string(std::string_view text)
    {
        auto const is_space = [](unsigned char c) { return std::isspace(c) != 0; };
        auto const first = std::ranges::find_if_not(text, is_space);
        auto const last = std::ranges::find_if_not(text | std::views::reverse, is_space).base();
        return (first < last) ? std::string(first, last) : std::string{};
    }

    // ============================================================================
    // Math Utilities
    // ============================================================================

    /// @brief Clamp a value to a specified range [low, high]
    /// @tparam T Arithmetic type (int, float, etc.)
    /// @param value The value to clamp
    /// @param low Lower bound
    /// @param high Upper bound
    /// @return Clamped value
    template <typename T>
    requires std::is_arithmetic_v<T>
    constexpr T clamp(T value, T low, T high)
    {
        T const validLow = std::min(low, high);
        T const validHigh = std::max(low, high);
        return std::clamp(value, validLow, validHigh);
    }

    /// @brief Compute the product of elements in a vector
    /// @param shape Vector of dimensions
    /// @return Product of all elements
    inline size_t vector_product(std::span<int64_t const> shape)
    {
        if (shape.empty()) {
            return 0;
        }
        return std::accumulate(shape.begin(), shape.end(), size_t{ 1 }, std::multiplies<>{});
    }

    // ============================================================================
    // File I/O Utilities
    // ============================================================================

    /// @brief Load class names from a file (one class name per line)
    /// @param path Path to the class names file
    /// @return Class names, or an IO error when the file cannot be read
    inline Result<std::vector<std::string>> get_class_names(std::string const& path)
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
            // Remove carriage return if present (Windows compatibility)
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

    /// @brief Read a whole file into memory
    /// @param path Path to the file
    /// @return File contents, or a status describing why it could not be read
    /// @note Convenience helper for the in-memory model-loading constructors. Real
    ///       callers typically get their bytes from an encrypted store, a network
    ///       stream or an embedded resource instead.
    inline Result<std::vector<uint8_t>> read_file_bytes(std::string const& path)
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

    // ============================================================================
    // Sigmoid Activation
    // ============================================================================

    /// @brief Apply sigmoid activation: 1 / (1 + exp(-x))
    /// @param x Input value
    /// @return Sigmoid of x
    inline float sigmoid(float x)
    {
        return 1.0f / (1.0f + std::exp(-x));
    }

    /// @brief Apply sigmoid activation to a vector in-place
    /// @param values Vector of values to transform
    inline void sigmoid_inplace(std::vector<float>& values)
    {
        for (auto& v : values) {
            v = sigmoid(v);
        }
    }

} // namespace yolo::utils
