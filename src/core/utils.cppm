module;

#include <stdint.h>

export module yolos.core.utils;

import std;

// ============================================================================
// YOLO Core Utilities
// ============================================================================
// Common utility functions used across all YOLO tasks.
// All functions are marked inline to prevent ODR violations.
//
// Author: YOLOs-CPP Team, https://github.com/Geekgineer/YOLOs-CPP
// ============================================================================

export namespace yolos::utils {

    /// @brief Trim leading/trailing ASCII whitespace (for optional label paths)
    inline std::string trim_string(std::string const& s)
    {
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
            ++a;
        }
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
            --b;
        }
        return s.substr(a, b - a);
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
    inline typename std::enable_if<std::is_arithmetic<T>::value, T>::type
    clamp(T const& value, T const& low, T const& high)
    {
        // Ensure range is valid; swap if necessary
        T validLow = low < high ? low : high;
        T validHigh = low < high ? high : low;

        if (value < validLow) {
            return validLow;
        }
        if (value > validHigh) {
            return validHigh;
        }
        return value;
    }

    /// @brief Compute the product of elements in a vector
    /// @param shape Vector of dimensions
    /// @return Product of all elements
    inline size_t vector_product(std::vector<int64_t> const& shape)
    {
        if (shape.empty()) {
            return 0;
        }
        return std::accumulate(shape.begin(), shape.end(), 1ULL, std::multiplies<size_t>());
    }

    // ============================================================================
    // File I/O Utilities
    // ============================================================================

    /// @brief Load class names from a file (one class name per line)
    /// @param path Path to the class names file
    /// @return Vector of class names
    inline std::vector<std::string> get_class_names(std::string const& path)
    {
        std::vector<std::string> classNames;
        std::string const p = trim_string(path);
        if (p.empty()) {
            return classNames;
        }
        std::ifstream infile(p);

        if (!infile) {
            std::cerr << "[ERROR] Failed to open class names file: " << p << std::endl;
            return classNames;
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

        return classNames;
    }

    /// @brief Read a whole file into memory
    /// @param path Path to the file
    /// @return File contents; empty vector on failure
    /// @note Convenience helper for the in-memory model-loading constructors. Real
    ///       callers typically get their bytes from an encrypted store, a network
    ///       stream or an embedded resource instead.
    inline std::vector<uint8_t> read_file_bytes(std::string const& path)
    {
        std::vector<uint8_t> bytes;
        std::ifstream file(path, std::ios::binary | std::ios::ate);

        if (!file) {
            std::cerr << "[ERROR] Failed to open file: " << path << std::endl;
            return bytes;
        }

        std::streamsize const size = file.tellg();
        if (size <= 0) {
            std::cerr << "[ERROR] File is empty: " << path << std::endl;
            return bytes;
        }

        file.seekg(0, std::ios::beg);
        bytes.resize(static_cast<size_t>(size));

        if (!file.read(reinterpret_cast<char*>(bytes.data()), size)) {
            std::cerr << "[ERROR] Failed to read file: " << path << std::endl;
            bytes.clear();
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

} // namespace yolos::utils
