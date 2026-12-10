module;

#include <mwrap/opencv/macros.hpp>

export module yolo.core.drawing;

import std;
import mcpplibs.mwrap.opencv;
import yolo.core.types;

export namespace yolo::drawing {

    std::vector<cv::Scalar> generate_colors(
        std::vector<std::string> const& classNames,
        int seed = 42)
    {
        static std::unordered_map<size_t, std::vector<cv::Scalar>> colorCache;

        size_t hashKey = 0;
        for (auto const& name : classNames) {
            hashKey ^= std::hash<std::string>{}(name) + 0x9e3779b9 + (hashKey << 6) + (hashKey >> 2);
        }

        auto it = colorCache.find(hashKey);
        if (it != colorCache.end()) {
            return it->second;
        }

        std::vector<cv::Scalar> colors;
        colors.reserve(classNames.size());

        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> dist(0, 255);

        for (size_t i = 0; i < classNames.size(); ++i) {
            colors.emplace_back(cv::Scalar(dist(rng), dist(rng), dist(rng)));
        }

        colorCache[hashKey] = colors;
        return colors;
    }

    std::vector<cv::Scalar> const& get_pose_palette()
    {
        static std::vector<cv::Scalar> const palette = {
            cv::Scalar(0, 128, 255),
            cv::Scalar(51, 153, 255),
            cv::Scalar(102, 178, 255),
            cv::Scalar(0, 230, 230),
            cv::Scalar(255, 153, 255),
            cv::Scalar(255, 204, 153),
            cv::Scalar(255, 102, 255),
            cv::Scalar(255, 51, 255),
            cv::Scalar(255, 178, 102),
            cv::Scalar(255, 153, 51),
            cv::Scalar(153, 153, 255),
            cv::Scalar(102, 102, 255),
            cv::Scalar(51, 51, 255),
            cv::Scalar(153, 255, 153),
            cv::Scalar(102, 255, 102),
            cv::Scalar(51, 255, 51),
            cv::Scalar(0, 255, 0),
            cv::Scalar(255, 0, 0),
            cv::Scalar(0, 0, 255),
            cv::Scalar(255, 255, 255)
        };
        return palette;
    }

    void draw_bounding_box(
        cv::Mat& image,
        BoundingBox const& box,
        std::string const& label,
        cv::Scalar const& color,
        int thickness = 2)
    {
        cv::rectangle(image, cv::Point(box.x, box.y), cv::Point(box.x + box.width, box.y + box.height), color, thickness, cv::LINE_AA);

        if (!label.empty()) {
            int fontFace = cv::FONT_HERSHEY_SIMPLEX;
            double fontScale = std::min(image.rows, image.cols) * 0.0008;
            fontScale = std::max(fontScale, 0.4);
            int textThickness = std::max(1, static_cast<int>(std::min(image.rows, image.cols) * 0.002));
            int baseline = 0;

            cv::Size textSize = cv::getTextSize(label, fontFace, fontScale, textThickness, &baseline);

            int labelY = std::max(box.y, textSize.height + 5);
            cv::Point labelTopLeft(box.x, labelY - textSize.height - 5);
            cv::Point labelBottomRight(box.x + textSize.width + 5, labelY + baseline - 5);

            cv::rectangle(image, labelTopLeft, labelBottomRight, color, cv::FILLED);
            cv::putText(image, label, cv::Point(box.x + 2, labelY - 2), fontFace, fontScale, cv::Scalar(255, 255, 255), textThickness, cv::LINE_AA);
        }
    }

    void draw_bounding_box_with_mask(
        cv::Mat& image,
        BoundingBox const& box,
        std::string const& label,
        cv::Scalar const& color,
        float maskAlpha = 0.4f)
    {
        cv::Mat overlay = image.clone();
        cv::rectangle(overlay, cv::Rect(box.x, box.y, box.width, box.height), color, cv::FILLED);
        cv::addWeighted(overlay, maskAlpha, image, 1.0f - maskAlpha, 0, image);

        draw_bounding_box(image, box, label, color, 2);
    }

    void draw_oriented_bounding_box(
        cv::Mat& image,
        OrientedBoundingBox const& obb,
        std::string const& label,
        cv::Scalar const& color,
        int thickness = 2)
    {
        cv::RotatedRect rotatedRect(
            cv::Point2f(obb.x, obb.y),
            cv::Size2f(obb.width, obb.height),
            obb.angle * 180.0f / static_cast<float>(CV_PI));

        cv::Point2f vertices[4];
        rotatedRect.points(vertices);

        for (int i = 0; i < 4; ++i) {
            cv::line(image, vertices[i], vertices[(i + 1) % 4], color, thickness, cv::LINE_AA);
        }

        if (!label.empty()) {
            int fontFace = cv::FONT_HERSHEY_DUPLEX;
            double fontScale = 0.5;
            int textThickness = 1;
            int baseline;

            cv::Size labelSize = cv::getTextSize(label, fontFace, fontScale, textThickness, &baseline);

            int x = static_cast<int>(obb.x - obb.width / 2);
            int y = static_cast<int>(obb.y - obb.height / 2) - 5;

            x = std::max(0, std::min(x, image.cols - labelSize.width));
            y = std::max(labelSize.height, std::min(y, image.rows - baseline));

            cv::Scalar labelBgColor = color * 0.6;
            cv::rectangle(image, cv::Rect(x, y - labelSize.height, labelSize.width, labelSize.height + baseline), labelBgColor, cv::FILLED);
            cv::putText(image, label, cv::Point(x, y), fontFace, fontScale, cv::Scalar::all(255), textThickness, cv::LINE_AA);
        }
    }

    void draw_pose_skeleton(
        cv::Mat& image,
        std::vector<KeyPoint> const& keypoints,
        std::vector<std::pair<int, int>> const& skeleton,
        int kptRadius = 4,
        float kptThreshold = 0.5f,
        int lineThickness = 2)
    {
        auto const& palette = get_pose_palette();

        static std::vector<int> const kptColorIndices = { 16, 16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 9, 9, 9, 9, 9, 9 };
        static std::vector<int> const limbColorIndices = { 9, 9, 9, 9, 7, 7, 7, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 16 };

        std::vector<cv::Point> kptPoints(keypoints.size(), cv::Point(-1, -1));
        std::vector<bool> valid(keypoints.size(), false);

        for (size_t i = 0; i < keypoints.size(); ++i) {
            if (keypoints[i].confidence >= kptThreshold) {
                int x = static_cast<int>(std::round(keypoints[i].x));
                int y = static_cast<int>(std::round(keypoints[i].y));
                kptPoints[i] = cv::Point(x, y);
                valid[i] = true;

                int colorIdx = (i < kptColorIndices.size()) ? kptColorIndices[i] : 0;
                cv::circle(image, cv::Point(x, y), kptRadius, palette[colorIdx], -1, cv::LINE_AA);
            }
        }

        for (size_t j = 0; j < skeleton.size(); ++j) {
            int src = skeleton[j].first;
            int dst = skeleton[j].second;

            if (src < static_cast<int>(keypoints.size()) &&
                dst < static_cast<int>(keypoints.size()) &&
                valid[src] && valid[dst]) {
                int limbColorIdx = (j < limbColorIndices.size()) ? limbColorIndices[j] : 0;
                cv::line(image, kptPoints[src], kptPoints[dst], palette[limbColorIdx], lineThickness, cv::LINE_AA);
            }
        }
    }

    void draw_segmentation_mask(
        cv::Mat& image,
        cv::Mat const& mask,
        cv::Scalar const& color,
        float alpha = 0.5f)
    {
        if (mask.empty()) {
            return;
        }

        cv::Mat maskGray;
        if (mask.channels() == 3) {
            cv::cvtColor(mask, maskGray, cv::COLOR_BGR2GRAY);
        } else {
            maskGray = mask;
        }

        cv::Mat maskBinary;
        cv::threshold(maskGray, maskBinary, 127, 255, cv::THRESH_BINARY);

        cv::Mat coloredMask;
        cv::cvtColor(maskBinary, coloredMask, cv::COLOR_GRAY2BGR);
        coloredMask.setTo(color, maskBinary);

        cv::addWeighted(image, 1.0, coloredMask, alpha, 0, image);
    }

    enum class DepthColormap {
        Jet,
        Inferno
    };

    enum class DepthNorm {
        Disparity,
        Metric
    };

    namespace detail {

        float percentile_in_place(std::vector<float>& pool, double q)
        {
            if (pool.empty()) {
                return 0.0f;
            }
            if (pool.size() == 1) {
                return pool[0];
            }

            double const pos = (static_cast<double>(pool.size()) - 1.0) * q / 100.0;
            size_t const lo = static_cast<size_t>(std::floor(pos));
            size_t const hi = static_cast<size_t>(std::ceil(pos));
            double const frac = pos - static_cast<double>(lo);

            std::nth_element(pool.begin(), pool.begin() + static_cast<std::ptrdiff_t>(lo), pool.end());
            double const loVal = pool[lo];
            if (hi == lo) {
                return static_cast<float>(loVal);
            }

            double const hiVal = *std::min_element(pool.begin() + static_cast<std::ptrdiff_t>(lo) + 1, pool.end());
            return static_cast<float>(loVal * (1.0 - frac) + hiVal * frac);
        }

    }

    cv::Mat colorize_depth(
        cv::Mat const& depth,
        DepthColormap cmap = DepthColormap::Jet,
        DepthNorm mode = DepthNorm::Disparity,
        float vmin = std::numeric_limits<float>::quiet_NaN(),
        float vmax = std::numeric_limits<float>::quiet_NaN())
    {
        CV_Assert(!depth.empty() && depth.type() == CV_32FC1);

        int const rows = depth.rows;
        int const cols = depth.cols;

        cv::Mat values(rows, cols, CV_32FC1, cv::Scalar(0.0f));
        std::vector<float> pool;
        pool.reserve(static_cast<size_t>(rows) * cols);

        for (int y = 0; y < rows; ++y) {
            float const* dRow = depth.ptr<float>(y);
            float* vRow = values.ptr<float>(y);
            for (int x = 0; x < cols; ++x) {
                if (dRow[x] > 0.0f) {
                    vRow[x] = (mode == DepthNorm::Disparity) ? (1.0f / dRow[x]) : dRow[x];
                    pool.push_back(vRow[x]);
                }
            }
        }

        float lo = vmin;
        float hi = vmax;
        if (std::isnan(lo) || std::isnan(hi)) {
            float derivedLo = 0.0f;
            float derivedHi = 1.0f;
            if (!pool.empty()) {
                if (mode == DepthNorm::Disparity) {
                    derivedLo = detail::percentile_in_place(pool, 2.0);
                    derivedHi = detail::percentile_in_place(pool, 98.0);
                } else {
                    auto const minMax = std::minmax_element(pool.begin(), pool.end());
                    derivedLo = *minMax.first;
                    derivedHi = *minMax.second;
                }
            }
            if (std::isnan(lo)) {
                lo = derivedLo;
            }
            if (std::isnan(hi)) {
                hi = derivedHi;
            }
        }
        if (hi <= lo) {
            hi = lo + 1e-6f;
        }

        cv::Mat indices(rows, cols, CV_8UC1);
        float const span = hi - lo;
        for (int y = 0; y < rows; ++y) {
            float const* vRow = values.ptr<float>(y);
            uchar* iRow = indices.ptr<uchar>(y);
            for (int x = 0; x < cols; ++x) {
                float dn = (vRow[x] - lo) / span;
                dn = std::min(1.0f, std::max(0.0f, dn));
                iRow[x] = static_cast<uchar>(dn * 255.0f);
            }
        }

        cv::Mat colored;
        cv::applyColorMap(indices, colored, (cmap == DepthColormap::Inferno) ? cv::COLORMAP_INFERNO : cv::COLORMAP_JET);

        for (int y = 0; y < rows; ++y) {
            float const* dRow = depth.ptr<float>(y);
            cv::Vec3b* cRow = colored.ptr<cv::Vec3b>(y);
            for (int x = 0; x < cols; ++x) {
                if (!(dRow[x] > 0.0f)) {
                    cRow[x] = cv::Vec3b(0, 0, 0);
                }
            }
        }

        return colored;
    }

    void draw_depth_map(
        cv::Mat& image,
        cv::Mat const& depth,
        float alpha = 0.6f,
        DepthColormap cmap = DepthColormap::Jet,
        DepthNorm mode = DepthNorm::Disparity,
        float vmin = std::numeric_limits<float>::quiet_NaN(),
        float vmax = std::numeric_limits<float>::quiet_NaN())
    {
        if (image.empty() || depth.empty()) {
            return;
        }

        cv::Mat heat = colorize_depth(depth, cmap, mode, vmin, vmax);
        if (heat.size() != image.size()) {
            cv::resize(heat, heat, image.size(), 0, 0, cv::INTER_LINEAR);
        }

        cv::addWeighted(image, 1.0 - alpha, heat, alpha, 0.0, image);
    }

}
