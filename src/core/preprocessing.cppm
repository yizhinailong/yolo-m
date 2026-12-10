module;

#include <mwrap/opencv/macros.hpp>

export module yolo.core.preprocessing;

import std;
import mcpplibs.mwrap.opencv;
import yolo.core.types;
import yolo.core.utils;

export namespace yolo::preprocessing {

    struct InferenceBuffer {
        std::vector<float> blob;
        cv::Mat resized;
        cv::Mat rgb_float;
        cv::Size last_input_size;
        cv::Size last_target_size;

        void EnsureCapacity(int height, int width, int channels = 3)
        {
            size_t required = static_cast<size_t>(height * width * channels);
            if (blob.size() < required) {
                blob.resize(required);
            }
        }
    };

    void letter_box(
        cv::Mat const& image,
        cv::Mat& outImage,
        cv::Size const& newShape,
        cv::Scalar const& color = cv::Scalar(114, 114, 114),
        bool autoSize = true,
        bool scaleFill = false,
        bool scaleUp = true,
        int stride = 32)
    {

        float ratio = std::min(static_cast<float>(newShape.height) / image.rows, static_cast<float>(newShape.width) / image.cols);

        if (!scaleUp) {
            ratio = std::min(ratio, 1.0f);
        }

        int newUnpadW = static_cast<int>(std::nearbyint(image.cols * ratio));
        int newUnpadH = static_cast<int>(std::nearbyint(image.rows * ratio));

        int dw = newShape.width - newUnpadW;
        int dh = newShape.height - newUnpadH;

        if (autoSize) {
            dw = dw % stride;
            dh = dh % stride;
        } else if (scaleFill) {
            newUnpadW = newShape.width;
            newUnpadH = newShape.height;
            dw = 0;
            dh = 0;
        }

        int padLeft = dw / 2;
        int padRight = dw - padLeft;
        int padTop = dh / 2;
        int padBottom = dh - padTop;

        if (image.cols != newUnpadW || image.rows != newUnpadH) {
            cv::resize(image, outImage, cv::Size(newUnpadW, newUnpadH), 0, 0, cv::INTER_LINEAR);
        } else {
            outImage = image.clone();
        }

        cv::copyMakeBorder(outImage, outImage, padTop, padBottom, padLeft, padRight, cv::BORDER_CONSTANT, color);
    }

    void letter_box_centered(
        cv::Mat const& image,
        cv::Mat& outImage,
        cv::Size const& newShape = cv::Size(640, 640),
        bool autoSize = false,
        bool scaleFill = false,
        bool scaleUp = true,
        bool center = true,
        int stride = 32,
        cv::Scalar const& paddingValue = cv::Scalar(114, 114, 114),
        int interpolation = cv::INTER_LINEAR)
    {

        float ratio = std::min(static_cast<float>(newShape.height) / image.rows, static_cast<float>(newShape.width) / image.cols);

        if (!scaleUp) {
            ratio = std::min(ratio, 1.0f);
        }

        int newUnpadW = static_cast<int>(std::round(image.cols * ratio));
        int newUnpadH = static_cast<int>(std::round(image.rows * ratio));

        int dw = newShape.width - newUnpadW;
        int dh = newShape.height - newUnpadH;

        if (autoSize) {
            dw = dw % stride;
            dh = dh % stride;
        } else if (scaleFill) {
            newUnpadW = newShape.width;
            newUnpadH = newShape.height;
            dw = 0;
            dh = 0;
        }

        if (center) {
            dw /= 2;
            dh /= 2;
        }

        if (image.cols != newUnpadW || image.rows != newUnpadH) {
            cv::resize(image, outImage, cv::Size(newUnpadW, newUnpadH), 0, 0, interpolation);
        } else {
            outImage = image.clone();
        }

        int top = center ? static_cast<int>(std::round(dh - 0.1f)) : 0;
        int bottom = static_cast<int>(std::round(dh + 0.1f));
        int left = center ? static_cast<int>(std::round(dw - 0.1f)) : 0;
        int right = static_cast<int>(std::round(dw + 0.1f));

        cv::copyMakeBorder(outImage, outImage, top, bottom, left, right, cv::BORDER_CONSTANT, paddingValue);
    }

    BoundingBox scale_coords(
        cv::Size const& letterboxShape,
        BoundingBox const& coords,
        cv::Size const& originalShape,
        bool clip = true)
    {

        float gain = std::min(static_cast<float>(letterboxShape.height) / originalShape.height, static_cast<float>(letterboxShape.width) / originalShape.width);

        int padX = static_cast<int>(std::round((letterboxShape.width - originalShape.width * gain) / 2.0f));
        int padY = static_cast<int>(std::round((letterboxShape.height - originalShape.height * gain) / 2.0f));

        BoundingBox result;
        result.x = static_cast<int>(std::round((coords.x - padX) / gain));
        result.y = static_cast<int>(std::round((coords.y - padY) / gain));
        result.width = static_cast<int>(std::round(coords.width / gain));
        result.height = static_cast<int>(std::round(coords.height / gain));

        if (clip) {
            result.x = utils::clamp(result.x, 0, originalShape.width);
            result.y = utils::clamp(result.y, 0, originalShape.height);
            result.width = utils::clamp(result.width, 0, originalShape.width - result.x);
            result.height = utils::clamp(result.height, 0, originalShape.height - result.y);
        }

        return result;
    }

    KeyPoint scale_keypoint(
        cv::Size const& letterboxShape,
        KeyPoint const& keypoint,
        cv::Size const& originalShape,
        bool clip = true)
    {

        float gain = std::min(static_cast<float>(letterboxShape.height) / originalShape.height, static_cast<float>(letterboxShape.width) / originalShape.width);

        float padX = (letterboxShape.width - originalShape.width * gain) / 2.0f;
        float padY = (letterboxShape.height - originalShape.height * gain) / 2.0f;

        KeyPoint result;
        result.x = (keypoint.x - padX) / gain;
        result.y = (keypoint.y - padY) / gain;
        result.confidence = keypoint.confidence;

        if (clip) {
            result.x = utils::clamp(result.x, 0.0f, static_cast<float>(originalShape.width - 1));
            result.y = utils::clamp(result.y, 0.0f, static_cast<float>(originalShape.height - 1));
        }

        return result;
    }

    void get_letterbox_params(
        cv::Size const& originalShape,
        cv::Size const& letterboxShape,
        float& scale,
        float& padX,
        float& padY)
    {
        scale = std::min(static_cast<float>(letterboxShape.height) / originalShape.height, static_cast<float>(letterboxShape.width) / originalShape.width);
        padX = (letterboxShape.width - originalShape.width * scale) / 2.0f;
        padY = (letterboxShape.height - originalShape.height * scale) / 2.0f;
    }

    void letter_box_to_blob_ptr(
        cv::Mat const& image,
        float* dst,
        int targetChannels,
        cv::Size const& targetSize,
        float padColor = 114.0f)
    {

        int const srcH = image.rows;
        int const srcW = image.cols;
        int const dstH = targetSize.height;
        int const dstW = targetSize.width;

        float const scale = std::min(static_cast<float>(dstH) / srcH, static_cast<float>(dstW) / srcW);

        int const newH = static_cast<int>(std::nearbyint(srcH * scale));
        int const newW = static_cast<int>(std::nearbyint(srcW * scale));

        float const dh = (dstH - newH) / 2.0f;
        float const dw = (dstW - newW) / 2.0f;
        int const padTop = static_cast<int>(std::nearbyint(dh - 0.1f));
        int const padLeft = static_cast<int>(std::nearbyint(dw - 0.1f));

        size_t const sliceSize = static_cast<size_t>(dstH) * dstW * targetChannels;
        float const padNorm = padColor / 255.0f;
        std::fill(dst, dst + sliceSize, padNorm);

        cv::Mat resized;
        if (newW != srcW || newH != srcH) {
            cv::resize(image, resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
        } else {
            resized = image;
        }

        constexpr float scale255 = 1.0f / 255.0f;
        if (targetChannels == 3) {
            float* rChannel = dst;
            float* gChannel = dst + dstH * dstW;
            float* bChannel = dst + 2 * dstH * dstW;

            for (int y = 0; y < newH; ++y) {
                int const dstY = y + padTop;
                uchar const* row = resized.ptr<uchar>(y);

                for (int x = 0; x < newW; ++x) {
                    int const dstX = x + padLeft;
                    int const dstIdx = dstY * dstW + dstX;
                    int const srcIdx = x * 3;

                    bChannel[dstIdx] = row[srcIdx + 0] * scale255;
                    gChannel[dstIdx] = row[srcIdx + 1] * scale255;
                    rChannel[dstIdx] = row[srcIdx + 2] * scale255;
                }
            }
        } else {
            float* channel = dst;

            for (int y = 0; y < newH; ++y) {
                int const dstY = y + padTop;
                uchar const* row = resized.ptr<uchar>(y);

                for (int x = 0; x < newW; ++x) {
                    int const dstX = x + padLeft;
                    int const dstIdx = dstY * dstW + dstX;

                    channel[dstIdx] = static_cast<float>(row[x]) * scale255;
                }
            }
        }
    }

    void letter_box_to_blob(
        cv::Mat const& image,
        std::vector<float>& blob,
        int targetChannels,
        cv::Size const& targetSize,
        cv::Size& actualSize,
        float padColor = 114.0f)
    {

        actualSize = targetSize;

        size_t const totalSize = static_cast<size_t>(targetSize.height) * targetSize.width * targetChannels;
        if (blob.size() < totalSize) {
            blob.resize(totalSize);
        }

        letter_box_to_blob_ptr(image, blob.data(), targetChannels, targetSize, padColor);
    }

    void letter_box_to_batch_blob(
        std::vector<cv::Mat> const& images,
        std::vector<float>& blob,
        int targetChannels,
        cv::Size const& targetSize,
        float padColor = 114.0f)
    {

        size_t const sliceSize = static_cast<size_t>(targetSize.height) * targetSize.width * targetChannels;
        size_t const totalSize = sliceSize * images.size();
        if (blob.size() < totalSize) {
            blob.resize(totalSize);
        }

        for (size_t i = 0; i < images.size(); ++i) {
            letter_box_to_blob_ptr(images[i], blob.data() + i * sliceSize, targetChannels, targetSize, padColor);
        }
    }

    void letter_box_to_blob(
        cv::Mat const& image,
        InferenceBuffer& buffer,
        int targetChannels,
        cv::Size const& targetSize,
        cv::Size& actualSize,
        bool dynamicShape = false)
    {

        int const srcH = image.rows;
        int const srcW = image.cols;
        int dstH = targetSize.height;
        int dstW = targetSize.width;

        float const scale = std::min(static_cast<float>(dstH) / srcH, static_cast<float>(dstW) / srcW);

        int newH = static_cast<int>(std::nearbyint(srcH * scale));
        int newW = static_cast<int>(std::nearbyint(srcW * scale));

        if (dynamicShape) {
            constexpr int stride = 32;
            dstH = ((newH + stride - 1) / stride) * stride;
            dstW = ((newW + stride - 1) / stride) * stride;
        }

        actualSize = cv::Size(dstW, dstH);
        buffer.EnsureCapacity(dstH, dstW, targetChannels);

        float const dh = (dstH - newH) / 2.0f;
        float const dw = (dstW - newW) / 2.0f;
        int const padTop = static_cast<int>(std::nearbyint(dh - 0.1f));
        int const padLeft = static_cast<int>(std::nearbyint(dw - 0.1f));

        constexpr float padNorm = 114.0f / 255.0f;
        std::fill(buffer.blob.begin(), buffer.blob.begin() + dstH * dstW * targetChannels, padNorm);

        if (newW != srcW || newH != srcH) {
            cv::resize(image, buffer.resized, cv::Size(newW, newH), 0, 0, cv::INTER_LINEAR);
        } else {
            buffer.resized = image;
        }

        constexpr float scale255 = 1.0f / 255.0f;
        if (targetChannels == 3) {
            float* rChannel = buffer.blob.data();
            float* gChannel = buffer.blob.data() + dstH * dstW;
            float* bChannel = buffer.blob.data() + 2 * dstH * dstW;

            for (int y = 0; y < newH; ++y) {
                int const dstY = y + padTop;
                uchar const* row = buffer.resized.ptr<uchar>(y);
                int const rowOffset = dstY * dstW + padLeft;

                for (int x = 0; x < newW; ++x) {
                    int const dstIdx = rowOffset + x;
                    int const srcIdx = x * 3;

                    bChannel[dstIdx] = row[srcIdx + 0] * scale255;
                    gChannel[dstIdx] = row[srcIdx + 1] * scale255;
                    rChannel[dstIdx] = row[srcIdx + 2] * scale255;
                }
            }
        } else {
            float* blobPtr = buffer.blob.data();
            for (int y = 0; y < newH; ++y) {
                int const dstY = y + padTop;
                uchar const* row = buffer.resized.ptr<uchar>(y);
                int const rowOffset = dstY * dstW + padLeft;

                for (int x = 0; x < newW; ++x) {
                    blobPtr[rowOffset + x] = static_cast<float>(row[x]) * scale255;
                }
            }
        }

        buffer.last_input_size = cv::Size(srcW, srcH);
        buffer.last_target_size = actualSize;
    }

    void get_scale_pad(
        cv::Size const& originalSize,
        cv::Size const& letterboxSize,
        float& scale,
        float& padX,
        float& padY)
    {
        scale = std::min(static_cast<float>(letterboxSize.height) / originalSize.height, static_cast<float>(letterboxSize.width) / originalSize.width);

        int const newW = static_cast<int>(std::nearbyint(originalSize.width * scale));
        int const newH = static_cast<int>(std::nearbyint(originalSize.height * scale));

        float const dw = (letterboxSize.width - newW) / 2.0f;
        float const dh = (letterboxSize.height - newH) / 2.0f;
        padX = std::nearbyint(dw - 0.1f);
        padY = std::nearbyint(dh - 0.1f);
    }

    void descale_coords_batch(
        float* coords,
        size_t count,
        float scale,
        float padX,
        float padY)
    {
        float const invScale = 1.0f / scale;
        for (size_t i = 0; i < count; ++i) {
            coords[i * 2 + 0] = (coords[i * 2 + 0] - padX) * invScale;
            coords[i * 2 + 1] = (coords[i * 2 + 1] - padY) * invScale;
        }
    }

    namespace detail {

        struct ResampleCoeffs {
            int ksize{ 0 };
            std::vector<float> weights;
            std::vector<int> starts;
            std::vector<int> counts;
        };

        uchar clip8(double value)
        {
            int const rounded = static_cast<int>(std::floor(value + 0.5));
            return static_cast<uchar>(rounded < 0 ? 0 : (rounded > 255 ? 255 : rounded));
        }

        ResampleCoeffs compute_bilinear_coeffs(int inSize, int outSize)
        {
            constexpr double filterSupport = 1.0;

            double const scale = static_cast<double>(inSize) / outSize;
            double const filterscale = (scale < 1.0) ? 1.0 : scale;
            double const support = filterSupport * filterscale;
            double const invFilterscale = 1.0 / filterscale;

            ResampleCoeffs coeffs;
            coeffs.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
            coeffs.weights.assign(static_cast<size_t>(outSize) * coeffs.ksize, 0.0f);
            coeffs.starts.resize(outSize);
            coeffs.counts.resize(outSize);

            for (int i = 0; i < outSize; ++i) {
                double const center = (i + 0.5) * scale;

                int start = static_cast<int>(center - support + 0.5);
                if (start < 0) {
                    start = 0;
                }
                int end = static_cast<int>(center + support + 0.5);
                if (end > inSize) {
                    end = inSize;
                }
                int const count = end - start;

                float* w = &coeffs.weights[static_cast<size_t>(i) * coeffs.ksize];
                double total = 0.0;
                for (int k = 0; k < count; ++k) {
                    double const x = std::abs((k + start - center + 0.5) * invFilterscale);
                    double const weight = (x < 1.0) ? (1.0 - x) : 0.0;
                    w[k] = static_cast<float>(weight);
                    total += weight;
                }
                if (total != 0.0) {
                    for (int k = 0; k < count; ++k) {
                        w[k] = static_cast<float>(w[k] / total);
                    }
                }

                coeffs.starts[i] = start;
                coeffs.counts[i] = count;
            }

            return coeffs;
        }

    }

    void resize_antialias_bilinear(
        cv::Mat const& src,
        cv::Mat& dst,
        cv::Size const& dstSize)
    {
        CV_Assert(src.depth() == CV_8U && !src.empty());
        CV_Assert(dstSize.width > 0 && dstSize.height > 0);

        int const channels = src.channels();

        cv::Mat temp;
        if (src.cols != dstSize.width) {
            temp.create(src.rows, dstSize.width, src.type());
            detail::ResampleCoeffs const cx = detail::compute_bilinear_coeffs(src.cols, dstSize.width);

            for (int y = 0; y < src.rows; ++y) {
                uchar const* srcRow = src.ptr<uchar>(y);
                uchar* dstRow = temp.ptr<uchar>(y);

                for (int x = 0; x < dstSize.width; ++x) {
                    float const* w = &cx.weights[static_cast<size_t>(x) * cx.ksize];
                    int const start = cx.starts[x];
                    int const count = cx.counts[x];

                    for (int c = 0; c < channels; ++c) {
                        double acc = 0.0;
                        for (int k = 0; k < count; ++k) {
                            acc += static_cast<double>(w[k]) * srcRow[(start + k) * channels + c];
                        }
                        dstRow[x * channels + c] = detail::clip8(acc);
                    }
                }
            }
        } else {
            temp = src;
        }

        if (temp.rows != dstSize.height) {
            cv::Mat out(dstSize.height, temp.cols, src.type());
            detail::ResampleCoeffs const cy = detail::compute_bilinear_coeffs(temp.rows, dstSize.height);

            for (int y = 0; y < dstSize.height; ++y) {
                float const* w = &cy.weights[static_cast<size_t>(y) * cy.ksize];
                int const start = cy.starts[y];
                int const count = cy.counts[y];
                uchar* dstRow = out.ptr<uchar>(y);

                std::vector<uchar const*> srcRows(static_cast<size_t>(count));
                for (int k = 0; k < count; ++k) {
                    srcRows[static_cast<size_t>(k)] = temp.ptr<uchar>(start + k);
                }

                for (int x = 0; x < temp.cols; ++x) {
                    for (int c = 0; c < channels; ++c) {
                        int const offset = x * channels + c;
                        double acc = 0.0;
                        for (int k = 0; k < count; ++k) {
                            acc += static_cast<double>(w[k]) * srcRows[static_cast<size_t>(k)][offset];
                        }
                        dstRow[offset] = detail::clip8(acc);
                    }
                }
            }
            dst = out;
        } else {
            dst = temp.clone();
        }
    }

    void crop_letterbox_and_resize(
        cv::Mat const& map,
        cv::Mat& out,
        cv::Size const& originalSize,
        int interpolation = cv::INTER_LINEAR)
    {
        CV_Assert(!map.empty() && map.type() == CV_32FC1);
        CV_Assert(originalSize.width > 0 && originalSize.height > 0);

        int const mapH = map.rows;
        int const mapW = map.cols;
        int const dstH = originalSize.height;
        int const dstW = originalSize.width;

        if (mapH == dstH && mapW == dstW) {
            out = map.clone();
            return;
        }

        double const gain = std::min(static_cast<double>(mapH) / dstH, static_cast<double>(mapW) / dstW);
        double const padW = (mapW - std::nearbyint(dstW * gain)) / 2.0;
        double const padH = (mapH - std::nearbyint(dstH * gain)) / 2.0;

        int top = static_cast<int>(std::nearbyint(padH - 0.1));
        int left = static_cast<int>(std::nearbyint(padW - 0.1));
        int bottom = mapH - static_cast<int>(std::nearbyint(padH + 0.1));
        int right = mapW - static_cast<int>(std::nearbyint(padW + 0.1));

        top = std::max(0, std::min(top, mapH - 1));
        left = std::max(0, std::min(left, mapW - 1));
        bottom = std::max(top + 1, std::min(bottom, mapH));
        right = std::max(left + 1, std::min(right, mapW));

        cv::Mat const cropped = map(cv::Rect(left, top, right - left, bottom - top));
        cv::resize(cropped, out, originalSize, 0, 0, interpolation);
    }

}
