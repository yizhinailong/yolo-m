module;

#include <mwrap/opencv/macros.hpp>

export module yolos.tasks.depth;

import std;
import mcpplibs.mwrap.opencv;
import mcpplibs.mwrap.onnxruntime;
import yolos.core.drawing;
import yolos.core.preprocessing;
import yolos.core.session;
import yolos.core.types;
import yolos.core.utils;

// ============================================================================
// YOLO Monocular Depth Estimation
// ============================================================================
// Per-pixel metric depth estimation using YOLO26-depth models.
//
// The exported ONNX graph already contains the clamp, exp, log-affine
// calibration and 4x upsample from Ultralytics' Depth head, so output0 is
// dense metric depth in meters at the model input resolution. Postprocessing
// is only: crop the letterbox padding, rescale to the original image size.
//
// Author: YOLOs-CPP Team, https://github.com/Geekgineer/YOLOs-CPP
// ============================================================================

export namespace yolos::depth {

    // ============================================================================
    // YOLODepthEstimator
    // ============================================================================

    /// @brief Monocular metric depth estimator for YOLO26-depth models
    ///
    /// Depth has no classes, no confidence and no IoU: the model emits one dense
    /// map, so this class intentionally exposes none of those parameters.
    class YOLODepthEstimator : public OrtSessionBase {
    public:
        /// @brief Constructor
        /// @param modelPath Path to the ONNX model file
        /// @param useGPU Whether to use GPU (CUDA) for inference
        /// @throws std::runtime_error if the model does not look like a depth export
        explicit YOLODepthEstimator(std::string const& modelPath, bool useGPU = false)
            : OrtSessionBase(modelPath, useGPU)
        {

            validateDepthOutput();

            // Pre-allocate inference buffer
            m_buffer.EnsureCapacity(m_input_shape.height, m_input_shape.width, m_input_channels);
        }

        virtual ~YOLODepthEstimator() = default;

        /// @brief Estimate per-pixel metric depth
        /// @param image Input image (BGR format)
        /// @return CV_32FC1 depth in meters, sized to @p image; empty if @p image is empty
        /// @note Values are metric meters straight from the model. They are never
        ///       normalized or rescaled here; use DrawDepth() / drawing::draw_depth_map()
        ///       to visualize.
        cv::Mat Estimate(cv::Mat const& image)
        {
            if (image.empty()) {
                return cv::Mat();
            }

            cv::Size actualSize;
            preprocessing::letter_box_to_blob(image, m_buffer, m_input_channels, m_input_shape, actualSize, m_is_dynamic_input_shape);

            std::vector<int64_t> const inputTensorShape = {
                1,
                static_cast<int64_t>(m_input_channels),
                actualSize.height,
                actualSize.width
            };
            Ort::Value inputTensor = createInputTensor(m_buffer.blob.data(), inputTensorShape);

            std::vector<Ort::Value> outputTensors = runInference(inputTensor);

            return postprocess(image.size(), outputTensors);
        }

        /// @brief Blend a colorized depth map over an image
        /// @param image Image to draw on, modified in place
        /// @param depth Depth map from Estimate()
        /// @param alpha Blend factor for the heatmap
        /// @param cmap Colormap to apply
        /// @param mode Disparity or metric normalization
        /// @note Forwards to drawing::draw_depth_map(). For video, prefer calling that
        ///       directly with explicit vmin/vmax: per-frame percentile normalization
        ///       makes the overlay flicker.
        void DrawDepth(
            cv::Mat& image,
            cv::Mat const& depth,
            float alpha = 0.6f,
            drawing::DepthColormap cmap = drawing::DepthColormap::Jet,
            drawing::DepthNorm mode = drawing::DepthNorm::Disparity) const
        {
            drawing::draw_depth_map(image, depth, alpha, cmap, mode);
        }

    protected:
        // Pre-allocated buffer for inference (avoids per-frame allocations)
        mutable preprocessing::InferenceBuffer m_buffer;

        /// @brief Crop letterbox padding and rescale the dense map to the original size
        /// @param originalSize Size of the un-letterboxed input image
        /// @param outputTensors Tensors returned by runInference()
        /// @return CV_32FC1 depth in meters at @p originalSize
        cv::Mat postprocess(
            cv::Size const& originalSize,
            std::vector<Ort::Value> const& outputTensors)
        {
            if (outputTensors.empty()) {
                return cv::Mat();
            }

            std::vector<int64_t> const shape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();
            if (shape.size() != 4 || shape[1] != 1) {
                throw std::runtime_error(
                    "Unexpected depth output shape. Expected [1, 1, H, W].");
            }

            int const mapH = static_cast<int>(shape[2]);
            int const mapW = static_cast<int>(shape[3]);

            // Wrap the tensor without copying; cv::resize makes the only copy.
            cv::Mat const mapView(mapH, mapW, CV_32FC1, const_cast<float*>(outputTensors[0].GetTensorData<float>()));

            cv::Mat result;
            preprocessing::crop_letterbox_and_resize(mapView, result, originalSize);
            return result;
        }

    private:
        /// @brief Fail fast when handed a model that is not a depth export
        void validateDepthOutput()
        {
            if (m_num_output_nodes != 1) {
                throw std::runtime_error(
                    "Expected 1 output node for a depth model, got " + std::to_string(m_num_output_nodes) +
                    ". A YOLO26-depth export has a single output of shape [1, 1, H, W].");
            }

            std::vector<int64_t> const shape =
                m_session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();

            // Dimension 1 may be -1 on a dynamic export; anything else must be exactly 1.
            bool const rankOk = shape.size() == 4;
            bool const channelOk = rankOk && (shape[1] == 1 || shape[1] == -1);
            if (!rankOk || !channelOk) {
                std::string got = "[";
                for (size_t i = 0; i < shape.size(); ++i) {
                    got += std::to_string(shape[i]);
                    if (i + 1 < shape.size()) {
                        got += ", ";
                    }
                }
                got += "]";
                throw std::runtime_error(
                    "Model output shape " + got + " is not a depth map. A YOLO26-depth export " "has a single output of shape [1, 1, H, W].");
            }
        }
    };

    // ============================================================================
    // Factory Function
    // ============================================================================

    /// @brief Create a depth estimator
    /// @param modelPath Path to the ONNX model
    /// @param useGPU Whether to use GPU
    /// @return Unique pointer to estimator
    inline std::unique_ptr<YOLODepthEstimator> create_depth_estimator(
        std::string const& modelPath,
        bool useGPU = false)
    {
        return std::make_unique<YOLODepthEstimator>(modelPath, useGPU);
    }

} // namespace yolos::depth
