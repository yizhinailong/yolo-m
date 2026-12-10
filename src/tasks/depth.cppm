module;

#include <mwrap/opencv/macros.hpp>

export module yolo.tasks.depth;

import std;
import mcpplibs.mwrap.opencv;
import mcpplibs.mwrap.onnxruntime;
import yolo.core.drawing;
import yolo.core.preprocessing;
import yolo.core.session;
import yolo.core.types;
import yolo.core.utils;

export namespace yolo::depth {

    class YOLODepthEstimator : public OrtSessionBase {
    public:
        explicit YOLODepthEstimator(std::string const& modelPath, bool useGPU = false)
            : OrtSessionBase(modelPath, useGPU)
        {

            validateDepthOutput();

            m_buffer.EnsureCapacity(m_input_shape.height, m_input_shape.width, m_input_channels);
        }

        virtual ~YOLODepthEstimator() = default;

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
        mutable preprocessing::InferenceBuffer m_buffer;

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

            cv::Mat const mapView(mapH, mapW, CV_32FC1, const_cast<float*>(outputTensors[0].GetTensorData<float>()));

            cv::Mat result;
            preprocessing::crop_letterbox_and_resize(mapView, result, originalSize);
            return result;
        }

    private:
        void validateDepthOutput()
        {
            if (m_num_output_nodes != 1) {
                throw std::runtime_error(
                    "Expected 1 output node for a depth model, got " + std::to_string(m_num_output_nodes) +
                    ". A YOLO26-depth export has a single output of shape [1, 1, H, W].");
            }

            std::vector<int64_t> const shape =
                m_session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();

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

    std::unique_ptr<YOLODepthEstimator> create_depth_estimator(
        std::string const& modelPath,
        bool useGPU = false)
    {
        return std::make_unique<YOLODepthEstimator>(modelPath, useGPU);
    }

}
