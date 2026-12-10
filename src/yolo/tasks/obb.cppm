module;

#include <mwrap/opencv/macros.hpp>

export module yolo.tasks.obb;

import std;
import mcpplibs.mwrap.opencv;
import mcpplibs.mwrap.onnxruntime;
import yolo.core.types;
import yolo.core.version;
import yolo.core.utils;
import yolo.core.preprocessing;
import yolo.core.nms;
import yolo.core.drawing;
import yolo.core.session;

export namespace yolo::obb {

    struct OBBResult {
        OrientedBoundingBox box;
        float conf{ 0.0f };
        int class_id{ -1 };

        OBBResult() = default;

        OBBResult(OrientedBoundingBox const& box_, float conf_, int classId_)
            : box(box_), conf(conf_), class_id(classId_) {}
    };

    class YOLOOBBDetector : public OrtSessionBase {
    public:
        YOLOOBBDetector(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false)
            : OrtSessionBase(modelPath, useGPU)
        {
            auto classNames = utils::get_class_names(labelsPath);
            if (!classNames) {
                throw std::runtime_error(classNames.error().ToString());
            }
            m_class_names = std::move(*classNames);
            m_class_colors = drawing::generate_colors(m_class_names);

            m_buffer.EnsureCapacity(m_input_shape.height, m_input_shape.width, m_input_channels);
        }

        YOLOOBBDetector(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false)
            : OrtSessionBase(modelData, modelSize, useGPU)
        {
            m_class_names = classNames.empty() ? GetExportedClassNamesFromMetadata() : classNames;
            m_class_colors = drawing::generate_colors(m_class_names);

            m_buffer.EnsureCapacity(m_input_shape.height, m_input_shape.width, m_input_channels);
        }

        virtual ~YOLOOBBDetector() = default;

        std::vector<OBBResult> Detect(
            cv::Mat const& image,
            float confThreshold = 0.25f,
            float iouThreshold = 0.45f,
            int maxDet = 300)
        {
            cv::Size actualSize;
            preprocessing::letter_box_to_blob(image, m_buffer, m_input_channels, m_input_shape, actualSize, m_is_dynamic_input_shape);

            std::vector<int64_t> inputTensorShape = { 1, static_cast<int64_t>(m_input_channels), actualSize.height, actualSize.width };
            Ort::Value inputTensor = createInputTensor(m_buffer.blob.data(), inputTensorShape);

            std::vector<Ort::Value> outputTensors = runInference(inputTensor);

            return postprocess(image.size(), actualSize, outputTensors, confThreshold, iouThreshold, maxDet);
        }

        virtual std::vector<std::vector<OBBResult>> BatchDetect(
            std::vector<cv::Mat> const& images,
            float confThreshold = 0.25f,
            float iouThreshold = 0.45f,
            int maxDet = 300)
        {
            std::vector<std::vector<OBBResult>> results;
            if (images.empty()) {
                return results;
            }

            if (SupportsBatchSize(images.size()) && allOutputsAreFloat()) {
                try {
                    return batchDetectPacked(images, confThreshold, iouThreshold, maxDet);
                } catch (Ort::Exception const&) {
                }
            }

            results.reserve(images.size());
            for (auto const& image : images) {
                results.push_back(Detect(image, confThreshold, iouThreshold, maxDet));
            }
            return results;
        }

        void DrawDetections(
            cv::Mat& image,
            std::vector<OBBResult> const& results,
            int thickness = 2) const
        {
            for (auto const& det : results) {
                if (det.class_id >= 0 && static_cast<size_t>(det.class_id) < m_class_names.size()) {
                    std::string label = m_class_names[det.class_id] + ": " +
                        std::to_string(static_cast<int>(det.conf * 100)) + "%";
                    cv::Scalar const& color = m_class_colors[det.class_id % m_class_colors.size()];
                    drawing::draw_oriented_bounding_box(image, det.box, label, color, thickness);
                }
            }
        }

        [[nodiscard]] std::vector<std::string> const& GetClassNames() const { return m_class_names; }

        [[nodiscard]] std::vector<cv::Scalar> const& GetClassColors() const { return m_class_colors; }

    protected:
        std::vector<std::string> m_class_names;
        std::vector<cv::Scalar> m_class_colors;

        mutable preprocessing::InferenceBuffer m_buffer;

        std::vector<float> m_batch_blob;

        std::vector<std::vector<OBBResult>> batchDetectPacked(
            std::vector<cv::Mat> const& images,
            float confThreshold,
            float iouThreshold,
            int maxDet)
        {
            int64_t const batchSize = static_cast<int64_t>(images.size());

            cv::Size letterboxSize;
            std::vector<Ort::Value> outputTensors = runBatchInference(images, m_batch_blob, letterboxSize);

            std::vector<std::vector<OBBResult>> results;
            results.reserve(images.size());
            for (int64_t i = 0; i < batchSize; ++i) {
                std::vector<Ort::Value> itemTensors = sliceOutputBatch(outputTensors, i, batchSize);
                results.push_back(postprocess(images[static_cast<size_t>(i)].size(), letterboxSize, itemTensors, confThreshold, iouThreshold, maxDet));
            }

            return results;
        }

        std::vector<OBBResult> postprocess(
            cv::Size const& originalSize,
            cv::Size const& resizedShape,
            std::vector<Ort::Value> const& outputTensors,
            float confThreshold,
            float iouThreshold,
            int maxDet)
        {
            float const* rawOutput = outputTensors[0].GetTensorData<float>();
            std::vector<int64_t> const outputShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();

            if (outputShape.size() == 3 && outputShape[2] == 7) {
                return postprocessV26(originalSize, resizedShape, rawOutput, outputShape, confThreshold, maxDet);
            } else {
                return postprocessV8(originalSize, resizedShape, rawOutput, outputShape, confThreshold, iouThreshold, maxDet);
            }
        }

        std::vector<OBBResult> postprocessV8(
            cv::Size const& originalSize,
            cv::Size const& resizedShape,
            float const* rawOutput,
            std::vector<int64_t> const& outputShape,
            float confThreshold,
            float iouThreshold,
            int maxDet)
        {
            std::vector<OBBResult> results;

            int const numFeatures = static_cast<int>(outputShape[1]);
            int const numDetections = static_cast<int>(outputShape[2]);

            if (numDetections == 0) {
                return results;
            }

            int const numLabels = numFeatures - 5;
            if (numLabels <= 0) {
                return results;
            }

            float scale, padX, padY;
            preprocessing::get_scale_pad(originalSize, resizedShape, scale, padX, padY);
            float const invScale = 1.0f / scale;

            cv::Mat output = cv::Mat(numFeatures, numDetections, CV_32F, const_cast<float*>(rawOutput));
            output = output.t();

            std::vector<OrientedBoundingBox> letterboxBoxes;
            std::vector<float> confidences;
            std::vector<int> classIds;
            letterboxBoxes.reserve(256);
            confidences.reserve(256);
            classIds.reserve(256);

            for (int i = 0; i < numDetections; ++i) {
                float const* row = output.ptr<float>(i);

                float maxScore = row[4];
                int class_id = 0;
                for (int j = 1; j < numLabels; ++j) {
                    float const score = row[4 + j];
                    if (score > maxScore) {
                        maxScore = score;
                        class_id = j;
                    }
                }

                if (maxScore <= confThreshold) {
                    continue;
                }

                float const x = row[0];
                float const y = row[1];
                float const w = row[2];
                float const h = row[3];
                float const angle = row[4 + numLabels];

                letterboxBoxes.emplace_back(x, y, w, h, angle);
                confidences.push_back(maxScore);
                classIds.push_back(class_id);
            }

            if (letterboxBoxes.empty()) {
                return results;
            }

            std::vector<int> keepIndices = nms::nms_rotated_batched(letterboxBoxes, confidences, classIds, iouThreshold, maxDet);

            results.reserve(keepIndices.size());
            for (int idx : keepIndices) {
                OrientedBoundingBox const& lbBox = letterboxBoxes[idx];
                float const cx = (lbBox.x - padX) * invScale;
                float const cy = (lbBox.y - padY) * invScale;
                float const bw = lbBox.width * invScale;
                float const bh = lbBox.height * invScale;

                results.emplace_back(OrientedBoundingBox(cx, cy, bw, bh, lbBox.angle), confidences[idx], classIds[idx]);
            }

            return results;
        }

        std::vector<OBBResult> postprocessV26(
            cv::Size const& originalSize,
            cv::Size const& resizedShape,
            float const* rawOutput,
            std::vector<int64_t> const& outputShape,
            float confThreshold,
            int maxDet)
        {
            std::vector<OBBResult> results;

            size_t const numDetections = outputShape[1];
            size_t const numFeatures = outputShape[2];

            float scale, padX, padY;
            preprocessing::get_scale_pad(originalSize, resizedShape, scale, padX, padY);
            float const invScale = 1.0f / scale;

            for (size_t d = 0; d < numDetections && static_cast<int>(results.size()) < maxDet; ++d) {
                size_t const base = d * numFeatures;

                float const x = rawOutput[base + 0];
                float const y = rawOutput[base + 1];
                float const w = rawOutput[base + 2];
                float const h = rawOutput[base + 3];
                float const conf = rawOutput[base + 4];
                int const class_id = static_cast<int>(rawOutput[base + 5]);
                float const angle = rawOutput[base + 6];

                if (conf < confThreshold) {
                    continue;
                }

                float const cx = (x - padX) * invScale;
                float const cy = (y - padY) * invScale;
                float const bw = w * invScale;
                float const bh = h * invScale;

                results.emplace_back(OrientedBoundingBox(cx, cy, bw, bh, angle), conf, class_id);
            }

            return results;
        }
    };

}
