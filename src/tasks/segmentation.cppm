module;

#include <mwrap/opencv/macros.hpp>

export module yolo.tasks.segmentation;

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

export namespace yolo::seg {

    struct Segmentation {
        BoundingBox box;
        float conf{ 0.0f };
        int class_id{ 0 };
        cv::Mat mask;

        Segmentation() = default;

        Segmentation(BoundingBox const& box_, float conf_, int classId_, cv::Mat const& mask_)
            : box(box_), conf(conf_), class_id(classId_), mask(mask_) {}
    };

    class YOLOSegDetector : public OrtSessionBase {
    public:
        YOLOSegDetector(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false)
            : OrtSessionBase(modelPath, useGPU)
        {

            if (m_num_output_nodes != 2) {
                throw std::runtime_error("Expected 2 output nodes for segmentation model (output0 and output1)");
            }

            auto classNames = utils::get_class_names(labelsPath);
            if (!classNames) {
                throw std::runtime_error(classNames.error().ToString());
            }
            m_class_names = std::move(*classNames);
            m_class_colors = drawing::generate_colors(m_class_names);

            m_buffer.EnsureCapacity(m_input_shape.height, m_input_shape.width, m_input_channels);
        }

        YOLOSegDetector(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false)
            : OrtSessionBase(modelData, modelSize, useGPU)
        {

            if (m_num_output_nodes != 2) {
                throw std::runtime_error("Expected 2 output nodes for segmentation model (output0 and output1)");
            }

            m_class_names = classNames.empty() ? GetExportedClassNamesFromMetadata() : classNames;
            m_class_colors = drawing::generate_colors(m_class_names);

            m_buffer.EnsureCapacity(m_input_shape.height, m_input_shape.width, m_input_channels);
        }

        virtual ~YOLOSegDetector() = default;

        std::vector<Segmentation> Segment(
            cv::Mat const& image,
            float confThreshold = 0.4f,
            float iouThreshold = 0.45f)
        {
            cv::Size actualSize;
            preprocessing::letter_box_to_blob(image, m_buffer, m_input_channels, m_input_shape, actualSize, m_is_dynamic_input_shape);

            std::vector<int64_t> inputTensorShape = { 1, static_cast<int64_t>(m_input_channels), actualSize.height, actualSize.width };
            Ort::Value inputTensor = createInputTensor(m_buffer.blob.data(), inputTensorShape);

            std::vector<Ort::Value> outputTensors = runInference(inputTensor);

            return postprocess(image.size(), actualSize, outputTensors, confThreshold, iouThreshold);
        }

        virtual std::vector<std::vector<Segmentation>> BatchSegment(
            std::vector<cv::Mat> const& images,
            float confThreshold = 0.4f,
            float iouThreshold = 0.45f)
        {
            std::vector<std::vector<Segmentation>> results;
            if (images.empty()) {
                return results;
            }

            if (SupportsBatchSize(images.size()) && allOutputsAreFloat()) {
                try {
                    return batchSegmentPacked(images, confThreshold, iouThreshold);
                } catch (Ort::Exception const&) {
                }
            }

            results.reserve(images.size());
            for (auto const& image : images) {
                results.push_back(Segment(image, confThreshold, iouThreshold));
            }
            return results;
        }

        void DrawSegmentations(
            cv::Mat& image,
            std::vector<Segmentation> const& results,
            float maskAlpha = 0.5f) const
        {
            for (auto const& seg : results) {
                if (seg.class_id < 0 || static_cast<size_t>(seg.class_id) >= m_class_names.size()) {
                    continue;
                }

                cv::Scalar const& color = m_class_colors[seg.class_id % m_class_colors.size()];

                if (!seg.mask.empty()) {
                    drawing::draw_segmentation_mask(image, seg.mask, color, maskAlpha);
                }

                std::string label = m_class_names[seg.class_id] + ": " +
                    std::to_string(static_cast<int>(seg.conf * 100)) + "%";
                drawing::draw_bounding_box(image, seg.box, label, color);
            }
        }

        void DrawMasksOnly(
            cv::Mat& image,
            std::vector<Segmentation> const& results,
            float maskAlpha = 0.5f) const
        {
            for (auto const& seg : results) {
                if (seg.class_id < 0 || static_cast<size_t>(seg.class_id) >= m_class_names.size()) {
                    continue;
                }
                cv::Scalar const& color = m_class_colors[seg.class_id % m_class_colors.size()];
                if (!seg.mask.empty()) {
                    drawing::draw_segmentation_mask(image, seg.mask, color, maskAlpha);
                }
            }
        }

        [[nodiscard]] std::vector<std::string> const& GetClassNames() const { return m_class_names; }

        [[nodiscard]] std::vector<cv::Scalar> const& GetClassColors() const { return m_class_colors; }

        void SetAgnosticNMS(bool enable) { m_agnostic_nms = enable; }

        [[nodiscard]] bool IsAgnosticNMS() const { return m_agnostic_nms; }

    protected:
        std::vector<std::string> m_class_names;
        std::vector<cv::Scalar> m_class_colors;
        bool m_agnostic_nms{ false };
        static constexpr float MASK_THRESHOLD = 0.5f;

        mutable preprocessing::InferenceBuffer m_buffer;

        std::vector<float> m_batch_blob;

        std::vector<std::vector<Segmentation>> batchSegmentPacked(
            std::vector<cv::Mat> const& images,
            float confThreshold,
            float iouThreshold)
        {
            int64_t const batchSize = static_cast<int64_t>(images.size());

            cv::Size letterboxSize;
            std::vector<Ort::Value> outputTensors = runBatchInference(images, m_batch_blob, letterboxSize);

            std::vector<std::vector<Segmentation>> results;
            results.reserve(images.size());
            for (int64_t i = 0; i < batchSize; ++i) {
                std::vector<Ort::Value> itemTensors = sliceOutputBatch(outputTensors, i, batchSize);
                results.push_back(postprocess(images[static_cast<size_t>(i)].size(), letterboxSize, itemTensors, confThreshold, iouThreshold));
            }

            return results;
        }

        std::vector<Segmentation> postprocess(
            cv::Size const& originalSize,
            cv::Size const& letterboxSize,
            std::vector<Ort::Value> const& outputTensors,
            float confThreshold,
            float iouThreshold)
        {
            std::vector<Segmentation> results;

            if (outputTensors.size() < 2) {
                return results;
            }

            float const* output0 = outputTensors[0].GetTensorData<float>();
            float const* output1 = outputTensors[1].GetTensorData<float>();

            auto shape0 = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();
            auto shape1 = outputTensors[1].GetTensorTypeAndShapeInfo().GetShape();

            if (shape1.size() != 4 || shape1[1] != 32) {
                throw std::runtime_error("Unexpected mask output shape. Expected [1, 32, maskH, maskW]");
            }

            bool const isV26Format = (shape0.size() == 3 && shape0[2] == 38);

            if (isV26Format) {
                return postprocessV26(originalSize, letterboxSize, output0, output1, shape0, shape1, confThreshold);
            }

            size_t const numFeatures = shape0[1];
            size_t const numDetections = shape0[2];

            if (numDetections == 0) {
                return results;
            }

            int const numClasses = static_cast<int>(numFeatures) - 4 - 32;
            if (numClasses <= 0) {
                return results;
            }

            int const maskH = static_cast<int>(shape1[2]);
            int const maskW = static_cast<int>(shape1[3]);

            std::vector<cv::Mat> prototypeMasks;
            prototypeMasks.reserve(32);
            for (int m = 0; m < 32; ++m) {
                cv::Mat proto(maskH, maskW, CV_32F, const_cast<float*>(output1 + m * maskH * maskW));
                prototypeMasks.emplace_back(proto.clone());
            }

            float gain, padW, padH;
            preprocessing::get_scale_pad(originalSize, letterboxSize, gain, padW, padH);
            float const invGain = 1.0f / gain;

            std::vector<cv::Rect2f> letterboxBoxes;
            std::vector<float> confidences;
            std::vector<int> classIds;
            std::vector<std::vector<float>> maskCoeffsList;
            letterboxBoxes.reserve(256);
            confidences.reserve(256);
            classIds.reserve(256);
            maskCoeffsList.reserve(256);

            for (size_t i = 0; i < numDetections; ++i) {
                float const xc = output0[0 * numDetections + i];
                float const yc = output0[1 * numDetections + i];
                float const w = output0[2 * numDetections + i];
                float const h = output0[3 * numDetections + i];

                int class_id = 0;
                float maxConf = output0[4 * numDetections + i];
                for (int c = 1; c < numClasses; ++c) {
                    float const conf = output0[(4 + c) * numDetections + i];
                    if (conf > maxConf) {
                        maxConf = conf;
                        class_id = c;
                    }
                }

                if (maxConf < confThreshold) {
                    continue;
                }

                cv::Rect2f box(xc - w * 0.5f, yc - h * 0.5f, w, h);

                letterboxBoxes.push_back(box);
                confidences.push_back(maxConf);
                classIds.push_back(class_id);

                std::vector<float> maskCoeffs(32);
                for (int m = 0; m < 32; ++m) {
                    maskCoeffs[m] = output0[(4 + numClasses + m) * numDetections + i];
                }
                maskCoeffsList.emplace_back(std::move(maskCoeffs));
            }

            if (letterboxBoxes.empty()) {
                return results;
            }

            std::vector<int> nmsIndices;
            if (m_agnostic_nms) {
                nms::nms_boxes_f(letterboxBoxes, confidences, confThreshold, iouThreshold, nmsIndices);
            } else {
                nms::nms_boxes_f_batched(letterboxBoxes, confidences, classIds, confThreshold, iouThreshold, nmsIndices);
            }

            if (nmsIndices.empty()) {
                return results;
            }

            float maskScaleX = static_cast<float>(maskW) / letterboxSize.width;
            float maskScaleY = static_cast<float>(maskH) / letterboxSize.height;

            results.reserve(nmsIndices.size());

            for (int idx : nmsIndices) {
                Segmentation seg;

                cv::Rect2f const& lbBox = letterboxBoxes[idx];
                float const left = (lbBox.x - padW) * invGain;
                float const top = (lbBox.y - padH) * invGain;
                float const scaledW = lbBox.width * invGain;
                float const scaledH = lbBox.height * invGain;

                seg.box.x = utils::clamp(static_cast<int>(left), 0, originalSize.width - 1);
                seg.box.y = utils::clamp(static_cast<int>(top), 0, originalSize.height - 1);
                seg.box.width = utils::clamp(static_cast<int>(scaledW), 1, originalSize.width - seg.box.x);
                seg.box.height = utils::clamp(static_cast<int>(scaledH), 1, originalSize.height - seg.box.y);
                seg.conf = confidences[idx];
                seg.class_id = classIds[idx];

                cv::Mat finalMask = cv::Mat::zeros(maskH, maskW, CV_32F);
                for (int m = 0; m < 32; ++m) {
                    finalMask += maskCoeffsList[idx][m] * prototypeMasks[m];
                }

                cv::exp(-finalMask, finalMask);
                finalMask = 1.0 / (1.0 + finalMask);

                int x1 = static_cast<int>(std::round((padW - 0.1f) * maskScaleX));
                int y1 = static_cast<int>(std::round((padH - 0.1f) * maskScaleY));
                int x2 = static_cast<int>(std::round((letterboxSize.width - padW + 0.1f) * maskScaleX));
                int y2 = static_cast<int>(std::round((letterboxSize.height - padH + 0.1f) * maskScaleY));

                x1 = std::max(0, std::min(x1, maskW - 1));
                y1 = std::max(0, std::min(y1, maskH - 1));
                x2 = std::max(x1, std::min(x2, maskW));
                y2 = std::max(y1, std::min(y2, maskH));

                if (x2 <= x1 || y2 <= y1) {
                    continue;
                }

                cv::Mat croppedMask = finalMask(cv::Rect(x1, y1, x2 - x1, y2 - y1)).clone();

                cv::Mat resizedMask;
                cv::resize(croppedMask, resizedMask, originalSize, 0, 0, cv::INTER_LINEAR);

                cv::Mat binaryMask;
                cv::threshold(resizedMask, binaryMask, MASK_THRESHOLD, 255.0, cv::THRESH_BINARY);
                binaryMask.convertTo(binaryMask, CV_8U);

                cv::Mat finalBinaryMask = cv::Mat::zeros(originalSize, CV_8U);
                cv::Rect roi(seg.box.x, seg.box.y, seg.box.width, seg.box.height);
                roi &= cv::Rect(0, 0, binaryMask.cols, binaryMask.rows);
                if (roi.area() > 0) {
                    binaryMask(roi).copyTo(finalBinaryMask(roi));
                }

                seg.mask = finalBinaryMask;
                results.push_back(seg);
            }

            return results;
        }

        std::vector<Segmentation> postprocessV26(
            cv::Size const& originalSize,
            cv::Size const& letterboxSize,
            float const* output0,
            float const* output1,
            std::vector<int64_t> const& shape0,
            std::vector<int64_t> const& shape1,
            float confThreshold)
        {
            std::vector<Segmentation> results;

            size_t const numDetections = shape0[1];
            size_t const numFeaturesPerDet = shape0[2];

            if (numDetections == 0 || numFeaturesPerDet != 38) {
                return results;
            }

            int const maskH = static_cast<int>(shape1[2]);
            int const maskW = static_cast<int>(shape1[3]);

            std::vector<cv::Mat> prototypeMasks;
            prototypeMasks.reserve(32);
            for (int m = 0; m < 32; ++m) {
                cv::Mat proto(maskH, maskW, CV_32F, const_cast<float*>(output1 + m * maskH * maskW));
                prototypeMasks.emplace_back(proto.clone());
            }

            float gain, padW, padH;
            preprocessing::get_scale_pad(originalSize, letterboxSize, gain, padW, padH);
            float const invGain = 1.0f / gain;

            float maskScaleX = static_cast<float>(maskW) / letterboxSize.width;
            float maskScaleY = static_cast<float>(maskH) / letterboxSize.height;

            results.reserve(numDetections);

            for (size_t i = 0; i < numDetections; ++i) {
                float const* det = output0 + i * numFeaturesPerDet;

                float const x1_lb = det[0];
                float const y1_lb = det[1];
                float const x2_lb = det[2];
                float const y2_lb = det[3];
                float const conf = det[4];
                int const class_id = static_cast<int>(det[5]);

                if (conf < confThreshold) {
                    continue;
                }

                float const x1 = (x1_lb - padW) * invGain;
                float const y1 = (y1_lb - padH) * invGain;
                float const x2 = (x2_lb - padW) * invGain;
                float const y2 = (y2_lb - padH) * invGain;

                Segmentation seg;
                seg.box.x = utils::clamp(static_cast<int>(x1), 0, originalSize.width - 1);
                seg.box.y = utils::clamp(static_cast<int>(y1), 0, originalSize.height - 1);
                seg.box.width = utils::clamp(static_cast<int>(x2 - x1), 1, originalSize.width - seg.box.x);
                seg.box.height = utils::clamp(static_cast<int>(y2 - y1), 1, originalSize.height - seg.box.y);
                seg.conf = conf;
                seg.class_id = class_id;

                std::vector<float> maskCoeffs(32);
                for (int m = 0; m < 32; ++m) {
                    maskCoeffs[m] = det[6 + m];
                }

                cv::Mat finalMask = cv::Mat::zeros(maskH, maskW, CV_32F);
                for (int m = 0; m < 32; ++m) {
                    finalMask += maskCoeffs[m] * prototypeMasks[m];
                }

                cv::exp(-finalMask, finalMask);
                finalMask = 1.0 / (1.0 + finalMask);

                int mx1 = static_cast<int>(std::round((padW - 0.1f) * maskScaleX));
                int my1 = static_cast<int>(std::round((padH - 0.1f) * maskScaleY));
                int mx2 = static_cast<int>(std::round((letterboxSize.width - padW + 0.1f) * maskScaleX));
                int my2 = static_cast<int>(std::round((letterboxSize.height - padH + 0.1f) * maskScaleY));

                mx1 = std::max(0, std::min(mx1, maskW - 1));
                my1 = std::max(0, std::min(my1, maskH - 1));
                mx2 = std::max(mx1, std::min(mx2, maskW));
                my2 = std::max(my1, std::min(my2, maskH));

                if (mx2 <= mx1 || my2 <= my1) {
                    continue;
                }

                cv::Mat croppedMask = finalMask(cv::Rect(mx1, my1, mx2 - mx1, my2 - my1)).clone();

                cv::Mat resizedMask;
                cv::resize(croppedMask, resizedMask, originalSize, 0, 0, cv::INTER_LINEAR);

                cv::Mat binaryMask;
                cv::threshold(resizedMask, binaryMask, MASK_THRESHOLD, 255.0, cv::THRESH_BINARY);
                binaryMask.convertTo(binaryMask, CV_8U);

                cv::Mat finalBinaryMask = cv::Mat::zeros(originalSize, CV_8U);
                cv::Rect roi(seg.box.x, seg.box.y, seg.box.width, seg.box.height);
                roi &= cv::Rect(0, 0, binaryMask.cols, binaryMask.rows);
                if (roi.area() > 0) {
                    binaryMask(roi).copyTo(finalBinaryMask(roi));
                }

                seg.mask = finalBinaryMask;
                results.push_back(seg);
            }

            return results;
        }
    };

}
