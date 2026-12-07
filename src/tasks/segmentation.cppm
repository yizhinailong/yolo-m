module;

#include <mwrap/opencv/macros.hpp>

export module yolos.tasks.segmentation;

import std;
import mcpplibs.mwrap.opencv;
import mcpplibs.mwrap.onnxruntime;
import yolos.core.types;
import yolos.core.version;
import yolos.core.utils;
import yolos.core.preprocessing;
import yolos.core.nms;
import yolos.core.drawing;
import yolos.core.session;

// ============================================================================
// YOLO Instance Segmentation
// ============================================================================
// Instance segmentation using YOLO models with mask prediction.
// Supports YOLOv8-seg and YOLOv11-seg models.
//
// Authors:
// YOLOs-CPP Team, https://github.com/Geekgineer/YOLOs-CPP
// 2- Mohamed Samir, www.linkedin.com/in/mohamed-samir-7a730b237/
// ============================================================================

export namespace yolos::seg {

    // ============================================================================
    // Segmentation Result Structure
    // ============================================================================

    /// @brief Segmentation result containing bounding box, confidence, class ID, and mask
    struct Segmentation {
        BoundingBox box;    ///< Axis-aligned bounding box
        float conf{ 0.0f }; ///< Confidence score
        int class_id{ 0 };  ///< Class ID
        cv::Mat mask;       ///< Binary mask (CV_8UC1) in original image coordinates

        Segmentation() = default;

        Segmentation(BoundingBox const& box_, float conf_, int classId_, cv::Mat const& mask_)
            : box(box_), conf(conf_), class_id(classId_), mask(mask_) {}
    };

    // ============================================================================
    // YOLOSegDetector Class
    // ============================================================================

    /// @brief YOLO segmentation detector with mask prediction
    class YOLOSegDetector : public OrtSessionBase {
    public:
        /// @brief Constructor
        /// @param modelPath Path to the ONNX model file
        /// @param labelsPath Path to the class names file
        /// @param useGPU Whether to use GPU for inference
        YOLOSegDetector(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false)
            : OrtSessionBase(modelPath, useGPU)
        {

            // Validate output count for segmentation models
            if (m_num_output_nodes != 2) {
                throw std::runtime_error("Expected 2 output nodes for segmentation model (output0 and output1)");
            }

            m_class_names = utils::get_class_names(labelsPath);
            m_class_colors = drawing::generate_colors(m_class_names);

            // Pre-allocate inference buffer
            m_buffer.EnsureCapacity(m_input_shape.height, m_input_shape.width, m_input_channels);
        }

        /// @brief Constructor loading the model from memory instead of a file
        /// @param modelData Pointer to the serialized ONNX model bytes
        /// @param modelSize Size of the buffer in bytes
        /// @param classNames Class names in class-id order; when empty, the
        ///        Ultralytics `names` entry from the ONNX metadata is used
        /// @param useGPU Whether to use GPU for inference
        /// @note ONNX Runtime copies the buffer during session creation, so
        ///       @p modelData may be freed once the constructor returns.
        YOLOSegDetector(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false)
            : OrtSessionBase(modelData, modelSize, useGPU)
        {

            // Validate output count for segmentation models
            if (m_num_output_nodes != 2) {
                throw std::runtime_error("Expected 2 output nodes for segmentation model (output0 and output1)");
            }

            m_class_names = classNames.empty() ? GetExportedClassNamesFromMetadata() : classNames;
            m_class_colors = drawing::generate_colors(m_class_names);

            // Pre-allocate inference buffer
            m_buffer.EnsureCapacity(m_input_shape.height, m_input_shape.width, m_input_channels);
        }

        virtual ~YOLOSegDetector() = default;

        /// @brief Run segmentation on an image (optimized with buffer reuse)
        /// @param image Input image (BGR format)
        /// @param confThreshold Confidence threshold
        /// @param iouThreshold IoU threshold for NMS
        /// @return Vector of segmentation results
        std::vector<Segmentation> Segment(
            cv::Mat const& image,
            float confThreshold = 0.4f,
            float iouThreshold = 0.45f)
        {
            // Optimized preprocessing with buffer reuse
            cv::Size actualSize;
            preprocessing::letter_box_to_blob(image, m_buffer, m_input_channels, m_input_shape, actualSize, m_is_dynamic_input_shape);

            // Create input tensor (uses pre-allocated blob)
            std::vector<int64_t> inputTensorShape = { 1, static_cast<int64_t>(m_input_channels), actualSize.height, actualSize.width };
            Ort::Value inputTensor = createInputTensor(m_buffer.blob.data(), inputTensorShape);

            // Run inference
            std::vector<Ort::Value> outputTensors = runInference(inputTensor);

            // Postprocess
            return postprocess(image.size(), actualSize, outputTensors, confThreshold, iouThreshold);
        }

        /// @brief Run segmentation on several images with a single ONNX Runtime call
        /// @param images Input images (BGR format)
        /// @param confThreshold Confidence threshold
        /// @param iouThreshold IoU threshold for NMS
        /// @return One segmentation vector per input image, in input order
        /// @note Packs the batch into one N*C*H*W tensor when the model accepts the
        ///       batch size (dynamic batch dimension, or a fixed one that matches
        ///       images.size()); otherwise falls back to Segment() per image.
        /// @note Batched runs letterbox every image to the model input shape, so a
        ///       dynamic-input-shape model can return slightly different masks than
        ///       Segment(), which picks a per-image stride-aligned shape.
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
                } catch (Ort::Exception const& e) {
                    // Some exports declare a dynamic batch dimension the graph cannot
                    // actually run (hard-coded Reshape targets, for instance).
                    std::cerr << "[WARNING] Batched inference failed (" << e.what()
                              << "). Falling back to per-image inference." << std::endl;
                }
            }

            results.reserve(images.size());
            for (auto const& image : images) {
                results.push_back(Segment(image, confThreshold, iouThreshold));
            }
            return results;
        }

        /// @brief Draw segmentations with boxes and labels on an image
        /// @param image Image to draw on
        /// @param results Vector of segmentation results
        /// @param maskAlpha Mask transparency (0-1)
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

                // Draw mask
                if (!seg.mask.empty()) {
                    drawing::draw_segmentation_mask(image, seg.mask, color, maskAlpha);
                }

                // Draw bounding box and label
                std::string label = m_class_names[seg.class_id] + ": " +
                    std::to_string(static_cast<int>(seg.conf * 100)) + "%";
                drawing::draw_bounding_box(image, seg.box, label, color);
            }
        }

        /// @brief Draw only segmentation masks (no boxes)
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

        /// @brief Get class names
        [[nodiscard]] std::vector<std::string> const& GetClassNames() const { return m_class_names; }

        /// @brief Get class colors
        [[nodiscard]] std::vector<cv::Scalar> const& GetClassColors() const { return m_class_colors; }

        /// @brief Enable or disable class-agnostic NMS (recommended for large vocabularies)
        /// When true, NMS ignores class IDs and suppresses overlapping boxes across classes.
        void SetAgnosticNMS(bool enable) { m_agnostic_nms = enable; }

        /// @brief Check whether agnostic NMS is enabled
        [[nodiscard]] bool IsAgnosticNMS() const { return m_agnostic_nms; }

    protected:
        std::vector<std::string> m_class_names;
        std::vector<cv::Scalar> m_class_colors;
        bool m_agnostic_nms{ false };
        static constexpr float MASK_THRESHOLD = 0.5f;

        // Pre-allocated buffer for inference (avoids per-frame allocations)
        mutable preprocessing::InferenceBuffer m_buffer;

        // Pre-allocated N*C*H*W buffer reused across BatchSegment() calls
        std::vector<float> m_batch_blob;

        /// @brief Single batched ONNX call plus per-image postprocessing
        /// Throws Ort::Exception if the model cannot run the requested batch size.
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
                // Zero-copy [1, ...] views (detections and mask prototypes) so the
                // regular postprocessing runs unchanged
                std::vector<Ort::Value> itemTensors = sliceOutputBatch(outputTensors, i, batchSize);
                results.push_back(postprocess(images[static_cast<size_t>(i)].size(), letterboxSize, itemTensors, confThreshold, iouThreshold));
            }

            return results;
        }

        /// @brief Postprocess segmentation outputs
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
            auto shape1 = outputTensors[1].GetTensorTypeAndShapeInfo().GetShape(); // [1, 32, maskH, maskW]

            if (shape1.size() != 4 || shape1[1] != 32) {
                throw std::runtime_error("Unexpected mask output shape. Expected [1, 32, maskH, maskW]");
            }

            // Detect YOLO26-seg format: [1, num_detections, 38] where dim2 == 38
            // vs standard format: [1, num_features, num_detections] where dim1 > dim2
            bool const isV26Format = (shape0.size() == 3 && shape0[2] == 38);

            if (isV26Format) {
                return postprocessV26(originalSize, letterboxSize, output0, output1, shape0, shape1, confThreshold);
            }

            // Standard format: [1, 116, num_detections]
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

            // Load prototype masks
            std::vector<cv::Mat> prototypeMasks;
            prototypeMasks.reserve(32);
            for (int m = 0; m < 32; ++m) {
                cv::Mat proto(maskH, maskW, CV_32F, const_cast<float*>(output1 + m * maskH * maskW));
                prototypeMasks.emplace_back(proto.clone());
            }

            // Pre-compute scale and padding for descaling AFTER NMS
            float gain, padW, padH;
            preprocessing::get_scale_pad(originalSize, letterboxSize, gain, padW, padH);
            float const invGain = 1.0f / gain;

            // Process detections in LETTERBOX coordinates with FLOAT precision (NMS applied before descaling)
            std::vector<cv::Rect2f> letterboxBoxes; // Float boxes in letterbox space for NMS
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

                // Find max class score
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

                // Store box in LETTERBOX coordinates as FLOAT (for precise NMS)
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

            // Class-agnostic NMS merges overlapping boxes across all classes (for large vocabularies).
            // Class-aware batched NMS uses per-class offsets to prevent cross-class suppression.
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

                // NOW descale box coordinates from letterbox to original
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

                // Compute mask from prototype masks and coefficients
                cv::Mat finalMask = cv::Mat::zeros(maskH, maskW, CV_32F);
                for (int m = 0; m < 32; ++m) {
                    finalMask += maskCoeffsList[idx][m] * prototypeMasks[m];
                }

                // Apply sigmoid activation
                cv::exp(-finalMask, finalMask);
                finalMask = 1.0 / (1.0 + finalMask);

                // Crop to letterbox area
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

                // Resize to original image size
                cv::Mat resizedMask;
                cv::resize(croppedMask, resizedMask, originalSize, 0, 0, cv::INTER_LINEAR);

                // Threshold and convert to binary
                cv::Mat binaryMask;
                cv::threshold(resizedMask, binaryMask, MASK_THRESHOLD, 255.0, cv::THRESH_BINARY);
                binaryMask.convertTo(binaryMask, CV_8U);

                // Crop to bounding box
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

        /// @brief Postprocess YOLO26-seg format outputs (end-to-end, no NMS needed)
        /// Output0 shape: [1, num_detections, 38] where 38 = 4 (x1,y1,x2,y2) + 1 (conf) + 1 (class_id) + 32 (mask_coeffs)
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
            size_t const numFeaturesPerDet = shape0[2]; // Should be 38

            if (numDetections == 0 || numFeaturesPerDet != 38) {
                return results;
            }

            int const maskH = static_cast<int>(shape1[2]);
            int const maskW = static_cast<int>(shape1[3]);

            // Load prototype masks
            std::vector<cv::Mat> prototypeMasks;
            prototypeMasks.reserve(32);
            for (int m = 0; m < 32; ++m) {
                cv::Mat proto(maskH, maskW, CV_32F, const_cast<float*>(output1 + m * maskH * maskW));
                prototypeMasks.emplace_back(proto.clone());
            }

            // Pre-compute scale and padding
            float gain, padW, padH;
            preprocessing::get_scale_pad(originalSize, letterboxSize, gain, padW, padH);
            float const invGain = 1.0f / gain;

            float maskScaleX = static_cast<float>(maskW) / letterboxSize.width;
            float maskScaleY = static_cast<float>(maskH) / letterboxSize.height;

            results.reserve(numDetections);

            for (size_t i = 0; i < numDetections; ++i) {
                float const* det = output0 + i * numFeaturesPerDet;

                // V26 format: [x1, y1, x2, y2, conf, class_id, mask_coeffs(32)]
                float const x1_lb = det[0];
                float const y1_lb = det[1];
                float const x2_lb = det[2];
                float const y2_lb = det[3];
                float const conf = det[4];
                int const class_id = static_cast<int>(det[5]);

                if (conf < confThreshold) {
                    continue;
                }

                // Descale from letterbox to original coordinates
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

                // Extract mask coefficients
                std::vector<float> maskCoeffs(32);
                for (int m = 0; m < 32; ++m) {
                    maskCoeffs[m] = det[6 + m];
                }

                // Compute mask from prototype masks and coefficients
                cv::Mat finalMask = cv::Mat::zeros(maskH, maskW, CV_32F);
                for (int m = 0; m < 32; ++m) {
                    finalMask += maskCoeffs[m] * prototypeMasks[m];
                }

                // Apply sigmoid activation
                cv::exp(-finalMask, finalMask);
                finalMask = 1.0 / (1.0 + finalMask);

                // Crop to letterbox area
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

                // Resize to original image size
                cv::Mat resizedMask;
                cv::resize(croppedMask, resizedMask, originalSize, 0, 0, cv::INTER_LINEAR);

                // Threshold and convert to binary
                cv::Mat binaryMask;
                cv::threshold(resizedMask, binaryMask, MASK_THRESHOLD, 255.0, cv::THRESH_BINARY);
                binaryMask.convertTo(binaryMask, CV_8U);

                // Crop to bounding box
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

} // namespace yolos::seg
