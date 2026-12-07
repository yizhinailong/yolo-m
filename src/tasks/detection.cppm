module;

#include <mwrap/opencv/macros.hpp>

export module yolos.tasks.detection;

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
// YOLO Object Detection
// ============================================================================
// Object detection using YOLO models with support for multiple versions
// (v7, v8, v10, v11, NAS) through runtime auto-detection or explicit selection.
//
// Author: YOLOs-CPP Team, https://github.com/Geekgineer/YOLOs-CPP
// ============================================================================

export namespace yolos::det {

    // ============================================================================
    // Detection Result Structure
    // ============================================================================

    /// @brief Detection result containing bounding box, confidence, and class ID
    struct Detection {
        BoundingBox box;    ///< Axis-aligned bounding box
        float conf{ 0.0f }; ///< Confidence score
        int class_id{ -1 }; ///< Class ID

        Detection() = default;

        Detection(BoundingBox const& box_, float conf_, int classId_)
            : box(box_), conf(conf_), class_id(classId_) {}
    };

    // ============================================================================
    // YOLODetector Base Class
    // ============================================================================

    /// @brief Base YOLO detector with runtime version auto-detection
    class YOLODetector : public OrtSessionBase {
    public:
        /// @brief Constructor
        /// @param modelPath Path to the ONNX model file
        /// @param labelsPath Path to the class names file
        /// @param useGPU Whether to use GPU for inference
        /// @param version YOLO version (Auto for runtime detection)
        YOLODetector(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false,
            YOLOVersion version = YOLOVersion::Auto)
            : OrtSessionBase(modelPath, useGPU),
              m_version(version)
        {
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
        /// @param version YOLO version (Auto for runtime detection)
        /// @note ONNX Runtime copies the buffer during session creation, so
        ///       @p modelData may be freed once the constructor returns.
        YOLODetector(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false,
            YOLOVersion version = YOLOVersion::Auto)
            : OrtSessionBase(modelData, modelSize, useGPU),
              m_version(version)
        {
            m_class_names = classNames.empty() ? GetExportedClassNamesFromMetadata() : classNames;
            m_class_colors = drawing::generate_colors(m_class_names);

            // Pre-allocate inference buffer
            m_buffer.EnsureCapacity(m_input_shape.height, m_input_shape.width, m_input_channels);
        }

        virtual ~YOLODetector() = default;

        /// @brief Run detection on an image (optimized with buffer reuse)
        /// @param image Input image (BGR format)
        /// @param confThreshold Confidence threshold
        /// @param iouThreshold IoU threshold for NMS
        /// @return Vector of detections
        virtual std::vector<Detection> Detect(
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

            // Determine version if auto
            YOLOVersion effectiveVersion = m_version;
            if (effectiveVersion == YOLOVersion::Auto) {
                effectiveVersion = detectVersion(outputTensors);
            }

            // Postprocess based on version
            return postprocess(image.size(), actualSize, outputTensors, effectiveVersion, confThreshold, iouThreshold);
        }

        /// @brief Run detection on several images with a single ONNX Runtime call
        /// @param images Input images (BGR format)
        /// @param confThreshold Confidence threshold
        /// @param iouThreshold IoU threshold for NMS
        /// @return One detection vector per input image, in input order
        /// @note Packs the batch into one N*C*H*W tensor when the model accepts the
        ///       batch size (dynamic batch dimension, or a fixed one that matches
        ///       images.size()), which is what improves GPU throughput. Otherwise it
        ///       falls back to calling Detect() per image, so the results are always
        ///       produced regardless of how the model was exported.
        /// @note Batched runs letterbox every image to the model input shape, so a
        ///       dynamic-input-shape model can return slightly different boxes than
        ///       Detect(), which picks a per-image stride-aligned shape.
        virtual std::vector<std::vector<Detection>> BatchDetect(
            std::vector<cv::Mat> const& images,
            float confThreshold = 0.4f,
            float iouThreshold = 0.45f)
        {
            std::vector<std::vector<Detection>> results;
            if (images.empty()) {
                return results;
            }

            if (SupportsBatchSize(images.size()) && allOutputsAreFloat()) {
                try {
                    return batchDetectPacked(images, confThreshold, iouThreshold);
                } catch (Ort::Exception const& e) {
                    // Some exports declare a dynamic batch dimension the graph cannot
                    // actually run (hard-coded Reshape targets, for instance).
                    std::cerr << "[WARNING] Batched inference failed (" << e.what()
                              << "). Falling back to per-image inference." << std::endl;
                }
            }

            results.reserve(images.size());
            for (auto const& image : images) {
                results.push_back(Detect(image, confThreshold, iouThreshold));
            }
            return results;
        }

        /// @brief Draw detections on an image
        /// @param image Image to draw on
        /// @param detections Vector of detections
        void DrawDetections(cv::Mat& image, std::vector<Detection> const& detections) const
        {
            for (auto const& det : detections) {
                if (det.class_id >= 0 && static_cast<size_t>(det.class_id) < m_class_names.size()) {
                    std::string label = m_class_names[det.class_id] + ": " +
                        std::to_string(static_cast<int>(det.conf * 100)) + "%";
                    cv::Scalar const& color = m_class_colors[det.class_id % m_class_colors.size()];
                    drawing::draw_bounding_box(image, det.box, label, color);
                }
            }
        }

        /// @brief Draw detections with semi-transparent mask fill
        void DrawDetectionsWithMask(
            cv::Mat& image,
            std::vector<Detection> const& detections,
            float alpha = 0.4f) const
        {
            for (auto const& det : detections) {
                if (det.class_id >= 0 && static_cast<size_t>(det.class_id) < m_class_names.size()) {
                    std::string label = m_class_names[det.class_id] + ": " +
                        std::to_string(static_cast<int>(det.conf * 100)) + "%";
                    cv::Scalar const& color = m_class_colors[det.class_id % m_class_colors.size()];
                    drawing::draw_bounding_box_with_mask(image, det.box, label, color, alpha);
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
        YOLOVersion m_version{ YOLOVersion::Auto };
        bool m_agnostic_nms{ false };
        std::vector<std::string> m_class_names;
        std::vector<cv::Scalar> m_class_colors;

        // Pre-allocated buffer for inference (avoids per-frame allocations)
        mutable preprocessing::InferenceBuffer m_buffer;

        // Pre-allocated N*C*H*W buffer reused across BatchDetect() calls
        std::vector<float> m_batch_blob;

        /// @brief Single batched ONNX call plus per-image postprocessing
        /// Throws Ort::Exception if the model cannot run the requested batch size.
        std::vector<std::vector<Detection>> batchDetectPacked(
            std::vector<cv::Mat> const& images,
            float confThreshold,
            float iouThreshold)
        {
            int64_t const batchSize = static_cast<int64_t>(images.size());

            cv::Size letterboxSize;
            std::vector<Ort::Value> outputTensors = runBatchInference(images, m_batch_blob, letterboxSize);

            // Determine version once from the batched output shape
            YOLOVersion effectiveVersion = m_version;
            if (effectiveVersion == YOLOVersion::Auto) {
                effectiveVersion = detectVersion(outputTensors);
            }

            std::vector<std::vector<Detection>> results;
            results.reserve(images.size());
            for (int64_t i = 0; i < batchSize; ++i) {
                // Zero-copy [1, ...] views so the regular postprocessing runs unchanged
                std::vector<Ort::Value> itemTensors = sliceOutputBatch(outputTensors, i, batchSize);
                results.push_back(postprocess(images[static_cast<size_t>(i)].size(), letterboxSize, itemTensors, effectiveVersion, confThreshold, iouThreshold));
            }

            return results;
        }

        /// @brief Detect YOLO version from output tensors
        YOLOVersion detectVersion(std::vector<Ort::Value> const& outputTensors)
        {
            std::vector<int64_t> const outputShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();
            return version::detect_from_output_shape(outputShape, outputTensors.size());
        }

        /// @brief Postprocess based on detected version
        virtual std::vector<Detection> postprocess(
            cv::Size const& originalSize,
            cv::Size const& resizedShape,
            std::vector<Ort::Value> const& outputTensors,
            YOLOVersion version,
            float confThreshold,
            float iouThreshold)
        {
            switch (version) {
                case YOLOVersion::V7:
                    return postprocessV7(originalSize, resizedShape, outputTensors, confThreshold, iouThreshold);
                case YOLOVersion::V10:
                case YOLOVersion::V26:
                    return postprocessV10(originalSize, resizedShape, outputTensors, confThreshold, iouThreshold);
                case YOLOVersion::NAS:
                    return postprocessNAS(originalSize, resizedShape, outputTensors, confThreshold, iouThreshold);
                default:
                    return postprocessStandard(originalSize, resizedShape, outputTensors, confThreshold, iouThreshold);
            }
        }

        /// @brief Standard postprocess for YOLOv8/v11 format [batch, features, boxes]
        /// Optimized: single box storage with batched NMS
        virtual std::vector<Detection> postprocessStandard(
            cv::Size const& originalSize,
            cv::Size const& resizedShape,
            std::vector<Ort::Value> const& outputTensors,
            float confThreshold,
            float iouThreshold)
        {
            std::vector<Detection> detections;
            float const* rawOutput = outputTensors[0].GetTensorData<float>();
            std::vector<int64_t> const outputShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();

            size_t const numFeatures = outputShape[1];
            size_t const numDetections = outputShape[2];

            if (numDetections == 0) {
                return detections;
            }

            int const numClasses = static_cast<int>(numFeatures) - 4;
            if (numClasses <= 0) {
                return detections;
            }

            // Pre-compute scale and padding once
            float scale, padX, padY;
            preprocessing::get_scale_pad(originalSize, resizedShape, scale, padX, padY);
            float const invScale = 1.0f / scale;

            std::vector<BoundingBox> boxes;
            std::vector<float> confs;
            std::vector<int> classIds;
            boxes.reserve(256); // Reasonable initial capacity
            confs.reserve(256);
            classIds.reserve(256);

            for (size_t d = 0; d < numDetections; ++d) {
                // Quick reject: check if any class score could exceed threshold
                // by checking box coordinates are valid first
                float const centerX = rawOutput[0 * numDetections + d];
                float const centerY = rawOutput[1 * numDetections + d];
                float const width = rawOutput[2 * numDetections + d];
                float const height = rawOutput[3 * numDetections + d];

                // Find max class score
                int class_id = 0;
                float maxScore = rawOutput[4 * numDetections + d];
                for (int c = 1; c < numClasses; ++c) {
                    float const score = rawOutput[(4 + c) * numDetections + d];
                    if (score > maxScore) {
                        maxScore = score;
                        class_id = c;
                    }
                }

                if (maxScore > confThreshold) {
                    // Convert center to corner and descale in one step
                    float const left = (centerX - width * 0.5f - padX) * invScale;
                    float const top = (centerY - height * 0.5f - padY) * invScale;
                    float const w = width * invScale;
                    float const h = height * invScale;

                    // Clip to image bounds
                    BoundingBox box;
                    box.x = utils::clamp(static_cast<int>(left), 0, originalSize.width - 1);
                    box.y = utils::clamp(static_cast<int>(top), 0, originalSize.height - 1);
                    box.width = utils::clamp(static_cast<int>(w), 1, originalSize.width - box.x);
                    box.height = utils::clamp(static_cast<int>(h), 1, originalSize.height - box.y);

                    boxes.push_back(box);
                    confs.push_back(maxScore);
                    classIds.push_back(class_id);
                }
            }

            // Class-agnostic NMS merges overlapping boxes across all classes (for large vocabularies).
            // Class-aware batched NMS uses per-class offsets to prevent cross-class suppression.
            std::vector<int> indices;
            if (m_agnostic_nms) {
                nms::nms_boxes(boxes, confs, confThreshold, iouThreshold, indices);
            } else {
                nms::nms_boxes_batched(boxes, confs, classIds, confThreshold, iouThreshold, indices);
            }

            detections.reserve(indices.size());
            for (int idx : indices) {
                detections.emplace_back(boxes[idx], confs[idx], classIds[idx]);
            }

            return detections;
        }

        /// @brief Postprocess for YOLOv7 format [batch, boxes, features]
        virtual std::vector<Detection> postprocessV7(
            cv::Size const& originalSize,
            cv::Size const& resizedShape,
            std::vector<Ort::Value> const& outputTensors,
            float confThreshold,
            float iouThreshold)
        {
            std::vector<Detection> detections;
            float const* rawOutput = outputTensors[0].GetTensorData<float>();
            std::vector<int64_t> const outputShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();

            size_t const numDetections = outputShape[1];
            size_t const numFeatures = outputShape[2];

            if (numDetections == 0) {
                return detections;
            }

            int const numClasses = static_cast<int>(numFeatures) - 5;
            if (numClasses <= 0) {
                return detections;
            }

            // Pre-compute scale and padding
            float scale, padX, padY;
            preprocessing::get_scale_pad(originalSize, resizedShape, scale, padX, padY);
            float const invScale = 1.0f / scale;

            std::vector<BoundingBox> boxes;
            std::vector<float> confs;
            std::vector<int> classIds;
            boxes.reserve(256);
            confs.reserve(256);
            classIds.reserve(256);

            for (size_t d = 0; d < numDetections; ++d) {
                float const objConf = rawOutput[d * numFeatures + 4];
                if (objConf <= confThreshold) {
                    continue;
                }

                float const centerX = rawOutput[d * numFeatures + 0];
                float const centerY = rawOutput[d * numFeatures + 1];
                float const width = rawOutput[d * numFeatures + 2];
                float const height = rawOutput[d * numFeatures + 3];

                int class_id = 0;
                float maxScore = rawOutput[d * numFeatures + 5];
                for (int c = 1; c < numClasses; ++c) {
                    float const score = rawOutput[d * numFeatures + 5 + c];
                    if (score > maxScore) {
                        maxScore = score;
                        class_id = c;
                    }
                }

                // Convert and descale in one step
                float const left = (centerX - width * 0.5f - padX) * invScale;
                float const top = (centerY - height * 0.5f - padY) * invScale;

                BoundingBox box;
                box.x = utils::clamp(static_cast<int>(left), 0, originalSize.width - 1);
                box.y = utils::clamp(static_cast<int>(top), 0, originalSize.height - 1);
                box.width = utils::clamp(static_cast<int>(width * invScale), 1, originalSize.width - box.x);
                box.height = utils::clamp(static_cast<int>(height * invScale), 1, originalSize.height - box.y);

                boxes.push_back(box);
                confs.push_back(objConf);
                classIds.push_back(class_id);
            }

            std::vector<int> indices;
            nms::nms_boxes_batched(boxes, confs, classIds, confThreshold, iouThreshold, indices);

            detections.reserve(indices.size());
            for (int idx : indices) {
                detections.emplace_back(boxes[idx], confs[idx], classIds[idx]);
            }

            return detections;
        }

        /// @brief Postprocess for YOLOv10 format [batch, boxes, 6] (end-to-end, no NMS needed)
        virtual std::vector<Detection> postprocessV10(
            cv::Size const& originalSize,
            cv::Size const& resizedShape,
            std::vector<Ort::Value> const& outputTensors,
            float confThreshold,
            float /*iouThreshold*/)
        {
            std::vector<Detection> detections;
            float const* rawOutput = outputTensors[0].GetTensorData<float>();
            std::vector<int64_t> const outputShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();

            int const numDetections = static_cast<int>(outputShape[1]);

            // Pre-compute scale and padding
            float scale, padX, padY;
            preprocessing::get_scale_pad(originalSize, resizedShape, scale, padX, padY);
            float const invScale = 1.0f / scale;

            detections.reserve(numDetections);

            for (int i = 0; i < numDetections; ++i) {
                float const confidence = rawOutput[i * 6 + 4];
                if (confidence <= confThreshold) {
                    continue;
                }

                float const x1 = (rawOutput[i * 6 + 0] - padX) * invScale;
                float const y1 = (rawOutput[i * 6 + 1] - padY) * invScale;
                float const x2 = (rawOutput[i * 6 + 2] - padX) * invScale;
                float const y2 = (rawOutput[i * 6 + 3] - padY) * invScale;
                int const class_id = static_cast<int>(rawOutput[i * 6 + 5]);

                BoundingBox box;
                box.x = utils::clamp(static_cast<int>(x1), 0, originalSize.width - 1);
                box.y = utils::clamp(static_cast<int>(y1), 0, originalSize.height - 1);
                box.width = utils::clamp(static_cast<int>(x2 - x1), 1, originalSize.width - box.x);
                box.height = utils::clamp(static_cast<int>(y2 - y1), 1, originalSize.height - box.y);

                detections.emplace_back(box, confidence, class_id);
            }

            return detections;
        }

        /// @brief Postprocess for YOLO-NAS format (two outputs: boxes and scores)
        virtual std::vector<Detection> postprocessNAS(
            cv::Size const& originalSize,
            cv::Size const& resizedShape,
            std::vector<Ort::Value> const& outputTensors,
            float confThreshold,
            float iouThreshold)
        {
            std::vector<Detection> detections;

            if (outputTensors.size() < 2) {
                return postprocessStandard(originalSize, resizedShape, outputTensors, confThreshold, iouThreshold);
            }

            float const* boxOutput = outputTensors[0].GetTensorData<float>();
            float const* scoreOutput = outputTensors[1].GetTensorData<float>();
            std::vector<int64_t> const boxShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();
            std::vector<int64_t> const scoreShape = outputTensors[1].GetTensorTypeAndShapeInfo().GetShape();

            int const numDetections = static_cast<int>(boxShape[1]);
            int const numClasses = static_cast<int>(scoreShape[2]);

            // Pre-compute scale and padding
            float scale, padX, padY;
            preprocessing::get_scale_pad(originalSize, resizedShape, scale, padX, padY);
            float const invScale = 1.0f / scale;

            std::vector<BoundingBox> boxes;
            std::vector<float> confs;
            std::vector<int> classIds;
            boxes.reserve(256);
            confs.reserve(256);
            classIds.reserve(256);

            for (int i = 0; i < numDetections; ++i) {
                // Find max class first (allows early continue if below threshold)
                int class_id = 0;
                float maxScore = scoreOutput[i * numClasses];
                for (int c = 1; c < numClasses; ++c) {
                    float const score = scoreOutput[i * numClasses + c];
                    if (score > maxScore) {
                        maxScore = score;
                        class_id = c;
                    }
                }

                if (maxScore <= confThreshold) {
                    continue;
                }

                float const x1 = (boxOutput[i * 4 + 0] - padX) * invScale;
                float const y1 = (boxOutput[i * 4 + 1] - padY) * invScale;
                float const x2 = (boxOutput[i * 4 + 2] - padX) * invScale;
                float const y2 = (boxOutput[i * 4 + 3] - padY) * invScale;

                BoundingBox box;
                box.x = utils::clamp(static_cast<int>(x1), 0, originalSize.width - 1);
                box.y = utils::clamp(static_cast<int>(y1), 0, originalSize.height - 1);
                box.width = utils::clamp(static_cast<int>(x2 - x1), 1, originalSize.width - box.x);
                box.height = utils::clamp(static_cast<int>(y2 - y1), 1, originalSize.height - box.y);

                boxes.push_back(box);
                confs.push_back(maxScore);
                classIds.push_back(class_id);
            }

            std::vector<int> indices;
            nms::nms_boxes_batched(boxes, confs, classIds, confThreshold, iouThreshold, indices);

            detections.reserve(indices.size());
            for (int idx : indices) {
                detections.emplace_back(boxes[idx], confs[idx], classIds[idx]);
            }

            return detections;
        }
    };

    // ============================================================================
    // Version-Specific Detector Subclasses
    // ============================================================================

    /// @brief YOLOv7 detector (forces V7 postprocessing)
    class YOLOv7Detector : public YOLODetector {
    public:
        YOLOv7Detector(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false)
            : YOLODetector(modelPath, labelsPath, useGPU, YOLOVersion::V7) {}

        YOLOv7Detector(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false)
            : YOLODetector(modelData, modelSize, classNames, useGPU, YOLOVersion::V7) {}
    };

    /// @brief YOLOv8 detector (forces standard postprocessing)
    class YOLOv8Detector : public YOLODetector {
    public:
        YOLOv8Detector(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false)
            : YOLODetector(modelPath, labelsPath, useGPU, YOLOVersion::V8) {}

        YOLOv8Detector(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false)
            : YOLODetector(modelData, modelSize, classNames, useGPU, YOLOVersion::V8) {}
    };

    /// @brief YOLOv10 detector (forces V10 end-to-end postprocessing)
    class YOLOv10Detector : public YOLODetector {
    public:
        YOLOv10Detector(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false)
            : YOLODetector(modelPath, labelsPath, useGPU, YOLOVersion::V10) {}

        YOLOv10Detector(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false)
            : YOLODetector(modelData, modelSize, classNames, useGPU, YOLOVersion::V10) {}
    };

    /// @brief YOLOv11 detector (forces standard postprocessing)
    class YOLOv11Detector : public YOLODetector {
    public:
        YOLOv11Detector(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false)
            : YOLODetector(modelPath, labelsPath, useGPU, YOLOVersion::V11) {}

        YOLOv11Detector(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false)
            : YOLODetector(modelData, modelSize, classNames, useGPU, YOLOVersion::V11) {}
    };

    /// @brief YOLO-NAS detector (forces NAS postprocessing)
    class YOLONASDetector : public YOLODetector {
    public:
        YOLONASDetector(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false)
            : YOLODetector(modelPath, labelsPath, useGPU, YOLOVersion::NAS) {}

        YOLONASDetector(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false)
            : YOLODetector(modelData, modelSize, classNames, useGPU, YOLOVersion::NAS) {}
    };

    /// @brief YOLOv26 detector (forces V26 end-to-end postprocessing)
    class YOLO26Detector : public YOLODetector {
    public:
        YOLO26Detector(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false)
            : YOLODetector(modelPath, labelsPath, useGPU, YOLOVersion::V26) {}

        YOLO26Detector(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false)
            : YOLODetector(modelData, modelSize, classNames, useGPU, YOLOVersion::V26) {}
    };

    // ============================================================================
    // Factory Function
    // ============================================================================

    /// @brief Create a detector with explicit version selection
    /// @param modelPath Path to the ONNX model
    /// @param labelsPath Path to the class names file
    /// @param version YOLO version (Auto for runtime detection)
    /// @param useGPU Whether to use GPU
    /// @return Unique pointer to detector
    inline std::unique_ptr<YOLODetector> create_detector(
        std::string const& modelPath,
        std::string const& labelsPath,
        YOLOVersion version = YOLOVersion::Auto,
        bool useGPU = false)
    {
        switch (version) {
            case YOLOVersion::V7:
                return std::make_unique<YOLOv7Detector>(modelPath, labelsPath, useGPU);
            case YOLOVersion::V8:
                return std::make_unique<YOLOv8Detector>(modelPath, labelsPath, useGPU);
            case YOLOVersion::V10:
                return std::make_unique<YOLOv10Detector>(modelPath, labelsPath, useGPU);
            case YOLOVersion::V11:
                return std::make_unique<YOLOv11Detector>(modelPath, labelsPath, useGPU);
            case YOLOVersion::V26:
                return std::make_unique<YOLO26Detector>(modelPath, labelsPath, useGPU);
            case YOLOVersion::NAS:
                return std::make_unique<YOLONASDetector>(modelPath, labelsPath, useGPU);
            default:
                return std::make_unique<YOLODetector>(modelPath, labelsPath, useGPU, YOLOVersion::Auto);
        }
    }

    /// @brief Create a detector from a model held in memory
    /// @param modelData Pointer to the serialized ONNX model bytes
    /// @param modelSize Size of the buffer in bytes
    /// @param classNames Class names in class-id order (empty = read ONNX metadata)
    /// @param version YOLO version (Auto for runtime detection)
    /// @param useGPU Whether to use GPU
    /// @return Unique pointer to detector
    inline std::unique_ptr<YOLODetector> create_detector_from_memory(
        void const* modelData,
        size_t modelSize,
        std::vector<std::string> const& classNames,
        YOLOVersion version = YOLOVersion::Auto,
        bool useGPU = false)
    {
        switch (version) {
            case YOLOVersion::V7:
                return std::make_unique<YOLOv7Detector>(modelData, modelSize, classNames, useGPU);
            case YOLOVersion::V8:
                return std::make_unique<YOLOv8Detector>(modelData, modelSize, classNames, useGPU);
            case YOLOVersion::V10:
                return std::make_unique<YOLOv10Detector>(modelData, modelSize, classNames, useGPU);
            case YOLOVersion::V11:
                return std::make_unique<YOLOv11Detector>(modelData, modelSize, classNames, useGPU);
            case YOLOVersion::V26:
                return std::make_unique<YOLO26Detector>(modelData, modelSize, classNames, useGPU);
            case YOLOVersion::NAS:
                return std::make_unique<YOLONASDetector>(modelData, modelSize, classNames, useGPU);
            default:
                return std::make_unique<YOLODetector>(modelData, modelSize, classNames, useGPU, YOLOVersion::Auto);
        }
    }

} // namespace yolos::det
