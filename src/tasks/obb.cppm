module;

#include <mwrap/opencv/macros.hpp>

export module yolos.tasks.obb;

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
// YOLO Oriented Bounding Box Detection (OBB)
// ============================================================================
// Object detection with rotated/oriented bounding boxes for aerial imagery
// and other scenarios requiring rotation-aware detection.
// Supports YOLOv8-obb, YOLOv11-obb, and YOLO26-obb models.
//
// Authors:
// YOLOs-CPP Team, https://github.com/Geekgineer/YOLOs-CPP
// 2- Mohamed Samir, www.linkedin.com/in/mohamed-samir-7a730b237/
// 3- Khaled Gabr, https://www.linkedin.com/in/khalidgabr/
// ============================================================================

export namespace yolos::obb {

    // ============================================================================
    // OBB Detection Result Structure
    // ============================================================================

    /// @brief OBB detection result containing oriented bounding box, confidence, and class ID
    struct OBBResult {
        OrientedBoundingBox box; ///< Oriented bounding box (center-based with angle)
        float conf{ 0.0f };      ///< Confidence score
        int class_id{ -1 };      ///< Class ID

        OBBResult() = default;

        OBBResult(OrientedBoundingBox const& box_, float conf_, int classId_)
            : box(box_), conf(conf_), class_id(classId_) {}
    };

    // ============================================================================
    // YOLOOBBDetector Class
    // ============================================================================

    /// @brief YOLO oriented bounding box detector for rotated object detection
    class YOLOOBBDetector : public OrtSessionBase {
    public:
        /// @brief Constructor
        /// @param modelPath Path to the ONNX model file
        /// @param labelsPath Path to the class names file
        /// @param useGPU Whether to use GPU for inference
        YOLOOBBDetector(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false)
            : OrtSessionBase(modelPath, useGPU)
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
        /// @note ONNX Runtime copies the buffer during session creation, so
        ///       @p modelData may be freed once the constructor returns.
        YOLOOBBDetector(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false)
            : OrtSessionBase(modelData, modelSize, useGPU)
        {
            m_class_names = classNames.empty() ? GetExportedClassNamesFromMetadata() : classNames;
            m_class_colors = drawing::generate_colors(m_class_names);

            // Pre-allocate inference buffer
            m_buffer.EnsureCapacity(m_input_shape.height, m_input_shape.width, m_input_channels);
        }

        virtual ~YOLOOBBDetector() = default;

        /// @brief Run OBB detection on an image (optimized with buffer reuse)
        /// @param image Input image (BGR format)
        /// @param confThreshold Confidence threshold
        /// @param iouThreshold IoU threshold for NMS
        /// @param maxDet Maximum number of detections to return
        /// @return Vector of OBB detection results
        std::vector<OBBResult> Detect(
            cv::Mat const& image,
            float confThreshold = 0.25f,
            float iouThreshold = 0.45f,
            int maxDet = 300)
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
            return postprocess(image.size(), actualSize, outputTensors, confThreshold, iouThreshold, maxDet);
        }

        /// @brief Run OBB detection on several images with a single ONNX Runtime call
        /// @param images Input images (BGR format)
        /// @param confThreshold Confidence threshold
        /// @param iouThreshold IoU threshold for NMS
        /// @param maxDet Maximum number of detections to return per image
        /// @return One OBB-result vector per input image, in input order
        /// @note Packs the batch into one N*C*H*W tensor when the model accepts the
        ///       batch size (dynamic batch dimension, or a fixed one that matches
        ///       images.size()); otherwise falls back to Detect() per image.
        /// @note Batched runs letterbox every image to the model input shape, so a
        ///       dynamic-input-shape model can return slightly different boxes than
        ///       Detect(), which picks a per-image stride-aligned shape.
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
                } catch (Ort::Exception const& e) {
                    // Some exports declare a dynamic batch dimension the graph cannot
                    // actually run (hard-coded Reshape targets, for instance).
                    std::cerr << "[WARNING] Batched inference failed (" << e.what()
                              << "). Falling back to per-image inference." << std::endl;
                }
            }

            results.reserve(images.size());
            for (auto const& image : images) {
                results.push_back(Detect(image, confThreshold, iouThreshold, maxDet));
            }
            return results;
        }

        /// @brief Draw OBB detections on an image
        /// @param image Image to draw on
        /// @param results Vector of OBB detection results
        /// @param thickness Line thickness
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

        /// @brief Get class names
        [[nodiscard]] std::vector<std::string> const& GetClassNames() const { return m_class_names; }

        /// @brief Get class colors
        [[nodiscard]] std::vector<cv::Scalar> const& GetClassColors() const { return m_class_colors; }

    protected:
        std::vector<std::string> m_class_names;
        std::vector<cv::Scalar> m_class_colors;

        // Pre-allocated buffer for inference
        mutable preprocessing::InferenceBuffer m_buffer;

        // Pre-allocated N*C*H*W buffer reused across BatchDetect() calls
        std::vector<float> m_batch_blob;

        /// @brief Single batched ONNX call plus per-image postprocessing
        /// Throws Ort::Exception if the model cannot run the requested batch size.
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
                // Zero-copy [1, ...] views so the regular postprocessing runs unchanged
                std::vector<Ort::Value> itemTensors = sliceOutputBatch(outputTensors, i, batchSize);
                results.push_back(postprocess(images[static_cast<size_t>(i)].size(), letterboxSize, itemTensors, confThreshold, iouThreshold, maxDet));
            }

            return results;
        }

        /// @brief Postprocess OBB detection outputs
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

            // Detect output format based on shape:
            // YOLOv8/v11: [1, num_features, num_detections] - requires NMS
            // YOLO26:     [1, 300, 7] - end-to-end, NMS-free
            if (outputShape.size() == 3 && outputShape[2] == 7) {
                // YOLO26 end-to-end format: [1, num_detections, 7]
                return postprocessV26(originalSize, resizedShape, rawOutput, outputShape, confThreshold, maxDet);
            } else {
                // YOLOv8/v11 format: [1, num_features, num_detections]
                return postprocessV8(originalSize, resizedShape, rawOutput, outputShape, confThreshold, iouThreshold, maxDet);
            }
        }

        /// @brief Postprocess YOLOv8/v11 OBB detection outputs (requires NMS)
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

            // Layout: [x, y, w, h, scores..., angle]
            int const numLabels = numFeatures - 5;
            if (numLabels <= 0) {
                return results;
            }

            // Pre-compute letterbox parameters for descaling AFTER NMS
            float scale, padX, padY;
            preprocessing::get_scale_pad(originalSize, resizedShape, scale, padX, padY);
            float const invScale = 1.0f / scale;

            // Transpose output for easier access
            cv::Mat output = cv::Mat(numFeatures, numDetections, CV_32F, const_cast<float*>(rawOutput));
            output = output.t();

            // Collect boxes in LETTERBOX coordinates (NMS applied before descaling)
            std::vector<OrientedBoundingBox> letterboxBoxes;
            std::vector<float> confidences;
            std::vector<int> classIds;
            letterboxBoxes.reserve(256);
            confidences.reserve(256);
            classIds.reserve(256);

            for (int i = 0; i < numDetections; ++i) {
                float const* row = output.ptr<float>(i);

                // Find best class first (enables early continue)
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

                // Store in LETTERBOX coordinates for NMS
                letterboxBoxes.emplace_back(x, y, w, h, angle);
                confidences.push_back(maxScore);
                classIds.push_back(class_id);
            }

            if (letterboxBoxes.empty()) {
                return results;
            }

            // Apply class-aware rotated NMS on LETTERBOX coordinates
            std::vector<int> keepIndices = nms::nms_rotated_batched(letterboxBoxes, confidences, classIds, iouThreshold, maxDet);

            results.reserve(keepIndices.size());
            for (int idx : keepIndices) {
                // NOW descale box coordinates from letterbox to original
                OrientedBoundingBox const& lbBox = letterboxBoxes[idx];
                float const cx = (lbBox.x - padX) * invScale;
                float const cy = (lbBox.y - padY) * invScale;
                float const bw = lbBox.width * invScale;
                float const bh = lbBox.height * invScale;

                results.emplace_back(OrientedBoundingBox(cx, cy, bw, bh, lbBox.angle), confidences[idx], classIds[idx]);
            }

            return results;
        }

        /// @brief Postprocess YOLO26 OBB detection outputs (end-to-end, NMS-free)
        std::vector<OBBResult> postprocessV26(
            cv::Size const& originalSize,
            cv::Size const& resizedShape,
            float const* rawOutput,
            std::vector<int64_t> const& outputShape,
            float confThreshold,
            int maxDet)
        {
            std::vector<OBBResult> results;

            size_t const numDetections = outputShape[1]; // 300
            size_t const numFeatures = outputShape[2];   // 7

            // Pre-compute letterbox parameters
            float scale, padX, padY;
            preprocessing::get_scale_pad(originalSize, resizedShape, scale, padX, padY);
            float const invScale = 1.0f / scale;

            for (size_t d = 0; d < numDetections && static_cast<int>(results.size()) < maxDet; ++d) {
                size_t const base = d * numFeatures;

                // YOLO26 OBB format: [x, y, w, h, conf, class_id, angle]
                float const x = rawOutput[base + 0];                        // center x
                float const y = rawOutput[base + 1];                        // center y
                float const w = rawOutput[base + 2];                        // width
                float const h = rawOutput[base + 3];                        // height
                float const conf = rawOutput[base + 4];                     // confidence
                int const class_id = static_cast<int>(rawOutput[base + 5]); // class id
                float const angle = rawOutput[base + 6];                    // angle in radians

                if (conf < confThreshold) {
                    continue;
                }

                // Convert to original image coordinates
                float const cx = (x - padX) * invScale;
                float const cy = (y - padY) * invScale;
                float const bw = w * invScale;
                float const bh = h * invScale;

                results.emplace_back(OrientedBoundingBox(cx, cy, bw, bh, angle), conf, class_id);
            }

            return results;
        }
    };

} // namespace yolos::obb
