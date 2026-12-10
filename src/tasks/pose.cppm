module;

#include <mwrap/opencv/macros.hpp>

export module yolo.tasks.pose;

import std;

export import yolo.core.status;

import mcpplibs.mwrap.opencv;
import mcpplibs.mwrap.onnxruntime;
import yolo.core.types;
import yolo.core.version;
import yolo.core.utils;
import yolo.core.preprocessing;
import yolo.core.nms;
import yolo.core.drawing;
import yolo.core.session;

export namespace yolo::pose {

    struct PoseResult {
        BoundingBox box;
        float conf{ 0.0f };
        int class_id{ 0 };
        std::vector<KeyPoint> keypoints;

        PoseResult() = default;

        PoseResult(
            BoundingBox const& box_,
            float conf_,
            int classId_,
            std::vector<KeyPoint> const& kpts)
            : box(box_), conf(conf_), class_id(classId_), keypoints(kpts) {}
    };

    class YOLOPoseDetector : public OrtSessionBase {
    public:
        YOLOPoseDetector(
            std::string const& modelPath,
            std::string const& labelsPath = "",
            bool useGPU = false)
            : OrtSessionBase(modelPath, useGPU)
        {

            if (!labelsPath.empty()) {
                auto classNames = utils::get_class_names(labelsPath);
                if (!classNames) {
                    throw std::runtime_error(classNames.error().ToString());
                }
                m_class_names = std::move(*classNames);
            } else {
                m_class_names = { "person" };
            }
            m_class_colors = drawing::generate_colors(m_class_names);

            m_buffer.EnsureCapacity(m_input_shape.height, m_input_shape.width, m_input_channels);
        }

        YOLOPoseDetector(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames = {},
            bool useGPU = false)
            : OrtSessionBase(modelData, modelSize, useGPU)
        {

            if (!classNames.empty()) {
                m_class_names = classNames;
            } else if (!GetExportedClassNamesFromMetadata().empty()) {
                m_class_names = GetExportedClassNamesFromMetadata();
            } else {
                m_class_names = { "person" };
            }
            m_class_colors = drawing::generate_colors(m_class_names);

            m_buffer.EnsureCapacity(m_input_shape.height, m_input_shape.width, m_input_channels);
        }

        virtual ~YOLOPoseDetector() = default;

        Result<std::vector<PoseResult>> Detect(
            cv::Mat const& image,
            float confThreshold = 0.4f,
            float iouThreshold = 0.5f)
        {
            cv::Size actualSize;
            preprocessing::letter_box_to_blob(image, m_buffer, m_input_channels, m_input_shape, actualSize, m_is_dynamic_input_shape);

            std::vector<int64_t> inputTensorShape = { 1, static_cast<int64_t>(m_input_channels), actualSize.height, actualSize.width };
            Ort::Value inputTensor = createInputTensor(m_buffer.blob.data(), inputTensorShape);

            std::vector<Ort::Value> outputTensors = runInference(inputTensor);

            return postprocess(image.size(), actualSize, outputTensors, confThreshold, iouThreshold);
        }

        virtual Result<std::vector<std::vector<PoseResult>>> BatchDetect(
            std::vector<cv::Mat> const& images,
            float confThreshold = 0.4f,
            float iouThreshold = 0.5f)
        {
            std::vector<std::vector<PoseResult>> results;
            if (images.empty()) {
                return results;
            }

            if (SupportsBatchSize(images.size()) && allOutputsAreFloat()) {
                try {
                    return batchDetectPacked(images, confThreshold, iouThreshold);
                } catch (Ort::Exception const&) {
                }
            }

            results.reserve(images.size());
            for (auto const& image : images) {
                auto poseResults = Detect(image, confThreshold, iouThreshold);
                if (!poseResults) {
                    return std::unexpected{ std::move(poseResults).error() };
                }
                results.push_back(std::move(*poseResults));
            }
            return results;
        }

        void DrawPoses(
            cv::Mat& image,
            std::vector<PoseResult> const& results,
            int kptRadius = 4,
            float kptThreshold = 0.5f,
            int lineThickness = 2) const
        {

            for (auto const& pose : results) {
                cv::rectangle(image, cv::Point(pose.box.x, pose.box.y), cv::Point(pose.box.x + pose.box.width, pose.box.y + pose.box.height), cv::Scalar(0, 255, 0), lineThickness);

                drawing::draw_pose_skeleton(image, pose.keypoints, GetPoseSkeleton(), kptRadius, kptThreshold, lineThickness);
            }
        }

        void DrawSkeletonsOnly(
            cv::Mat& image,
            std::vector<PoseResult> const& results,
            int kptRadius = 4,
            float kptThreshold = 0.5f,
            int lineThickness = 2) const
        {
            for (auto const& pose : results) {
                drawing::draw_pose_skeleton(image, pose.keypoints, GetPoseSkeleton(), kptRadius, kptThreshold, lineThickness);
            }
        }

        [[nodiscard]] std::vector<std::string> const& GetClassNames() const { return m_class_names; }

        [[nodiscard]] static std::vector<std::pair<int, int>> const& GetPoseSkeleton()
        {
            static std::vector<std::pair<int, int>> const skeleton = {
                {  0,  1 },
                {  0,  2 },
                {  1,  3 },
                {  2,  4 },
                {  3,  5 },
                {  4,  6 },
                {  5,  7 },
                {  7,  9 },
                {  6,  8 },
                {  8, 10 },
                {  5,  6 },
                {  5, 11 },
                {  6, 12 },
                { 11, 12 },
                { 11, 13 },
                { 13, 15 },
                { 12, 14 },
                { 14, 16 }
            };
            return skeleton;
        }

    protected:
        std::vector<std::string> m_class_names;
        std::vector<cv::Scalar> m_class_colors;
        static constexpr int NUM_KEYPOINTS = 17;
        static constexpr int FEATURES_PER_KEYPOINT = 3;

        mutable preprocessing::InferenceBuffer m_buffer;

        std::vector<float> m_batch_blob;

        Result<std::vector<std::vector<PoseResult>>> batchDetectPacked(
            std::vector<cv::Mat> const& images,
            float confThreshold,
            float iouThreshold)
        {
            int64_t const batchSize = static_cast<int64_t>(images.size());

            cv::Size letterboxSize;
            std::vector<Ort::Value> outputTensors = runBatchInference(images, m_batch_blob, letterboxSize);

            std::vector<std::vector<PoseResult>> results;
            results.reserve(images.size());
            for (int64_t i = 0; i < batchSize; ++i) {
                std::vector<Ort::Value> itemTensors = sliceOutputBatch(outputTensors, i, batchSize);
                auto itemResults = postprocess(images[static_cast<size_t>(i)].size(), letterboxSize, itemTensors, confThreshold, iouThreshold);
                if (!itemResults) {
                    return std::unexpected{ std::move(itemResults).error() };
                }
                results.push_back(std::move(*itemResults));
            }

            return results;
        }

        Result<std::vector<PoseResult>> postprocess(
            cv::Size const& originalSize,
            cv::Size const& resizedShape,
            std::vector<Ort::Value> const& outputTensors,
            float confThreshold,
            float iouThreshold)
        {
            float const* rawOutput = outputTensors[0].GetTensorData<float>();
            std::vector<int64_t> const outputShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();

            int const expectedFeaturesV8 = 4 + 1 + NUM_KEYPOINTS * FEATURES_PER_KEYPOINT;
            int const expectedFeaturesV26 = 4 + 1 + 1 + NUM_KEYPOINTS * FEATURES_PER_KEYPOINT;

            if (outputShape.size() == 3 && outputShape[2] == expectedFeaturesV26) {
                return postprocessV26(originalSize, resizedShape, rawOutput, outputShape, confThreshold);
            } else if (outputShape.size() == 3 && outputShape[1] == expectedFeaturesV8) {
                return postprocessV8(originalSize, resizedShape, rawOutput, outputShape, confThreshold, iouThreshold);
            }

            std::string shape;
            for (auto const dim : outputShape) {
                if (!shape.empty()) {
                    shape += ", ";
                }
                shape += std::to_string(dim);
            }
            return std::unexpected{ Status::NotSupported("unsupported pose model output shape", std::format("[{}]", shape)) };
        }

        std::vector<PoseResult> postprocessV8(
            cv::Size const& originalSize,
            cv::Size const& resizedShape,
            float const* rawOutput,
            std::vector<int64_t> const& outputShape,
            float confThreshold,
            float iouThreshold)
        {
            std::vector<PoseResult> results;

            size_t const numDetections = outputShape[2];

            float scale, padX, padY;
            preprocessing::get_scale_pad(originalSize, resizedShape, scale, padX, padY);
            float const invScale = 1.0f / scale;

            std::vector<BoundingBox> boxes;
            std::vector<float> confidences;
            std::vector<std::vector<KeyPoint>> allKeypoints;
            boxes.reserve(64);
            confidences.reserve(64);
            allKeypoints.reserve(64);

            for (size_t d = 0; d < numDetections; ++d) {
                float const objConfidence = rawOutput[4 * numDetections + d];
                if (objConfidence < confThreshold) {
                    continue;
                }

                float const cx = rawOutput[0 * numDetections + d];
                float const cy = rawOutput[1 * numDetections + d];
                float const w = rawOutput[2 * numDetections + d];
                float const h = rawOutput[3 * numDetections + d];

                BoundingBox box;
                box.x = utils::clamp(static_cast<int>((cx - w * 0.5f - padX) * invScale), 0, originalSize.width - 1);
                box.y = utils::clamp(static_cast<int>((cy - h * 0.5f - padY) * invScale), 0, originalSize.height - 1);
                box.width = utils::clamp(static_cast<int>(w * invScale), 1, originalSize.width - box.x);
                box.height = utils::clamp(static_cast<int>(h * invScale), 1, originalSize.height - box.y);

                std::vector<KeyPoint> keypoints;
                keypoints.reserve(NUM_KEYPOINTS);
                for (int k = 0; k < NUM_KEYPOINTS; ++k) {
                    int const offset = 5 + k * FEATURES_PER_KEYPOINT;
                    KeyPoint kpt;
                    kpt.x = (rawOutput[offset * numDetections + d] - padX) * invScale;
                    kpt.y = (rawOutput[(offset + 1) * numDetections + d] - padY) * invScale;
                    float const rawConf = rawOutput[(offset + 2) * numDetections + d];
                    kpt.confidence = 1.0f / (1.0f + std::exp(-rawConf));

                    kpt.x = utils::clamp(kpt.x, 0.0f, static_cast<float>(originalSize.width - 1));
                    kpt.y = utils::clamp(kpt.y, 0.0f, static_cast<float>(originalSize.height - 1));

                    keypoints.push_back(kpt);
                }

                boxes.push_back(box);
                confidences.push_back(objConfidence);
                allKeypoints.push_back(std::move(keypoints));
            }

            if (boxes.empty()) {
                return results;
            }

            std::vector<int> indices;
            nms::nms_boxes(boxes, confidences, confThreshold, iouThreshold, indices);

            results.reserve(indices.size());
            for (int idx : indices) {
                results.emplace_back(boxes[idx], confidences[idx], 0, allKeypoints[idx]);
            }

            return results;
        }

        std::vector<PoseResult> postprocessV26(
            cv::Size const& originalSize,
            cv::Size const& resizedShape,
            float const* rawOutput,
            std::vector<int64_t> const& outputShape,
            float confThreshold)
        {
            std::vector<PoseResult> results;

            size_t const numDetections = outputShape[1];
            size_t const numFeatures = outputShape[2];

            float scale, padX, padY;
            preprocessing::get_scale_pad(originalSize, resizedShape, scale, padX, padY);
            float const invScale = 1.0f / scale;

            for (size_t d = 0; d < numDetections; ++d) {
                size_t const base = d * numFeatures;

                float const x1 = rawOutput[base + 0];
                float const y1 = rawOutput[base + 1];
                float const x2 = rawOutput[base + 2];
                float const y2 = rawOutput[base + 3];
                float const conf = rawOutput[base + 4];

                if (conf < confThreshold) {
                    continue;
                }

                BoundingBox box;
                box.x = utils::clamp(static_cast<int>((x1 - padX) * invScale), 0, originalSize.width - 1);
                box.y = utils::clamp(static_cast<int>((y1 - padY) * invScale), 0, originalSize.height - 1);
                int const x2_scaled = utils::clamp(static_cast<int>((x2 - padX) * invScale), 0, originalSize.width - 1);
                int const y2_scaled = utils::clamp(static_cast<int>((y2 - padY) * invScale), 0, originalSize.height - 1);
                box.width = std::max(1, x2_scaled - box.x);
                box.height = std::max(1, y2_scaled - box.y);

                std::vector<KeyPoint> keypoints;
                keypoints.reserve(NUM_KEYPOINTS);
                for (int k = 0; k < NUM_KEYPOINTS; ++k) {
                    size_t const kptBase = base + 6 + k * FEATURES_PER_KEYPOINT;
                    KeyPoint kpt;
                    kpt.x = (rawOutput[kptBase + 0] - padX) * invScale;
                    kpt.y = (rawOutput[kptBase + 1] - padY) * invScale;
                    kpt.confidence = rawOutput[kptBase + 2];

                    kpt.x = utils::clamp(kpt.x, 0.0f, static_cast<float>(originalSize.width - 1));
                    kpt.y = utils::clamp(kpt.y, 0.0f, static_cast<float>(originalSize.height - 1));

                    keypoints.push_back(kpt);
                }

                results.emplace_back(box, conf, 0, std::move(keypoints));
            }

            return results;
        }
    };

}
