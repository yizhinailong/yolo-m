module;

#include <mwrap/opencv/macros.hpp>

export module yolos.tasks.classification;

import std;
import mcpplibs.mwrap.opencv;
import mcpplibs.mwrap.onnxruntime;
import yolos.core.version;
import yolos.core.utils;
import yolos.core.preprocessing;

// ============================================================================
// YOLO Image Classification
// ============================================================================
// Image classification using YOLO models (v11, v12, YOLO26).
// Supports efficient classification with Ultralytics-style preprocessing.
//
// Author: YOLOs-CPP Team, https://github.com/Geekgineer/YOLOs-CPP
// ============================================================================

export namespace yolos::cls {

    // ============================================================================
    // Classification Result Structure
    // ============================================================================

    /// @brief Classification result containing class ID, confidence, and class name
    struct ClassificationResult {
        int class_id{ -1 };       ///< Predicted class ID
        float confidence{ 0.0f }; ///< Confidence score
        std::string class_name{}; ///< Human-readable class name

        ClassificationResult() = default;

        ClassificationResult(int id, float conf, std::string name)
            : class_id(id), confidence(conf), class_name(std::move(name)) {}
    };

    // ============================================================================
    // Drawing Utility for Classification
    // ============================================================================

    /// @brief Draw classification result on an image
    /// @param image Image to draw on
    /// @param result Classification result
    /// @param position Position for the text
    /// @param textColor Text color
    /// @param bgColor Background color
    inline void draw_classification_result(
        cv::Mat& image,
        ClassificationResult const& result,
        cv::Point const& position = cv::Point(10, 30),
        cv::Scalar const& textColor = cv::Scalar(0, 255, 0),
        cv::Scalar const& bgColor = cv::Scalar(0, 0, 0))
    {
        if (image.empty() || result.class_id == -1) {
            return;
        }

        std::ostringstream ss;
        ss << result.class_name << ": " << std::fixed << std::setprecision(1) << result.confidence * 100 << "%";
        std::string text = ss.str();

        int fontFace = cv::FONT_HERSHEY_SIMPLEX;
        double fontScale = std::min(image.rows, image.cols) * 0.001;
        fontScale = std::max(fontScale, 0.5);
        int thickness = std::max(1, static_cast<int>(fontScale * 2));
        int baseline = 0;

        cv::Size textSize = cv::getTextSize(text, fontFace, fontScale, thickness, &baseline);

        cv::Point textPos = position;
        textPos.y = std::max(textPos.y, textSize.height + 5);

        cv::Point bgTopLeft(textPos.x - 2, textPos.y - textSize.height - 5);
        cv::Point bgBottomRight(textPos.x + textSize.width + 2, textPos.y + 5);

        bgTopLeft.x = utils::clamp(bgTopLeft.x, 0, image.cols - 1);
        bgTopLeft.y = utils::clamp(bgTopLeft.y, 0, image.rows - 1);
        bgBottomRight.x = utils::clamp(bgBottomRight.x, 0, image.cols - 1);
        bgBottomRight.y = utils::clamp(bgBottomRight.y, 0, image.rows - 1);

        cv::rectangle(image, bgTopLeft, bgBottomRight, bgColor, cv::FILLED);
        cv::putText(image, text, textPos, fontFace, fontScale, textColor, thickness, cv::LINE_AA);
    }

    // ============================================================================
    // YOLOClassifier Base Class
    // ============================================================================

    /// @brief YOLO classifier for image classification
    class YOLOClassifier {
    public:
        /// @brief Constructor
        /// @param modelPath Path to the ONNX model file
        /// @param labelsPath Path to the class names file
        /// @param useGPU Whether to use GPU for inference
        /// @param targetInputShape Target input shape for preprocessing
        YOLOClassifier(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false,
            cv::Size const& targetInputShape = cv::Size(224, 224))
            : m_input_image_shape(targetInputShape),
              m_env(ORT_LOGGING_LEVEL_WARNING, "YOLOClassifier")
        {

            configureSessionOptions(useGPU);

#ifdef _WIN32
            std::wstring wModelPath(modelPath.begin(), modelPath.end());
            m_session = Ort::Session(m_env, wModelPath.c_str(), m_session_options);
#else
            m_session = Ort::Session(m_env, modelPath.c_str(), m_session_options);
#endif

            introspectSession(modelPath);
            m_class_names = utils::get_class_names(labelsPath);
        }

        /// @brief Constructor loading the model from memory instead of a file
        /// @param modelData Pointer to the serialized ONNX model bytes
        /// @param modelSize Size of the buffer in bytes
        /// @param classNames Class names in class-id order
        /// @param useGPU Whether to use GPU for inference
        /// @param targetInputShape Target input shape for preprocessing
        /// @note ONNX Runtime copies the buffer during session creation, so
        ///       @p modelData may be freed once the constructor returns.
        YOLOClassifier(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false,
            cv::Size const& targetInputShape = cv::Size(224, 224))
            : m_input_image_shape(targetInputShape),
              m_env(ORT_LOGGING_LEVEL_WARNING, "YOLOClassifier")
        {

            if (modelData == nullptr || modelSize == 0) {
                throw std::invalid_argument("Model buffer is empty (modelData == nullptr or modelSize == 0).");
            }

            configureSessionOptions(useGPU);

            m_session = Ort::Session(m_env, modelData, modelSize, m_session_options);

            introspectSession("<memory buffer, " + std::to_string(modelSize) + " bytes>");
            m_class_names = classNames;
        }

        virtual ~YOLOClassifier() = default;

        /// @brief Run classification on an image
        /// @param image Input image (BGR format)
        /// @return Classification result
        ClassificationResult Classify(cv::Mat const& image)
        {
            if (image.empty()) {
                return {};
            }

            // Preprocess
            std::vector<int64_t> inputTensorShape;
            preprocess(image, inputTensorShape);

            // Create input tensor
            size_t inputTensorSize = utils::vector_product(inputTensorShape);
            static Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
                memoryInfo,
                m_input_buffer.data(),
                inputTensorSize,
                inputTensorShape.data(),
                inputTensorShape.size());

            // Run inference
            std::vector<Ort::Value> outputTensors = m_session.Run(
                Ort::RunOptions{ nullptr },
                m_input_names.data(),
                &inputTensor,
                m_num_input_nodes,
                m_output_names.data(),
                m_num_output_nodes);

            if (outputTensors.empty()) {
                return {};
            }

            return postprocess(outputTensors);
        }

        /// @brief Run classification on several images with a single ONNX Runtime call
        /// @param images Input images (BGR format)
        /// @return One result per input image, in input order
        /// @note Packs the batch into one N*3*H*W tensor when the model accepts the
        ///       batch size (dynamic batch dimension, or a fixed one that matches
        ///       images.size()); otherwise falls back to Classify() per image.
        ///       Empty inputs yield a default-constructed result at their position.
        std::vector<ClassificationResult> BatchClassify(std::vector<cv::Mat> const& images)
        {
            std::vector<ClassificationResult> results;
            if (images.empty()) {
                return results;
            }

            bool const anyEmpty = std::any_of(images.begin(), images.end(), [](cv::Mat const& m) { return m.empty(); });
            bool const canBatch = !anyEmpty &&
                (m_is_dynamic_batch_size || m_model_batch_size == static_cast<int>(images.size()));

            if (canBatch) {
                try {
                    return batchClassifyPacked(images);
                } catch (Ort::Exception const& e) {
                    // Some exports declare a dynamic batch dimension the graph cannot
                    // actually run (hard-coded Reshape targets, for instance).
                    std::cerr << "[WARNING] Batched inference failed (" << e.what()
                              << "). Falling back to per-image inference." << std::endl;
                }
            }

            results.reserve(images.size());
            for (auto const& image : images) {
                results.push_back(Classify(image));
            }
            return results;
        }

        /// @brief Draw classification result on an image
        void DrawResult(
            cv::Mat& image,
            ClassificationResult const& result,
            cv::Point const& position = cv::Point(10, 30)) const
        {
            draw_classification_result(image, result, position);
        }

        /// @brief Get input shape
        [[nodiscard]] cv::Size GetInputShape() const { return m_input_image_shape; }

        /// @brief Check if input shape is dynamic
        [[nodiscard]] bool IsDynamicInputShape() const { return m_is_dynamic_input_shape; }

        /// @brief Check if the model's batch dimension is dynamic
        [[nodiscard]] bool IsDynamicBatchSize() const { return m_is_dynamic_batch_size; }

        /// @brief Fixed batch size baked into the model, or -1 when the batch dim is dynamic
        [[nodiscard]] int GetModelBatchSize() const { return m_model_batch_size; }

        /// @brief Get class names
        [[nodiscard]] std::vector<std::string> const& GetClassNames() const { return m_class_names; }

    protected:
        cv::Size m_input_image_shape;
        Ort::Env m_env{ nullptr };
        Ort::SessionOptions m_session_options{ nullptr };
        Ort::Session m_session{ nullptr };
        bool m_is_dynamic_input_shape{ false };
        bool m_is_dynamic_batch_size{ false };
        int m_model_batch_size{ 1 };
        std::vector<float> m_input_buffer;

        std::vector<Ort::AllocatedStringPtr> m_input_name_allocs;
        std::vector<char const*> m_input_names;
        std::vector<Ort::AllocatedStringPtr> m_output_name_allocs;
        std::vector<char const*> m_output_names;

        size_t m_num_input_nodes{ 0 };
        size_t m_num_output_nodes{ 0 };
        int m_num_classes{ 0 };
        std::vector<std::string> m_class_names;

        /// @brief Single batched ONNX call plus per-image postprocessing
        /// Throws Ort::Exception if the model cannot run the requested batch size.
        std::vector<ClassificationResult> batchClassifyPacked(
            std::vector<cv::Mat> const& images)
        {
            // Every image is center-cropped to the same square, so one shared shape works
            int const targetSize = m_input_image_shape.width;
            size_t const sliceSize = static_cast<size_t>(3) * targetSize * targetSize;
            m_input_buffer.resize(sliceSize * images.size());

            for (size_t i = 0; i < images.size(); ++i) {
                preprocessInto(images[i], m_input_buffer.data() + i * sliceSize);
            }

            std::vector<int64_t> inputTensorShape = {
                static_cast<int64_t>(images.size()),
                3,
                targetSize,
                targetSize
            };

            static Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
                memoryInfo,
                m_input_buffer.data(),
                m_input_buffer.size(),
                inputTensorShape.data(),
                inputTensorShape.size());

            std::vector<Ort::Value> outputTensors = m_session.Run(
                Ort::RunOptions{ nullptr },
                m_input_names.data(),
                &inputTensor,
                m_num_input_nodes,
                m_output_names.data(),
                m_num_output_nodes);

            if (outputTensors.empty()) {
                return std::vector<ClassificationResult>(images.size());
            }

            float const* rawOutput = outputTensors[0].GetTensorData<float>();
            std::vector<int64_t> const outputShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();
            size_t const scoresPerImage = outputShape.size() >= 2 ? static_cast<size_t>(outputShape.back()) : static_cast<size_t>(m_num_classes);

            std::vector<ClassificationResult> results;
            results.reserve(images.size());
            for (size_t i = 0; i < images.size(); ++i) {
                results.push_back(postprocessScores(rawOutput + i * scoresPerImage));
            }

            return results;
        }

        void configureSessionOptions(bool useGPU)
        {
            m_session_options = Ort::SessionOptions();
            m_session_options.SetIntraOpNumThreads(std::min(4, static_cast<int>(std::thread::hardware_concurrency())));
            m_session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

            std::vector<std::string> providers = Ort::GetAvailableProviders();
            if (useGPU && std::find(providers.begin(), providers.end(), "CUDAExecutionProvider") != providers.end()) {
                OrtCUDAProviderOptions cudaOptions{};
                m_session_options.AppendExecutionProvider_CUDA(cudaOptions);
                std::cout << "[INFO] Classification using GPU (CUDA)" << std::endl;
            } else {
                std::cout << "[INFO] Classification using CPU" << std::endl;
            }
        }

        /// @brief Read node names, shapes and class count from an already-created session
        /// @param modelLabel Human-readable model identifier used only for logging
        void introspectSession(std::string const& modelLabel)
        {
            Ort::AllocatorWithDefaultOptions allocator;

            m_num_input_nodes = m_session.GetInputCount();
            m_num_output_nodes = m_session.GetOutputCount();

            // Input node
            auto inputName = m_session.GetInputNameAllocated(0, allocator);
            m_input_name_allocs.push_back(std::move(inputName));
            m_input_names.push_back(m_input_name_allocs.back().get());

            Ort::TypeInfo inputTypeInfo = m_session.GetInputTypeInfo(0);
            std::vector<int64_t> inputShape = inputTypeInfo.GetTensorTypeAndShapeInfo().GetShape();
            if (inputShape.size() == 4) {
                m_is_dynamic_input_shape = (inputShape[2] == -1 || inputShape[3] == -1);
                m_is_dynamic_batch_size = (inputShape[0] <= 0);
                m_model_batch_size = m_is_dynamic_batch_size ? -1 : static_cast<int>(inputShape[0]);
                if (!m_is_dynamic_input_shape) {
                    m_input_image_shape = cv::Size(static_cast<int>(inputShape[3]), static_cast<int>(inputShape[2]));
                }
            }

            // Output node
            auto outputName = m_session.GetOutputNameAllocated(0, allocator);
            m_output_name_allocs.push_back(std::move(outputName));
            m_output_names.push_back(m_output_name_allocs.back().get());

            Ort::TypeInfo outputTypeInfo = m_session.GetOutputTypeInfo(0);
            std::vector<int64_t> outputShape = outputTypeInfo.GetTensorTypeAndShapeInfo().GetShape();
            if (outputShape.size() >= 2) {
                m_num_classes = static_cast<int>(outputShape.back());
            } else if (outputShape.size() == 1) {
                m_num_classes = static_cast<int>(outputShape[0]);
            }

            std::cout << "[INFO] Classification model loaded: " << modelLabel << std::endl;
            std::cout << "[INFO] Input shape: " << m_input_image_shape.width << "x" << m_input_image_shape.height << std::endl;
            std::cout << "[INFO] Batch size: "
                      << (m_is_dynamic_batch_size ? std::string("dynamic") : std::to_string(m_model_batch_size))
                      << std::endl;
            std::cout << "[INFO] Number of classes: " << m_num_classes << std::endl;
        }

        /// @brief Preprocess image for classification into the shared input buffer
        ///
        /// Mirrors ultralytics.data.augment.classify_transforms(), which is
        ///     T.Resize(size, BILINEAR) -> T.CenterCrop(size) -> T.ToTensor()
        ///       -> T.Normalize(mean=0, std=1)   [a no-op]
        /// applied to a PIL image. The work itself lives in preprocessInto().
        void preprocess(cv::Mat const& image, std::vector<int64_t>& inputTensorShape)
        {
            int const targetSize = m_input_image_shape.width;
            inputTensorShape = { 1, 3, targetSize, targetSize };
            m_input_buffer.resize(static_cast<size_t>(3) * targetSize * targetSize);
            preprocessInto(image, m_input_buffer.data());
        }

        /// @brief Preprocess image for classification (Ultralytics-style) into a CHW slice
        /// @param image Input BGR image
        /// @param dst Destination slice; must hold 3 * targetSize * targetSize floats
        /// @note Safe to point at one image of a batched N*3*H*W buffer.
        void preprocessInto(cv::Mat const& image, float* dst)
        {
            int targetSize = m_input_image_shape.width;
            int h = image.rows;
            int w = image.cols;

            // Resize: shortest side to target_size, maintaining aspect ratio
            // Use truncation (not round) to match torchvision.transforms.Resize behavior
            int newH, newW;
            if (h < w) {
                newH = targetSize;
                newW = static_cast<int>(w * targetSize / h); // Truncate like Python int()
            } else {
                newW = targetSize;
                newH = static_cast<int>(h * targetSize / w); // Truncate like Python int()
            }

            cv::Mat rgbImage;
            cv::cvtColor(image, rgbImage, cv::COLOR_BGR2RGB);

            // Ultralytics resizes through PIL, whose BILINEAR filter antialiases.
            // cv::resize(INTER_LINEAR) does not, which inflated confidences and could
            // flip the top-1 class relative to Ultralytics (issue #137).
            cv::Mat resized;
            preprocessing::resize_antialias_bilinear(rgbImage, resized, cv::Size(newW, newH));

            // Center crop to target_size x target_size.
            // torchvision uses int(round(diff / 2.0)); Python's round() breaks ties to
            // even, which is what std::nearbyint does under the default rounding mode.
            int yStart = std::max(0, static_cast<int>(std::nearbyint((newH - targetSize) / 2.0)));
            int xStart = std::max(0, static_cast<int>(std::nearbyint((newW - targetSize) / 2.0)));
            cv::Mat cropped = resized(cv::Rect(xStart, yStart, targetSize, targetSize));

            // Normalize to [0, 1]
            cv::Mat floatImage;
            cropped.convertTo(floatImage, CV_32F, 1.0 / 255.0);

            int const finalH = floatImage.rows;
            int const finalW = floatImage.cols;

            // Convert HWC to CHW format
            std::vector<cv::Mat> channels(3);
            cv::split(floatImage, channels);
            for (int c = 0; c < 3; ++c) {
                std::memcpy(dst + static_cast<size_t>(c) * finalH * finalW, channels[c].ptr<float>(), static_cast<size_t>(finalH) * finalW * sizeof(float));
            }
        }

        /// @brief Postprocess classification output
        ClassificationResult postprocess(std::vector<Ort::Value> const& outputTensors)
        {
            return postprocessScores(outputTensors[0].GetTensorData<float>());
        }

        /// @brief Turn one image's raw score row into a result
        /// @param rawOutput Pointer to this image's scores (m_num_classes floats)
        ClassificationResult postprocessScores(float const* rawOutput)
        {
            int numScores = m_num_classes > 0 ? m_num_classes : static_cast<int>(m_class_names.size());
            if (numScores <= 0) {
                return {};
            }

            // Find max score (YOLO classification ONNX export includes softmax, outputs are probabilities)
            int bestClassId = 0;
            float maxProb = rawOutput[0];

            for (int i = 1; i < numScores; ++i) {
                if (rawOutput[i] > maxProb) {
                    maxProb = rawOutput[i];
                    bestClassId = i;
                }
            }

            std::string class_name = (bestClassId >= 0 && static_cast<size_t>(bestClassId) < m_class_names.size()) ? m_class_names[bestClassId] : ("Class_" + std::to_string(bestClassId));

            return ClassificationResult(bestClassId, maxProb, class_name);
        }
    };

    // ============================================================================
    // Version-Specific Classifier Subclasses
    // ============================================================================

    /// @brief YOLOv11 classifier
    class YOLO11Classifier : public YOLOClassifier {
    public:
        YOLO11Classifier(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false)
            : YOLOClassifier(modelPath, labelsPath, useGPU) {}

        YOLO11Classifier(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false)
            : YOLOClassifier(modelData, modelSize, classNames, useGPU) {}
    };

    /// @brief YOLOv12 classifier
    class YOLO12Classifier : public YOLOClassifier {
    public:
        YOLO12Classifier(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false)
            : YOLOClassifier(modelPath, labelsPath, useGPU) {}

        YOLO12Classifier(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false)
            : YOLOClassifier(modelData, modelSize, classNames, useGPU) {}
    };

    /// @brief YOLO26 classifier
    class YOLO26Classifier : public YOLOClassifier {
    public:
        YOLO26Classifier(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false)
            : YOLOClassifier(modelPath, labelsPath, useGPU) {}

        YOLO26Classifier(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false)
            : YOLOClassifier(modelData, modelSize, classNames, useGPU) {}
    };

    // ============================================================================
    // Factory Function
    // ============================================================================

    /// @brief Create a classifier with explicit version selection
    /// @param modelPath Path to the ONNX model
    /// @param labelsPath Path to the class names file
    /// @param version YOLO version
    /// @param useGPU Whether to use GPU
    /// @return Unique pointer to classifier
    inline std::unique_ptr<YOLOClassifier> create_classifier(
        std::string const& modelPath,
        std::string const& labelsPath,
        YOLOVersion version = YOLOVersion::V11,
        bool useGPU = false)
    {
        switch (version) {
            case YOLOVersion::V26:
                return std::make_unique<YOLO26Classifier>(modelPath, labelsPath, useGPU);
            case YOLOVersion::V12:
                return std::make_unique<YOLO12Classifier>(modelPath, labelsPath, useGPU);
            default:
                return std::make_unique<YOLO11Classifier>(modelPath, labelsPath, useGPU);
        }
    }

    /// @brief Create a classifier from a model held in memory
    /// @param modelData Pointer to the serialized ONNX model bytes
    /// @param modelSize Size of the buffer in bytes
    /// @param classNames Class names in class-id order
    /// @param version YOLO version
    /// @param useGPU Whether to use GPU
    /// @return Unique pointer to classifier
    inline std::unique_ptr<YOLOClassifier> create_classifier_from_memory(
        void const* modelData,
        size_t modelSize,
        std::vector<std::string> const& classNames,
        YOLOVersion version = YOLOVersion::V11,
        bool useGPU = false)
    {
        switch (version) {
            case YOLOVersion::V26:
                return std::make_unique<YOLO26Classifier>(modelData, modelSize, classNames, useGPU);
            case YOLOVersion::V12:
                return std::make_unique<YOLO12Classifier>(modelData, modelSize, classNames, useGPU);
            default:
                return std::make_unique<YOLO11Classifier>(modelData, modelSize, classNames, useGPU);
        }
    }

} // namespace yolos::cls
