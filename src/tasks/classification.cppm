module;

#include <mwrap/opencv/macros.hpp>

export module yolo.tasks.classification;

import std;
import mcpplibs.mwrap.opencv;
import mcpplibs.mwrap.onnxruntime;
import yolo.core.version;
import yolo.core.utils;
import yolo.core.preprocessing;

export namespace yolo::cls {

    struct ClassificationResult {
        int class_id{ -1 };
        float confidence{ 0.0f };
        std::string class_name{};

        ClassificationResult() = default;

        ClassificationResult(int id, float conf, std::string name)
            : class_id(id), confidence(conf), class_name(std::move(name)) {}
    };

    void draw_classification_result(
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

    class YOLOClassifier {
    public:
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

            introspectSession();
            auto classNames = utils::get_class_names(labelsPath);
            if (!classNames) {
                throw std::runtime_error(classNames.error().ToString());
            }
            m_class_names = std::move(*classNames);
        }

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

            introspectSession();
            m_class_names = classNames;
        }

        virtual ~YOLOClassifier() = default;

        ClassificationResult Classify(cv::Mat const& image)
        {
            if (image.empty()) {
                return {};
            }

            std::vector<int64_t> inputTensorShape;
            preprocess(image, inputTensorShape);

            size_t inputTensorSize = utils::vector_product(inputTensorShape);
            static Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
                memoryInfo,
                m_input_buffer.data(),
                inputTensorSize,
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
                return {};
            }

            return postprocess(outputTensors);
        }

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
                } catch (Ort::Exception const&) {
                }
            }

            results.reserve(images.size());
            for (auto const& image : images) {
                results.push_back(Classify(image));
            }
            return results;
        }

        void DrawResult(
            cv::Mat& image,
            ClassificationResult const& result,
            cv::Point const& position = cv::Point(10, 30)) const
        {
            draw_classification_result(image, result, position);
        }

        [[nodiscard]] cv::Size GetInputShape() const { return m_input_image_shape; }

        [[nodiscard]] bool IsDynamicInputShape() const { return m_is_dynamic_input_shape; }

        [[nodiscard]] bool IsDynamicBatchSize() const { return m_is_dynamic_batch_size; }

        [[nodiscard]] int GetModelBatchSize() const { return m_model_batch_size; }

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

        std::vector<ClassificationResult> batchClassifyPacked(
            std::vector<cv::Mat> const& images)
        {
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
            }
        }

        void introspectSession()
        {
            Ort::AllocatorWithDefaultOptions allocator;

            m_num_input_nodes = m_session.GetInputCount();
            m_num_output_nodes = m_session.GetOutputCount();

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
        }

        void preprocess(cv::Mat const& image, std::vector<int64_t>& inputTensorShape)
        {
            int const targetSize = m_input_image_shape.width;
            inputTensorShape = { 1, 3, targetSize, targetSize };
            m_input_buffer.resize(static_cast<size_t>(3) * targetSize * targetSize);
            preprocessInto(image, m_input_buffer.data());
        }

        void preprocessInto(cv::Mat const& image, float* dst)
        {
            int targetSize = m_input_image_shape.width;
            int h = image.rows;
            int w = image.cols;

            int newH, newW;
            if (h < w) {
                newH = targetSize;
                newW = static_cast<int>(w * targetSize / h);
            } else {
                newW = targetSize;
                newH = static_cast<int>(h * targetSize / w);
            }

            cv::Mat rgbImage;
            cv::cvtColor(image, rgbImage, cv::COLOR_BGR2RGB);

            cv::Mat resized;
            preprocessing::resize_antialias_bilinear(rgbImage, resized, cv::Size(newW, newH));

            int yStart = std::max(0, static_cast<int>(std::nearbyint((newH - targetSize) / 2.0)));
            int xStart = std::max(0, static_cast<int>(std::nearbyint((newW - targetSize) / 2.0)));
            cv::Mat cropped = resized(cv::Rect(xStart, yStart, targetSize, targetSize));

            cv::Mat floatImage;
            cropped.convertTo(floatImage, CV_32F, 1.0 / 255.0);

            int const finalH = floatImage.rows;
            int const finalW = floatImage.cols;

            std::vector<cv::Mat> channels(3);
            cv::split(floatImage, channels);
            for (int c = 0; c < 3; ++c) {
                std::memcpy(dst + static_cast<size_t>(c) * finalH * finalW, channels[c].ptr<float>(), static_cast<size_t>(finalH) * finalW * sizeof(float));
            }
        }

        ClassificationResult postprocess(std::vector<Ort::Value> const& outputTensors)
        {
            return postprocessScores(outputTensors[0].GetTensorData<float>());
        }

        ClassificationResult postprocessScores(float const* rawOutput)
        {
            int numScores = m_num_classes > 0 ? m_num_classes : static_cast<int>(m_class_names.size());
            if (numScores <= 0) {
                return {};
            }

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

    std::unique_ptr<YOLOClassifier> create_classifier(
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

    std::unique_ptr<YOLOClassifier> create_classifier_from_memory(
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

}
