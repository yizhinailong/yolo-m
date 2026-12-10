module;

#include <mwrap/opencv/macros.hpp>

export module yolo.core.session;

import std;
import mcpplibs.mwrap.opencv;
import mcpplibs.mwrap.onnxruntime;
import yolo.core.onnx_metadata;
import yolo.core.preprocessing;
import yolo.core.utils;
import yolo.core.version;

export namespace yolo {

    class OrtSessionBase {
    public:
        OrtSessionBase(std::string const& modelPath, bool useGPU = false, int numThreads = 0)
            : m_env(ORT_LOGGING_LEVEL_WARNING, "YOLOS")
        {

            configureSessionOptions(useGPU, numThreads);

#ifdef _WIN32
            std::wstring wModelPath(modelPath.begin(), modelPath.end());
            m_session = Ort::Session(m_env, wModelPath.c_str(), m_session_options);
#else
            m_session = Ort::Session(m_env, modelPath.c_str(), m_session_options);
#endif

            introspectSession();
        }

        OrtSessionBase(
            void const* modelData,
            size_t modelSize,
            bool useGPU = false,
            int numThreads = 0)
            : m_env(ORT_LOGGING_LEVEL_WARNING, "YOLOS")
        {

            if (modelData == nullptr || modelSize == 0) {
                throw std::invalid_argument("Model buffer is empty (modelData == nullptr or modelSize == 0).");
            }

            configureSessionOptions(useGPU, numThreads);

            m_session = Ort::Session(m_env, modelData, modelSize, m_session_options);

            introspectSession();
        }

        virtual ~OrtSessionBase() = default;

        OrtSessionBase(OrtSessionBase const&) = delete;
        OrtSessionBase& operator=(OrtSessionBase const&) = delete;

        OrtSessionBase(OrtSessionBase&&) = default;
        OrtSessionBase& operator=(OrtSessionBase&&) = default;

        [[nodiscard]] cv::Size GetInputShape() const noexcept { return m_input_shape; }

        [[nodiscard]] bool IsDynamicInputShape() const noexcept { return m_is_dynamic_input_shape; }

        [[nodiscard]] bool IsDynamicBatchSize() const noexcept { return m_is_dynamic_batch_size; }

        [[nodiscard]] int GetModelBatchSize() const noexcept { return m_model_batch_size; }

        [[nodiscard]] bool SupportsBatchSize(size_t count) const noexcept
        {
            if (count == 0) {
                return false;
            }
            if (m_is_dynamic_batch_size) {
                return true;
            }
            return m_model_batch_size == static_cast<int>(count);
        }

        [[nodiscard]] std::string const& GetDevice() const noexcept { return m_device; }

        [[nodiscard]] size_t GetNumInputNodes() const noexcept { return m_num_input_nodes; }

        [[nodiscard]] size_t GetNumOutputNodes() const noexcept { return m_num_output_nodes; }

        [[nodiscard]] std::vector<std::string> const& GetExportedClassNamesFromMetadata() const noexcept
        {
            return m_exported_class_names_from_metadata;
        }

    protected:
        Ort::Env m_env{ nullptr };
        Ort::SessionOptions m_session_options{ nullptr };
        Ort::Session m_session{ nullptr };

        std::vector<Ort::AllocatedStringPtr> m_input_name_allocs;
        std::vector<char const*> m_input_names;
        std::vector<Ort::AllocatedStringPtr> m_output_name_allocs;
        std::vector<char const*> m_output_names;

        size_t m_num_input_nodes{ 0 };
        size_t m_num_output_nodes{ 0 };

        int m_input_channels{ 3 };
        cv::Size m_input_shape;
        bool m_is_dynamic_input_shape{ false };
        bool m_is_dynamic_batch_size{ false };
        int m_model_batch_size{ 1 };
        std::string m_device{ "cpu" };

        std::vector<std::string> m_exported_class_names_from_metadata;

        std::vector<Ort::Value> runInference(Ort::Value& inputTensor)
        {
            return m_session.Run(
                Ort::RunOptions{ nullptr },
                m_input_names.data(),
                &inputTensor,
                m_num_input_nodes,
                m_output_names.data(),
                m_num_output_nodes);
        }

        Ort::Value createInputTensor(float* blob, std::vector<int64_t> const& inputTensorShape)
        {
            static Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            size_t inputTensorSize = utils::vector_product(inputTensorShape);

            return Ort::Value::CreateTensor<float>(
                memoryInfo,
                blob,
                inputTensorSize,
                inputTensorShape.data(),
                inputTensorShape.size());
        }

        std::vector<Ort::Value> runBatchInference(
            std::vector<cv::Mat> const& images,
            std::vector<float>& blob,
            cv::Size& letterboxSize)
        {
            letterboxSize = m_input_shape;
            preprocessing::letter_box_to_batch_blob(images, blob, m_input_channels, letterboxSize);

            std::vector<int64_t> const inputTensorShape = {
                static_cast<int64_t>(images.size()),
                static_cast<int64_t>(m_input_channels),
                letterboxSize.height,
                letterboxSize.width
            };

            Ort::Value inputTensor = createInputTensor(blob.data(), inputTensorShape);
            return runInference(inputTensor);
        }

        [[nodiscard]] bool allOutputsAreFloat() const
        {
            for (size_t i = 0; i < m_num_output_nodes; ++i) {
                Ort::TypeInfo info = m_session.GetOutputTypeInfo(i);
                if (info.GetONNXType() != ONNX_TYPE_TENSOR ||
                    info.GetTensorTypeAndShapeInfo().GetElementType() !=
                        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                    return false;
                }
            }
            return true;
        }

        static std::vector<Ort::Value> sliceOutputBatch(
            std::vector<Ort::Value>& batchOutputs,
            int64_t batchIndex,
            int64_t batchSize)
        {
            static Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

            std::vector<Ort::Value> views;
            views.reserve(batchOutputs.size());

            for (auto& tensor : batchOutputs) {
                std::vector<int64_t> shape = tensor.GetTensorTypeAndShapeInfo().GetShape();
                float* data = tensor.GetTensorMutableData<float>();

                if (shape.empty() || shape[0] != batchSize) {
                    views.push_back(Ort::Value::CreateTensor<float>(memoryInfo, data, utils::vector_product(shape), shape.data(), shape.size()));
                    continue;
                }

                std::vector<int64_t> sliceShape = shape;
                sliceShape[0] = 1;
                size_t const sliceElems = utils::vector_product(sliceShape);

                views.push_back(Ort::Value::CreateTensor<float>(memoryInfo, data + static_cast<size_t>(batchIndex) * sliceElems, sliceElems, sliceShape.data(), sliceShape.size()));
            }

            return views;
        }

    private:
        void configureSessionOptions(bool useGPU, int numThreads)
        {
            m_session_options = Ort::SessionOptions();

            int threads = (numThreads > 0) ? numThreads : std::min(6, static_cast<int>(std::thread::hardware_concurrency()));
            m_session_options.SetIntraOpNumThreads(threads);
            m_session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

            std::vector<std::string> availableProviders = Ort::GetAvailableProviders();
            auto cudaIt = std::find(availableProviders.begin(), availableProviders.end(), "CUDAExecutionProvider");

            if (useGPU && cudaIt != availableProviders.end()) {
                OrtCUDAProviderOptions cudaOptions{};
                m_session_options.AppendExecutionProvider_CUDA(cudaOptions);
                m_device = "gpu";
            } else {
                m_device = "cpu";
            }
        }

        void introspectSession()
        {
            m_num_input_nodes = m_session.GetInputCount();
            m_num_output_nodes = m_session.GetOutputCount();

            Ort::AllocatorWithDefaultOptions allocator;

            for (size_t i = 0; i < m_num_input_nodes; ++i) {
                auto inputName = m_session.GetInputNameAllocated(i, allocator);
                m_input_name_allocs.push_back(std::move(inputName));
                m_input_names.push_back(m_input_name_allocs.back().get());
            }

            for (size_t i = 0; i < m_num_output_nodes; ++i) {
                auto outputName = m_session.GetOutputNameAllocated(i, allocator);
                m_output_name_allocs.push_back(std::move(outputName));
                m_output_names.push_back(m_output_name_allocs.back().get());
            }

            Ort::TypeInfo inputTypeInfo = m_session.GetInputTypeInfo(0);
            std::vector<int64_t> inputTensorShape = inputTypeInfo.GetTensorTypeAndShapeInfo().GetShape();

            if (inputTensorShape.size() >= 4) {
                m_is_dynamic_batch_size = (inputTensorShape[0] <= 0);
                m_model_batch_size = m_is_dynamic_batch_size ? -1 : static_cast<int>(inputTensorShape[0]);
                m_is_dynamic_input_shape = (inputTensorShape[2] == -1 || inputTensorShape[3] == -1);

                m_input_channels = (inputTensorShape[1] == -1) ? 3 : static_cast<int>(inputTensorShape[1]);
                int height = (inputTensorShape[2] == -1) ? 640 : static_cast<int>(inputTensorShape[2]);
                int width = (inputTensorShape[3] == -1) ? 640 : static_cast<int>(inputTensorShape[3]);
                m_input_shape = cv::Size(width, height);
            } else {
                throw std::runtime_error("Invalid input tensor shape. Expected 4D tensor [N, C, H, W].");
            }

            try {
                m_exported_class_names_from_metadata = onnxmeta::try_get_exported_class_names(m_session);
            } catch (...) {
                m_exported_class_names_from_metadata.clear();
            }
        }
    };

}
