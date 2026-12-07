module;

#include <mwrap/opencv/macros.hpp>

export module yolos.core.session;

import std;
import mcpplibs.mwrap.opencv;
import mcpplibs.mwrap.onnxruntime;
import yolos.core.onnx_metadata;
import yolos.core.preprocessing;
import yolos.core.utils;
import yolos.core.version;

// ============================================================================
// YOLO ONNX Session Base
// ============================================================================
// Common ONNX Runtime session setup and management for all YOLO detectors.
//
// Author: YOLOs-CPP Team, https://github.com/Geekgineer/YOLOs-CPP
// ============================================================================

export namespace yolos {

    // ============================================================================
    // OrtSessionBase - Common ONNX Runtime session management
    // ============================================================================

    /// @brief Base class for ONNX Runtime session management
    /// Handles model loading, session configuration, and common inference setup
    class OrtSessionBase {
    public:
        /// @brief Constructor - loads and initializes the ONNX model
        /// @param modelPath Path to the ONNX model file
        /// @param useGPU Whether to use GPU (CUDA) for inference
        /// @param numThreads Number of intra-op threads (0 = auto)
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

            introspectSession(modelPath);
        }

        /// @brief Constructor - initializes the ONNX model from an in-memory buffer
        /// @param modelData Pointer to the serialized ONNX model bytes
        /// @param modelSize Size of the buffer in bytes
        /// @param useGPU Whether to use GPU (CUDA) for inference
        /// @param numThreads Number of intra-op threads (0 = auto)
        /// @note ONNX Runtime copies the buffer while creating the session, so the
        ///       caller may free @p modelData as soon as the constructor returns.
        ///       Useful for encrypted stores, network streams and embedded resources.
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

            introspectSession("<memory buffer, " + std::to_string(modelSize) + " bytes>");
        }

        virtual ~OrtSessionBase() = default;

        // Prevent copying
        OrtSessionBase(OrtSessionBase const&) = delete;
        OrtSessionBase& operator=(OrtSessionBase const&) = delete;

        // Allow moving
        OrtSessionBase(OrtSessionBase&&) = default;
        OrtSessionBase& operator=(OrtSessionBase&&) = default;

        /// @brief Get the input image shape expected by the model
        [[nodiscard]] cv::Size GetInputShape() const noexcept { return m_input_shape; }

        /// @brief Check if input shape is dynamic
        [[nodiscard]] bool IsDynamicInputShape() const noexcept { return m_is_dynamic_input_shape; }

        /// @brief Check if batch size is dynamic
        [[nodiscard]] bool IsDynamicBatchSize() const noexcept { return m_is_dynamic_batch_size; }

        /// @brief Fixed batch size baked into the model, or -1 when the batch dim is dynamic
        [[nodiscard]] int GetModelBatchSize() const noexcept { return m_model_batch_size; }

        /// @brief Whether a single ONNX call can process exactly @p count images
        /// Dynamic-batch models accept any count; fixed-batch models only their own.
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

        /// @brief Get the device being used for inference
        [[nodiscard]] std::string const& GetDevice() const noexcept { return m_device; }

        /// @brief Get the number of input nodes
        [[nodiscard]] size_t GetNumInputNodes() const noexcept { return m_num_input_nodes; }

        /// @brief Get the number of output nodes
        [[nodiscard]] size_t GetNumOutputNodes() const noexcept { return m_num_output_nodes; }

        /// @brief Class names from ONNX custom metadata `names` (Ultralytics), if present.
        [[nodiscard]] std::vector<std::string> const& GetExportedClassNamesFromMetadata() const noexcept
        {
            return m_exported_class_names_from_metadata;
        }

    protected:
        Ort::Env m_env{ nullptr };
        Ort::SessionOptions m_session_options{ nullptr };
        Ort::Session m_session{ nullptr };

        // Input/output node names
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

        /// Ultralytics-exported `names` dict parsed from ONNX metadata (empty if missing).
        std::vector<std::string> m_exported_class_names_from_metadata;

        /// @brief Run inference with the given input tensor
        /// @param inputTensor Input tensor
        /// @return Vector of output tensors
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

        /// @brief Create an input tensor from a blob
        /// @param blob Pointer to the input data
        /// @param inputTensorShape Shape of the input tensor
        /// @return ONNX Runtime input tensor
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

        /// @brief Letterbox a batch of images and run a single batched inference
        /// @param images Input BGR images (all letterboxed to the same target size)
        /// @param blob Scratch buffer reused across calls for the N*C*H*W input
        /// @param[out] letterboxSize Shared letterbox size used for every image
        /// @return Output tensors with a leading batch dimension of images.size()
        /// @note Batching forces one common letterbox target (the model input shape),
        ///       so dynamic-input-shape models do not get per-image stride alignment
        ///       here the way the single-image paths do.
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

        /// @brief Check that every model output is a float tensor
        /// The batch-slicing helper below only understands float tensors.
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

        /// @brief Build zero-copy single-image views into batched output tensors
        /// @param batchOutputs Output tensors produced by a batched run
        /// @param batchIndex Index of the image to view
        /// @param batchSize Batch size the run was made with
        /// @return Tensors shaped [1, ...] aliasing @p batchOutputs (no data copied)
        /// @note The returned views borrow @p batchOutputs' memory, so they must not
        ///       outlive it. Slicing lets the existing single-image postprocessing
        ///       (including subclass overrides) run unchanged on each batch element.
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

                // Outputs whose leading dimension is not the batch cannot be sliced;
                // share them whole so postprocessing still sees the full tensor.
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

            // Set thread count
            int threads = (numThreads > 0) ? numThreads : std::min(6, static_cast<int>(std::thread::hardware_concurrency()));
            m_session_options.SetIntraOpNumThreads(threads);
            m_session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

            // Configure execution provider
            std::vector<std::string> availableProviders = Ort::GetAvailableProviders();
            auto cudaIt = std::find(availableProviders.begin(), availableProviders.end(), "CUDAExecutionProvider");

            if (useGPU && cudaIt != availableProviders.end()) {
                OrtCUDAProviderOptions cudaOptions{};
                m_session_options.AppendExecutionProvider_CUDA(cudaOptions);
                m_device = "gpu";
                std::cout << "[INFO] Inference device: GPU (CUDA)" << std::endl;
            } else {
                if (useGPU) {
                    std::cout << "[WARNING] GPU requested but CUDA not available. Falling back to CPU." << std::endl;
                }
                m_device = "cpu";
                std::cout << "[INFO] Inference device: CPU" << std::endl;
            }
        }

        /// @brief Read node names, shapes and metadata from an already-created session
        /// @param modelLabel Human-readable model identifier used only for logging
        void introspectSession(std::string const& modelLabel)
        {
            // Get node counts
            m_num_input_nodes = m_session.GetInputCount();
            m_num_output_nodes = m_session.GetOutputCount();

            Ort::AllocatorWithDefaultOptions allocator;

            // Get input node names
            for (size_t i = 0; i < m_num_input_nodes; ++i) {
                auto inputName = m_session.GetInputNameAllocated(i, allocator);
                m_input_name_allocs.push_back(std::move(inputName));
                m_input_names.push_back(m_input_name_allocs.back().get());
            }

            // Get output node names
            for (size_t i = 0; i < m_num_output_nodes; ++i) {
                auto outputName = m_session.GetOutputNameAllocated(i, allocator);
                m_output_name_allocs.push_back(std::move(outputName));
                m_output_names.push_back(m_output_name_allocs.back().get());
            }

            // Get input shape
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

            std::cout << "[INFO] Model loaded: " << modelLabel << std::endl;
            std::cout << "[INFO] Input shape: " << m_input_shape.width << "x" << m_input_shape.height
                      << (m_is_dynamic_input_shape ? " (dynamic)" : "") << std::endl;
            std::cout << "[INFO] Batch size: "
                      << (m_is_dynamic_batch_size ? std::string("dynamic") : std::to_string(m_model_batch_size))
                      << std::endl;
            std::cout << "[INFO] Inputs: " << m_num_input_nodes << ", Outputs: " << m_num_output_nodes << std::endl;

            try {
                m_exported_class_names_from_metadata = onnxmeta::try_get_exported_class_names(m_session);
            } catch (...) {
                m_exported_class_names_from_metadata.clear();
            }
        }
    };

} // namespace yolos
