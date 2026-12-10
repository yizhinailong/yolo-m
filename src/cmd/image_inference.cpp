import std;

import mcpplibs.cmdline;
import mcpplibs.mwrap.opencv;
import yolo;

namespace {

    constexpr std::string_view DEFAULT_MODEL_PATH = "models/yolo11n.onnx";
    constexpr std::string_view DEFAULT_INPUT_PATH = "data/dog.jpg";
    constexpr std::string_view DEFAULT_LABELS_PATH = "data/coco.names";
    constexpr std::string_view DEFAULT_OUTPUT_DIR = "results";

    constexpr std::string_view HELP_EPILOGUE = R"(Arguments:
  model    ONNX model file (default: models/yolo11n.onnx)
  input    Image file or directory (default: data/dog.jpg)
  labels   Class names file (default: data/coco.names))";

    constexpr std::array<std::string_view, 6> IMAGE_EXTENSIONS{
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tiff",
        ".tif"
    };

    bool is_supported_image(std::filesystem::path const& path)
    {
        std::string extension = path.extension().string();
        std::ranges::transform(extension, extension.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return std::ranges::find(IMAGE_EXTENSIONS, std::string_view{ extension }) != IMAGE_EXTENSIONS.end();
    }

    std::vector<std::filesystem::path> collect_images(std::string_view input)
    {
        std::filesystem::path const path{ input };
        if (std::filesystem::is_directory(path)) {
            std::vector<std::filesystem::path> images;
            for (auto const& entry : std::filesystem::directory_iterator{ path }) {
                if (entry.is_regular_file() && is_supported_image(entry.path())) {
                    images.push_back(std::filesystem::absolute(entry.path()));
                }
            }
            return images;
        }
        if (std::filesystem::is_regular_file(path)) {
            return { path };
        }
        return {};
    }

    int run_inference(
        std::string_view model_path,
        std::string_view input_path,
        std::string_view labels_path,
        std::string_view output_dir)
    {
        std::vector<std::filesystem::path> const image_files = collect_images(input_path);
        if (image_files.empty()) {
            std::println(std::cerr, "No image files found at: {}", input_path);
            return 1;
        }

        try {
            yolo::det::YOLODetector detector{ std::string{ model_path }, std::string{ labels_path } };
            std::println("Inference device: {}", detector.GetDevice());
            cv::Size const input_shape = detector.GetInputShape();
            std::println(
                "Input shape: {}x{}{}",
                input_shape.width,
                input_shape.height,
                detector.IsDynamicInputShape() ? " (dynamic)" : "");
            std::filesystem::create_directories(output_dir);

            for (auto const& image_path : image_files) {
                std::println("\nProcessing: {}", image_path.string());

                cv::Mat image = cv::imread(image_path.string());
                if (image.empty()) {
                    std::println(std::cerr, "Error: could not open or find the image");
                    continue;
                }

                auto const start = std::chrono::high_resolution_clock::now();
                std::vector<yolo::det::Detection> const results = detector.Detect(image);
                auto const duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::high_resolution_clock::now() - start);

                std::println("Detection completed in: {} ms", duration.count());
                std::println("Number of detections found: {}", results.size());
                for (std::size_t i = 0; i < results.size(); ++i) {
                    std::println(
                        "Detection {}: Class={}, Confidence={}, Box=({},{},{},{})",
                        i,
                        results[i].class_id,
                        results[i].conf,
                        results[i].box.x,
                        results[i].box.y,
                        results[i].box.width,
                        results[i].box.height);
                }

                detector.DrawDetections(image, results);

                std::filesystem::path const output = std::filesystem::path{ output_dir } /
                    (image_path.stem().string() + "_detected" + image_path.extension().string());
                if (!cv::imwrite(output.string(), image)) {
                    std::println(std::cerr, "Error: could not write {}", output.string());
                    continue;
                }
                std::println("Annotated image saved: {}", output.string());
            }
        } catch (std::exception const& error) {
            std::println(std::cerr, "Inference failed: {}", error.what());
            return 1;
        }

        return 0;
    }

}

int main(int argc, char* argv[])
{
    mcpplibs::cmdline::App app("image_inference");
    (void)app.version("0.1.0")
        .description("Run YOLO object detection on an image or a directory of images")
        .help_options({ .layout = mcpplibs::cmdline::HelpLayout::compact })
        .help_epilogue(HELP_EPILOGUE)
        .arg(mcpplibs::cmdline::Arg("model").default_value(DEFAULT_MODEL_PATH).value_hint(mcpplibs::cmdline::ValueHint::file).help("ONNX model file"))
        .arg(mcpplibs::cmdline::Arg("input").default_value(DEFAULT_INPUT_PATH).value_hint(mcpplibs::cmdline::ValueHint::file).help("Image file or directory"))
        .arg(mcpplibs::cmdline::Arg("labels").default_value(DEFAULT_LABELS_PATH).value_hint(mcpplibs::cmdline::ValueHint::file).help("Class names file"))
        .option(mcpplibs::cmdline::Option("output").short_name('o').takes_value().value_name("DIR").value_hint(mcpplibs::cmdline::ValueHint::directory).help("Directory for annotated images (default: results)"))
        .example("image_inference")
        .example("image_inference models/yolo11n.onnx data/")
        .example("image_inference --output out models/yolo11n.onnx data/dog.jpg")
        .action([](mcpplibs::cmdline::ParsedArgs const& args) -> int {
            return run_inference(
                args.positional_or(0, DEFAULT_MODEL_PATH),
                args.positional_or(1, DEFAULT_INPUT_PATH),
                args.positional_or(2, DEFAULT_LABELS_PATH),
                args.value("output").value_or(std::string{ DEFAULT_OUTPUT_DIR }));
        });

    return app.run(argc, argv);
}
