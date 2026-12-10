import std;

import mcpplibs.mtest;
import mcpplibs.mwrap.opencv;
import yolo;

mcpplibs::mtest::UTest image_inference{"detects the dog in data/dog.jpg", [] {
    constexpr std::string_view MODEL_PATH = "models/yolo11n.onnx";
    constexpr std::string_view IMAGE_PATH = "data/dog.jpg";
    constexpr std::string_view LABELS_PATH = "data/coco.names";

    if (!std::filesystem::exists(MODEL_PATH)) {
        mcpplibs::mtest::skip("models/yolo11n.onnx is not present");
    }

    cv::Mat image = cv::imread(std::string{ IMAGE_PATH });
    if (image.empty()) {
        mcpplibs::mtest::fail(std::format("could not read {}", IMAGE_PATH));
    }

    try {
        yolo::det::YOLODetector detector{ std::string{ MODEL_PATH }, std::string{ LABELS_PATH } };
        std::vector<yolo::det::Detection> const results = detector.Detect(image);

        if (results.empty()) {
            mcpplibs::mtest::fail("no detection was found");
        }
        if (results.front().class_id != 16) {
            mcpplibs::mtest::fail(std::format("expected class 16 (dog), got {}", results.front().class_id));
        }
        if (results.front().conf <= 0.5f) {
            mcpplibs::mtest::fail(std::format("expected confidence above 0.5, got {}", results.front().conf));
        }
    } catch (std::exception const& error) {
        mcpplibs::mtest::fail(std::format("inference failed: {}", error.what()));
    }
}};
