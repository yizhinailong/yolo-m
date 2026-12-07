/**
 * @file image_inference_test.cpp
 * @brief Object detection in static images on CPU, adapted from YOLOs-CPP to
 *        the mcpp module toolchain.
 *
 * The path to the model, the image (or image directory) and the class-name
 * file can be given on the command line:
 *
 *   image_inference [model.onnx] [image-or-directory] [labels.names]
 *
 * Defaults are models/yolo11n.onnx, data/dog.jpg and data/coco.names, relative
 * to the project root. Annotated images are written to results/ so the program
 * runs headless; no GUI backend is required.
 *
 * Author: YOLOs-CPP Team, https://github.com/Geekgineer/YOLOs-CPP
 */

import std;

import mcpplibs.mwrap.opencv;
import yolos;

using namespace yolos::det;

namespace fs = std::filesystem;

namespace {

    std::vector<std::string> collectImages(std::string const& path)
    {
        std::vector<std::string> files;
        if (fs::is_directory(path)) {
            for (auto const& entry : fs::directory_iterator(path)) {
                if (!entry.is_regular_file()) {
                    continue;
                }
                std::string ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp" ||
                    ext == ".tiff" || ext == ".tif") {
                    files.push_back(fs::absolute(entry.path()).string());
                }
            }
        } else if (fs::is_regular_file(path)) {
            files.push_back(path);
        }
        return files;
    }

} // namespace

int main(int argc, char* argv[])
{
    std::string modelPath = "models/yolo11n.onnx";
    std::string imagePath = "data/dog.jpg";
    std::string labelsPath = "data/coco.names";

    if (argc > 1) {
        modelPath = argv[1];
    }
    if (argc > 2) {
        imagePath = argv[2];
    }
    if (argc > 3) {
        labelsPath = argv[3];
    }

    std::vector<std::string> const imageFiles = collectImages(imagePath);
    if (imageFiles.empty()) {
        std::cerr << "No image files found at: " << imagePath << '\n';
        return 1;
    }

    bool const isGPU = false; // CPU mode for the first milestone.

    try {
        YOLODetector detector(modelPath, labelsPath, isGPU);

        fs::create_directories("results");

        for (auto const& imgPath : imageFiles) {
            std::cout << "\nProcessing: " << imgPath << '\n';

            cv::Mat image = cv::imread(imgPath);
            if (image.empty()) {
                std::cerr << "Error: could not open or find the image\n";
                continue;
            }

            auto const start = std::chrono::high_resolution_clock::now();
            std::vector<Detection> const results = detector.Detect(image);
            auto const duration = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::high_resolution_clock::now() - start);

            std::cout << "Detection completed in: " << duration.count() << " ms\n";
            std::cout << "Number of detections found: " << results.size() << '\n';
            for (size_t i = 0; i < results.size(); ++i) {
                std::cout << "Detection " << i << ": Class=" << results[i].class_id
                          << ", Confidence=" << results[i].conf
                          << ", Box=(" << results[i].box.x << ',' << results[i].box.y << ','
                          << results[i].box.width << ',' << results[i].box.height << ")\n";
            }

            detector.DrawDetections(image, results);

            fs::path const source(imgPath);
            fs::path const output =
                fs::path("results") / (source.stem().string() + "_detected" + source.extension().string());
            if (!cv::imwrite(output.string(), image)) {
                std::cerr << "Error: could not write " << output.string() << '\n';
                continue;
            }
            std::cout << "Annotated image saved: " << output.string() << '\n';
        }
    } catch (std::exception const& error) {
        std::cerr << "Inference failed: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
