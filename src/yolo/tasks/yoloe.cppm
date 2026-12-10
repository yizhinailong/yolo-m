module;

#include <mwrap/opencv/macros.hpp>

export module yolo.tasks.yoloe;

import std;
import mcpplibs.mwrap.opencv;
import yolo.tasks.detection;
import yolo.tasks.segmentation;
import yolo.core.drawing;
import yolo.core.utils;
import yolo.core.version;

export namespace yolo::yoloe {

    namespace detail {

        void validate_inline_classes_match_onnx_export(
            std::vector<std::string> const& user,
            std::vector<std::string> const& exportedFromMetadata)
        {
            if (exportedFromMetadata.empty()) {
                return;
            }
            if (user.size() != exportedFromMetadata.size()) {
                std::ostringstream os;
                os << "YOLOE: passed " << user.size() << " class name(s), but this ONNX was exported with "
                   << exportedFromMetadata.size() << ".\n"
                   << "Exported vocabulary (from ONNX metadata): ";
                for (size_t i = 0; i < exportedFromMetadata.size(); ++i) {
                    if (i) {
                        os << ", ";
                    }
                    os << "'" << exportedFromMetadata[i] << "'";
                }
                os << "\nUse the same list and order as in Python `model.set_classes([...])` before export, " "or create a new ONNX (see scripts/export_yoloe_classes.py).";
                throw std::invalid_argument(os.str());
            }
        }

    }

    class YOLOEDetector : public det::YOLODetector {
    public:
        YOLOEDetector(
            std::string const& modelPath,
            std::vector<std::string> const& classNames,
            bool useGPU = false,
            bool agnosticNms = true)
            : det::YOLODetector(modelPath, "", useGPU, YOLOVersion::Auto)
        {
            if (classNames.empty()) {
                throw std::invalid_argument("YOLOEDetector: classNames must not be empty");
            }
            detail::validate_inline_classes_match_onnx_export(classNames, GetExportedClassNamesFromMetadata());
            m_class_names = classNames;
            m_class_colors = drawing::generate_colors(m_class_names);
            m_agnostic_nms = agnosticNms;
        }

        YOLOEDetector(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false,
            bool agnosticNms = true)
            : det::YOLODetector(modelPath, labelsPath, useGPU, YOLOVersion::Auto)
        {
            m_agnostic_nms = agnosticNms;
        }

        YOLOEDetector(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false,
            bool agnosticNms = true)
            : det::YOLODetector(modelData, modelSize, classNames, useGPU, YOLOVersion::Auto)
        {
            if (classNames.empty()) {
                throw std::invalid_argument("YOLOEDetector: classNames must not be empty");
            }
            detail::validate_inline_classes_match_onnx_export(classNames, GetExportedClassNamesFromMetadata());
            m_agnostic_nms = agnosticNms;
        }

        virtual ~YOLOEDetector() = default;

        void SetClasses(std::vector<std::string> const& classNames)
        {
            if (classNames.empty()) {
                throw std::invalid_argument("YOLOEDetector::SetClasses: classNames must not be empty");
            }
            detail::validate_inline_classes_match_onnx_export(classNames, GetExportedClassNamesFromMetadata());
            m_class_names = classNames;
            m_class_colors = drawing::generate_colors(m_class_names);
        }
    };

    class YOLOESegDetector : public seg::YOLOSegDetector {
    public:
        YOLOESegDetector(
            std::string const& modelPath,
            std::vector<std::string> const& classNames,
            bool useGPU = false,
            bool agnosticNms = true)
            : seg::YOLOSegDetector(modelPath, "", useGPU)
        {
            if (classNames.empty()) {
                throw std::invalid_argument("YOLOESegDetector: classNames must not be empty");
            }
            detail::validate_inline_classes_match_onnx_export(classNames, GetExportedClassNamesFromMetadata());
            m_class_names = classNames;
            m_class_colors = drawing::generate_colors(m_class_names);
            m_agnostic_nms = agnosticNms;
        }

        YOLOESegDetector(
            std::string const& modelPath,
            std::string const& labelsPath,
            bool useGPU = false,
            bool agnosticNms = true)
            : seg::YOLOSegDetector(modelPath, labelsPath, useGPU)
        {
            m_agnostic_nms = agnosticNms;
        }

        YOLOESegDetector(
            void const* modelData,
            size_t modelSize,
            std::vector<std::string> const& classNames,
            bool useGPU = false,
            bool agnosticNms = true)
            : seg::YOLOSegDetector(modelData, modelSize, classNames, useGPU)
        {
            if (classNames.empty()) {
                throw std::invalid_argument("YOLOESegDetector: classNames must not be empty");
            }
            detail::validate_inline_classes_match_onnx_export(classNames, GetExportedClassNamesFromMetadata());
            m_agnostic_nms = agnosticNms;
        }

        virtual ~YOLOESegDetector() = default;

        void SetClasses(std::vector<std::string> const& classNames)
        {
            if (classNames.empty()) {
                throw std::invalid_argument("YOLOESegDetector::SetClasses: classNames must not be empty");
            }
            detail::validate_inline_classes_match_onnx_export(classNames, GetExportedClassNamesFromMetadata());
            m_class_names = classNames;
            m_class_colors = drawing::generate_colors(m_class_names);
        }
    };

    std::unique_ptr<YOLOEDetector> create_yoloe_detector(
        std::string const& modelPath,
        std::vector<std::string> const& classNames,
        bool useGPU = false,
        bool agnosticNms = true)
    {
        return std::make_unique<YOLOEDetector>(modelPath, classNames, useGPU, agnosticNms);
    }

    std::unique_ptr<YOLOEDetector> create_yoloe_detector(
        std::string const& modelPath,
        std::string const& labelsPath,
        bool useGPU = false,
        bool agnosticNms = true)
    {
        return std::make_unique<YOLOEDetector>(modelPath, labelsPath, useGPU, agnosticNms);
    }

    std::unique_ptr<YOLOESegDetector> create_yoloe_seg_detector(
        std::string const& modelPath,
        std::vector<std::string> const& classNames,
        bool useGPU = false,
        bool agnosticNms = true)
    {
        return std::make_unique<YOLOESegDetector>(modelPath, classNames, useGPU, agnosticNms);
    }

    std::unique_ptr<YOLOESegDetector> create_yoloe_seg_detector(
        std::string const& modelPath,
        std::string const& labelsPath,
        bool useGPU = false,
        bool agnosticNms = true)
    {
        return std::make_unique<YOLOESegDetector>(modelPath, labelsPath, useGPU, agnosticNms);
    }

    std::unique_ptr<YOLOEDetector> create_yoloe_detector_from_memory(
        void const* modelData,
        size_t modelSize,
        std::vector<std::string> const& classNames,
        bool useGPU = false,
        bool agnosticNms = true)
    {
        return std::make_unique<YOLOEDetector>(modelData, modelSize, classNames, useGPU, agnosticNms);
    }

    std::unique_ptr<YOLOESegDetector> create_yoloe_seg_detector_from_memory(
        void const* modelData,
        size_t modelSize,
        std::vector<std::string> const& classNames,
        bool useGPU = false,
        bool agnosticNms = true)
    {
        return std::make_unique<YOLOESegDetector>(modelData, modelSize, classNames, useGPU, agnosticNms);
    }

}
