module;

#include <stdint.h>

export module yolo.core.version;

import std;

export namespace yolo {

    enum class YOLOVersion {
        Auto,
        V7,
        V8,
        V10,
        V11,
        V12,
        V26,
        NAS
    };

}

export namespace yolo::version {

    std::string to_string(YOLOVersion version)
    {
        switch (version) {
            case YOLOVersion::Auto: return "Auto";
            case YOLOVersion::V7  : return "YOLOv7";
            case YOLOVersion::V8  : return "YOLOv8";
            case YOLOVersion::V10 : return "YOLOv10";
            case YOLOVersion::V11 : return "YOLOv11";
            case YOLOVersion::V12 : return "YOLOv12";
            case YOLOVersion::V26 : return "YOLOv26";
            case YOLOVersion::NAS : return "YOLO-NAS";
            default               : return "Unknown";
        }
    }

    YOLOVersion detect_from_output_shape(
        std::vector<int64_t> const& outputShape,
        size_t numOutputs = 1)
    {
        if (numOutputs == 2) {
            return YOLOVersion::NAS;
        }

        if (outputShape.size() < 3) {
            return YOLOVersion::V11;
        }

        int64_t const dim1 = outputShape[1];
        int64_t const dim2 = outputShape[2];

        if (dim2 == 6) {
            return YOLOVersion::V10;
        }

        if (dim2 == 4 && numOutputs == 1) {
            return YOLOVersion::NAS;
        }

        if (dim1 > dim2) {
            return YOLOVersion::V7;
        }

        return YOLOVersion::V11;
    }

    YOLOVersion detect_classification_version(std::vector<int64_t> const& outputShape)
    {
        return YOLOVersion::V11;
    }

    bool requires_nms(YOLOVersion version)
    {
        return version != YOLOVersion::V10 && version != YOLOVersion::V26;
    }

}
