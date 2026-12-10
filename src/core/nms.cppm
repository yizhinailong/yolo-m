module;

#include <mwrap/opencv/macros.hpp>

export module yolo.core.nms;

import std;
import mcpplibs.mwrap.opencv;
import yolo.core.types;

export namespace yolo::nms {

    void nms_boxes(
        std::vector<BoundingBox> const& boxes,
        std::vector<float> const& scores,
        float scoreThreshold,
        float nmsThreshold,
        std::vector<int>& indices)
    {
        indices.clear();

        size_t const numBoxes = boxes.size();
        if (numBoxes == 0) {
            return;
        }

        std::vector<int> sortedIndices;
        sortedIndices.reserve(numBoxes);
        for (size_t i = 0; i < numBoxes; ++i) {
            if (scores[i] >= scoreThreshold) {
                sortedIndices.push_back(static_cast<int>(i));
            }
        }

        if (sortedIndices.empty()) {
            return;
        }

        std::sort(sortedIndices.begin(), sortedIndices.end(), [&scores](int a, int b) { return scores[a] > scores[b]; });

        std::vector<float> areas(numBoxes, 0.0f);
        for (size_t i = 0; i < numBoxes; ++i) {
            areas[i] = static_cast<float>(boxes[i].width * boxes[i].height);
        }

        std::vector<bool> suppressed(numBoxes, false);

        for (size_t i = 0; i < sortedIndices.size(); ++i) {
            int currentIdx = sortedIndices[i];
            if (suppressed[currentIdx]) {
                continue;
            }

            indices.push_back(currentIdx);

            BoundingBox const& currentBox = boxes[currentIdx];
            float const x1_max = static_cast<float>(currentBox.x);
            float const y1_max = static_cast<float>(currentBox.y);
            float const x2_max = static_cast<float>(currentBox.x + currentBox.width);
            float const y2_max = static_cast<float>(currentBox.y + currentBox.height);
            float const areaCurrent = areas[currentIdx];

            for (size_t j = i + 1; j < sortedIndices.size(); ++j) {
                int compareIdx = sortedIndices[j];
                if (suppressed[compareIdx]) {
                    continue;
                }

                BoundingBox const& compareBox = boxes[compareIdx];
                float const x1 = std::max(x1_max, static_cast<float>(compareBox.x));
                float const y1 = std::max(y1_max, static_cast<float>(compareBox.y));
                float const x2 = std::min(x2_max, static_cast<float>(compareBox.x + compareBox.width));
                float const y2 = std::min(y2_max, static_cast<float>(compareBox.y + compareBox.height));

                float const interWidth = x2 - x1;
                float const interHeight = y2 - y1;

                if (interWidth <= 0 || interHeight <= 0) {
                    continue;
                }

                float const intersection = interWidth * interHeight;
                float const unionArea = areaCurrent + areas[compareIdx] - intersection;
                float const iou = (unionArea > 0.0f) ? (intersection / unionArea) : 0.0f;

                if (iou > nmsThreshold) {
                    suppressed[compareIdx] = true;
                }
            }
        }
    }

    void nms_boxes_f(
        std::vector<cv::Rect2f> const& boxes,
        std::vector<float> const& scores,
        float scoreThreshold,
        float nmsThreshold,
        std::vector<int>& indices)
    {
        indices.clear();

        size_t const numBoxes = boxes.size();
        if (numBoxes == 0) {
            return;
        }

        std::vector<int> sortedIndices;
        sortedIndices.reserve(numBoxes);
        for (size_t i = 0; i < numBoxes; ++i) {
            if (scores[i] >= scoreThreshold) {
                sortedIndices.push_back(static_cast<int>(i));
            }
        }

        if (sortedIndices.empty()) {
            return;
        }

        std::sort(sortedIndices.begin(), sortedIndices.end(), [&scores](int a, int b) { return scores[a] > scores[b]; });

        std::vector<float> areas(numBoxes, 0.0f);
        for (size_t i = 0; i < numBoxes; ++i) {
            areas[i] = boxes[i].width * boxes[i].height;
        }

        std::vector<bool> suppressed(numBoxes, false);

        for (size_t i = 0; i < sortedIndices.size(); ++i) {
            int currentIdx = sortedIndices[i];
            if (suppressed[currentIdx]) {
                continue;
            }

            indices.push_back(currentIdx);

            cv::Rect2f const& currentBox = boxes[currentIdx];
            float const x1_max = currentBox.x;
            float const y1_max = currentBox.y;
            float const x2_max = currentBox.x + currentBox.width;
            float const y2_max = currentBox.y + currentBox.height;
            float const areaCurrent = areas[currentIdx];

            for (size_t j = i + 1; j < sortedIndices.size(); ++j) {
                int compareIdx = sortedIndices[j];
                if (suppressed[compareIdx]) {
                    continue;
                }

                cv::Rect2f const& compareBox = boxes[compareIdx];
                float const x1 = std::max(x1_max, compareBox.x);
                float const y1 = std::max(y1_max, compareBox.y);
                float const x2 = std::min(x2_max, compareBox.x + compareBox.width);
                float const y2 = std::min(y2_max, compareBox.y + compareBox.height);

                float const interWidth = x2 - x1;
                float const interHeight = y2 - y1;

                if (interWidth <= 0 || interHeight <= 0) {
                    continue;
                }

                float const intersection = interWidth * interHeight;
                float const unionArea = areaCurrent + areas[compareIdx] - intersection;
                float const iou = (unionArea > 0.0f) ? (intersection / unionArea) : 0.0f;

                if (iou > nmsThreshold) {
                    suppressed[compareIdx] = true;
                }
            }
        }
    }

    void nms_boxes_f_batched(
        std::vector<cv::Rect2f> const& boxes,
        std::vector<float> const& scores,
        std::vector<int> const& classIds,
        float scoreThreshold,
        float nmsThreshold,
        std::vector<int>& indices)
    {
        std::vector<cv::Rect2f> offsetBoxes = boxes;
        float const offset = 7680.0f;

        for (size_t i = 0; i < offsetBoxes.size(); ++i) {
            offsetBoxes[i].x += classIds[i] * offset;
            offsetBoxes[i].y += classIds[i] * offset;
        }

        nms_boxes_f(offsetBoxes, scores, scoreThreshold, nmsThreshold, indices);
    }

    float compute_rotated_iou(
        OrientedBoundingBox const& box1,
        OrientedBoundingBox const& box2)
    {
        cv::RotatedRect rect1(
            cv::Point2f(box1.x, box1.y),
            cv::Size2f(box1.width, box1.height),
            box1.angle * 180.0f / static_cast<float>(CV_PI));

        cv::RotatedRect rect2(
            cv::Point2f(box2.x, box2.y),
            cv::Size2f(box2.width, box2.height),
            box2.angle * 180.0f / static_cast<float>(CV_PI));

        std::vector<cv::Point2f> intersectionPoints;
        int result = cv::rotatedRectangleIntersection(rect1, rect2, intersectionPoints);

        if (result == cv::INTERSECT_NONE) {
            return 0.0f;
        }

        float intersectionArea = 0.0f;
        if (intersectionPoints.size() > 2) {
            intersectionArea = static_cast<float>(cv::contourArea(intersectionPoints));
        }

        float area1 = box1.width * box1.height;
        float area2 = box2.width * box2.height;
        float unionArea = area1 + area2 - intersectionArea;

        if (unionArea < 1e-7f) {
            return 0.0f;
        }

        return intersectionArea / unionArea;
    }

    std::vector<int> nms_rotated(
        std::vector<OrientedBoundingBox> const& boxes,
        std::vector<float> const& scores,
        float nmsThreshold = 0.45f,
        int maxDet = 300)
    {
        if (boxes.empty()) {
            return {};
        }

        std::vector<int> indices(boxes.size());
        std::iota(indices.begin(), indices.end(), 0);

        std::sort(indices.begin(), indices.end(), [&scores](int a, int b) { return scores[a] > scores[b]; });

        std::vector<bool> suppressed(boxes.size(), false);
        std::vector<int> keep;

        for (size_t i = 0; i < indices.size(); ++i) {
            int idx = indices[i];

            if (suppressed[idx]) {
                continue;
            }

            keep.push_back(idx);

            if (static_cast<int>(keep.size()) >= maxDet) {
                break;
            }

            for (size_t j = i + 1; j < indices.size(); ++j) {
                int idx2 = indices[j];

                if (suppressed[idx2]) {
                    continue;
                }

                float iou = compute_rotated_iou(boxes[idx], boxes[idx2]);

                if (iou >= nmsThreshold) {
                    suppressed[idx2] = true;
                }
            }
        }

        return keep;
    }

    void nms_boxes_batched(
        std::vector<BoundingBox> const& boxes,
        std::vector<float> const& scores,
        std::vector<int> const& classIds,
        float scoreThreshold,
        float nmsThreshold,
        std::vector<int>& indices)
    {
        std::vector<BoundingBox> offsetBoxes = boxes;
        int const offset = 7680;

        for (size_t i = 0; i < offsetBoxes.size(); ++i) {
            offsetBoxes[i].x += classIds[i] * offset;
            offsetBoxes[i].y += classIds[i] * offset;
        }

        nms_boxes(offsetBoxes, scores, scoreThreshold, nmsThreshold, indices);
    }

    std::vector<int> nms_rotated_batched(
        std::vector<OrientedBoundingBox> const& boxes,
        std::vector<float> const& scores,
        std::vector<int> const& classIds,
        float nmsThreshold = 0.45f,
        int maxDet = 300)
    {
        if (boxes.empty()) {
            return {};
        }

        std::vector<OrientedBoundingBox> offsetBoxes = boxes;
        float const offset = 7680.0f;

        for (size_t i = 0; i < offsetBoxes.size(); ++i) {
            offsetBoxes[i].x += classIds[i] * offset;
            offsetBoxes[i].y += classIds[i] * offset;
        }

        return nms_rotated(offsetBoxes, scores, nmsThreshold, maxDet);
    }

}
