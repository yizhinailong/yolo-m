export module yolo.core.types;

import std;

export namespace yolo {

    struct BoundingBox {
        int x{ 0 };
        int y{ 0 };
        int width{ 0 };
        int height{ 0 };

        BoundingBox() = default;

        BoundingBox(int x_, int y_, int width_, int height_)
            : x(x_), y(y_), width(width_), height(height_) {}

        [[nodiscard]] float Area() const noexcept
        {
            return static_cast<float>(width * height);
        }

        [[nodiscard]] BoundingBox Intersect(BoundingBox const& other) const noexcept
        {
            int xStart = std::max(x, other.x);
            int yStart = std::max(y, other.y);
            int xEnd = std::min(x + width, other.x + other.width);
            int yEnd = std::min(y + height, other.y + other.height);
            int iw = std::max(0, xEnd - xStart);
            int ih = std::max(0, yEnd - yStart);
            return BoundingBox(xStart, yStart, iw, ih);
        }

        [[nodiscard]] float Iou(BoundingBox const& other) const noexcept
        {
            BoundingBox inter = Intersect(other);
            float interArea = inter.Area();
            float unionArea = Area() + other.Area() - interArea;
            return (unionArea > 0.0f) ? (interArea / unionArea) : 0.0f;
        }
    };

    struct OrientedBoundingBox {
        float x{ 0.0f };
        float y{ 0.0f };
        float width{ 0.0f };
        float height{ 0.0f };
        float angle{ 0.0f };

        OrientedBoundingBox() = default;

        OrientedBoundingBox(float x_, float y_, float width_, float height_, float angle_)
            : x(x_), y(y_), width(width_), height(height_), angle(angle_) {}

        [[nodiscard]] float Area() const noexcept
        {
            return width * height;
        }
    };

    struct KeyPoint {
        float x{ 0.0f };
        float y{ 0.0f };
        float confidence{ 0.0f };

        KeyPoint() = default;

        KeyPoint(float x_, float y_, float conf_ = 0.0f)
            : x(x_), y(y_), confidence(conf_) {}
    };

    std::vector<std::pair<int, int>> const& get_pose_skeleton()
    {
        static std::vector<std::pair<int, int>> const POSE_SKELETON = {
            {  0,  1 },
            {  0,  2 },
            {  1,  3 },
            {  2,  4 },
            {  3,  5 },
            {  4,  6 },
            {  5,  7 },
            {  7,  9 },
            {  6,  8 },
            {  8, 10 },
            {  5,  6 },
            {  5, 11 },
            {  6, 12 },
            { 11, 12 },
            { 11, 13 },
            { 13, 15 },
            { 12, 14 },
            { 14, 16 }
        };
        return POSE_SKELETON;
    }

}
