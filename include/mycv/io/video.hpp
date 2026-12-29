#pragma once
#include <mycv/core/mat.hpp>

namespace mycv {

// Linux V4L2 单平面摄像头。宽高和帧率由驱动协商。
class VideoCapture {
public:
    VideoCapture();
    explicit VideoCapture(int index, int width = 640, int height = 480, int fps = 0);
    ~VideoCapture();
    VideoCapture(const VideoCapture &) = delete;
    VideoCapture &operator=(const VideoCapture &) = delete;

    bool open(int index, int width = 640, int height = 480, int fps = 0);
    bool isOpened() const { return device_ != nullptr; }
    // 成功返回独立的 U8C3 BGR 帧，失败清空 frame。
    bool read(Mat &frame);
    void release();
    int width() const;
    int height() const;
    double fps() const; // 驱动未报告时为 0

private:
    struct Device;
    std::unique_ptr<Device> device_;
};

} // namespace mycv
