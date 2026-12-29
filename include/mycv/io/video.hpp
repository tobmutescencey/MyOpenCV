#pragma once
#include <mycv/core/mat.hpp>
#include <cstdint>
#include <string>

namespace mycv {

// Linux V4L2 摄像头，或通过可选 FFmpeg 后端打开本地视频文件。
class VideoCapture {
  public:
    VideoCapture();
    explicit VideoCapture(int index, int width = 640, int height = 480, int fps = 0);
    explicit VideoCapture(const std::string &path);
    ~VideoCapture();
    VideoCapture(const VideoCapture &) = delete;
    VideoCapture &operator=(const VideoCapture &) = delete;

    bool open(int index, int width = 640, int height = 480, int fps = 0);
    bool open(const std::string &path);
    bool isOpened() const { return device_ != nullptr; }
    // 成功返回独立的 U8C3 BGR 帧，失败清空 frame。
    bool read(Mat &frame);
    void release();
    int width() const;
    int height() const;
    double fps() const; // 未报告时为 0
    int64_t frameCount() const; // 文件元数据未提供时为 0，读到末尾后返回实际帧数
    int64_t position() const; // 下一帧的序号，从 0 开始
    bool seekFrame(int64_t index); // 仅文件支持，下一次 read 读取指定帧
    bool eof() const; // 文件正常读完后为 true，解码失败为 false

  private:
    struct Device;
    std::unique_ptr<Device> device_;
};

// 固定帧率、无音频。按扩展名选择 MP4/MPEG-4、AVI/MJPEG、MKV/FFV1。
class VideoWriter {
  public:
    VideoWriter();
    VideoWriter(const std::string &path, double fps, Size size);
    ~VideoWriter();
    VideoWriter(const VideoWriter &) = delete;
    VideoWriter &operator=(const VideoWriter &) = delete;

    bool open(const std::string &path, double fps, Size size);
    bool isOpened() const { return encoder_ != nullptr; }
    bool write(const Mat &frame); // U8C1 或 U8C3，尺寸必须与 open 一致
    bool release(); // 排空编码器、写入文件尾，返回写入是否成功

  private:
    struct Encoder;
    std::unique_ptr<Encoder> encoder_;
};
} // namespace mycv
