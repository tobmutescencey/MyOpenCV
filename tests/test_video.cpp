#include "../src/io/video_internal.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <mycv/mycv.hpp>
#include <stdexcept>
#include <vector>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) throw std::runtime_error(#expr);                                              \
    } while (0)

#ifdef MYCV_MOCK_CAMERA
#include <linux/videodev2.h>
#include <unistd.h>

// 临时文件提供真实的 mmap 和 poll，仅模拟设备打开和驱动命令。
static int camera = -1, queued = 0, stopped = 0;
static bool badFrame = false;
extern "C" int __wrap_open(const char *path, int, ...) {
    if (std::strcmp(path, "/dev/video42")) return -1;
    auto *file = std::tmpfile();
    if (!file) return -1;
    camera = dup(fileno(file));
    fclose(file);
    return camera;
}

extern "C" int __wrap_ioctl(int fd, unsigned long request, void *arg) {
    CHECK(fd == camera);
    switch (request) {
    case VIDIOC_QUERYCAP:
        static_cast<v4l2_capability *>(arg)->capabilities =
            V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING;
        break;
    case VIDIOC_S_FMT: {
        auto &p = static_cast<v4l2_format *>(arg)->fmt.pix;
        CHECK(p.pixelformat == V4L2_PIX_FMT_YUYV);
        p.width = 2;
        p.height = 1;
        p.bytesperline = 4;
        break;
    }
    case VIDIOC_S_PARM:
    case VIDIOC_STREAMON:
        break;
    case VIDIOC_REQBUFS:
        static_cast<v4l2_requestbuffers *>(arg)->count = 1;
        break;
    case VIDIOC_QUERYBUF:
        static_cast<v4l2_buffer *>(arg)->length = 4;
        return ftruncate(fd, 4);
    case VIDIOC_QBUF:
        ++queued;
        break;
    case VIDIOC_DQBUF:
        static_cast<v4l2_buffer *>(arg)->bytesused = badFrame ? 3 : 4;
        break;
    case VIDIOC_STREAMOFF:
        ++stopped;
        break;
    default:
        return -1;
    }
    return 0;
}
#endif

int main() {
    using namespace mycv;
    VideoCapture cap;
    Mat frame(1, 1, U8C3);
    CHECK(!cap.open(-1) && !cap.isOpened());
    CHECK(!cap.read(frame) && frame.empty());
    const uint8_t pixels[] = {16, 128, 235, 128, 0, 0, 81, 90, 81, 240};
    auto color = detail::decodeYuyv(pixels, sizeof pixels, 2, 2, 6);
    CHECK(color.ptr(0)[0] == 0 && color.ptr(0)[3] == 255);
    CHECK(color.ptr(1)[0] == 0 && color.ptr(1)[2] == 255);
    CHECK(detail::decodeYuyv(pixels, 9, 2, 2, 6).empty());
#ifdef MYCV_MOCK_CAMERA
    CHECK(cap.open(42, 640, 480, 30) && cap.isOpened());
    CHECK(cap.width() == 2 && cap.height() == 1 && cap.fps() == 30);
    CHECK(pwrite(camera, pixels, 4, 0) == 4);
    CHECK(cap.read(frame));
    Mat first = frame;
    badFrame = true;
    CHECK(!cap.read(frame) && frame.empty() && queued == 3);
    badFrame = false;
    CHECK(pwrite(camera, pixels + 6, 4, 0) == 4);
    CHECK(cap.read(frame) && frame.ptr(0)[2] == 255 && first.ptr(0)[2] == 0);
    CHECK(cap.open(42) && stopped == 1);
    cap.release();
    cap.release();
    CHECK(!cap.isOpened() && stopped == 2);
#endif
#ifdef MYCV_HAVE_JPEG
    const std::string path = MYCV_DATA_DIR "/test_color.jpg";
    std::ifstream file(path, std::ios::binary);
    std::vector<uint8_t> bytes(std::istreambuf_iterator<char>(file), {});
    auto ref = imread(path);
    auto decoded = detail::decodeMjpeg(bytes.data(), bytes.size(), ref.cols, ref.rows);
    CHECK(decoded.type == U8C3);
    for (int y = 0; y < ref.rows; ++y)
        CHECK(!std::memcmp(ref.ptr(y), decoded.ptr(y), ref.cols * 3));
    try {
        detail::decodeMjpeg(pixels, sizeof pixels, 2, 1);
        return 1;
    } catch (const std::runtime_error &) {
    }
#endif
}
