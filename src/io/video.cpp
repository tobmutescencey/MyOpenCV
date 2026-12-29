#include "video_internal.hpp"
#include <algorithm>
#include <climits>
#include <mycv/io/video.hpp>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __linux__
#include <cerrno>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace mycv {

Mat detail::decodeYuyv(const uint8_t *data, size_t bytes, int w, int h, size_t stride) {
    if (!data || w <= 0 || w % 2 || h <= 0 || stride < size_t(w) * 2 || bytes < size_t(w) * 2 ||
        size_t(h - 1) > (bytes - size_t(w) * 2) / stride)
        return {};
    Mat frame(h, w, U8C3);
    // BT.601 有限范围，每两个相邻像素共用一对色度分量。
    auto clip = [](int v) { return std::clamp((v + 128) / 256, 0, 255); };
    for (int row = 0; row < h; ++row) {
        auto src = data + row * stride;
        auto dst = frame.ptr(row);
        for (int x = 0; x < w; x += 2, src += 4) {
            int u = src[1] - 128, v = src[3] - 128;
            for (int i : {0, 2}) {
                int y = 298 * (src[i] - 16);
                *dst++ = clip(y + 516 * u);
                *dst++ = clip(y - 100 * u - 208 * v);
                *dst++ = clip(y + 409 * v);
            }
        }
    }
    return frame;
}

struct VideoCapture::Device {
    std::unique_ptr<detail::FileReader> file;
    int64_t captured = 0;
    int width = 0, height = 0;
    double fps = 0;
#ifdef __linux__
    int fd = -1;
    bool streaming = false;
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    v4l2_pix_format format{};
    struct Buffer {
        void *addr;
        size_t size;
    };
    std::vector<Buffer> buffers;

    bool control(unsigned long request, void *arg) {
        int rc;
        do {
            rc = ioctl(fd, request, arg);
        } while (rc < 0 && errno == EINTR);
        return rc == 0;
    }

    ~Device() {
        if (streaming) control(VIDIOC_STREAMOFF, &type);
        for (auto b : buffers)
            munmap(b.addr, b.size);
        if (fd >= 0) close(fd);
    }

    bool configure(int w, int h, unsigned code) {
        v4l2_format f{};
        f.type = type;
        auto &p = f.fmt.pix;
        p.width = w;
        p.height = h;
        p.pixelformat = code;
        p.field = V4L2_FIELD_ANY;
        if (!control(VIDIOC_S_FMT, &f) || p.pixelformat != code || !p.width || !p.height ||
            p.width > INT_MAX || p.height > INT_MAX)
            return false;
        if (code == V4L2_PIX_FMT_YUYV && (p.width % 2 || p.bytesperline < 2 * p.width))
            return false;
        format = p;
        width = p.width;
        height = p.height;
        return true;
    }

    bool start(int index, int w, int h, int rate) {
        fd =
            ::open(("/dev/video" + std::to_string(index)).c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
        v4l2_capability cap{};
        if (fd < 0 || !control(VIDIOC_QUERYCAP, &cap)) return false;
        auto caps = cap.capabilities & V4L2_CAP_DEVICE_CAPS ? cap.device_caps : cap.capabilities;
        if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING)) return false;

        bool configured = configure(w, h, V4L2_PIX_FMT_YUYV);
#ifdef MYCV_HAVE_JPEG
        if (!configured) configured = configure(w, h, V4L2_PIX_FMT_MJPEG);
#endif
        if (!configured) return false;
        v4l2_streamparm params{};
        params.type = type;
        auto &period = params.parm.capture.timeperframe;
        if (rate) period = {1, static_cast<unsigned>(rate)};
        if (control(rate ? VIDIOC_S_PARM : VIDIOC_G_PARM, &params)) {
            if (period.numerator) fps = double(period.denominator) / period.numerator;
        } else if (rate)
            return false;

        v4l2_requestbuffers req{};
        req.count = 4;
        req.type = type;
        req.memory = V4L2_MEMORY_MMAP;
        if (!control(VIDIOC_REQBUFS, &req) || !req.count) return false;
        buffers.reserve(req.count);
        for (unsigned i = 0; i < req.count; ++i) {
            v4l2_buffer b{};
            b.type = type;
            b.memory = req.memory;
            b.index = i;
            if (!control(VIDIOC_QUERYBUF, &b)) return false;
            void *addr =
                mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, b.m.offset);
            if (addr == MAP_FAILED) return false;
            buffers.push_back({addr, b.length});
            if (!control(VIDIOC_QBUF, &b)) return false;
        }
        streaming = control(VIDIOC_STREAMON, &type);
        return streaming;
    }

    Mat next() {
        pollfd event{fd, POLLIN, 0};
        int rc;
        do {
            rc = poll(&event, 1, 2000);
        } while (rc < 0 && errno == EINTR);
        if (rc <= 0 || !(event.revents & POLLIN)) return {};
        v4l2_buffer b{};
        b.type = type;
        b.memory = V4L2_MEMORY_MMAP;
        if (!control(VIDIOC_DQBUF, &b)) return {};
        Mat frame;
        try {
            if (b.index < buffers.size() && !(b.flags & V4L2_BUF_FLAG_ERROR) && b.bytesused &&
                b.bytesused <= buffers[b.index].size) {
                auto data = static_cast<const uint8_t *>(buffers[b.index].addr);
                if (format.pixelformat == V4L2_PIX_FMT_YUYV)
                    frame =
                        detail::decodeYuyv(data, b.bytesused, width, height, format.bytesperline);
#ifdef MYCV_HAVE_JPEG
                else
                    frame = detail::decodeMjpeg(data, b.bytesused, width, height);
#endif
            }
        } catch (const std::runtime_error &) {
            // 损坏的帧也必须归还给驱动。
        } catch (...) {
            control(VIDIOC_QBUF, &b);
            throw;
        }
        if (!control(VIDIOC_QBUF, &b)) return {};
        return frame;
    }
#endif
};

VideoCapture::VideoCapture() = default;
VideoCapture::VideoCapture(int index, int w, int h, int rate) { open(index, w, h, rate); }
VideoCapture::VideoCapture(const std::string &path) { open(path); }
VideoCapture::~VideoCapture() = default;
void VideoCapture::release() { device_.reset(); }
int VideoCapture::width() const { return device_ ? device_->width : 0; }
int VideoCapture::height() const { return device_ ? device_->height : 0; }
double VideoCapture::fps() const { return device_ ? device_->fps : 0; }

int64_t VideoCapture::frameCount() const {
    return device_ && device_->file ? device_->file->count : 0;
}

int64_t VideoCapture::position() const {
    if (!device_) return 0;
    return device_->file ? device_->file->position : device_->captured;
}

bool VideoCapture::eof() const { return device_ && device_->file && device_->file->eof; }

bool VideoCapture::seekFrame(int64_t index) {
    return device_ && device_->file && index >= 0 && device_->file->seek(index);
}

bool VideoCapture::open(const std::string &path) {
    release();
    auto file = detail::openVideoFile(path);
    if (!file) return false;
    auto dev = std::make_unique<Device>();
    dev->width = file->width;
    dev->height = file->height;
    dev->fps = file->fps;
    dev->file = std::move(file);
    device_ = std::move(dev);
    return true;
}

bool VideoCapture::open(int index, int w, int h, int rate) {
    release();
    if (index < 0 || w <= 0 || h <= 0 || rate < 0) return false;
#ifdef __linux__
    auto dev = std::make_unique<Device>();
    if (!dev->start(index, w, h, rate)) return false;
    device_ = std::move(dev);
#endif
    return isOpened();
}

bool VideoCapture::read(Mat &frame) {
    frame.release();
    if (!device_) return false;
    if (device_->file) {
        frame = device_->file->next();
#ifdef __linux__
    } else {
        frame = device_->next();
        if (!frame.empty()) ++device_->captured;
#endif
    }
    return !frame.empty();
}

} // namespace mycv
