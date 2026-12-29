#include "video_internal.hpp"
#include <mycv/io/video.hpp>

#ifdef MYCV_HAVE_FFMPEG
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avutil.h>
#include <libswscale/swscale.h>
}
#endif

namespace mycv {
#ifdef MYCV_HAVE_FFMPEG
namespace {
// 每个实例独占编解码器及缓冲区，打开中途失败也由析构函数回收。
struct Codec {
    AVCodecContext *ctx = nullptr;
    AVPacket *packet = av_packet_alloc();
    AVFrame *frame = av_frame_alloc();
    AVFrame *converted = av_frame_alloc();
    SwsContext *sws = nullptr;

    Codec() = default;
    Codec(const Codec &) = delete;
    Codec &operator=(const Codec &) = delete;
    ~Codec() {
        sws_freeContext(sws);
        av_frame_free(&converted);
        av_frame_free(&frame);
        av_packet_free(&packet);
        avcodec_free_context(&ctx);
    }

    bool allocate(const AVCodec *codec) {
        if (!codec || !packet || !frame || !converted) return false;
        ctx = avcodec_alloc_context3(codec);
        return ctx != nullptr;
    }

    static bool buffer(AVFrame *f, AVPixelFormat format, int w, int h) {
        if (f->format == format && f->width == w && f->height == h && f->buf[0])
            return av_frame_make_writable(f) >= 0;
        av_frame_unref(f);
        f->format = format;
        f->width = w;
        f->height = h;
        return av_frame_get_buffer(f, 32) >= 0;
    }

    // 旧式 YUVJ 与对应的 YUV 布局相同，显式传递全范围标记给 swscale。
    static AVPixelFormat layout(int format) {
        switch (format) {
        case AV_PIX_FMT_YUVJ420P:
            return AV_PIX_FMT_YUV420P;
        case AV_PIX_FMT_YUVJ422P:
            return AV_PIX_FMT_YUV422P;
        case AV_PIX_FMT_YUVJ444P:
            return AV_PIX_FMT_YUV444P;
        case AV_PIX_FMT_YUVJ440P:
            return AV_PIX_FMT_YUV440P;
        default:
            return AVPixelFormat(format);
        }
    }

    bool convert(AVFrame *from, AVFrame *to) {
        auto src = layout(from->format), dst = layout(to->format);
        sws = sws_getCachedContext(sws, from->width, from->height, src, to->width, to->height, dst,
                                   SWS_BILINEAR, nullptr, nullptr, nullptr);
        if (!sws) return false;
        int space = from->colorspace == AVCOL_SPC_BT709 ? SWS_CS_ITU709 : SWS_CS_DEFAULT;
        auto coefficients = sws_getCoefficients(space);
        bool full = from->color_range == AVCOL_RANGE_JPEG || src != from->format;
        bool fullOut = to->color_range == AVCOL_RANGE_JPEG || dst != to->format;
        if (sws_setColorspaceDetails(sws, coefficients, full, coefficients, fullOut, 0, 1 << 16,
                                     1 << 16) < 0)
            return false;
        return sws_scale(sws, from->data, from->linesize, 0, from->height, to->data,
                         to->linesize) == to->height;
    }
};

struct Decoder : Codec {
    AVFormatContext *input = nullptr;
    int stream = -1;
    bool draining = false, pending = false;
    ~Decoder() { avformat_close_input(&input); }

    bool start(const std::string &path) {
        AVDictionary *options = nullptr;
        av_dict_set(&options, "protocol_whitelist", "file", 0);
        int rc = avformat_open_input(&input, path.c_str(), nullptr, &options);
        av_dict_free(&options);
        if (rc < 0) return false;
        // 单轨 MJPEG AVI 的文件头已提供尺寸和时间基。避免对短 JPEG 包额外探测，
        // 否则某些 FFmpeg 版本会对完整帧发出 EOI missing 警告。
        bool avi = input->nb_streams == 1 && !std::strcmp(input->iformat->name, "avi");
        auto params = avi ? input->streams[0]->codecpar : nullptr;
        bool known = params && params->codec_id == AV_CODEC_ID_MJPEG && params->width > 0 &&
                     params->height > 0;
        if (!known && avformat_find_stream_info(input, nullptr) < 0) return false;
        const AVCodec *codec = nullptr;
        stream = av_find_best_stream(input, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
        if (stream < 0 || !allocate(codec)) return false;
        auto track = input->streams[stream];
        if (track->disposition & AV_DISPOSITION_ATTACHED_PIC) return false;
        if (avcodec_parameters_to_context(ctx, track->codecpar) < 0) return false;
        ctx->pkt_timebase = track->time_base;
        return avcodec_open2(ctx, codec, nullptr) >= 0 && ctx->width > 0 && ctx->height > 0;
    }

    // 先取尽解码器已有的帧，再送下一个视频包。文件末尾只送一次空包，读完延迟帧。
    int decode() {
        if (pending) {
            pending = false;
            return 0;
        }
        for (;;) {
            int rc = avcodec_receive_frame(ctx, frame);
            if (rc != AVERROR(EAGAIN) || draining) return rc;
            for (;;) {
                rc = av_read_frame(input, packet);
                if (rc == AVERROR_EOF) {
                    draining = true;
                    rc = avcodec_send_packet(ctx, nullptr);
                    break;
                }
                if (rc < 0) return rc;
                bool video = packet->stream_index == stream;
                if (video) rc = avcodec_send_packet(ctx, packet);
                av_packet_unref(packet);
                if (video) break;
            }
            if (rc < 0) return rc;
        }
    }
};

struct Reader final : detail::FileReader {
    std::string path;
    std::unique_ptr<Decoder> decoder;
    bool failed = false;

    Mat next() override {
        if (eof || failed) return {};
        auto &d = *decoder;
        int rc = d.decode();
        if (rc == AVERROR_EOF) {
            eof = true;
            count = position;
            return {};
        }
        if (rc < 0 || !Codec::buffer(d.converted, AV_PIX_FMT_BGR24, width, height) ||
            !d.convert(d.frame, d.converted)) {
            failed = true;
            return {};
        }
        Mat result(height, width, U8C3);
        for (int y = 0; y < height; ++y)
            std::memcpy(result.ptr(y), d.converted->data[0] + size_t(y) * d.converted->linesize[0],
                        size_t(width) * 3);
        ++position;
        return result;
    }

    bool seek(int64_t index) override {
        if (index < 0 || (eof && index >= count)) return false;
        // 按显示顺序定位，避免用平均帧率换算可变帧率视频的时间戳。
        // 临时解码器确认目标帧可用后再替换，失败不影响当前读取位置。
        auto candidate = std::make_unique<Decoder>();
        if (!candidate->start(path)) return false;
        for (int64_t i = 0; i < index; ++i)
            if (candidate->decode() < 0) return false;
        if (candidate->decode() < 0) return false;
        candidate->pending = true;
        decoder = std::move(candidate);
        position = index;
        failed = eof = false;
        return true;
    }
};
} // namespace

std::unique_ptr<detail::FileReader> detail::openVideoFile(const std::string &path) {
    std::error_code error;
    if (path.find('\0') != std::string::npos || !std::filesystem::is_regular_file(path, error))
        return {};
    auto result = std::make_unique<Reader>();
    result->path = std::filesystem::absolute(path, error).string();
    if (error) return {};
    auto d = std::make_unique<Decoder>();
    if (!d->start(result->path)) return {};
    auto track = d->input->streams[d->stream];
    auto rate = track->avg_frame_rate;
    if (rate.num <= 0 || rate.den <= 0) rate = av_guess_frame_rate(d->input, track, nullptr);
    if ((rate.num <= 0 || rate.den <= 0) && !std::strcmp(d->input->iformat->name, "avi"))
        rate = av_inv_q(track->time_base);
    if (rate.num > 0 && rate.den > 0) result->fps = av_q2d(rate);
    result->count = std::max<int64_t>(0, track->nb_frames);
    result->width = d->ctx->width;
    result->height = d->ctx->height;
    result->decoder = std::move(d);
    return result;
}

struct VideoWriter::Encoder : Codec {
    AVFormatContext *output = nullptr;
    AVStream *stream = nullptr;
    int64_t index = 0;
    bool failed = false;

    ~Encoder() {
        if (output) {
            if (output->pb) avio_closep(&output->pb);
            avformat_free_context(output);
        }
    }

    bool start(const std::string &path, double fps, Size size) {
        if (path.empty() || path.find('\0') != std::string::npos || !(fps > 0) ||
            !std::isfinite(fps) || size.width <= 0 || size.height <= 0)
            return false;
        std::error_code error;
        auto file = std::filesystem::absolute(path, error);
        if (error) return false;
        std::string ext = file.extension().string();
        for (char &c : ext)
            c = char(std::tolower(static_cast<unsigned char>(c)));
        AVCodecID id;
        AVPixelFormat format;
        if (ext == ".mp4") {
            if (size.width % 2 || size.height % 2) return false;
            id = AV_CODEC_ID_MPEG4;
            format = AV_PIX_FMT_YUV420P;
        } else if (ext == ".avi") {
            id = AV_CODEC_ID_MJPEG;
            format = AV_PIX_FMT_YUV444P;
        } else if (ext == ".mkv") {
            id = AV_CODEC_ID_FFV1;
            format = AV_PIX_FMT_BGR0;
        } else
            return false;

        auto codec = avcodec_find_encoder(id);
        if (!allocate(codec)) return false;
        auto name = file.string();
        if (avformat_alloc_output_context2(&output, nullptr, nullptr, name.c_str()) < 0)
            return false;
        stream = avformat_new_stream(output, nullptr);
        if (!stream) return false;
        ctx->width = size.width;
        ctx->height = size.height;
        ctx->pix_fmt = format;
        ctx->framerate = av_d2q(fps, 60000);
        if (ctx->framerate.num <= 0 || ctx->framerate.den <= 0) return false;
        ctx->time_base = av_inv_q(ctx->framerate);
        ctx->gop_size = 12;
        if (id == AV_CODEC_ID_MPEG4) {
            ctx->max_b_frames = 2;
            ctx->bit_rate = int64_t(
                std::clamp(size.width * double(size.height) * fps * .4, 400000., 50000000.));
        }
        if (id == AV_CODEC_ID_MJPEG) ctx->color_range = AVCOL_RANGE_JPEG;
        if (output->oformat->flags & AVFMT_GLOBALHEADER) ctx->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        if (avcodec_open2(ctx, codec, nullptr) < 0 ||
            avcodec_parameters_from_context(stream->codecpar, ctx) < 0)
            return false;
        stream->time_base = ctx->time_base;
        stream->avg_frame_rate = ctx->framerate;
        if (!buffer(converted, format, size.width, size.height)) return false;
        converted->color_range = ctx->color_range;
        if (avio_open(&output->pb, name.c_str(), AVIO_FLAG_WRITE) < 0) return false;
        return avformat_write_header(output, nullptr) >= 0;
    }

    bool encode(AVFrame *input) {
        if (avcodec_send_frame(ctx, input) < 0) return false;
        for (;;) {
            int rc = avcodec_receive_packet(ctx, packet);
            if (rc == AVERROR(EAGAIN)) return input != nullptr;
            if (rc == AVERROR_EOF) return input == nullptr;
            if (rc < 0) return false;
            packet->stream_index = stream->index;
            if (packet->duration <= 0) packet->duration = 1;
            av_packet_rescale_ts(packet, ctx->time_base, stream->time_base);
            rc = av_interleaved_write_frame(output, packet);
            av_packet_unref(packet);
            if (rc < 0) return false;
        }
    }

    bool push(const Mat &src) {
        if (failed || src.empty() || (src.type != U8C1 && src.type != U8C3) ||
            src.cols != ctx->width || src.rows != ctx->height)
            return false;
        auto format = src.type == U8C1 ? AV_PIX_FMT_GRAY8 : AV_PIX_FMT_BGR24;
        if (!buffer(frame, format, src.cols, src.rows) || av_frame_make_writable(converted) < 0)
            return false;
        // 独立对齐缓冲区支持非连续 ROI，避免 SIMD 转换读到行尾之外。
        for (int y = 0; y < src.rows; ++y)
            std::memcpy(frame->data[0] + size_t(y) * frame->linesize[0], src.ptr(y),
                        size_t(src.cols) * channels(src.type));
        frame->color_range = AVCOL_RANGE_JPEG;
        if (!convert(frame, converted)) return false;
        converted->pts = index++;
        failed = !encode(converted);
        return !failed;
    }

    bool finish() {
        bool ok = !failed && encode(nullptr);
        if (av_write_trailer(output) < 0) ok = false;
        if (avio_closep(&output->pb) < 0) ok = false;
        return ok;
    }
};
#else
std::unique_ptr<detail::FileReader> detail::openVideoFile(const std::string &) { return {}; }
struct VideoWriter::Encoder {
    bool start(const std::string &, double, Size) { return false; }
    bool push(const Mat &) { return false; }
    bool finish() { return true; }
};
#endif

VideoWriter::VideoWriter() = default;
VideoWriter::VideoWriter(const std::string &path, double fps, Size size) { open(path, fps, size); }
VideoWriter::~VideoWriter() { release(); }

bool VideoWriter::open(const std::string &path, double fps, Size size) {
    if (!release()) return false;
    auto encoder = std::make_unique<Encoder>();
    if (!encoder->start(path, fps, size)) return false;
    encoder_ = std::move(encoder);
    return true;
}

bool VideoWriter::write(const Mat &frame) { return encoder_ && encoder_->push(frame); }

bool VideoWriter::release() {
    if (!encoder_) return true;
    bool ok = encoder_->finish();
    encoder_.reset();
    return ok;
}
} // namespace mycv
