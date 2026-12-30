#include "video_internal.hpp"
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <istream>
#include <limits>
#include <memory>
#include <mycv/core/check.hpp>
#include <mycv/core/types.hpp>
#include <mycv/io/image.hpp>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef MYCV_HAVE_JPEG
#include <csetjmp>
#include <jpeglib.h>
#endif

namespace mycv {
namespace {

// ---------- PGM / PPM ----------

// 每个数字字段前都需要分隔符。只在头部字段之间跳过注释。
int readInt(std::istream &in) {
    if (!std::isspace(in.get())) throw std::runtime_error("P5/P6: 头部缺少空白分隔符");
    for (;;) {
        while (std::isspace(in.peek()))
            in.get();
        if (in.peek() != '#') break;
        in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }

    if (!std::isdigit(in.peek())) throw std::runtime_error("P5/P6: 头部数字非法");
    int v = 0;
    while (std::isdigit(in.peek())) {
        const int digit = in.get() - '0';
        if (v > (std::numeric_limits<int>::max() - digit) / 10)
            throw std::runtime_error("P5/P6: 头部数字超出 int 范围");
        v = v * 10 + digit;
    }
    return v;
}

// maxval 后面恰好一个空白。CRLF 是两个，'\r' 之后补一个 '\n'
void eatSeparator(std::istream &in) {
    const int sep = in.get();
    if (!std::isspace(sep)) throw std::runtime_error("P5/P6: MAXVAL 后缺少空白分隔符");
    if (sep == '\r' && in.peek() == '\n') in.get();
}

Mat readPnm(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("imread: 打不开 " + path);

    if (in.get() != 'P') throw std::runtime_error("imread: 不是 PGM/PPM " + path);
    const int kind = in.get();
    if (kind != '5' && kind != '6') throw std::runtime_error("imread: 魔数不是 P5/P6 " + path);

    const int w = readInt(in);
    const int h = readInt(in);
    const int maxv = readInt(in);
    if (w <= 0 || h <= 0) throw std::runtime_error("imread: 尺寸非法 " + path);
    if (maxv != 255) throw std::runtime_error("imread: 只支持 MAXVAL=255 " + path);

    eatSeparator(in);

    const int chans = (kind == '6') ? 3 : 1;
    // 分配前检查字节数及剩余文件长度，避免按截断文件的声明尺寸分配。
    if (w > std::numeric_limits<std::streamsize>::max() / h / chans)
        throw std::runtime_error("imread: 像素数据过大 " + path);
    const auto want = static_cast<std::streamsize>(w) * h * chans;
    const auto start = in.tellg();
    in.seekg(0, std::ios::end);
    if (start == -1 || !in || in.tellg() - start < want)
        throw std::runtime_error("imread: 像素数据不足 " + path);
    in.seekg(start);
    if (!in) throw std::runtime_error("imread: 无法定位像素数据 " + path);

    Mat m(h, w, chans == 3 ? U8C3 : U8C1);
    in.read(reinterpret_cast<char *>(m.data), want);
    if (!in || in.gcount() != want) throw std::runtime_error("imread: 像素数据不足 " + path);

    // PPM 存 RGB，转成 BGR 和 OpenCV 一致
    if (chans == 3) {
        uint8_t *p = m.data;
        const std::size_t n = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
        for (std::size_t i = 0; i < n; ++i, p += 3)
            std::swap(p[0], p[2]);
    }
    return m;
}

void writePnm(const std::string &path, const Mat &m) {
    const int chans = channels(m.type);

    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("imwrite: 打不开 " + path);

    out << (chans == 1 ? "P5\n" : "P6\n") << m.cols << " " << m.rows << "\n255\n";

    const std::size_t rowBytes = static_cast<std::size_t>(m.cols) * static_cast<std::size_t>(chans);
    if (chans == 1 && m.isContinuous()) {
        out.write(reinterpret_cast<const char *>(m.data),
                  static_cast<std::streamsize>(static_cast<std::size_t>(m.rows) * rowBytes));
    } else {
        std::vector<uint8_t> row(rowBytes);
        for (int r = 0; r < m.rows; ++r) {
            const uint8_t *src = m.ptr(r);
            if (chans == 1) {
                out.write(reinterpret_cast<const char *>(src),
                          static_cast<std::streamsize>(rowBytes));
            } else {
                for (std::size_t i = 0; i < rowBytes; i += 3) { // BGR -> RGB
                    row[i] = src[i + 2];
                    row[i + 1] = src[i + 1];
                    row[i + 2] = src[i];
                }
                out.write(reinterpret_cast<const char *>(row.data()),
                          static_cast<std::streamsize>(rowBytes));
            }
        }
    }
    out.close();
    if (!out) throw std::runtime_error("imwrite: 写入失败 " + path);
}

// ---------- JPEG ----------

#ifdef MYCV_HAVE_JPEG

// libjpeg 的错误回调必须 longjmp，因为它没有异常接口
struct JpegErrorMgr {
    jpeg_error_mgr pub;
    std::jmp_buf jump;
};

void jpegErrorExit(j_common_ptr cinfo) {
    auto *err = reinterpret_cast<JpegErrorMgr *>(cinfo->err);
    std::longjmp(err->jump, 1);
}

// 让有析构函数的对象和 libjpeg 状态留在调用方，避免 longjmp 跨过析构。
void decodeJpeg(const std::string &path, std::FILE *fp, jpeg_decompress_struct &cinfo,
                JpegErrorMgr &jerr, std::vector<uint8_t> &row, Mat &m,
                const uint8_t *data = nullptr, size_t bytes = 0, int width = 0, int height = 0) {
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpegErrorExit;

    if (setjmp(jerr.jump)) {
        throw std::runtime_error("imread: JPEG 解码失败 " + path);
    }

    jpeg_create_decompress(&cinfo);
    if (fp) jpeg_stdio_src(&cinfo, fp);
    else jpeg_mem_src(&cinfo, const_cast<uint8_t *>(data), bytes);
    jpeg_read_header(&cinfo, TRUE);

    // 灰度 JPEG 保持单通道，彩色输出 RGB（后面转 BGR）
    if (!fp && (int(cinfo.image_width) != width || int(cinfo.image_height) != height))
        throw std::runtime_error("MJPEG: 帧尺寸不匹配");
    const bool gray = fp && cinfo.num_components == 1;
    cinfo.out_color_space = gray ? JCS_GRAYSCALE : JCS_RGB;
    jpeg_start_decompress(&cinfo);

    const int w = static_cast<int>(cinfo.output_width);
    const int h = static_cast<int>(cinfo.output_height);
    const int cn = gray ? 1 : 3;

    m.create(h, w, gray ? U8C1 : U8C3);

    row.resize(static_cast<std::size_t>(w) * cn);
    while (cinfo.output_scanline < cinfo.output_height) {
        const JDIMENSION y = cinfo.output_scanline;
        JSAMPROW rp = row.data();
        jpeg_read_scanlines(&cinfo, &rp, 1);
        uint8_t *d = m.ptr(static_cast<int>(y));
        if (gray) {
            std::memcpy(d, row.data(), static_cast<std::size_t>(w));
        } else {
            for (int x = 0; x < w; ++x) { // RGB -> BGR
                d[x * 3 + 0] = row[x * 3 + 2];
                d[x * 3 + 1] = row[x * 3 + 1];
                d[x * 3 + 2] = row[x * 3 + 0];
            }
        }
    }

    jpeg_finish_decompress(&cinfo);
}

Mat readJpeg(const std::string &path) {
    std::FILE *fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("imread: 打不开 " + path);

    std::unique_ptr<std::FILE, int (*)(std::FILE *)> file(fp, std::fclose);
    JpegErrorMgr jerr{};
    jpeg_decompress_struct cinfo{};
    std::unique_ptr<jpeg_decompress_struct, decltype(&jpeg_destroy_decompress)> guard(
        &cinfo, jpeg_destroy_decompress);
    std::vector<uint8_t> row;
    Mat m;
    decodeJpeg(path, fp, cinfo, jerr, row, m);
    return m;
}

// 让有析构函数的对象和 libjpeg 状态留在调用方，避免 longjmp 跨过析构。
void encodeJpeg(const std::string &path, std::FILE *fp, jpeg_compress_struct &cinfo,
                JpegErrorMgr &jerr, std::vector<uint8_t> &row, const Mat &m, int quality) {
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpegErrorExit;

    if (setjmp(jerr.jump)) {
        throw std::runtime_error("imwrite: JPEG 编码失败 " + path);
    }

    jpeg_create_compress(&cinfo);
    jpeg_stdio_dest(&cinfo, fp);

    const int cn = channels(m.type);
    cinfo.image_width = static_cast<JDIMENSION>(m.cols);
    cinfo.image_height = static_cast<JDIMENSION>(m.rows);
    cinfo.input_components = cn;
    cinfo.in_color_space = (cn == 1) ? JCS_GRAYSCALE : JCS_RGB;

    jpeg_set_defaults(&cinfo);
    jpeg_set_quality(&cinfo, quality, TRUE); // TRUE = 强制基线量化表，和 imwrite 一致
    jpeg_start_compress(&cinfo, TRUE);

    const std::size_t rowBytes = static_cast<std::size_t>(m.cols) * cn;
    row.resize(rowBytes);
    while (cinfo.next_scanline < cinfo.image_height) {
        const uint8_t *s = m.ptr(static_cast<int>(cinfo.next_scanline));
        if (cn == 1) {
            std::memcpy(row.data(), s, rowBytes);
        } else {
            for (int x = 0; x < m.cols; ++x) { // BGR -> RGB
                row[x * 3 + 0] = s[x * 3 + 2];
                row[x * 3 + 1] = s[x * 3 + 1];
                row[x * 3 + 2] = s[x * 3 + 0];
            }
        }
        JSAMPROW rp = row.data();
        jpeg_write_scanlines(&cinfo, &rp, 1);
    }

    jpeg_finish_compress(&cinfo);
}

void writeJpeg(const std::string &path, const Mat &m, int quality) {
    if (quality < 1) quality = 1;
    if (quality > 100) quality = 100;

    std::FILE *fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("imwrite: 打不开 " + path);

    std::unique_ptr<std::FILE, int (*)(std::FILE *)> file(fp, std::fclose);
    JpegErrorMgr jerr{};
    jpeg_compress_struct cinfo{};
    std::unique_ptr<jpeg_compress_struct, decltype(&jpeg_destroy_compress)> guard(
        &cinfo, jpeg_destroy_compress);
    std::vector<uint8_t> row;
    encodeJpeg(path, fp, cinfo, jerr, row, m, quality);
    if (std::fclose(file.release()) != 0)
        throw std::runtime_error("imwrite: JPEG 写入失败 " + path);
}

#endif // MYCV_HAVE_JPEG

// 扩展名比较
bool hasExt(const std::string &path, const char *ext) {
    const std::size_t n = std::strlen(ext);
    if (path.size() <= n) return false;
    for (std::size_t i = 0; i < n; ++i) {
        const char a =
            static_cast<char>(std::tolower(static_cast<unsigned char>(path[path.size() - n + i])));
        if (a != ext[i]) return false;
    }
    return true;
}

} // namespace

#ifdef MYCV_HAVE_JPEG
Mat detail::decodeMjpeg(const uint8_t *data, size_t bytes, int width, int height) {
    JpegErrorMgr jerr{};
    jpeg_decompress_struct cinfo{};
    std::unique_ptr<jpeg_decompress_struct, decltype(&jpeg_destroy_decompress)> guard(
        &cinfo, jpeg_destroy_decompress);
    std::vector<uint8_t> row;
    Mat m;
    decodeJpeg("MJPEG", nullptr, cinfo, jerr, row, m, data, bytes, width, height);
    if (jerr.pub.num_warnings) throw std::runtime_error("MJPEG: 损坏的帧");
    return m;
}
#endif

Mat imread(const std::string &path) {
    // 先看前两个字节定格式
    std::ifstream probe(path, std::ios::binary);
    if (!probe) throw std::runtime_error("imread: 打不开 " + path);

    unsigned char magic[2] = {0, 0};
    probe.read(reinterpret_cast<char *>(magic), 2);
    const std::streamsize got = probe.gcount();
    probe.close();

    if (got == 2 && magic[0] == 0xFF && magic[1] == 0xD8) {
#ifdef MYCV_HAVE_JPEG
        return readJpeg(path);
#else
        throw std::runtime_error("imread: 编译时没开 JPEG" + path);
#endif
    }
    return readPnm(path);
}

void imwrite(const std::string &path, const Mat &m, [[maybe_unused]] int jpegQuality) {
    MYCV_ASSERT(!m.empty());
    MYCV_ASSERT(depthOf(m.type) == DEPTH_8U); // 只写 8 位

    const int chans = channels(m.type);
    MYCV_ASSERT(chans == 1 || chans == 3);

    if (hasExt(path, ".jpg") || hasExt(path, ".jpeg")) {
#ifdef MYCV_HAVE_JPEG
        writeJpeg(path, m, jpegQuality);
        return;
#else
        throw std::runtime_error("imwrite: 编译时没开 JPEG" + path);
#endif
    }
    writePnm(path, m);
}

} // namespace mycv
