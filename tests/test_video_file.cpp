#include "test_utils.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <mycv/mycv.hpp>

using namespace mycv;
namespace fs = std::filesystem;

#ifdef MYCV_HAVE_FFMPEG
static void roundTrip(const std::string &path, bool lossless) {
    const int w = lossless ? 97 : 96, h = lossless ? 65 : 64, n = 17;
    const double rate = 30000.0 / 1001;
    VideoWriter writer(path, rate, {w, h});
    CHECK(writer.isOpened());
    if (!writer.isOpened()) return;
    CHECK(!writer.write(Mat()));
    CHECK(!writer.write(Mat(h, w + 1, U8C3)));
    CHECK(!writer.write(Mat(h, w, F32C1)));
    std::vector<Mat> expected;
    for (int i = 0; i < n; ++i) {
        Mat frame = Mat(h + 2, w + 5, U8C3).roi({2, 1, w, h});
        frame.setTo(Scalar(20 + i * 10, 180 - i * 7, 90 + i * 4));
        if (lossless) frame = makeRandomBGR(h + 2, w + 5, i).roi({2, 1, w, h});
        if (i == 5) {
            frame.setTo(Scalar::all(137));
            CHECK(writer.write(Mat(h, w, U8C1, Scalar(137))));
        } else
            CHECK(writer.write(frame));
        expected.push_back(frame);
    }
    CHECK(writer.release() && writer.release());
    CHECK(!writer.isOpened() && !writer.write(expected[0]));
    VideoCapture cap(path);
    CHECK(cap.isOpened());
    if (!cap.isOpened()) return;
    CHECK(cap.width() == w && cap.height() == h);
    CHECK(std::abs(cap.fps() - rate) < .001);
    CHECK(cap.position() == 0 && !cap.eof());
    CHECK(cap.frameCount() == 0 || cap.frameCount() == n);
    Mat frame;
    std::vector<Mat> decoded;
    for (int i = 0; i < n; ++i) {
        CHECK(cap.read(frame));
        if (frame.empty()) return;
        CHECK(frame.type == U8C3 && frame.rows == h && frame.cols == w);
        CHECK(cap.position() == i + 1);
        CHECK(norm(frame, expected[i], NORM_INF) <= (lossless ? 0 : 6));
        decoded.push_back(frame);
    }
    CHECK(!cap.read(frame) && frame.empty() && cap.eof());
    CHECK(!cap.read(frame) && cap.eof() && cap.frameCount() == n);
    CHECK(!cap.seekFrame(-1) && !cap.seekFrame(n));
    for (int i : {12, 3, 16, 0}) {
        CHECK(cap.seekFrame(i) && !cap.eof() && cap.position() == i);
        CHECK(cap.read(frame) && norm(frame, decoded[i], NORM_INF) == 0);
    }
    CHECK(!cap.seekFrame(n + 5) && cap.position() == 1);
    CHECK(cap.read(frame) && norm(frame, decoded[1], NORM_INF) == 0);
    cap.release();
    CHECK(!cap.isOpened() && !cap.eof() && !cap.position() && !cap.frameCount());
    CHECK(cap.open(path) && cap.read(frame));
    CHECK(!cap.open(-1) && !cap.isOpened());
    fs::remove(path);
}
#endif

int main() {
    VideoCapture cap;
    VideoWriter writer;
    CHECK(!cap.open("missing-mycv-video.mp4") && !cap.eof() && !cap.seekFrame(0));
    CHECK(!writer.open("invalid.xyz", 25, {16, 16}));
    CHECK(!writer.open("invalid.mp4", 0, {16, 16}));
    CHECK(!writer.open("invalid.mp4", 25, {17, 16}));
    CHECK(!writer.isOpened() && writer.release());
    std::string path = "test_mycv_local_file";
#ifdef MYCV_HAVE_FFMPEG
    roundTrip(path + ".mp4", false);
    roundTrip(path + ".AVI", false);
    roundTrip(path + ".mkv", true);
    {
        VideoWriter scoped(path + ".mp4", 25, {64, 48});
        CHECK(scoped.write(Mat::zeros(48, 64, U8C3)));
    }
    Mat frame;
    CHECK(cap.open(path + ".mp4") && cap.read(frame));
    CHECK(!cap.read(frame) && cap.eof());
    cap.release();
    fs::remove(path + ".mp4");
    std::ofstream(path + ".bad") << "no video here";
    CHECK(!cap.open(path + ".bad"));
    fs::remove(path + ".bad");
#else
    CHECK(!writer.open(path + ".mp4", 25, {16, 16}));
    CHECK(!cap.open(path + ".mp4"));
#endif
    return testResult("test_video_file");
}
