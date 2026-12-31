// P4.3 实机验收工具：逐帧 CSV、轮廓诊断、跟踪路与调试预览共用同一张 BGR 输入。
// 用法见文件末尾 usage()。无窗口，不依赖 SDL/FFmpeg。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mycv/mycv.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace mycv;

namespace {

using Clock = std::chrono::steady_clock;
using Millis = std::chrono::duration<double, std::milli>;

constexpr double kPi = 3.14159265358979323846;

struct Options {
    std::string caseName = "case";
    std::string outDir = ".";
    std::string imagePath; // 非空时用静止图像回放替代摄像头
    int device = 0, width = 640, height = 480, fps = 30;
    int frames = 300, warmup = 0;
    HsvRange range{170, 10, 100, 255, 80, 255};
    HsvLighting lighting{};
    ColorMarkerOptions color;
    MarkerTrackerOptions tracker;
    int previewEvery = 0; // 0 关闭，N 每 N 帧写一次预览
    std::set<int> occludeFrames, emptyFrames;
    bool hasOccludeCenter = false;
    Point2f occludeCenter{0, 0};
    int occludeRadius = 60;
    int monitorSec = 60;
};

void usage() {
    std::cout
        << "usage: sample_validate --case NAME --out DIR [options]\n"
           "  --device N (0) --width 640 --height 480 --fps 30\n"
           "  --frames N (300) --warmup N (0)\n"
           "  --image PATH            静止图像回放（每帧同一张图，忽略摄像头参数）\n"
           "  --h-min 170 --h-max 10 --s-min 100 --s-max 255 --v-min 80 --v-max 255\n"
           "  --min-pixels 100 --max-pixels 0(=不限) --max-aspect 0(=不限) --anisotropy 0.012\n"
           "  --shape circle|square|triangle|any --min-quality 0\n"
           "  --light-block 0 --light-floor 0 --light-glare 0\n"
           "  --radius 24 --min-sep 2 --max-misses 5\n"
           "  --preview N             每 N 帧输出 src/mask/overlay 三张 PPM/PGM（0 关闭）\n"
           "  --occlude a-b,c         这些帧把目标区域涂成背景色（图像遮挡）\n"
           "  --occlude-center x,y    遮挡中心，缺省用上一帧有效中心\n"
           "  --occlude-radius R (60) 遮挡半边长\n"
           "  --inject-empty a-b,c    这些帧在关联前清空候选（关联注入）\n"
           "  --monitor N (60)        每 N 秒打印 RSS 与温度\n";
}

std::set<int> parseFrames(const std::string &text) {
    std::set<int> out;
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        auto dash = item.find('-');
        if (dash == std::string::npos) {
            out.insert(std::stoi(item));
        } else {
            int a = std::stoi(item.substr(0, dash));
            int b = std::stoi(item.substr(dash + 1));
            if (b < a) std::swap(a, b);
            for (int i = a; i <= b; ++i)
                out.insert(i);
        }
    }
    return out;
}

const char *shapeName(MarkerShape s) {
    switch (s) {
    case MarkerShape::Circle:
        return "circle";
    case MarkerShape::Square:
        return "square";
    default:
        return "triangle";
    }
}

MarkerShape parseShape(const std::string &s) {
    if (s == "circle") return MarkerShape::Circle;
    if (s == "square") return MarkerShape::Square;
    return MarkerShape::Triangle;
}

const char *decisionName(MarkerDecision d) {
    switch (d) {
    case MarkerDecision::Waiting:
        return "waiting";
    case MarkerDecision::Matched:
        return "matched";
    case MarkerDecision::NoMatch:
        return "nomatch";
    case MarkerDecision::Ambiguous:
        return "ambiguous";
    case MarkerDecision::Expired:
        return "expired";
    }
    return "?";
}

// 5x7 点阵，只够画帧号
const char *glyph(char c) {
    switch (c) {
    case '0':
        return "01110"
               "10001"
               "10011"
               "10101"
               "11001"
               "10001"
               "01110";
    case '1':
        return "00100"
               "01100"
               "00100"
               "00100"
               "00100"
               "00100"
               "01110";
    case '2':
        return "01110"
               "10001"
               "00001"
               "00010"
               "00100"
               "01000"
               "11111";
    case '3':
        return "11110"
               "00001"
               "00001"
               "01110"
               "00001"
               "00001"
               "11110";
    case '4':
        return "00010"
               "00110"
               "01010"
               "10010"
               "11111"
               "00010"
               "00010";
    case '5':
        return "11111"
               "10000"
               "11110"
               "00001"
               "00001"
               "10001"
               "01110";
    case '6':
        return "00110"
               "01000"
               "10000"
               "11110"
               "10001"
               "10001"
               "01110";
    case '7':
        return "11111"
               "00001"
               "00010"
               "00100"
               "01000"
               "01000"
               "01000";
    case '8':
        return "01110"
               "10001"
               "10001"
               "01110"
               "10001"
               "10001"
               "01110";
    case '9':
        return "01110"
               "10001"
               "10001"
               "01111"
               "00001"
               "00010"
               "01100";
    case ':':
        return "00000"
               "00100"
               "00100"
               "00000"
               "00100"
               "00100"
               "00000";
    case 'F':
        return "11111"
               "10000"
               "11110"
               "10000"
               "10000"
               "10000"
               "10000";
    default:
        return nullptr;
    }
}

void drawText(Mat &img, int x, int y, const std::string &text, const Scalar &color, int scale) {
    for (char c : text) {
        const char *g = glyph(c);
        if (!g) {
            x += 4 * scale;
            continue;
        }
        for (int r = 0; r < 7; ++r)
            for (int col = 0; col < 5; ++col)
                if (g[r * 5 + col] == '1')
                    rectangle(img, {x + col * scale, y + r * scale},
                              {x + (col + 1) * scale - 1, y + (r + 1) * scale - 1}, color, -1);
        x += 6 * scale;
    }
}

void drawCross(Mat &img, Point p, const Scalar &color, int arm) {
    line(img, {p.x - arm, p.y}, {p.x + arm, p.y}, color, 1);
    line(img, {p.x, p.y - arm}, {p.x, p.y + arm}, color, 1);
}

struct ContourInfo {
    double area = 0, perimeter = 0, circularity = 0;
    double cx = 0, cy = 0;
    Rect bounds{};
};

ContourInfo describe(const std::vector<Point> &c) {
    ContourInfo info;
    info.area = contourArea(c);
    info.perimeter = arcLength(c, true);
    info.circularity =
        info.perimeter > 0 ? 4 * kPi * info.area / (info.perimeter * info.perimeter) : 0;
    info.bounds = boundingRect(c);
    // 多边形质心（鞋带公式）；退化时退回外接框中心
    double a2 = 0, sx = 0, sy = 0;
    for (size_t i = 0; i < c.size(); ++i) {
        const Point &p = c[i], &q = c[(i + 1) % c.size()];
        double cross = double(p.x) * q.y - double(q.x) * p.y;
        a2 += cross;
        sx += (p.x + q.x) * cross;
        sy += (p.y + q.y) * cross;
    }
    if (std::abs(a2) > 1e-9 && c.size() >= 3) {
        info.cx = sx / (3 * a2);
        info.cy = sy / (3 * a2);
    } else {
        info.cx = info.bounds.x + info.bounds.width / 2.0;
        info.cy = info.bounds.y + info.bounds.height / 2.0;
    }
    return info;
}

long rssKb() {
    std::ifstream in("/proc/self/statm");
    long size = 0, resident = 0;
    if (!(in >> size >> resident)) return -1;
    return resident * 4; // 页按 4 KiB 估算，用于趋势判断
}

double temperatureC() {
    std::ifstream in("/sys/class/thermal/thermal_zone0/temp");
    long milli = 0;
    if (!(in >> milli)) return -1;
    return milli / 1000.0;
}

// 打开不覆盖旧结果：case.csv 已存在则换 case-2.csv
std::string uniqueBase(const std::string &outDir, const std::string &caseName) {
    std::filesystem::path dir(outDir);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    for (int n = 1;; ++n) {
        std::string name = n == 1 ? caseName : caseName + "-" + std::to_string(n);
        if (!std::filesystem::exists(dir / (name + ".csv"))) return (dir / name).string();
    }
}

void put(std::ostream &out, const char *label, const std::string &value) {
    out << label << '=' << value << '\n';
}

} // namespace

int main(int argc, char **argv) try {
    Options opt;
    opt.color.minPixels = 100;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--case")
            opt.caseName = next();
        else if (arg == "--out")
            opt.outDir = next();
        else if (arg == "--image")
            opt.imagePath = next();
        else if (arg == "--device")
            opt.device = std::stoi(next());
        else if (arg == "--width")
            opt.width = std::stoi(next());
        else if (arg == "--height")
            opt.height = std::stoi(next());
        else if (arg == "--fps")
            opt.fps = std::stoi(next());
        else if (arg == "--frames")
            opt.frames = std::stoi(next());
        else if (arg == "--warmup")
            opt.warmup = std::stoi(next());
        else if (arg == "--h-min")
            opt.range.hMin = std::stoi(next());
        else if (arg == "--h-max")
            opt.range.hMax = std::stoi(next());
        else if (arg == "--s-min")
            opt.range.sMin = std::stoi(next());
        else if (arg == "--s-max")
            opt.range.sMax = std::stoi(next());
        else if (arg == "--v-min")
            opt.range.vMin = std::stoi(next());
        else if (arg == "--v-max")
            opt.range.vMax = std::stoi(next());
        else if (arg == "--min-pixels")
            opt.color.minPixels = std::stoul(next());
        else if (arg == "--max-pixels") {
            size_t v = std::stoull(next());
            opt.color.maxPixels = v ? v : std::numeric_limits<size_t>::max();
        } else if (arg == "--max-aspect") {
            double v = std::stod(next());
            opt.color.maxAspect = v > 0 ? v : std::numeric_limits<double>::infinity();
        } else if (arg == "--anisotropy")
            opt.color.circleAnisotropyLimit = std::stod(next());
        else if (arg == "--min-quality")
            opt.color.minQuality = std::stod(next());
        else if (arg == "--shape") {
            std::string s = next();
            if (s != "any") opt.color.shape = parseShape(s);
        } else if (arg == "--light-block")
            opt.lighting.blockWidth = std::stoi(next());
        else if (arg == "--light-floor")
            opt.lighting.vFloor = std::stoi(next());
        else if (arg == "--light-glare")
            opt.lighting.maxGlareWidth = std::stoi(next());
        else if (arg == "--radius")
            opt.tracker.radius = std::stod(next());
        else if (arg == "--min-sep")
            opt.tracker.minSeparation = std::stod(next());
        else if (arg == "--max-misses")
            opt.tracker.maxMisses = std::stoi(next());
        else if (arg == "--preview")
            opt.previewEvery = std::stoi(next());
        else if (arg == "--occlude")
            opt.occludeFrames = parseFrames(next());
        else if (arg == "--inject-empty")
            opt.emptyFrames = parseFrames(next());
        else if (arg == "--occlude-radius")
            opt.occludeRadius = std::stoi(next());
        else if (arg == "--occlude-center") {
            std::string s = next();
            auto comma = s.find(',');
            if (comma == std::string::npos) throw std::runtime_error("bad --occlude-center");
            opt.occludeCenter = {std::stof(s.substr(0, comma)), std::stof(s.substr(comma + 1))};
            opt.hasOccludeCenter = true;
        } else if (arg == "--monitor")
            opt.monitorSec = std::stoi(next());
        else if (arg == "--help" || arg == "-h") {
            usage();
            return 0;
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }
    if (opt.frames <= 0 || opt.tracker.maxMisses < 0)
        throw std::runtime_error("bad frames/max-misses");
    opt.color.range = opt.range;
    opt.color.lighting = opt.lighting;
    if (!opt.color.shape) opt.color.shape = MarkerShape::Circle;

    const std::string base = uniqueBase(opt.outDir, opt.caseName);
    const std::string csvPath = base + ".csv";
    const std::string contourCsvPath = base + ".contours.csv";
    const std::string paramsPath = base + ".params.txt";
    const std::string previewDir = base + ".previews";

    std::ofstream csv(csvPath), contourCsv(contourCsvPath), params(paramsPath);
    if (!csv || !contourCsv || !params) throw std::runtime_error("cannot write output files");
    csv << std::fixed << std::setprecision(4);
    contourCsv << std::fixed << std::setprecision(2);
    csv << "case,frame,recv_ns,interval_ms,mask_px,contours,target_idx,target_area,"
           "target_perimeter,target_circularity,target_cx,target_cy,bbox_x,bbox_y,bbox_w,bbox_h,"
           "candidates,overflow,injected,decision,state,center_x,center_y,expired,"
           "mask_ms,diag_ms,detect_ms,track_ms,total_ms,preview_ms\n";
    contourCsv << "case,frame,idx,area,perimeter,circularity,bbox_x,bbox_y,bbox_w,bbox_h,"
                  "cx,cy,target\n";

    VideoCapture cap;
    Mat still;
    int frameWidth = 0, frameHeight = 0;
    double reportedFps = 0;
    if (!opt.imagePath.empty()) {
        still = imread(opt.imagePath);
        if (still.empty()) throw std::runtime_error("cannot read image " + opt.imagePath);
        if (still.type != U8C3) throw std::runtime_error("image must be BGR (PPM/JPEG)");
        frameWidth = still.cols;
        frameHeight = still.rows;
    } else {
        if (!cap.open(opt.device, opt.width, opt.height, opt.fps))
            throw std::runtime_error("cannot open /dev/video" + std::to_string(opt.device));
        frameWidth = cap.width();
        frameHeight = cap.height();
        reportedFps = cap.fps();
        if (!cap.isOpened()) throw std::runtime_error("capture not opened");
        for (int i = 0; i < opt.warmup; ++i) {
            Mat scratch;
            if (!cap.read(scratch)) throw std::runtime_error("warmup read failed");
        }
    }
    const Size size{frameWidth, frameHeight};
    std::cout << "case=" << opt.caseName << " resolved=" << frameWidth << "x" << frameHeight
              << " reported_fps=" << reportedFps << " source="
              << (opt.imagePath.empty() ? "/dev/video" + std::to_string(opt.device) : opt.imagePath)
              << '\n';

    MarkerDetector<ColorMarkerOptions> detector(size, opt.color, {32});
    MarkerTracker tracker(*opt.color.shape, {}, opt.tracker);
    bool seeded = false;
    int seedFrame = -1, expiredFrame = -1;
    std::optional<Point2f> lastCenter;
    std::optional<Point2f> lastTrackerCenter;
    size_t readFails = 0, overflowFrames = 0, detectedFrames = 0;
    size_t trackedFrames = 0, reacquiredFrames = 0, lostFrames = 0, waitingFrames = 0;
    size_t expiredFrames = 0, longIntervals = 0;
    std::vector<double> intervals, processTimes;
    Clock::time_point firstReceived{}, previousReceived{};
    auto wallStart = std::chrono::system_clock::now();
    std::time_t wallStartT = std::chrono::system_clock::to_time_t(wallStart);

    params << "case=" << opt.caseName << '\n'
           << "csv=" << csvPath << '\n'
           << "contours_csv=" << contourCsvPath << '\n'
           << "preview_dir=" << (opt.previewEvery ? previewDir : std::string("(disabled)")) << '\n'
           << "started=" << std::ctime(&wallStartT);
    put(params, "source",
        opt.imagePath.empty() ? "/dev/video" + std::to_string(opt.device) : opt.imagePath);
    params << "resolved=" << frameWidth << "x" << frameHeight << " reported_fps=" << reportedFps
           << " requested=" << opt.width << "x" << opt.height << '@' << opt.fps << '\n'
           << "frames=" << opt.frames << " warmup=" << opt.warmup << '\n'
           << "hsv=h" << opt.range.hMin << ".." << opt.range.hMax << " s" << opt.range.sMin << ".."
           << opt.range.sMax << " v" << opt.range.vMin << ".." << opt.range.vMax << '\n'
           << "min_pixels=" << opt.color.minPixels << " max_pixels="
           << (opt.color.maxPixels == std::numeric_limits<size_t>::max() ? 0 : opt.color.maxPixels)
           << " max_aspect=" << (std::isfinite(opt.color.maxAspect) ? opt.color.maxAspect : 0)
           << " anisotropy=" << opt.color.circleAnisotropyLimit
           << " min_quality=" << opt.color.minQuality << " shape=" << shapeName(*opt.color.shape)
           << '\n'
           << "lighting=block" << opt.lighting.blockWidth << ",floor" << opt.lighting.vFloor
           << ",glare" << opt.lighting.maxGlareWidth << '\n'
           << "tracker=radius" << opt.tracker.radius << ",min_sep" << opt.tracker.minSeparation
           << ",max_misses" << opt.tracker.maxMisses << '\n'
           << "preview_every=" << opt.previewEvery << " occlude_radius=" << opt.occludeRadius
           << " occlude_center="
           << (opt.hasOccludeCenter
                   ? std::to_string(opt.occludeCenter.x) + "," + std::to_string(opt.occludeCenter.y)
                   : std::string("last"))
           << " monitor_sec=" << opt.monitorSec << '\n'
           << "inject_empty_frames=";
    for (int f : opt.emptyFrames)
        params << f << ',';
    params << "\nocclude_frames=";
    for (int f : opt.occludeFrames)
        params << f << ',';
    params << "\nargv=";
    for (int i = 0; i < argc; ++i)
        params << argv[i] << ' ';
    params << '\n';
    params.flush();

    const std::vector<GeometricMarker> emptyCandidates;
    int failures = 0;
    for (int frameIndex = 0; frameIndex < opt.frames; ++frameIndex) {
        Mat frame = still.empty() ? Mat() : still.clone();
        if (still.empty()) {
            if (!cap.read(frame)) {
                ++readFails;
                if (++failures >= 5) {
                    csv.flush();
                    throw std::runtime_error("read failed 5x at frame " +
                                             std::to_string(frameIndex));
                }
                --frameIndex; // 读失败不计入帧号，重试
                continue;
            }
        }
        failures = 0;
        const auto received = Clock::now();
        if (frameIndex == 0) firstReceived = received;
        double intervalMs = 0;
        if (frameIndex > 0) {
            intervalMs = Millis(received - previousReceived).count();
            intervals.push_back(intervalMs);
            if (reportedFps > 0 && intervalMs > 1500 / reportedFps) ++longIntervals;
        }
        previousReceived = received;
        if (frame.cols != frameWidth || frame.rows != frameHeight)
            throw std::runtime_error("frame size changed");

        // 图像遮挡：把目标区域涂成背景色（取左上角小块的均值）
        std::string injected = "none";
        auto occludeIt = opt.occludeFrames.find(frameIndex);
        if (occludeIt != opt.occludeFrames.end()) {
            Point2f center = opt.hasOccludeCenter ? opt.occludeCenter
                             : lastCenter         ? *lastCenter
                                                  : Point2f{-1, -1};
            if (center.x >= 0) {
                int sum[3]{0, 0, 0}, count = 0;
                for (int y = 0; y < std::min(12, frame.rows); ++y)
                    for (int x = 0; x < std::min(12, frame.cols); ++x) {
                        auto px = frame.ptr(y) + 3 * x;
                        for (int c = 0; c < 3; ++c)
                            sum[c] += px[c];
                        ++count;
                    }
                Scalar bg(sum[0] / count, sum[1] / count, sum[2] / count);
                int x0 = std::max(0, int(std::lround(center.x)) - opt.occludeRadius);
                int y0 = std::max(0, int(std::lround(center.y)) - opt.occludeRadius);
                int x1 = std::min(frame.cols - 1, int(std::lround(center.x)) + opt.occludeRadius);
                int y1 = std::min(frame.rows - 1, int(std::lround(center.y)) + opt.occludeRadius);
                rectangle(frame, {x0, y0}, {x1, y1}, bg, -1);
                injected = "occlude";
            }
        }

        // 诊断路：hsvMask -> findContours -> 面积/周长/外接框/圆度
        auto t0 = Clock::now();
        Mat mask;
        hsvMask(frame, mask, opt.range, opt.lighting);
        const double maskPx = sum(mask)[0] / 255.0;
        auto t1 = Clock::now();
        auto contours = findContours(mask);
        std::vector<ContourInfo> infos;
        infos.reserve(contours.size());
        for (const auto &c : contours)
            infos.push_back(describe(c));
        // 目标轮廓：优先取跟踪中心附近质心最近的轮廓，无中心时取面积最大
        int targetIdx = -1;
        double bestScore = std::numeric_limits<double>::infinity();
        if (!infos.empty()) {
            if (lastTrackerCenter) {
                for (size_t i = 0; i < infos.size(); ++i) {
                    double d = std::hypot(infos[i].cx - lastTrackerCenter->x,
                                          infos[i].cy - lastTrackerCenter->y);
                    if (d <= 2 * opt.tracker.radius && d < bestScore) {
                        bestScore = d;
                        targetIdx = int(i);
                    }
                }
            }
            if (targetIdx < 0) {
                double maxArea = -1;
                for (size_t i = 0; i < infos.size(); ++i)
                    if (infos[i].area > maxArea) {
                        maxArea = infos[i].area;
                        targetIdx = int(i);
                    }
            }
        }
        auto t2 = Clock::now();

        // 跟踪路：与 capture.cpp --track-red 一致
        auto batch = detector.detect(frame);
        const bool overflow = batch.total > batch.markers.size();
        if (overflow) ++overflowFrames;
        if (batch.total > 0) ++detectedFrames;
        auto t3 = Clock::now();
        if (!seeded && batch.total == 1 && injected != "occlude") {
            tracker.reset(batch.markers.front().center);
            seeded = true;
            seedFrame = frameIndex;
        }
        bool injectEmpty = opt.emptyFrames.count(frameIndex) > 0;
        if (injectEmpty) injected = injected == "none" ? "empty" : injected + "+empty";
        const std::vector<GeometricMarker> &candidates =
            (injectEmpty || overflow) ? emptyCandidates : batch.markers;
        MarkerObservation obs{TrackState::Lost, {}};
        if (seeded) obs = tracker.update(candidates);
        auto t4 = Clock::now();
        double previewMs = 0;

        const bool expiredNow = tracker.expired();
        const char *state = "waiting";
        if (!seeded)
            state = "waiting";
        else if (obs.marker)
            state = obs.state == TrackState::Reacquired ? "reacquired" : "tracking";
        else if (expiredNow)
            state = "expired";
        else if (tracker.decision() == MarkerDecision::NoMatch ||
                 tracker.decision() == MarkerDecision::Ambiguous)
            state = "lost";
        else
            state = "waiting";
        if (seeded && !obs.marker && !expiredNow) ++lostFrames;
        if (seeded && obs.marker) {
            ++trackedFrames;
            if (obs.state == TrackState::Reacquired) ++reacquiredFrames;
            lastCenter = obs.marker->center;
            lastTrackerCenter = obs.marker->center;
        }
        if (!seeded) ++waitingFrames;
        if (expiredNow) {
            ++expiredFrames;
            if (expiredFrame < 0) expiredFrame = frameIndex;
        }

        const double maskMs = Millis(t1 - t0).count();
        const double diagMs = Millis(t2 - t1).count();
        const double detectMs = Millis(t3 - t2).count();
        const double trackMs = Millis(t4 - t3).count();
        const double totalMs = Millis(t4 - received).count(); // 不含预览和 CSV 写盘
        processTimes.push_back(totalMs);

        // 逐帧 CSV（无有效位置时坐标留空）
        const ContourInfo *target = targetIdx >= 0 ? &infos[targetIdx] : nullptr;
        csv << opt.caseName << ',' << frameIndex << ','
            << std::chrono::duration_cast<std::chrono::nanoseconds>(received.time_since_epoch())
                   .count()
            << ',';
        if (frameIndex > 0) csv << intervalMs;
        csv << ',' << maskPx << ',' << contours.size() << ',' << targetIdx << ',';
        if (target)
            csv << target->area << ',' << target->perimeter << ',' << target->circularity << ','
                << target->cx << ',' << target->cy << ',' << target->bounds.x << ','
                << target->bounds.y << ',' << target->bounds.width << ',' << target->bounds.height;
        else
            csv << ",,,,,,,,,";
        csv << ',' << batch.total << ',' << (overflow ? 1 : 0) << ',' << injected << ','
            << decisionName(tracker.decision()) << ',' << state << ',';
        if (obs.marker)
            csv << obs.marker->center.x << ',' << obs.marker->center.y;
        else
            csv << ',';
        csv << ',' << (expiredNow ? 1 : 0) << ',' << maskMs << ',' << diagMs << ',' << detectMs
            << ',' << trackMs << ',' << totalMs << ',';
        // 预览（可选）
        if (opt.previewEvery > 0 && frameIndex % opt.previewEvery == 0) {
            auto p0 = Clock::now();
            std::error_code ec;
            std::filesystem::create_directories(previewDir, ec);
            char name[64];
            std::snprintf(name, sizeof name, "%06d_", frameIndex);
            std::string prefix = previewDir + "/" + name;
            Mat src = frame.clone();
            Mat overlay = frame.clone();
            drawText(src, 6, 6, "F:" + std::to_string(frameIndex), Scalar(0, 255, 255), 2);
            drawText(overlay, 6, 6, "F:" + std::to_string(frameIndex), Scalar(0, 255, 255), 2);
            for (size_t i = 0; i < contours.size(); ++i) {
                const auto &c = contours[i];
                bool isTarget = int(i) == targetIdx;
                Scalar color = isTarget ? Scalar(0, 255, 0) : Scalar(255, 128, 0);
                for (size_t k = 0; k < c.size(); ++k) {
                    const Point &a = c[k], &b = c[(k + 1) % c.size()];
                    line(overlay, a, b, color, isTarget ? 2 : 1);
                }
                if (isTarget) {
                    const Rect &r = infos[i].bounds;
                    rectangle(overlay, {r.x, r.y}, {r.x + r.width - 1, r.y + r.height - 1},
                              Scalar(0, 255, 255), 1);
                    drawCross(overlay,
                              {int(std::lround(infos[i].cx)), int(std::lround(infos[i].cy))},
                              Scalar(0, 0, 255), 8);
                }
            }
            if (lastTrackerCenter) {
                Point center{int(std::lround(lastTrackerCenter->x)),
                             int(std::lround(lastTrackerCenter->y))};
                circle(overlay, center, 5, Scalar(255, 255, 0), 1);
                circle(overlay, center, int(std::lround(opt.tracker.radius)), Scalar(255, 255, 0),
                       1);
            }
            imwrite(prefix + "src.ppm", src);
            imwrite(prefix + "mask.pgm", mask);
            imwrite(prefix + "overlay.ppm", overlay);
            previewMs = Millis(Clock::now() - p0).count();
        }
        csv << previewMs << '\n';

        // 逐轮廓明细
        for (size_t i = 0; i < infos.size(); ++i) {
            const auto &info = infos[i];
            contourCsv << opt.caseName << ',' << frameIndex << ',' << i << ',' << info.area << ','
                       << info.perimeter << ',' << info.circularity << ',' << info.bounds.x << ','
                       << info.bounds.y << ',' << info.bounds.width << ',' << info.bounds.height
                       << ',' << info.cx << ',' << info.cy << ',' << (int(i) == targetIdx ? 1 : 0)
                       << '\n';
        }

        // 每秒一行状态
        static bool printed = false;
        static Clock::time_point lastPrint{};
        if (!printed || Millis(received - lastPrint).count() >= 1000) {
            double sinceStart = Millis(received - firstReceived).count() / 1000.0;
            double fps = sinceStart > 0 ? (frameIndex + 1) / sinceStart : 0;
            std::cout << "t=" << sinceStart << "s frame=" << frameIndex << " fps=" << fps
                      << " mask=" << maskPx << " contours=" << contours.size()
                      << " candidates=" << batch.total << " state=" << state << " center=";
            if (obs.marker)
                std::cout << obs.marker->center.x << ',' << obs.marker->center.y;
            else
                std::cout << '-';
            std::cout << '\n';
            lastPrint = received;
            printed = true;
        }
        if (opt.monitorSec > 0) {
            static Clock::time_point lastMon = received;
            if (Millis(received - lastMon).count() >= opt.monitorSec * 1000.0) {
                std::cout << "monitor t=" << Millis(received - firstReceived).count() / 1000.0
                          << "s frame=" << frameIndex << " rss_kb=" << rssKb()
                          << " temp_c=" << temperatureC() << " long_intervals=" << longIntervals
                          << " tracked=" << trackedFrames << '\n';
                lastMon = received;
            }
        }
    }
    csv.flush();
    contourCsv.flush();
    const double elapsed = Millis(Clock::now() - firstReceived).count();
    auto pct = [](std::vector<double> v, double p) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        size_t idx = size_t(std::ceil(p * v.size())) - 1;
        return v[std::min(idx, v.size() - 1)];
    };
    std::ostringstream summary;
    summary << "frames=" << opt.frames << " elapsed_ms=" << elapsed
            << " avg_fps=" << (elapsed > 0 ? 1000.0 * opt.frames / elapsed : 0.0) << '\n'
            << "interval_ms p50=" << pct(intervals, .5) << " p95=" << pct(intervals, .95) << " max="
            << (intervals.empty() ? 0.0 : *std::max_element(intervals.begin(), intervals.end()))
            << " long_intervals=" << longIntervals << '\n'
            << "total_ms p50=" << pct(processTimes, .5) << " p95=" << pct(processTimes, .95)
            << " max="
            << (processTimes.empty() ? 0.0
                                     : *std::max_element(processTimes.begin(), processTimes.end()))
            << '\n'
            << "detected_frames=" << detectedFrames << " overflow_frames=" << overflowFrames
            << " read_fails=" << readFails << '\n'
            << "seeded=" << (seeded ? 1 : 0) << " seed_frame=" << seedFrame
            << " tracked=" << trackedFrames << " reacquired=" << reacquiredFrames
            << " lost=" << lostFrames << " waiting=" << waitingFrames
            << " expired=" << (tracker.expired() ? 1 : 0) << " expired_frame=" << expiredFrame
            << '\n';
    if (lastCenter)
        summary << "last_center=" << lastCenter->x << ',' << lastCenter->y << '\n';
    else
        summary << "last_center=\n";
    std::cout << summary.str();
    params << "\n[summary]\n" << summary.str();
    params.flush();
    std::cout << "csv=" << csvPath << '\n'
              << "contours_csv=" << contourCsvPath << '\n'
              << "params=" << paramsPath << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr << "sample_validate: " << e.what() << '\n';
    return 1;
}
