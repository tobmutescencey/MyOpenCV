#include "marker_score.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <mycv/mycv.hpp>

using namespace mycv;

static float number(const char *arg) {
    std::string text(arg);
    size_t end;
    float value = std::stof(text, &end);
    if (end != text.size() || !std::isfinite(value)) throw std::runtime_error("invalid number");
    return value;
}

int main(int argc, char **argv) try {
    if (argc < 4 || argc > 6)
        throw std::runtime_error(
            "usage: sample_marker_replay video seedX seedY [labels.txt [tolerance]]");
    VideoCapture video(argv[1]);
    Mat frame;
    if (!video.isOpened() || !video.read(frame))
        throw std::runtime_error("cannot read first frame");
    Size size{frame.cols, frame.rows};
    Point2f seed{number(argv[2]), number(argv[3])};
    if (seed.x < 0 || seed.y < 0 || seed.x >= size.width || seed.y >= size.height)
        throw std::runtime_error("seed outside frame");
    bool labeled = argc >= 5;
    std::ifstream labels;
    if (labeled) {
        labels.open(argv[4]);
        if (!labels) throw std::runtime_error("cannot open labels");
    }
    double tolerance = argc == 6 ? number(argv[5]) : 2;
    if (tolerance < 0) throw std::runtime_error("negative tolerance");
    ColorMarkerOptions options;
    options.shape = MarkerShape::Circle;
    options.range = {170, 10, 100, 255, 80, 255};
    options.lighting = {16, 20, 0};
    options.circleAnisotropyLimit = .013;
    MarkerTracker tracker(MarkerShape::Circle, seed);
    std::vector<uint8_t> storage(colorMarkerWorkspaceBytes(size, options));
    Workspace workspace(storage.data(), storage.size());
    std::vector<GeometricMarker> candidates;
    std::vector<double> times;
    replay::Score score;
    size_t outputs = 0;
    std::cout << "frame,candidates,state,x,y,score,ms\n";
    do {
        if (frame.cols != size.width || frame.rows != size.height)
            throw std::runtime_error("frame size changed");
        size_t i = times.size();
        auto truth = labeled ? replay::readLabel(labels, i, size) : replay::Center{};
        auto start = std::chrono::steady_clock::now();
        detectColorMarkers(frame, candidates, workspace, options);
        auto obs = tracker.update(candidates);
        auto elapsed = std::chrono::steady_clock::now() - start;
        times.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
        replay::Center measured;
        if (obs.marker) {
            measured = obs.marker->center;
            ++outputs;
        }
        const char *state = tracker.expired()                     ? "expired"
                            : !measured                           ? "lost"
                            : obs.state == TrackState::Reacquired ? "reacquired"
                                                                  : "tracking";
        std::cout << i << ',' << candidates.size() << ',' << state << ',';
        if (measured)
            std::cout << measured->x << ',' << measured->y;
        else
            std::cout << ',';
        std::cout << ',' << (labeled ? score.add(truth, measured, tolerance) : "unlabeled") << ','
                  << times.back() << '\n';
    } while (video.read(frame));
    if (!video.eof()) throw std::runtime_error("video decode failed");
    if (labeled && (!(labels >> std::ws).eof() || labels.bad()))
        throw std::runtime_error("extra labels or input error");
    std::sort(times.begin(), times.end());
    std::cerr << "frames=" << times.size() << " outputs=" << outputs
              << " P95_ms=" << times[times.size() - 1 - times.size() / 20]
              << " workspace_peak=" << workspace.peakBytes() << '\n';
    if (labeled) {
        std::cerr << "hits=" << score.hits << " misses=" << score.misses << " wrong=" << score.wrong
                  << " false_alarms=" << score.falseAlarms << " silent=" << score.silent
                  << " recovered=" << score.recovered << "/" << score.returns;
        if (score.recovered)
            std::cerr << " mean_delay_frames=" << double(score.totalDelay) / score.recovered;
        std::cerr << '\n';
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
