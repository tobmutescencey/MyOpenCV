#pragma once
#include <cmath>
#include <istream>
#include <mycv/imgproc/markers.hpp>
#include <sstream>
#include <stdexcept>

namespace replay {
using Center = std::optional<mycv::Point2f>;

inline Center readLabel(std::istream &input, size_t index, mycv::Size size) {
    std::string line;
    if (!std::getline(input, line))
        throw std::runtime_error("missing label at frame " + std::to_string(index));
    std::istringstream row(line);
    size_t id;
    float x, y;
    std::string extra;
    if (!(row >> id >> x >> y) || id != index || (row >> extra))
        throw std::runtime_error("invalid label at frame " + std::to_string(index));
    if (x == -1 && y == -1) return {};
    if (!(x >= 0 && x < size.width && y >= 0 && y < size.height))
        throw std::runtime_error("label outside frame " + std::to_string(index));
    return mycv::Point2f{x, y};
}

struct Score {
    size_t hits = 0, misses = 0, wrong = 0, falseAlarms = 0, silent = 0;
    size_t returns = 0, recovered = 0, delay = 0, totalDelay = 0;
    bool seen = false, absent = false, waiting = false;

    const char *add(Center truth, Center measured, double tolerance) {
        if (!truth) {
            absent = seen;
            waiting = false;
            if (measured) {
                ++falseAlarms;
                return "false_alarm";
            }
            ++silent;
            return "silent";
        }
        if (absent) {
            ++returns;
            waiting = true;
            delay = 0;
        }
        absent = false;
        seen = true;
        if (measured && std::hypot(double(measured->x) - truth->x,
                                   double(measured->y) - truth->y) <= tolerance) {
            ++hits;
            if (waiting) {
                ++recovered;
                totalDelay += delay;
                waiting = false;
            }
            return "hit";
        }
        if (waiting) ++delay;
        if (measured) {
            ++wrong;
            return "wrong";
        }
        ++misses;
        return "miss";
    }
};
} // namespace replay
