#include "../samples/marker_score.hpp"
#include "test_utils.hpp"

int main() {
    using namespace replay;
    mycv::Size size{80, 60};
    std::istringstream labels("0 -1 -1\n1 20.5 15\n");
    CHECK(!readLabel(labels, 0, size));
    auto point = readLabel(labels, 1, size);
    CHECK(point && point->x == 20.5 && point->y == 15);
    CHECK_THROWS(readLabel(labels, 2, size));
    for (auto text : {"1 10 10", "0 -1 4", "0 80 5", "0 0 60", "0 3", "0 2 3 4", "0 nan 1"}) {
        std::istringstream bad(text);
        CHECK_THROWS(readLabel(bad, 0, size));
    }
    Score score;
    score.add({}, {}, 2);
    score.add(point, mycv::Point2f{22.5, 15}, 2);
    CHECK(!score.returns && score.hits == 1);
    score.add({}, point, 2);
    score.add({}, {}, 2);
    score.add(point, {}, 2);
    score.add(point, mycv::Point2f{25, 15}, 2);
    score.add(point, point, 2);
    CHECK(score.recovered == 1 && score.returns == 1 && score.totalDelay == 2);
    score.add({}, {}, 2);
    score.add(point, {}, 2);
    score.add({}, {}, 2);
    score.add(point, point, 2);
    CHECK(score.recovered == 2 && score.returns == 3 && score.totalDelay == 2);
    CHECK(score.hits == 3 && score.misses == 2 && score.wrong == 1);
    CHECK(score.falseAlarms == 1 && score.silent == 4);
    return testResult("test_marker_score");
}
