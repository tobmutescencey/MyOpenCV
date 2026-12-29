#include <iostream>
#include <mycv/mycv.hpp>

int main(int argc, char **argv) try {
    if (argc != 4) {
        std::cerr << "用法：sample_stitch 基准图 待配准图 输出图\n";
        return 1;
    }
    auto base = mycv::imread(argv[1]);
    auto other = mycv::imread(argv[2]);
    auto panorama = mycv::stitch(base, other);
    if (panorama.empty()) {
        std::cerr << "拼接失败，请检查重叠区域、纹理和透视变化\n";
        return 1;
    }
    mycv::imwrite(argv[3], panorama);
    std::cout << panorama.cols << " x " << panorama.rows << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
