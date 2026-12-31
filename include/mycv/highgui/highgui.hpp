#pragma once
#include <mycv/core/mat.hpp>
#include <optional>
#include <string>

namespace mycv {
// 在主线程调用。支持 U8C1 灰度和 U8C3 BGR，同名窗口更新内容。
void imshow(const std::string &name, const Mat &image);
// 在当前图像上拖框或单击。单击取边长 clickSize 的方框，Esc、Q 或关闭窗口返回空。
std::optional<Rect> selectROI(const std::string &name, const Mat &image, int clickSize = 64);
// delay 为毫秒，非正值阻塞。超时或无窗口返回 -1，最后一个窗口关闭返回 27。
int waitKey(int delay = 0);
void destroyAllWindows();
} // namespace mycv
