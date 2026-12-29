#pragma once
#include <mycv/core/mat.hpp>
#include <string>

namespace mycv {
// 在主线程调用。支持 U8C1 灰度和 U8C3 BGR，同名窗口更新内容。
void imshow(const std::string &name, const Mat &image);
// delay 为毫秒，非正值阻塞。超时或无窗口返回 -1，最后一个窗口关闭返回 27。
int waitKey(int delay = 0);
void destroyAllWindows();
} // namespace mycv
