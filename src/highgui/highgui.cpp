#include <algorithm>
#include <mycv/imgproc/draw.hpp>
#include <cstring>
#include <map>
#include <memory>
#include <mycv/highgui/highgui.hpp>
#include <stdexcept>
#ifdef MYCV_HAVE_SDL2
#include <SDL.h>
#endif

namespace mycv {
#ifdef MYCV_HAVE_SDL2
namespace {
[[noreturn]] void fail() { throw std::runtime_error(std::string("HighGUI: ") + SDL_GetError()); }

struct Window {
    std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> handle{nullptr, SDL_DestroyWindow};
    std::unique_ptr<SDL_Surface, decltype(&SDL_FreeSurface)> pixels{nullptr, SDL_FreeSurface};

    void draw() {
        auto surface = SDL_GetWindowSurface(handle.get());
        if (!surface || SDL_BlitSurface(pixels.get(), nullptr, surface, nullptr) < 0 ||
            SDL_UpdateWindowSurface(handle.get()) < 0)
            fail();
    }

    Window(const std::string &name, int w, int h) {
        pixels.reset(SDL_CreateRGBSurfaceWithFormat(0, w, h, 24, SDL_PIXELFORMAT_BGR24));
        if (!pixels) fail();
        handle.reset(SDL_CreateWindow(name.c_str(), SDL_WINDOWPOS_UNDEFINED,
                                      SDL_WINDOWPOS_UNDEFINED, w, h, 0));
        if (!handle) fail();
    }

    void update(const Mat &image) {
        if (pixels->w != image.cols || pixels->h != image.rows) {
            auto p = SDL_CreateRGBSurfaceWithFormat(0, image.cols, image.rows, 24,
                                                    SDL_PIXELFORMAT_BGR24);
            if (!p) fail();
            pixels.reset(p);
            SDL_SetWindowSize(handle.get(), image.cols, image.rows);
        }
        // 保存独立副本供窗口重绘，输入 ROI 和 SDL 表面各有自己的行步长。
        for (int y = 0; y < image.rows; ++y) {
            auto dst = static_cast<uint8_t *>(pixels->pixels) + size_t(y) * pixels->pitch;
            auto src = image.ptr(y);
            if (image.type == U8C3) {
                std::memcpy(dst, src, size_t(image.cols) * 3);
            } else {
                for (int x = 0; x < image.cols; ++x, dst += 3)
                    dst[0] = dst[1] = dst[2] = src[x];
            }
        }
        draw();
    }
};

struct Gui {
    std::map<std::string, Window> windows;
    Gui() {
        if (SDL_InitSubSystem(SDL_INIT_VIDEO) < 0) fail();
    }
    ~Gui() {
        windows.clear();
        SDL_QuitSubSystem(SDL_INIT_VIDEO);
    }
};

std::unique_ptr<Gui> gui;

void handleWindowEvent(const SDL_WindowEvent &event) {
    auto &windows = gui->windows;
    for (auto it = windows.begin(); it != windows.end(); ++it) {
        auto &window = it->second;
        if (SDL_GetWindowID(window.handle.get()) != event.windowID) continue;
        if (event.event == SDL_WINDOWEVENT_CLOSE) windows.erase(it);
        else if (event.event == SDL_WINDOWEVENT_EXPOSED) window.draw();
        break;
    }
}
} // namespace
#endif

void imshow(const std::string &name, const Mat &image) {
    if (name.empty() || image.empty() || (image.type != U8C1 && image.type != U8C3))
        throw std::invalid_argument("imshow: 需要窗口名和非空 U8C1 或 U8C3 图像");
#ifdef MYCV_HAVE_SDL2
    if (!gui) gui = std::make_unique<Gui>();
    auto it = gui->windows.try_emplace(name, name, image.cols, image.rows).first;
    it->second.update(image);
#else
    throw std::runtime_error("imshow: 编译时未启用 SDL2");
#endif
}

std::optional<Rect> selectROI(const std::string &name, const Mat &image, int clickSize) {
    if (clickSize <= 0) throw std::invalid_argument("selectROI: clickSize must be positive");
    imshow(name, image);
#ifdef MYCV_HAVE_SDL2
    auto &window = gui->windows.at(name);
    const auto id = SDL_GetWindowID(window.handle.get());
    auto clip = [&](int x, int y) {
        return Point{std::clamp(x, 0, image.cols - 1), std::clamp(y, 0, image.rows - 1)};
    };
    Point start{};
    bool dragging = false;
    Mat preview;
    auto region = [&](Point end) {
        int dx = std::abs(start.x - end.x), dy = std::abs(start.y - end.y);
        if (dx < 3 && dy < 3) {
            int w = std::min(clickSize, image.cols), h = std::min(clickSize, image.rows);
            return Rect{std::clamp(start.x - w / 2, 0, image.cols - w),
                        std::clamp(start.y - h / 2, 0, image.rows - h), w, h};
        }
        return Rect{std::min(start.x, end.x), std::min(start.y, end.y), dx + 1, dy + 1};
    };
    SDL_Event e{};
    for (;;) {
        if (!SDL_WaitEvent(&e)) fail();
        if (e.type == SDL_QUIT) {
            destroyAllWindows();
            return {};
        }
        if (e.type == SDL_WINDOWEVENT) {
            bool close = e.window.windowID == id && e.window.event == SDL_WINDOWEVENT_CLOSE;
            handleWindowEvent(e.window);
            if (close) return {};
        }
        if (e.type == SDL_KEYDOWN && e.key.windowID == id &&
            (e.key.keysym.sym == SDLK_ESCAPE || e.key.keysym.sym == SDLK_q)) {
            window.update(image);
            return {};
        }
        if (e.type == SDL_MOUSEBUTTONDOWN && e.button.windowID == id &&
            e.button.button == SDL_BUTTON_LEFT) {
            start = clip(e.button.x, e.button.y);
            dragging = true;
        }
        if (!dragging) continue;
        if (e.type == SDL_MOUSEMOTION && e.motion.windowID == id) {
            auto box = region(clip(e.motion.x, e.motion.y));
            image.copyTo(preview);
            rectangle(preview, {box.x, box.y}, {box.x + box.width - 1, box.y + box.height - 1},
                      Scalar(255, 220, 0), 2);
            window.update(preview);
        }
        if (e.type == SDL_MOUSEBUTTONUP && e.button.windowID == id &&
            e.button.button == SDL_BUTTON_LEFT) {
            window.update(image);
            return region(clip(e.button.x, e.button.y));
        }
    }
#else
    return {}; // 无 SDL2 时 imshow 已抛出异常。
#endif
}

int waitKey(int delay) {
#ifdef MYCV_HAVE_SDL2
    if (!gui || gui->windows.empty()) return -1;
    const auto start = SDL_GetTicks();
    SDL_Event e;
    for (;;) {
        if (delay > 0) {
            auto elapsed = SDL_GetTicks() - start;
            if (elapsed >= static_cast<Uint32>(delay) ||
                !SDL_WaitEventTimeout(&e, delay - static_cast<int>(elapsed)))
                return -1;
        } else if (!SDL_WaitEvent(&e)) {
            fail();
        }
        if (e.type == SDL_KEYDOWN) return e.key.keysym.sym;
        if (e.type == SDL_QUIT) {
            destroyAllWindows();
            return 27;
        }
        if (e.type != SDL_WINDOWEVENT) continue;
        handleWindowEvent(e.window);
        if (gui->windows.empty()) return 27;
    }
#else
    (void)delay;
    return -1;
#endif
}

void destroyAllWindows() {
#ifdef MYCV_HAVE_SDL2
    gui.reset();
#endif
}
} // namespace mycv
