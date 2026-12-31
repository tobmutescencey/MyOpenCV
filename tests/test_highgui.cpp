#include <mycv/mycv.hpp>
#define SDL_MAIN_HANDLED
#include <SDL.h>
#include <stdexcept>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) throw std::runtime_error(#expr);                                              \
    } while (0)

static Uint32 shownWindow() {
    SDL_Event event{};
    while (SDL_PeepEvents(&event, 1, SDL_GETEVENT, SDL_WINDOWEVENT, SDL_WINDOWEVENT) > 0) {
        if (event.type == SDL_WINDOWEVENT && event.window.event == SDL_WINDOWEVENT_SHOWN)
            return event.window.windowID;
    }
    throw std::runtime_error("missing window");
}

static void checkColor(Uint32 id, int row, int r, int g, int b) {
    auto surface = SDL_GetWindowSurface(SDL_GetWindowFromID(id));
    CHECK(surface && surface->h > row);
    auto pixels = static_cast<uint8_t *>(surface->pixels) + row * surface->pitch;
    uint8_t rgb[3]{};
    CHECK(SDL_ConvertPixels(1, 1, surface->format->format, pixels, surface->pitch,
                            SDL_PIXELFORMAT_RGB24, rgb, 3) == 0);
    CHECK(rgb[0] == r && rgb[1] == g && rgb[2] == b);
}

static void closeWindow(Uint32 id) {
    SDL_Event e{};
    e.type = SDL_WINDOWEVENT;
    e.window.event = SDL_WINDOWEVENT_CLOSE;
    e.window.windowID = id;
    CHECK(SDL_PushEvent(&e) == 1);
}

static void selection(Uint32 id) {
    using namespace mycv;
    Mat image(80, 120, U8C3, Scalar(1, 2, 3));
    auto mouse = [&](Uint32 type, int x, int y) {
        SDL_Event e{};
        e.type = type;
        if (type == SDL_MOUSEMOTION) {
            e.motion.windowID = id;
            e.motion.x = x;
            e.motion.y = y;
        } else {
            e.button.windowID = id;
            e.button.button = SDL_BUTTON_LEFT;
            e.button.x = x;
            e.button.y = y;
        }
        CHECK(SDL_PushEvent(&e) == 1);
    };
    mouse(SDL_MOUSEBUTTONDOWN, 93, 62);
    mouse(SDL_MOUSEMOTION, 18, 12);
    mouse(SDL_MOUSEBUTTONUP, 18, 12);
    auto drag = selectROI("a", image);
    CHECK(drag && drag->x == 18 && drag->y == 12 && drag->width == 76 && drag->height == 51);
    CHECK(image.ptr(12)[54] == 1);
    mouse(SDL_MOUSEBUTTONDOWN, 118, 1);
    mouse(SDL_MOUSEBUTTONUP, 118, 1);
    auto click = selectROI("a", image);
    CHECK(click && click->x == 56 && click->y == 0 && click->width == 64 && click->height == 64);
    mouse(SDL_MOUSEBUTTONDOWN, 5, 6);
    mouse(SDL_MOUSEBUTTONUP, -20, 200);
    auto clip = selectROI("a", image);
    CHECK(clip && clip->x == 0 && clip->y == 6 && clip->width == 6 && clip->height == 74);
    SDL_Event e{};
    e.type = SDL_KEYDOWN;
    e.key.windowID = id;
    e.key.keysym.sym = SDLK_ESCAPE;
    CHECK(SDL_PushEvent(&e) == 1 && !selectROI("a", image));
}

int main() {
    using namespace mycv;
    CHECK(waitKey() == -1);
    for (auto image : {Mat(), Mat(1, 1, F64C1)}) {
        try {
            imshow("invalid", image);
            return 1;
        } catch (const std::invalid_argument &) {
        }
    }
    Mat image(2, 5, U8C3, Scalar(1, 2, 3));
    auto roi = image.roi({1, 0, 3, 2});
    roi.ptr(1)[0] = 99;
    imshow("a", roi);
    auto a = shownWindow();
    checkColor(a, 1, 3, 2, 99);
    imshow("a", Mat(4, 4, U8C1, Scalar(77)));
    checkColor(a, 3, 77, 77, 77);
    selection(a);
    imshow("b", image);
    auto b = shownWindow();
    CHECK(a != b && waitKey(5) == -1);
    SDL_Event e{};
    e.type = SDL_KEYDOWN;
    e.key.keysym.sym = SDLK_q;
    CHECK(SDL_PushEvent(&e) == 1 && waitKey() == 'q');
    closeWindow(a);
    CHECK(!selectROI("a", image));
    CHECK(waitKey(5) == -1 && !SDL_GetWindowFromID(a));
    closeWindow(b);
    CHECK(waitKey() == 27);
    destroyAllWindows();
    imshow("again", image);
    destroyAllWindows();
    destroyAllWindows();
    CHECK(waitKey() == -1);
}
