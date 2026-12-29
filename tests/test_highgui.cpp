#include <mycv/mycv.hpp>
#define SDL_MAIN_HANDLED
#include <SDL.h>
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (0)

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

int main() {
    using namespace mycv;
    CHECK(waitKey() == -1);
    for (auto image : {Mat(), Mat(1, 1, F64C1)}) {
        try {
            imshow("invalid", image);
            return 1;
        } catch (const std::invalid_argument &) {}
    }
    Mat image(2, 5, U8C3, Scalar(1, 2, 3));
    auto roi = image.roi({1, 0, 3, 2});
    roi.ptr(1)[0] = 99;
    imshow("a", roi);
    auto a = shownWindow();
    checkColor(a, 1, 3, 2, 99);
    imshow("a", Mat(4, 4, U8C1, Scalar(77)));
    checkColor(a, 3, 77, 77, 77);
    imshow("b", image);
    auto b = shownWindow();
    CHECK(a != b && waitKey(5) == -1);
    SDL_Event e{};
    e.type = SDL_KEYDOWN;
    e.key.keysym.sym = SDLK_q;
    CHECK(SDL_PushEvent(&e) == 1 && waitKey() == 'q');
    closeWindow(a);
    CHECK(waitKey(5) == -1 && !SDL_GetWindowFromID(a));
    closeWindow(b);
    CHECK(waitKey() == 27);
    destroyAllWindows();
    imshow("again", image);
    destroyAllWindows();
    destroyAllWindows();
    CHECK(waitKey() == -1);
}
