#pragma once
#include <stdexcept>
#include <string>

// The selected bare-metal target supplies a nonallocating, nonreturning handler.
#ifdef MYCV_FAIL_STOP
namespace mycv {
[[noreturn]] void failStop() noexcept;
}
#define MYCV_THROW(error) ::mycv::failStop()
#define MYCV_ASSERT(cond) ((cond) ? (void)0 : ::mycv::failStop())
#else
#define MYCV_THROW(error) throw error
#define MYCV_ASSERT(cond)                                                                          \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            throw std::runtime_error(std::string("MyOpenCV: ") + #cond +                           \
                                     " failed at " __FILE__ ":" + std::to_string(__LINE__));       \
        }                                                                                          \
    } while (0)
#endif
