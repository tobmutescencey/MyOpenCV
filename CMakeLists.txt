cmake_minimum_required(VERSION 3.16)
project(MyOpenCV VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 不指定 -DCMAKE_BUILD_TYPE 时按 Release 编，否则卷积慢到没法用
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)   # clangd 用

add_library(mycv STATIC)
include(cmake/Modules.cmake)
target_compile_features(mycv PUBLIC cxx_std_17)
target_include_directories(mycv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(mycv PRIVATE -Wall -Wextra)

option(MYCV_SIMD "Enable hand-written SIMD image kernels when supported" ON)
if(MYCV_SIMD)
  target_compile_definitions(mycv PRIVATE MYCV_SIMD)
endif()

# JPEG：系统有 libjpeg 就开，没有就只支持 PGM/PPM。
find_package(JPEG QUIET)
if(JPEG_FOUND)
  target_link_libraries(mycv PUBLIC JPEG::JPEG)
  target_compile_definitions(mycv PRIVATE MYCV_HAVE_JPEG=1)
else()
  message(STATUS "JPEG: 没找到 libjpeg")
endif()

option(MYCV_FFMPEG "Enable local video file I/O when FFmpeg is available" ON)
if(MYCV_FFMPEG)
  find_package(PkgConfig QUIET)
  if(PkgConfig_FOUND)
    pkg_check_modules(FFMPEG QUIET IMPORTED_TARGET libavformat>=59 libavcodec>=59 libavutil libswscale)
  endif()
  if(TARGET PkgConfig::FFMPEG)
    target_link_libraries(mycv PRIVATE PkgConfig::FFMPEG)
    target_compile_definitions(mycv PRIVATE MYCV_HAVE_FFMPEG=1)
    message(STATUS "FFmpeg: enabled video file I/O")
  else()
    message(STATUS "FFmpeg development libraries unavailable, disabling video file I/O")
  endif()
endif()

option(MYCV_GUI "Enable interactive windows and target selection with SDL2" ON)
if(MYCV_GUI)
  find_package(SDL2 QUIET CONFIG)
  if(TARGET SDL2::SDL2)
    target_link_libraries(mycv PRIVATE SDL2::SDL2)
    target_compile_definitions(mycv PRIVATE MYCV_HAVE_SDL2=1)
  endif()
endif()

option(MYCV_OPENMP "Parallelize independent image rows with OpenMP" ON)
if(MYCV_OPENMP)
  find_package(OpenMP QUIET)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(mycv PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()

option(MYCV_MEMORY_STATS "Track Mat buffers and corner selection storage" OFF)
if(MYCV_MEMORY_STATS)
  target_compile_definitions(mycv PRIVATE MYCV_MEMORY_STATS)
endif()

# 作为依赖时只注册库，示例和测试属于顶层开发构建。
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  include(cmake/Samples.cmake)
  include(CTest)
  if(BUILD_TESTING)
    add_subdirectory(tests)
  endif()
endif()
