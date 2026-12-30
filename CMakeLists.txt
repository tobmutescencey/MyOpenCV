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

add_library(mycv STATIC
  # Core
  src/core/mat.cpp
  src/core/matrix_ops.cpp
  src/core/copy.cpp
  src/core/convert.cpp
  src/core/memory.cpp
  src/core/workspace.cpp
  src/core/arithm.cpp
  src/core/channels.cpp
  src/core/stat.cpp
  src/core/mathfuncs.cpp
  src/core/gemm.cpp
  src/core/linalg.cpp

  src/calib3d/camera.cpp
  src/calib3d/epipolar.cpp
  src/calib3d/bundle.cpp
  src/calib3d/stereo.cpp
  src/calib3d/pose.cpp
  src/calib3d/pose_ransac.cpp
  src/calib3d/calibration.cpp
  src/calib3d/chessboard.cpp

  src/features2d/brief.cpp
  src/features2d/orb.cpp
  src/features2d/matcher.cpp
  src/features2d/planar.cpp
  src/video/tracking.cpp
  src/video/template_pyramid.cpp
  src/video/stabilizer.cpp
  src/video/odometry.cpp

  # Imgproc
  src/imgproc/color.cpp
  src/imgproc/row_kernels.cpp
  src/imgproc/geom.cpp
  src/imgproc/warp.cpp
  src/imgproc/homography.cpp
  src/imgproc/similarity.cpp
  src/stitching/stitch.cpp
  src/imgproc/thresh.cpp
  src/imgproc/filter.cpp
  src/imgproc/smooth.cpp
  src/imgproc/derivatives.cpp
  src/imgproc/morph.cpp
  src/imgproc/edge.cpp
  src/imgproc/corners.cpp
  src/imgproc/template_match.cpp
  src/imgproc/shape_match.cpp
  src/imgproc/contours.cpp
  src/imgproc/draw.cpp

  # IO
  src/io/image.cpp
  src/io/video.cpp
  src/io/video_file.cpp
  src/highgui/highgui.cpp
)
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

find_package(SDL2 QUIET CONFIG)
if(TARGET SDL2::SDL2)
  target_link_libraries(mycv PRIVATE SDL2::SDL2)
  target_compile_definitions(mycv PRIVATE MYCV_HAVE_SDL2=1)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(sample_preview EXCLUDE_FROM_ALL samples/preview.cpp)
    target_link_libraries(sample_preview PRIVATE mycv)
  endif()
endif()

include(CTest)
if(BUILD_TESTING)
  add_subdirectory(tests)
endif()

option(MYCV_OPENMP "Parallelize independent image rows with OpenMP" ON)
if(MYCV_OPENMP)
  find_package(OpenMP QUIET)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(mycv PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(sample_capture EXCLUDE_FROM_ALL samples/capture.cpp)
  target_link_libraries(sample_capture PRIVATE mycv)
endif()

add_executable(sample_planar EXCLUDE_FROM_ALL samples/planar.cpp)
target_link_libraries(sample_planar PRIVATE mycv)

add_executable(sample_shape EXCLUDE_FROM_ALL samples/shape.cpp)
target_link_libraries(sample_shape PRIVATE mycv)

add_executable(sample_match EXCLUDE_FROM_ALL samples/match.cpp)
target_link_libraries(sample_match PRIVATE mycv)

add_executable(sample_stitch EXCLUDE_FROM_ALL samples/stitch.cpp)
target_link_libraries(sample_stitch PRIVATE mycv)

add_executable(sample_pose EXCLUDE_FROM_ALL samples/pose.cpp)
target_link_libraries(sample_pose PRIVATE mycv)

add_executable(sample_calibrate EXCLUDE_FROM_ALL samples/calibrate.cpp)
target_link_libraries(sample_calibrate PRIVATE mycv)

add_executable(sample_pose_ransac EXCLUDE_FROM_ALL samples/pose_ransac.cpp)
target_link_libraries(sample_pose_ransac PRIVATE mycv)

if(TARGET PkgConfig::FFMPEG)
  add_executable(sample_video EXCLUDE_FROM_ALL samples/video.cpp)
  target_link_libraries(sample_video PRIVATE mycv)
endif()

option(MYCV_MEMORY_STATS "Track Mat buffers and corner selection storage" OFF)
if(MYCV_MEMORY_STATS)
  target_compile_definitions(mycv PRIVATE MYCV_MEMORY_STATS)
  target_compile_definitions(sample_match PRIVATE MYCV_MEMORY_STATS)
  target_compile_definitions(sample_shape PRIVATE MYCV_MEMORY_STATS)
  target_compile_definitions(sample_planar PRIVATE MYCV_MEMORY_STATS)
  if(BUILD_TESTING)
    add_executable(test_memory_stats tests/test_memory_stats.cpp)
    target_link_libraries(test_memory_stats PRIVATE mycv)
    add_test(NAME test_memory_stats COMMAND test_memory_stats)
  endif()
endif()
