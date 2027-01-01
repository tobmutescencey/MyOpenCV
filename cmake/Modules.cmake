# 各层在同一静态库内按模块编译，保留 libmycv.a 和原有链接方式。

# core
target_sources(mycv PRIVATE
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
)

# graph
target_sources(mycv PRIVATE src/graph/image_graph.cpp)

# imgproc
target_sources(mycv PRIVATE
  src/imgproc/color.cpp
  src/imgproc/row_kernels.cpp
  src/imgproc/row_pipeline.cpp
  src/imgproc/geom.cpp
  src/imgproc/warp.cpp
  src/imgproc/homography.cpp
  src/imgproc/similarity.cpp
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
  src/imgproc/components.cpp
  src/imgproc/markers.cpp
  src/imgproc/polygon.cpp
  src/imgproc/fitting.cpp
  src/imgproc/draw.cpp
)

# features2d
target_sources(mycv PRIVATE
  src/features2d/brief.cpp
  src/features2d/orb.cpp
  src/features2d/matcher.cpp
  src/features2d/planar.cpp
)

# calib3d
target_sources(mycv PRIVATE
  src/calib3d/camera.cpp
  src/calib3d/rigid.cpp
  src/calib3d/frames.cpp
  src/calib3d/hand_eye.cpp
  src/calib3d/hand_eye_ransac.cpp
  src/calib3d/epipolar.cpp
  src/calib3d/bundle.cpp
  src/calib3d/stereo.cpp
  src/calib3d/pose.cpp
  src/calib3d/pose_ransac.cpp
  src/calib3d/calibration.cpp
  src/calib3d/chessboard.cpp
)

# video
target_sources(mycv PRIVATE
  src/video/tracking.cpp
  src/video/target_tracker.cpp
  src/video/multi_tracker.cpp
  src/video/marker_tracker.cpp
  src/video/template_pyramid.cpp
  src/video/stabilizer.cpp
  src/video/odometry.cpp
  src/video/attitude.cpp
  src/video/association.cpp
)

# stitching
target_sources(mycv PRIVATE
  src/stitching/stitch.cpp
)

# perception
target_sources(mycv PRIVATE
  src/perception/target_model.cpp
  src/perception/object_tracker.cpp
  src/perception/work_plane.cpp
  src/perception/planar_motion.cpp
  src/perception/rectangle_pose.cpp
  src/perception/color_target.cpp
  src/perception/model_io.cpp
)

# robot
target_sources(mycv PRIVATE src/robot/servo.cpp)

# io
target_sources(mycv PRIVATE
  src/io/calibration.cpp
  src/io/image.cpp
  src/io/video.cpp
  src/io/video_file.cpp
)

# highgui
target_sources(mycv PRIVATE
  src/highgui/highgui.cpp
)
