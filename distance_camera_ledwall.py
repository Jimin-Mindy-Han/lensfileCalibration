import cv2
import numpy as np
import math


# ============================================================
# 1. 설정
# ============================================================

IMAGE_PATH = "ledwall.jpg"
OUTPUT_PATH = "ledwall_pose_result.png"

IMAGE_WIDTH = 1920
IMAGE_HEIGHT = 1080

# LED Wall 실제 크기 [m]
WALL_WIDTH = 6.72
WALL_HEIGHT = 2.16

# Checkerboard square 크기 [m]
SQUARE_SIZE = 0.24

# 28 x 9 squares -> 27 x 8 internal corners
CHECKERBOARD_SIZE = (27, 8)

# Sony A7R IV
SENSOR_WIDTH_MM = 35.7

# 1920 x 1080 영상이 sensor 전체 width를 사용한다고 가정
SENSOR_HEIGHT_MM = SENSOR_WIDTH_MM * 9.0 / 16.0

FOCAL_LENGTH_MM = 24.0


# ============================================================
# 2. 현재 고정된 FreeD pose
#
# Tracking Offset Z=180 적용 이후
# Reality에서 보이는 값
# ============================================================

FREED_LOCATION = np.array([
    1.525,
    1.203,
    149.839-13.0
], dtype=np.float64)

FREED_ROTATION = np.array([
    1.438,      # X / Roll
    -3.706,     # Y / Tilt
    179.821     # Z / Pan
], dtype=np.float64)


# ============================================================
# 3. Camera Intrinsic
# ============================================================

fx = FOCAL_LENGTH_MM * IMAGE_WIDTH / SENSOR_WIDTH_MM
fy = FOCAL_LENGTH_MM * IMAGE_HEIGHT / SENSOR_HEIGHT_MM

cx = IMAGE_WIDTH / 2.0
cy = IMAGE_HEIGHT / 2.0

camera_matrix = np.array([
    [fx, 0,  cx],
    [0,  fy, cy],
    [0,   0,  1]
], dtype=np.float64)

# 카메라 내부 distortion correction 사용 중
dist_coeffs = np.zeros((5, 1), dtype=np.float64)


print("===================================")
print(" Camera Intrinsic")
print("===================================")

print(camera_matrix)

print(f"\nfx = {fx:.3f} px")
print(f"fy = {fy:.3f} px")


# ============================================================
# 4. 이미지 로드
# ============================================================

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(
        f"이미지를 찾을 수 없습니다: {IMAGE_PATH}"
    )

h, w = image.shape[:2]

if (w, h) != (IMAGE_WIDTH, IMAGE_HEIGHT):
    raise ValueError(
        f"현재 이미지: {w} x {h}\n"
        f"필요 이미지: {IMAGE_WIDTH} x {IMAGE_HEIGHT}"
    )

gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)


# ============================================================
# 5. Checkerboard 검출
# ============================================================

found, corners = cv2.findChessboardCornersSB(
    gray,
    CHECKERBOARD_SIZE,
    flags=(
        cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_EXHAUSTIVE
        | cv2.CALIB_CB_ACCURACY
    )
)

if not found:
    raise RuntimeError(
        "Checkerboard를 찾지 못했습니다."
    )

image_points = corners.reshape(-1, 2)


# ============================================================
# 6. Corner 방향 정규화
#
# 우리가 정의할 object point 순서:
#
# 왼쪽 위
#   ↓
# 오른쪽 방향으로 진행
#   ↓
# 다음 row
#
# findChessboardCornersSB가 반대로 반환할 수 있으므로
# 방향을 통일
# ============================================================

cols, rows = CHECKERBOARD_SIZE

grid = image_points.reshape(
    rows,
    cols,
    2
)

p_first = grid[0, 0]
p_last = grid[-1, -1]

if (
    p_first[0] > p_last[0]
    and
    p_first[1] > p_last[1]
):
    grid = grid[::-1, ::-1]

image_points = grid.reshape(-1, 2)


print(
    f"\nCheckerboard detection success: "
    f"{len(image_points)} corners"
)


# ============================================================
# 7. LED Wall 좌표계 생성
#
# Wall 중심 = (0, 0, 0)
#
# Wall 좌표:
#
#                 +Y
#                  ↑
#
#       ┌─────────────────────┐
#       │                     │
#       │          O ───────→ +X
#       │                     │
#       └─────────────────────┘
#
# +X = Wall 오른쪽
# +Y = Wall 위쪽
#
# +Z는 Wall 정면, 즉 카메라 쪽으로 정의
# ============================================================

object_points = []

wall_left = -WALL_WIDTH / 2.0
wall_top = WALL_HEIGHT / 2.0

for r in range(rows):

    for c in range(cols):

        x = (
            wall_left
            + (c + 1) * SQUARE_SIZE
        )

        y = (
            wall_top
            - (r + 1) * SQUARE_SIZE
        )

        object_points.append([
            x,
            y,
            0.0
        ])

object_points = np.array(
    object_points,
    dtype=np.float64
)


# ============================================================
# 8. solvePnP
#
# 결과:
#
# X_camera = R * X_wall + t
#
# 즉:
# Wall 좌표 -> OpenCV Camera 좌표
# ============================================================

success, rvec, tvec = cv2.solvePnP(
    object_points,
    image_points,
    camera_matrix,
    dist_coeffs,
    flags=cv2.SOLVEPNP_ITERATIVE
)

if not success:
    raise RuntimeError(
        "solvePnP 계산 실패"
    )

R_wall_to_camera, _ = cv2.Rodrigues(
    rvec
)

# ============================================================
# FreeD Local AddTrack Rotation Correction
# ============================================================
#
# solvePnP:
#
#   X_camera = R_wall_to_camera @ X_wall + t
#
# Wall 좌표계:
#   +X = 오른쪽
#   +Y = 위
#   +Z = Wall 정면 (카메라 쪽)
#
# OpenCV Camera 좌표계:
#   +X = 오른쪽
#   +Y = 아래
#   +Z = 카메라가 보는 방향
#
#
# 카메라가 LED Wall을 완벽하게 정면으로 바라본다면:
#
#   Camera +X(right)   = Wall +X
#   Camera +Y(down)    = Wall -Y
#   Camera +Z(forward) = Wall -Z
#
# 따라서 이상적인 Wall -> Camera 회전은:
# ============================================================

R_ideal_wall_to_camera = np.array([
    [1.0,  0.0,  0.0],
    [0.0, -1.0,  0.0],
    [0.0,  0.0, -1.0]
], dtype=np.float64)


# ============================================================
# 실제 카메라와 이상적인 정면 카메라 사이의
# LOCAL rotation error
#
# R_error:
# ideal camera frame -> actual camera frame
# ============================================================

R_error = (
    R_wall_to_camera
    @ R_ideal_wall_to_camera.T
)


# ============================================================
# 우리가 AddTrack에 넣고 싶은 것은
#
# "현재 virtual camera를 실제 camera 쪽으로 보정하는 회전"
#
# 따라서 error 자체를 local correction으로 사용
# ============================================================

rvec_error, _ = cv2.Rodrigues(R_error)

rotation_error_rad = rvec_error.reshape(3)

rotation_error_deg = np.degrees(
    rotation_error_rad
)


# ============================================================
# OpenCV camera local axis -> ZD FreeD local rotation
#
# OpenCV:
#
# rotation around Camera X
#     = Roll
#
# rotation around Camera Y
#     = vertical Tilt
#
# rotation around Camera Z
#     = optical-axis Roll
#
# 하지만 ZD local:
#
# X Rotation = Roll around forward axis
# Y Rotation = Tilt
# Z Rotation = Pan
#
# 따라서 단순히 OpenCV rvec의 index를
# X/Y/Z 그대로 쓰면 안 됨.
#
# OpenCV camera local:
#
#   CV X = right
#   CV Y = down
#   CV Z = forward
#
# ZD camera local:
#
#   ZD X = forward
#   ZD Y = right
#   ZD Z = up
#
# 즉:
#
#   CV Z rotation -> ZD X Roll
#   CV X rotation -> ZD Z Pan/Tilt 성분
#   CV Y rotation -> ZD Y 계열
#
# 아래에서는 사용자가 확인한 실제 AddTrack 방향에 맞춰
# 최종 local Roll/Tilt/Pan을 직접 계산한다.
# ============================================================


# ------------------------------------------------------------
# Roll
#
# 카메라 optical axis(forward)를 중심으로 한 회전
# = OpenCV local Z rotation
#
# ZD X+ :
# 정면에서 볼 때 반시계방향
# ------------------------------------------------------------

addtrack_roll = rotation_error_deg[2]


# ------------------------------------------------------------
# Tilt
#
# 카메라 right axis를 중심으로 회전
# = OpenCV local X rotation
#
# ZD Y+ :
# 카메라가 아래를 바라보는 방향
#
# OpenCV right-hand rotation around +X는
# forward(+Z)를 +Y(down) 방향으로 회전시키므로
# ZD Y+와 같은 방향
# ------------------------------------------------------------

addtrack_tilt = rotation_error_deg[0]


# ------------------------------------------------------------
# Pan
#
# 카메라 up/down axis를 중심으로 회전
#
# OpenCV local +Y는 DOWN 축.
#
# ZD Z+ :
# 카메라가 왼쪽을 바라보는 방향
#
# OpenCV +Y(down) right-hand rotation도
# forward를 오른쪽/왼쪽 중 어느 쪽으로 보내는지
# 부호를 맞추면 아래와 같이 사용
# ------------------------------------------------------------

addtrack_pan = rotation_error_deg[1]


print("\n===================================")
print(" Local Rotation Error")
print("===================================")

print(
    f"CV local X = "
    f"{rotation_error_deg[0]:+.4f} deg"
)

print(
    f"CV local Y = "
    f"{rotation_error_deg[1]:+.4f} deg"
)

print(
    f"CV local Z = "
    f"{rotation_error_deg[2]:+.4f} deg"
)


print("\n===================================")
print(" FreeD Local AddTrack Correction")
print("===================================")

print(
    f"X / Roll = "
    f"{addtrack_roll:+.4f} deg"
)

print(
    f"Y / Tilt = "
    f"{addtrack_tilt:+.4f} deg"
)

print(
    f"Z / Pan  = "
    f"{addtrack_pan:+.4f} deg"
)


# ============================================================
# 9. Camera 위치를 Wall 좌표계로 계산
#
# C = -R^T t
# ============================================================

camera_position_wall = (
    -R_wall_to_camera.T @ tvec
).reshape(3)

cam_wall_x = camera_position_wall[0]
cam_wall_y = camera_position_wall[1]
cam_wall_z = camera_position_wall[2]


print("\n===================================")
print(" Camera Position relative to Wall")
print("===================================")

print(
    f"Wall X (right)   = "
    f"{cam_wall_x:+.4f} m"
)

print(
    f"Wall Y (up)      = "
    f"{cam_wall_y:+.4f} m"
)

print(
    f"Wall Z (front)   = "
    f"{cam_wall_z:+.4f} m"
)


# ============================================================
# 10. 거리
# ============================================================

distance_center = np.linalg.norm(
    camera_position_wall
)

distance_plane = abs(
    cam_wall_z
)


print("\n===================================")
print(" Distance")
print("===================================")

print(
    f"Camera <-> Wall Center = "
    f"{distance_center:.4f} m"
)

print(
    f"Camera <-> Wall Plane  = "
    f"{distance_plane:.4f} m"
)


# ============================================================
# 11. 카메라가 Wall 정면에서 얼마나 틀어졌는지 계산
#
# OpenCV camera:
#
# +X = right
# +Y = down
# +Z = forward
#
# 카메라 forward vector는 camera local +Z
#
# 이를 Wall 좌표계로 변환
# ============================================================

R_camera_to_wall = (
    R_wall_to_camera.T
)

camera_forward_wall = (
    R_camera_to_wall
    @ np.array([
        0.0,
        0.0,
        1.0
    ])
)

camera_right_wall = (
    R_camera_to_wall
    @ np.array([
        1.0,
        0.0,
        0.0
    ])
)

camera_down_wall = (
    R_camera_to_wall
    @ np.array([
        0.0,
        1.0,
        0.0
    ])
)


# ============================================================
# 12. Pan / Tilt 계산
#
# Wall 기준:
#
# 카메라가 Wall을 정확하게 정면으로 보면
# forward ≈ (0, 0, -1)
#
# Pan:
# Wall 좌우 방향으로 얼마나 틀어졌는지
#
# Tilt:
# Wall 위아래 방향으로 얼마나 틀어졌는지
# ============================================================

forward_x = camera_forward_wall[0]
forward_y = camera_forward_wall[1]
forward_z = camera_forward_wall[2]


pan_from_wall = math.degrees(
    math.atan2(
        forward_x,
        -forward_z
    )
)

tilt_from_wall = math.degrees(
    math.atan2(
        forward_y,
        math.sqrt(
            forward_x ** 2
            + forward_z ** 2
        )
    )
)


# ============================================================
# 13. Roll 계산
#
# 카메라의 오른쪽 방향이
# Wall 수평선에 대해 얼마나 기울어졌는지
# ============================================================

roll_from_wall = math.degrees(
    math.atan2(
        camera_right_wall[1],
        camera_right_wall[0]
    )
)


print("\n===================================")
print(" Camera deviation from Wall")
print("===================================")

print(
    f"Roll = "
    f"{roll_from_wall:+.3f} deg"
)

print(
    f"Tilt = "
    f"{tilt_from_wall:+.3f} deg"
)

print(
    f"Pan  = "
    f"{pan_from_wall:+.3f} deg"
)


# ============================================================
# 14. 현재 FreeD 기준 pose 출력
# ============================================================

print("\n===================================")
print(" Fixed FreeD Reference Pose")
print("===================================")

print(
    f"Location X = "
    f"{FREED_LOCATION[0]:+.3f}"
)

print(
    f"Location Y = "
    f"{FREED_LOCATION[1]:+.3f}"
)

print(
    f"Location Z = "
    f"{FREED_LOCATION[2]:+.3f}"
)

print()

print(
    f"Rotation X / Roll = "
    f"{FREED_ROTATION[0]:+.3f} deg"
)

print(
    f"Rotation Y / Tilt = "
    f"{FREED_ROTATION[1]:+.3f} deg"
)

print(
    f"Rotation Z / Pan  = "
    f"{FREED_ROTATION[2]:+.3f} deg"
)


# ============================================================
# 15. Reprojection Error
# ============================================================

projected_points, _ = cv2.projectPoints(
    object_points,
    rvec,
    tvec,
    camera_matrix,
    dist_coeffs
)

projected_points = (
    projected_points
    .reshape(-1, 2)
)

errors = np.linalg.norm(
    projected_points
    - image_points,
    axis=1
)

mean_error = np.mean(errors)

rmse_error = np.sqrt(
    np.mean(errors ** 2)
)

max_error = np.max(errors)


print("\n===================================")
print(" Reprojection Error")
print("===================================")

print(
    f"Mean = "
    f"{mean_error:.3f} px"
)

print(
    f"RMSE = "
    f"{rmse_error:.3f} px"
)

print(
    f"Max  = "
    f"{max_error:.3f} px"
)


# ============================================================
# 16. 결과 이미지
# ============================================================

result = image.copy()


# 검출 corner = 빨강
for point in image_points:

    x, y = np.round(
        point
    ).astype(int)

    cv2.circle(
        result,
        (x, y),
        3,
        (0, 0, 255),
        -1
    )


# solvePnP reprojection = 초록
for point in projected_points:

    x, y = np.round(
        point
    ).astype(int)

    cv2.circle(
        result,
        (x, y),
        2,
        (0, 255, 0),
        -1
    )


# ============================================================
# 17. LED Wall 외곽 projection
# ============================================================

wall_corners = np.array([
    [
        -WALL_WIDTH / 2.0,
        +WALL_HEIGHT / 2.0,
        0.0
    ],

    [
        +WALL_WIDTH / 2.0,
        +WALL_HEIGHT / 2.0,
        0.0
    ],

    [
        +WALL_WIDTH / 2.0,
        -WALL_HEIGHT / 2.0,
        0.0
    ],

    [
        -WALL_WIDTH / 2.0,
        -WALL_HEIGHT / 2.0,
        0.0
    ]
], dtype=np.float64)


wall_projection, _ = cv2.projectPoints(
    wall_corners,
    rvec,
    tvec,
    camera_matrix,
    dist_coeffs
)

wall_projection = (
    wall_projection
    .reshape(-1, 2)
    .astype(np.int32)
)

cv2.polylines(
    result,
    [wall_projection],
    True,
    (255, 0, 0),
    3
)


# ============================================================
# 18. 결과 텍스트
# ============================================================

cv2.putText(
    result,
    (
        f"Distance: "
        f"{distance_plane:.3f} m"
    ),
    (30, 50),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    (0, 255, 255),
    2
)

cv2.putText(
    result,
    (
        f"Roll {roll_from_wall:+.3f} "
        f"Tilt {tilt_from_wall:+.3f} "
        f"Pan {pan_from_wall:+.3f}"
    ),
    (30, 90),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 255, 255),
    2
)

cv2.putText(
    result,
    (
        f"RMSE: "
        f"{rmse_error:.3f} px"
    ),
    (30, 130),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 255, 255),
    2
)


# ============================================================
# 19. 저장
# ============================================================

cv2.imwrite(
    OUTPUT_PATH,
    result
)

print(
    f"\nResult saved: "
    f"{OUTPUT_PATH}"
)