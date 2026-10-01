import cv2
import numpy as np


# ============================================================
# 1. 설정
# ============================================================

IMAGE_PATH = "ledwall.png"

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
# 2. Camera Intrinsic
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

# 렌즈 왜곡 보정이 이미 적용되어 있다고 가정
dist_coeffs = np.zeros((5, 1), dtype=np.float64)


# ============================================================
# 3. 이미지 로드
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
# 4. Checkerboard 검출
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

cols, rows = CHECKERBOARD_SIZE

grid = image_points.reshape(
    rows,
    cols,
    2
)

# corner 순서 정규화
p_first = grid[0, 0]
p_last = grid[-1, -1]

if (
    p_first[0] > p_last[0]
    and
    p_first[1] > p_last[1]
):
    grid = grid[::-1, ::-1]

image_points = grid.reshape(-1, 2)


# ============================================================
# 5. LED Wall 위 Checkerboard의 3D 좌표
#
# Wall 중심 = (0, 0, 0)
# X = 오른쪽
# Y = 위쪽
# Z = Wall 평면의 수직 방향
# ============================================================

object_points = []

wall_left = -WALL_WIDTH / 2.0
wall_top = WALL_HEIGHT / 2.0

for r in range(rows):
    for c in range(cols):

        x = wall_left + (c + 1) * SQUARE_SIZE
        y = wall_top - (r + 1) * SQUARE_SIZE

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
# 6. solvePnP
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

R_wall_to_camera, _ = cv2.Rodrigues(rvec)


# ============================================================
# 7. 카메라 위치를 LED Wall 좌표계에서 계산
#
# X_camera = R * X_wall + t
#
# 따라서 카메라 중심:
#
# C = -R^T * t
# ============================================================

camera_position_wall = (
    -R_wall_to_camera.T @ tvec
).reshape(3)


# ============================================================
# 8. 카메라 -> LED Wall 거리 및 중심으로부터 좌우 거리
# ============================================================

# LED Wall 평면까지 수직 거리
distance_to_wall = abs(
    camera_position_wall[2]
)

# LED Wall 중심으로부터 카메라의 좌우 위치
# + : Wall 기준 오른쪽
# - : Wall 기준 왼쪽
horizontal_offset = camera_position_wall[0]


print("==============================")
print(" Camera Position relative to Wall")
print("==============================")

print(
    f"Distance to Wall = "
    f"{distance_to_wall:.4f} m"
)

print(
    f"Horizontal Offset from Wall Center = "
    f"{horizontal_offset:+.4f} m"
)

print(
    f"Horizontal Offset = "
    f"{horizontal_offset * 100:+.2f} cm"
)

# ============================================================
# LED Wall의 Roll / Tilt / Yaw 계산
# ============================================================

R_wall_to_camera, _ = cv2.Rodrigues(rvec)

# Wall의 법선 벡터
wall_normal_camera = R_wall_to_camera @ np.array([
    0.0,
    0.0,
    1.0
])

nx, ny, nz = wall_normal_camera

# 좌우 방향 회전
yaw = np.degrees(
    np.arctan2(
        nx,
        abs(nz)
    )
)

# 위아래 방향 회전
tilt = np.degrees(
    np.arctan2(
        ny,
        np.sqrt(nx**2 + nz**2)
    )
)

# Wall의 수평축 방향
wall_right_camera = R_wall_to_camera @ np.array([
    1.0,
    0.0,
    0.0
])

rx, ry, rz = wall_right_camera

# 화면상 시계/반시계 방향 회전
roll = np.degrees(
    np.arctan2(
        ry,
        rx
    )
)

print("==============================")
print(" LED Wall Orientation")
print("==============================")
print(f"Yaw  = {yaw:+.3f} deg")
print(f"Tilt = {tilt:+.3f} deg")
print(f"Roll = {roll:+.3f} deg")

print("Camera position =", camera_position_wall)
print("Rotation matrix =")
print(R_wall_to_camera)