import cv2
import numpy as np

# ============================================================
# 1. 설정값
# ============================================================

IMAGE_PATH = "ledwall.jpg"

CHECKERBOARD_SIZE = (27, 8)
SQUARE_SIZE = 24.0  # cm

LED_WIDTH = 672.0
LED_HEIGHT = 216.0

IMAGE_WIDTH = 1920
IMAGE_HEIGHT = 1080

FOCAL_LENGTH_MM = 24.0
SENSOR_WIDTH_MM = 35.7
SENSOR_HEIGHT_MM = 23.8


# ============================================================
# 2. LED Wall Local 3D checkerboard 좌표 생성
# ============================================================

cols, rows = CHECKERBOARD_SIZE

object_points = []

for row in range(rows):
    for col in range(cols):

        # findChessboardCornersSB 결과 기준
        # 0번 = 오른쪽 아래
        # 오른쪽 -> 왼쪽
        # 아래 -> 위

        x = LED_WIDTH / 2.0 - SQUARE_SIZE - col * SQUARE_SIZE
        y = SQUARE_SIZE + row * SQUARE_SIZE
        z = 0.0

        object_points.append([x, y, z])

object_points = np.array(object_points, dtype=np.float32)


# ============================================================
# 3. 이미지 읽기
# ============================================================

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# ============================================================
# 4. Checkerboard 2D corner 검출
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
    raise RuntimeError("Checkerboard corner를 찾지 못했습니다.")

image_points = corners.reshape(-1, 2)


# ============================================================
# 5. Camera Intrinsic 계산
# ============================================================

# 16:9에서 센서 가로 전체를 사용한다고 가정
USED_SENSOR_WIDTH_MM = SENSOR_WIDTH_MM
USED_SENSOR_HEIGHT_MM = (
    SENSOR_WIDTH_MM * IMAGE_HEIGHT / IMAGE_WIDTH
)

fx = (
    FOCAL_LENGTH_MM
    * IMAGE_WIDTH
    / USED_SENSOR_WIDTH_MM
)

fy = (
    FOCAL_LENGTH_MM
    * IMAGE_HEIGHT
    / USED_SENSOR_HEIGHT_MM
)

cx = IMAGE_WIDTH / 2.0
cy = IMAGE_HEIGHT / 2.0

camera_matrix = np.array([
    [fx, 0.0, cx],
    [0.0, fy, cy],
    [0.0, 0.0, 1.0]
], dtype=np.float64)

# 이미 distortion correction된 이미지
dist_coeffs = np.zeros((5, 1), dtype=np.float64)

print("\nCamera Matrix:")
print(camera_matrix)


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
    raise RuntimeError("solvePnP failed")

R_cv, _ = cv2.Rodrigues(rvec)

print("\n=== solvePnP ===")

print("rvec:")
print(rvec)

print("tvec:")
print(tvec)

print("R_cv:")
print(R_cv)


# ============================================================
# 7. Reprojection Error
# ============================================================

projected_points, _ = cv2.projectPoints(
    object_points,
    rvec,
    tvec,
    camera_matrix,
    dist_coeffs
)

projected_points = projected_points.reshape(-1, 2)

errors = np.linalg.norm(
    image_points - projected_points,
    axis=1
)

print("\n=== Reprojection Error ===")
print(f"Mean : {np.mean(errors):.3f} px")
print(f"RMSE : {np.sqrt(np.mean(errors**2)):.3f} px")
print(f"Max  : {np.max(errors):.3f} px")


# ============================================================
# 8. OpenCV Camera -> FreeD Camera 좌표축 변환
# ============================================================

# OpenCV
# +X = Right
# +Y = Down
# +Z = Forward
#
# FreeD Camera
# +X = Backward
# +Y = Right
# +Z = Up

C = np.array([
    [0.0,  0.0, -1.0],
    [1.0,  0.0,  0.0],
    [0.0, -1.0,  0.0]
], dtype=np.float64)

# LED Wall pose in FreeD Camera coordinate
R_camera = C @ R_cv
t_camera = C @ tvec

print("\n=== LED Wall in Camera Coordinate ===")

print("Position:")
print(t_camera)

print("Rotation Matrix:")
print(R_camera)


# ============================================================
# 9. LED Wall 기본축 차이 제거
# ============================================================

# LED local:
# +X = Right
# +Y = Up
# +Z = Normal
#
# Camera local:
# +X = Backward
# +Y = Right
# +Z = Up

R_ref = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0]
], dtype=np.float64)

R_offset = R_ref @ R_camera.T

R_camera_corrected = R_offset @ C @ R_cv

R_relative = R_camera_corrected @ R_ref.T

print("\n=== Relative LED Rotation ===")
print(R_relative)


# ============================================================
# 10. Rotation utility
# ============================================================

def Rx(a):
    a = np.deg2rad(a)

    return np.array([
        [1, 0, 0],
        [0, np.cos(a), -np.sin(a)],
        [0, np.sin(a),  np.cos(a)]
    ])


def Ry(a):
    a = np.deg2rad(a)

    return np.array([
        [ np.cos(a), 0, np.sin(a)],
        [0, 1, 0],
        [-np.sin(a), 0, np.cos(a)]
    ])


def Rz(a):
    a = np.deg2rad(a)

    return np.array([
        [np.cos(a), -np.sin(a), 0],
        [np.sin(a),  np.cos(a), 0],
        [0, 0, 1]
    ])


# ============================================================
# 11. FreeD Camera World Pose
# ============================================================

cam_pos_world = np.array([
    1.525,
    1.203,
    149.839
], dtype=np.float64).reshape(3, 1)

rot_x = 1.438
rot_y = -3.706
rot_z = 179.821


# Euler 순서를 아직 모르므로 둘 다 계산
R_world_from_cam_XYZ = (
    Rz(rot_z)
    @ Ry(rot_y)
    @ Rx(rot_x)
)

R_world_from_cam_ZYX = (
    Rx(rot_x)
    @ Ry(rot_y)
    @ Rz(rot_z)
)


# ============================================================
# 12. LED Wall World Pose
# ============================================================

# XYZ assumption
R_world_led_XYZ = (
    R_world_from_cam_XYZ
    @ R_camera
)

t_world_led_XYZ = (
    cam_pos_world
    + R_world_from_cam_XYZ @ t_camera
)

# ZYX assumption
R_world_led_ZYX = (
    R_world_from_cam_ZYX
    @ R_camera
)

t_world_led_ZYX = (
    cam_pos_world
    + R_world_from_cam_ZYX @ t_camera
)

print("\n=== LED Wall World Pose : XYZ assumption ===")

print("Position:")
print(t_world_led_XYZ)

print("Rotation:")
print(R_world_led_XYZ)


print("\n=== LED Wall World Pose : ZYX assumption ===")

print("Position:")
print(t_world_led_ZYX)

print("Rotation:")
print(R_world_led_ZYX)


# ============================================================
# 13. Relative Rotation -> Euler
# ============================================================

def rotation_matrix_to_euler_xyz(R):

    sy = np.sqrt(
        R[0, 0] ** 2
        + R[1, 0] ** 2
    )

    singular = sy < 1e-6

    if not singular:

        x = np.arctan2(
            R[2, 1],
            R[2, 2]
        )

        y = np.arctan2(
            -R[2, 0],
            sy
        )

        z = np.arctan2(
            R[1, 0],
            R[0, 0]
        )

    else:

        x = np.arctan2(
            -R[1, 2],
            R[1, 1]
        )

        y = np.arctan2(
            -R[2, 0],
            sy
        )

        z = 0.0

    return np.degrees([x, y, z])


def rotation_matrix_to_euler_zyx(R):

    sy = np.sqrt(
        R[2, 2] ** 2
        + R[1, 2] ** 2
    )

    singular = sy < 1e-6

    if not singular:

        x = np.arctan2(
            -R[1, 2],
            R[2, 2]
        )

        y = np.arctan2(
            R[0, 2],
            sy
        )

        z = np.arctan2(
            -R[0, 1],
            R[0, 0]
        )

    else:

        x = 0.0

        y = np.arctan2(
            R[0, 2],
            sy
        )

        z = np.arctan2(
            R[1, 0],
            R[1, 1]
        )

    return np.degrees([x, y, z])


euler_xyz = rotation_matrix_to_euler_xyz(
    R_relative
)

euler_zyx = rotation_matrix_to_euler_zyx(
    R_relative
)


print("\n=== Camera 기준 LED Relative Rotation : XYZ ===")

print(f"Roll : {euler_xyz[0]:.3f} deg")
print(f"Tilt : {euler_xyz[1]:.3f} deg")
print(f"Pan  : {euler_xyz[2]:.3f} deg")


print("\n=== Camera 기준 LED Relative Rotation : ZYX ===")

print(f"Roll : {euler_zyx[0]:.3f} deg")
print(f"Tilt : {euler_zyx[1]:.3f} deg")
print(f"Pan  : {euler_zyx[2]:.3f} deg")


# ============================================================
# 14. Checkerboard 검출 확인
# ============================================================

result = image.copy()

cv2.drawChessboardCorners(
    result,
    CHECKERBOARD_SIZE,
    corners,
    found
)

cv2.imshow(
    "Detected Checkerboard",
    result
)

cv2.waitKey(0)
cv2.destroyAllWindows()