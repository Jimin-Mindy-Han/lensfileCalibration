import cv2
import numpy as np


# ============================================================
# 1. 설정
# ============================================================

IMAGE_PATH = "wireframe.jpg"

IMAGE_WIDTH = 1920
IMAGE_HEIGHT = 1080

# LED Wall 실제 크기 [m]
WALL_WIDTH = 6.72
WALL_HEIGHT = 2.16

# Wireframe 한 cell 크기 [m]
SQUARE_SIZE = 0.24

# 28 x 9 cells -> 27 x 8 internal intersections
CHECKERBOARD_SIZE = (27, 8)

# Wireframe 전체 line 개수
GRID_COL_LINES = 29
GRID_ROW_LINES = 10

# Sony A7R IV
SENSOR_WIDTH_MM = 35.7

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
# 4. Wireframe 내부 격자 교차점 검출
# ============================================================

# 흰색 wireframe만 binary로 추출
_, binary = cv2.threshold(
    gray,
    100,
    255,
    cv2.THRESH_BINARY
)

# 직선 검출
lines = cv2.HoughLinesP(
    binary,
    rho=1,
    theta=np.pi / 1800.0,
    threshold=80,
    minLineLength=120,
    maxLineGap=20
)

if lines is None:
    raise RuntimeError(
        "Wireframe line을 찾지 못했습니다."
    )


vertical_lines = []
horizontal_lines = []


# ------------------------------------------------------------
# line을 ax + by + c = 0 형태로 변환
# ------------------------------------------------------------

for line in lines.reshape(-1, 4):

    x1, y1, x2, y2 = line

    dx = x2 - x1
    dy = y2 - y1

    length = np.hypot(dx, dy)

    if length == 0:
        continue

    # 거의 세로인 선
    if abs(dy) > abs(dx) * 2.0:

        a = y1 - y2
        b = x2 - x1
        c = x1 * y2 - x2 * y1

        norm = np.hypot(a, b)

        vertical_lines.append(
            np.array([a, b, c], dtype=np.float64) / norm
        )

    # 거의 가로인 선
    elif abs(dx) > abs(dy) * 2.0:

        a = y1 - y2
        b = x2 - x1
        c = x1 * y2 - x2 * y1

        norm = np.hypot(a, b)

        horizontal_lines.append(
            np.array([a, b, c], dtype=np.float64) / norm
        )


# ============================================================
# 같은 grid line이 여러 번 검출되므로 clustering
# ============================================================

def cluster_lines(lines, direction, threshold=8.0):

    if direction == "vertical":

        reference = IMAGE_HEIGHT / 2.0

        def position(line):
            a, b, c = line
            return -(b * reference + c) / a

    else:

        reference = IMAGE_WIDTH / 2.0

        def position(line):
            a, b, c = line
            return -(a * reference + c) / b


    lines = sorted(
        lines,
        key=position
    )

    clusters = []

    for line in lines:

        p = position(line)

        added = False

        for cluster in clusters:

            cluster_position = np.mean([
                position(x)
                for x in cluster
            ])

            if abs(p - cluster_position) < threshold:

                cluster.append(line)
                added = True
                break

        if not added:
            clusters.append([line])


    result = []

    for cluster in clusters:

        # 같은 직선인데 계수 부호가 반대인 경우가 있으므로
        # 첫 번째 line과 방향을 맞춤
        reference_line = cluster[0]

        aligned_lines = []

        for line in cluster:

            if np.dot(
                    line[:2],
                    reference_line[:2]
            ) < 0:
                line = -line

            aligned_lines.append(line)

        mean_line = np.mean(
            np.stack(aligned_lines),
            axis=0
        )

        norm = np.hypot(
            mean_line[0],
            mean_line[1]
        )

        if norm < 1e-8:
            continue

        mean_line /= norm

        result.append(mean_line)

    result = sorted(
        result,
        key=position
    )

    return result


vertical_lines = cluster_lines(
    vertical_lines,
    "vertical"
)

horizontal_lines = cluster_lines(
    horizontal_lines,
    "horizontal"
)


print(
    f"Detected vertical lines: "
    f"{len(vertical_lines)}"
)

print(
    f"Detected horizontal lines: "
    f"{len(horizontal_lines)}"
)


# ============================================================
# 필요한 grid line 개수 확인
# ============================================================

if len(vertical_lines) != GRID_COL_LINES:
    raise RuntimeError(
        f"세로선을 {GRID_COL_LINES}개 찾아야 하지만 "
        f"{len(vertical_lines)}개를 찾았습니다."
    )

if len(horizontal_lines) != GRID_ROW_LINES:
    raise RuntimeError(
        f"가로선을 {GRID_ROW_LINES}개 찾아야 하지만 "
        f"{len(horizontal_lines)}개를 찾았습니다."
    )


# ============================================================
# 두 직선의 교점 계산
# ============================================================

def intersect_lines(line1, line2):

    a1, b1, c1 = line1
    a2, b2, c2 = line2

    A = np.array([
        [a1, b1],
        [a2, b2]
    ], dtype=np.float64)

    B = np.array([
        -c1,
        -c2
    ], dtype=np.float64)

    return np.linalg.solve(
        A,
        B
    )


# ============================================================
# 외곽선 제외
#
# 전체:
# 29 vertical lines
# 10 horizontal lines
#
# 내부:
# 27 x 8 intersections
# ============================================================

internal_vertical = vertical_lines[1:-1]
internal_horizontal = horizontal_lines[1:-1]

image_points = []

for horizontal in internal_horizontal:

    for vertical in internal_vertical:

        point = intersect_lines(
            vertical,
            horizontal
        )

        image_points.append(point)

image_points = np.array(
    image_points,
    dtype=np.float64
)


cols, rows = CHECKERBOARD_SIZE

print(
    f"Wireframe intersections detected: "
    f"{len(image_points)}"
)


# ============================================================
# 5. LED Wall 위 Wireframe 교차점의 3D 좌표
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

R_wall_to_camera, _ = cv2.Rodrigues(
    rvec
)


# ============================================================
# 7. 카메라 위치를 Wall 좌표계에서 계산
# ============================================================

camera_position_wall = (
    -R_wall_to_camera.T @ tvec
).reshape(3)


# ============================================================
# 8. 거리 / 좌우 위치
# ============================================================

distance_to_wall = abs(
    camera_position_wall[2]
)

horizontal_offset = (
    camera_position_wall[0]
)


print("==============================")
print(" Camera Position relative to Wireframe")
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
# 9. Wireframe Roll / Tilt / Yaw
# ============================================================

wall_normal_camera = (
    R_wall_to_camera
    @ np.array([
        0.0,
        0.0,
        1.0
    ])
)

nx, ny, nz = wall_normal_camera


yaw = np.degrees(
    np.arctan2(
        nx,
        abs(nz)
    )
)


tilt = np.degrees(
    np.arctan2(
        ny,
        np.sqrt(
            nx**2 + nz**2
        )
    )
)


wall_right_camera = (
    R_wall_to_camera
    @ np.array([
        1.0,
        0.0,
        0.0
    ])
)

rx, ry, rz = wall_right_camera


roll = np.degrees(
    np.arctan2(
        ry,
        rx
    )
)


print("==============================")
print(" Wireframe Orientation")
print("==============================")

print(
    f"Yaw  = {yaw:+.3f} deg"
)

print(
    f"Tilt = {tilt:+.3f} deg"
)

print(
    f"Roll = {roll:+.3f} deg"
)

print("Camera position =", camera_position_wall)
print("Rotation matrix =")
print(R_wall_to_camera)