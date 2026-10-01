import cv2
import numpy as np
import math

# ============================================================
# 1. 설정
# ============================================================

IMAGE_WIDTH = 1920
IMAGE_HEIGHT = 1080

# LED Wall / Checkerboard
WALL_WIDTH = 6.72       # m
WALL_HEIGHT = 2.16      # m
SQUARE_SIZE = 0.24      # m

CHECKERBOARD_COLS = 27   # internal corners
CHECKERBOARD_ROWS = 8

# Sony A7R IV + 24 mm
SENSOR_WIDTH_MM = 35.7
SENSOR_HEIGHT_MM = SENSOR_WIDTH_MM * IMAGE_HEIGHT / IMAGE_WIDTH
FOCAL_LENGTH_MM = 24.0

fx = FOCAL_LENGTH_MM * IMAGE_WIDTH / SENSOR_WIDTH_MM
fy = FOCAL_LENGTH_MM * IMAGE_HEIGHT / SENSOR_HEIGHT_MM
cx = IMAGE_WIDTH / 2.0
cy = IMAGE_HEIGHT / 2.0

K = np.array([
    [fx, 0, cx],
    [0, fy, cy],
    [0, 0, 1]
], dtype=np.float64)

dist_coeffs = np.zeros((5, 1), dtype=np.float64)

print("Camera Matrix K:")
print(K)

# ------------------------------------------------------------
# Pan별 이미지 경로
# 이름은 본인 파일명에 맞게 수정
# ------------------------------------------------------------

images = {
    -20: "roll_pan_-20_wireframe.jpg",
    -10: "roll_pan_-10_wireframe.jpg",
      0: "roll_pan_0_wireframe.jpg",
     10: "roll_pan_10_wireframe.jpg",
     20: "roll_pan_20_wireframe.jpg",
}


# ============================================================
# 2. 마우스로 코너 선택
# ============================================================

clicked_points = []
display_image = None


def mouse_callback(event, x, y, flags, param):
    global clicked_points, display_image

    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append((float(x), float(y)))

        redraw_points()


def redraw_points():
    global display_image

    display_image = original_image.copy()

    for i, (x, y) in enumerate(clicked_points):

        cv2.circle(
            display_image,
            (int(x), int(y)),
            5,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            display_image,
            str(i + 1),
            (int(x) + 8, int(y) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    cv2.imshow("Select checkerboard corners", display_image)


def select_points(image_path):

    global clicked_points
    global original_image
    global display_image

    image = cv2.imread(image_path)

    if image is None:
        raise RuntimeError(f"이미지를 읽지 못했습니다: {image_path}")

    original_image = image.copy()
    display_image = image.copy()

    clicked_points = []

    cv2.namedWindow(
        "Select checkerboard corners",
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        "Select checkerboard corners",
        1280,
        720
    )

    cv2.setMouseCallback(
        "Select checkerboard corners",
        mouse_callback
    )

    print()
    print("----------------------------------------")
    print(f"Image: {image_path}")
    print("----------------------------------------")
    print("Left click : checkerboard corner 선택")
    print("U          : 마지막 점 삭제")
    print("ENTER      : 선택 완료")
    print("----------------------------------------")

    redraw_points()

    while True:

        key = cv2.waitKey(20) & 0xFF

        # ENTER
        if key == 13:
            break

        # U 또는 u
        elif key == ord("u"):

            if len(clicked_points) > 0:
                clicked_points.pop()
                redraw_points()

        # ESC
        elif key == 27:
            cv2.destroyAllWindows()
            raise RuntimeError("사용자가 중단했습니다.")

    cv2.destroyAllWindows()

    return np.array(clicked_points, dtype=np.float64)


# ============================================================
# 3. 클릭한 점에 해당하는 checkerboard row / col 입력
# ============================================================

def get_object_points(image_points):

    object_points = []

    print()
    print("각 점에 해당하는 checkerboard row, col을 입력하세요.")
    print()
    print("현재 정의:")
    print("row = 0 ~ 7")
    print("col = 0 ~ 26")
    print()

    for i, (u, v) in enumerate(image_points):

        while True:

            print(
                f"Point {i+1:02d} "
                f"| image = ({u:.1f}, {v:.1f})"
            )

            text = input(
                "row col 입력 (예: 3 12): "
            ).strip()

            try:

                row, col = map(int, text.split())

                if not (0 <= row < CHECKERBOARD_ROWS):
                    print("row 범위가 잘못되었습니다.")
                    continue

                if not (0 <= col < CHECKERBOARD_COLS):
                    print("col 범위가 잘못되었습니다.")
                    continue

                break

            except:
                print("예: 3 12 형태로 입력하세요.")

        # ----------------------------------------------------
        # 기존 checkerboard 좌표 정의 그대로 사용
        #
        # index 0 = bottom-right
        # horizontal = right -> left
        # vertical   = bottom -> top
        # ----------------------------------------------------

        X = (
            WALL_WIDTH / 2.0
            - SQUARE_SIZE
            - col * SQUARE_SIZE
        )

        Y = (
            SQUARE_SIZE
            + row * SQUARE_SIZE
        )

        Z = 0.0

        object_points.append([X, Y, Z])

    return np.array(object_points, dtype=np.float64)


# ============================================================
# 4. PnP
# ============================================================

def solve_pose(object_points, image_points):

    if len(object_points) < 4:
        raise RuntimeError("PnP에는 최소 4개의 점이 필요합니다.")

    success, rvec, tvec = cv2.solvePnP(
        object_points,
        image_points,
        K,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        raise RuntimeError("solvePnP 실패")

    # wall -> camera rotation
    R_world_to_camera, _ = cv2.Rodrigues(rvec)

    # camera position in wall coordinate
    camera_position = (
        -R_world_to_camera.T @ tvec
    ).reshape(3)

    # reprojection error
    projected, _ = cv2.projectPoints(
        object_points,
        rvec,
        tvec,
        K,
        dist_coeffs
    )

    projected = projected.reshape(-1, 2)

    errors = np.linalg.norm(
        projected - image_points,
        axis=1
    )

    rmse = np.sqrt(np.mean(errors ** 2))

    return {
        "R": R_world_to_camera,
        "rvec": rvec,
        "tvec": tvec,
        "camera_position": camera_position,
        "rmse": rmse
    }


# ============================================================
# 5. 두 자세 사이 실제 회전축 계산
# ============================================================

def relative_rotation_axis(pose1, pose2):

    R1 = pose1["R"]
    R2 = pose2["R"]

    # OpenCV PnP의 R:
    #     Wall -> Camera
    #
    # Camera -> Wall:
    #     R.T
    #
    # 따라서 camera orientation 1 -> 2의 상대 회전
    # (wall coordinate 기준)
    #
    R_delta = R2.T @ R1

    rvec_delta, _ = cv2.Rodrigues(R_delta)

    rvec_delta = rvec_delta.reshape(3)

    angle_rad = np.linalg.norm(rvec_delta)

    if angle_rad < 1e-10:
        axis = np.array([0.0, 0.0, 0.0])

    else:
        axis = rvec_delta / angle_rad

    angle_deg = np.degrees(angle_rad)

    return axis, angle_deg, R_delta


# ============================================================
# 6. 모든 Pan 이미지 처리
# ============================================================

poses = {}

for pan_angle, image_path in images.items():

    print()
    print("========================================")
    print(f"Pan {pan_angle:+d} deg")
    print("========================================")

    image_points = select_points(image_path)

    print(f"\n선택된 점 개수: {len(image_points)}")

    object_points = get_object_points(
        image_points
    )

    pose = solve_pose(
        object_points,
        image_points
    )

    poses[pan_angle] = pose

    print()
    print("PnP Result")
    print("----------------------------------------")

    print("Camera position in wall coordinate:")
    print(pose["camera_position"])

    print()
    print(f"Reprojection RMSE = {pose['rmse']:.3f} px")


# ============================================================
# 7. 인접 Pan 사이 실제 회전축
# ============================================================

pan_angles = sorted(poses.keys())

print()
print()
print("========================================")
print("Relative Rotation Axis")
print("========================================")

for i in range(len(pan_angles) - 1):

    a1 = pan_angles[i]
    a2 = pan_angles[i + 1]

    axis, angle, _ = relative_rotation_axis(
        poses[a1],
        poses[a2]
    )

    print()
    print(f"Pan {a1:+d} -> {a2:+d}")
    print("----------------------------------------")

    print(
        f"Rotation angle = {angle:.4f} deg"
    )

    print(
        "Rotation axis "
        f"= [{axis[0]:+.6f}, "
        f"{axis[1]:+.6f}, "
        f"{axis[2]:+.6f}]"
    )

    # wall의 +Y가 수직 방향이므로,
    # Pan축이 wall vertical과 얼마나 다른지 계산
    vertical_axis = np.array(
        [0.0, 1.0, 0.0]
    )

    cos_angle = np.clip(
        abs(np.dot(axis, vertical_axis)),
        -1.0,
        1.0
    )

    axis_error = np.degrees(
        np.arccos(cos_angle)
    )

    print(
        f"Difference from wall vertical axis "
        f"= {axis_error:.4f} deg"
    )


# ============================================================
# 8. -20 -> +20 전체 회전축
# ============================================================

if -20 in poses and 20 in poses:

    axis, angle, _ = relative_rotation_axis(
        poses[-20],
        poses[20]
    )

    print()
    print("========================================")
    print("Pan -20 -> +20 overall")
    print("========================================")

    print(
        f"Rotation angle = {angle:.4f} deg"
    )

    print(
        "Rotation axis "
        f"= [{axis[0]:+.6f}, "
        f"{axis[1]:+.6f}, "
        f"{axis[2]:+.6f}]"
    )

    vertical_axis = np.array(
        [0.0, 1.0, 0.0]
    )

    cos_angle = np.clip(
        abs(np.dot(axis, vertical_axis)),
        -1.0,
        1.0
    )

    axis_error = np.degrees(
        np.arccos(cos_angle)
    )

    print(
        f"Difference from wall vertical axis "
        f"= {axis_error:.4f} deg"
    )