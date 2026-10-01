import cv2
import numpy as np


# ============================================================
# 1. 설정
# ============================================================

LEDWALL_IMAGE_PATH = "roll_pan_20_ledwall.jpg"
WIREFRAME_IMAGE_PATH = "roll_pan_20_wireframe.jpg"

# 비교할 점 개수
NUM_POINTS = 8


# ============================================================
# 2. 이미지 로드
# ============================================================

led_image = cv2.imread(LEDWALL_IMAGE_PATH)
wire_image = cv2.imread(WIREFRAME_IMAGE_PATH)

if led_image is None:
    raise FileNotFoundError(LEDWALL_IMAGE_PATH)

if wire_image is None:
    raise FileNotFoundError(WIREFRAME_IMAGE_PATH)


# ============================================================
# 3. 클릭 좌표 저장
# ============================================================

led_points = []
wire_points = []


# ============================================================
# 4. 마우스 콜백
# ============================================================

def led_mouse_callback(event, x, y, flags, param):

    global led_points

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(led_points) >= NUM_POINTS:
            return

        led_points.append((x, y))

        print(
            f"LED point {len(led_points):02d}: "
            f"({x}, {y})"
        )


def wire_mouse_callback(event, x, y, flags, param):

    global wire_points

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(wire_points) >= NUM_POINTS:
            return

        wire_points.append((x, y))

        print(
            f"Wire point {len(wire_points):02d}: "
            f"({x}, {y})"
        )


# ============================================================
# 5. 점 표시 함수
# ============================================================

def draw_points(image, points):

    result = image.copy()

    for i, (x, y) in enumerate(points):

        cv2.circle(
            result,
            (x, y),
            6,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            result,
            str(i + 1),
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    return result


# ============================================================
# 6. LED Wall 점 선택
# ============================================================

cv2.namedWindow(
    "LED Wall",
    cv2.WINDOW_NORMAL
)

cv2.setMouseCallback(
    "LED Wall",
    led_mouse_callback
)

print()
print("===================================")
print(" LED Wall")
print("===================================")
print(
    f"같은 물리적 위치의 점을 "
    f"{NUM_POINTS}개 순서대로 클릭하세요."
)
print("잘못 클릭했으면 R 키로 초기화")
print("완료하면 Enter")


while True:

    display = draw_points(
        led_image,
        led_points
    )

    cv2.imshow(
        "LED Wall",
        display
    )

    key = cv2.waitKey(20) & 0xFF

    # R
    if key == ord("r"):

        led_points.clear()

        print("LED points reset")

    # Enter
    elif key == 13:

        if len(led_points) != NUM_POINTS:

            print(
                f"{NUM_POINTS}개를 모두 클릭해야 합니다. "
                f"현재 {len(led_points)}개"
            )

            continue

        break


cv2.destroyWindow(
    "LED Wall"
)


# ============================================================
# 7. Wireframe 점 선택
# ============================================================

cv2.namedWindow(
    "Wireframe",
    cv2.WINDOW_NORMAL
)

cv2.setMouseCallback(
    "Wireframe",
    wire_mouse_callback
)

print()
print("===================================")
print(" Wireframe")
print("===================================")
print(
    "LED Wall에서 선택한 점과 "
    "동일한 위치를 같은 순서로 클릭하세요."
)
print("잘못 클릭했으면 R 키로 초기화")
print("완료하면 Enter")


while True:

    display = draw_points(
        wire_image,
        wire_points
    )

    cv2.imshow(
        "Wireframe",
        display
    )

    key = cv2.waitKey(20) & 0xFF

    # R
    if key == ord("r"):

        wire_points.clear()

        print("Wire points reset")

    # Enter
    elif key == 13:

        if len(wire_points) != NUM_POINTS:

            print(
                f"{NUM_POINTS}개를 모두 클릭해야 합니다. "
                f"현재 {len(wire_points)}개"
            )

            continue

        break


cv2.destroyAllWindows()


# ============================================================
# 8. numpy 변환
# ============================================================

led_points = np.array(
    led_points,
    dtype=np.float64
)

wire_points = np.array(
    wire_points,
    dtype=np.float64
)


# ============================================================
# 9. 픽셀 차이 계산
#
# dX = Wire - LED
# dY = Wire - LED
# ============================================================

delta = (
    wire_points
    - led_points
)

dx = delta[:, 0]
dy = delta[:, 1]

distance = np.linalg.norm(
    delta,
    axis=1
)


# ============================================================
# 10. 각 점 결과
# ============================================================

print()
print("===================================")
print(" Pixel Difference")
print("===================================")

for i in range(NUM_POINTS):

    lx, ly = led_points[i]
    wx, wy = wire_points[i]

    print(
        f"Point {i + 1:02d} | "
        f"LED ({lx:.1f}, {ly:.1f}) | "
        f"Wire ({wx:.1f}, {wy:.1f}) | "
        f"dX = {dx[i]:+.1f}px | "
        f"dY = {dy[i]:+.1f}px | "
        f"Error = {distance[i]:.1f}px"
    )


# ============================================================
# 11. 평균 결과
# ============================================================

print()
print("===================================")
print(" Average")
print("===================================")

print(
    f"Mean dX = "
    f"{np.mean(dx):+.2f} px"
)

print(
    f"Mean dY = "
    f"{np.mean(dy):+.2f} px"
)

print(
    f"Mean Error = "
    f"{np.mean(distance):.2f} px"
)


# ============================================================
# 12. 결과 이미지 저장
# ============================================================

led_result = draw_points(
    led_image,
    led_points.astype(int)
)

wire_result = draw_points(
    wire_image,
    wire_points.astype(int)
)

cv2.imwrite(
    "ledwall_clicked_points.jpg",
    led_result
)

cv2.imwrite(
    "wireframe_clicked_points.jpg",
    wire_result
)

print()
print("Result images saved.")