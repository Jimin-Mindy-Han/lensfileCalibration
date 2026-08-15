import cv2
import numpy as np

# =========================
# 설정
# =========================

IMAGE_PATH = "checkerboard_pan_left_distortion_on.jpg"

# checkerboard 내부 코너 개수
# 예: 가로 10칸, 세로 7칸이면 내부 코너는 9 x 6
CHECKERBOARD_SIZE = (27, 8)

# 결과 이미지 저장 경로
OUTPUT_PATH = "checkerboard_pan_left_distortion_on_straightness_result.png"


# =========================
# 함수
# =========================

def point_to_line_distance(point, line):
    """
    point: (x, y)
    line: cv2.fitLine 결과 [vx, vy, x0, y0]
    """
    x, y = point
    vx, vy, x0, y0 = line.flatten()

    # 2D 점-직선 거리
    return abs(vy * (x - x0) - vx * (y - y0))


def analyze_line(points):
    """
    여러 점에 최적 직선을 fitting하고
    각 점의 직선으로부터의 거리 계산
    """
    pts = np.array(points, dtype=np.float32)

    line = cv2.fitLine(
        pts,
        cv2.DIST_L2,
        0,
        0.01,
        0.01
    )

    errors = [
        point_to_line_distance(p, line)
        for p in pts
    ]

    return {
        "mean": np.mean(errors),
        "max": np.max(errors),
        "rmse": np.sqrt(np.mean(np.square(errors))),
        "errors": errors,
        "line": line
    }


# =========================
# 이미지 불러오기
# =========================

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {IMAGE_PATH}")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)



# =========================
# Checkerboard corner 검출
# =========================

found, corners = cv2.findChessboardCornersSB(
    gray,
    CHECKERBOARD_SIZE,
    flags=cv2.CALIB_CB_NORMALIZE_IMAGE +
          cv2.CALIB_CB_EXHAUSTIVE +
          cv2.CALIB_CB_ACCURACY
)

if not found:
    raise RuntimeError(
        "Checkerboard corner를 찾지 못했습니다. "
        "CHECKERBOARD_SIZE를 확인하세요."
    )

corners = corners.reshape(-1, 2)

cols, rows = CHECKERBOARD_SIZE

# OpenCV 결과는 row-major order
grid = corners.reshape(rows, cols, 2)


# =========================
# 가로줄 분석
# =========================

horizontal_results = []

for r in range(rows):
    points = grid[r, :, :]
    result = analyze_line(points)
    horizontal_results.append(result)


# =========================
# 세로줄 분석
# =========================

vertical_results = []

for c in range(cols):
    points = grid[:, c, :]
    result = analyze_line(points)
    vertical_results.append(result)


# =========================
# 출력
# =========================

print("\n===== Horizontal Lines =====")

for i, result in enumerate(horizontal_results):
    print(
        f"Row {i:02d} | "
        f"Mean: {result['mean']:.3f} px | "
        f"RMSE: {result['rmse']:.3f} px | "
        f"Max: {result['max']:.3f} px"
    )


print("\n===== Vertical Lines =====")

for i, result in enumerate(vertical_results):
    print(
        f"Col {i:02d} | "
        f"Mean: {result['mean']:.3f} px | "
        f"RMSE: {result['rmse']:.3f} px | "
        f"Max: {result['max']:.3f} px"
    )


# 전체 오차
all_errors = []

for result in horizontal_results:
    all_errors.extend(result["errors"])

for result in vertical_results:
    all_errors.extend(result["errors"])

all_errors = np.array(all_errors)

print("\n===== Overall Straightness Error =====")

print(f"Mean : {np.mean(all_errors):.3f} px")
print(f"RMSE : {np.sqrt(np.mean(all_errors ** 2)):.3f} px")
print(f"Max  : {np.max(all_errors):.3f} px")


# =========================
# 시각화
# =========================

result_image = image.copy()

# corner 표시
for p in corners:
    x, y = p.astype(int)
    cv2.circle(result_image, (x, y), 4, (0, 0, 255), -1)


# 가로 fitting line 표시
for r, result in enumerate(horizontal_results):

    vx, vy, x0, y0 = result["line"].flatten()

    length = 3000

    p1 = (
        int(x0 - vx * length),
        int(y0 - vy * length)
    )

    p2 = (
        int(x0 + vx * length),
        int(y0 + vy * length)
    )

    cv2.line(result_image, p1, p2, (0, 255, 0), 1)


# 세로 fitting line 표시
for c, result in enumerate(vertical_results):

    vx, vy, x0, y0 = result["line"].flatten()

    length = 3000

    p1 = (
        int(x0 - vx * length),
        int(y0 - vy * length)
    )

    p2 = (
        int(x0 + vx * length),
        int(y0 + vy * length)
    )

    cv2.line(result_image, p1, p2, (255, 0, 0), 1)


cv2.imwrite(OUTPUT_PATH, result_image)

print(f"\n결과 이미지 저장: {OUTPUT_PATH}")