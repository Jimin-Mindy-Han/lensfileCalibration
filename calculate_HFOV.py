import cv2
import numpy as np
import math

# =========================
# 설정
# =========================

IMAGE_PATH = "ledwall.jpg"

IMAGE_WIDTH = 1920
IMAGE_HEIGHT = 1080

# 실제 LED Wall 크기 [m]
WALL_WIDTH_M = 6.72

# 이전 solvePnP 결과의 카메라 -> LED Wall 평면 수직거리 [m]
DISTANCE_TO_WALL_M = 4.9624


# =========================
# 이미지 로드
# =========================

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(IMAGE_PATH)

h, w = image.shape[:2]

if (w, h) != (IMAGE_WIDTH, IMAGE_HEIGHT):
    raise ValueError(
        f"이미지 크기가 {w}x{h} 입니다. "
        f"{IMAGE_WIDTH}x{IMAGE_HEIGHT} 이미지가 필요합니다."
    )


# =========================
# LED Wall 좌우 끝 선택
#
# 가장 안정적인 방법:
# 이미지에서 LED Wall의 실제 왼쪽/오른쪽 끝 x 픽셀을 직접 입력
# =========================

# 예시값 - 실제 이미지에 맞게 수정
LEFT_X = 80
RIGHT_X = 1840

wall_pixel_width = RIGHT_X - LEFT_X

print("===== LED Wall Pixel Width =====")
print(f"Left X  : {LEFT_X} px")
print(f"Right X : {RIGHT_X} px")
print(f"Width   : {wall_pixel_width} px")


# =========================
# LED Wall 자체가 차지하는 실제 시야각
# =========================

wall_angle_rad = 2.0 * math.atan(
    (WALL_WIDTH_M / 2.0)
    / DISTANCE_TO_WALL_M
)

wall_angle_deg = math.degrees(wall_angle_rad)

print("\n===== LED Wall Angular Width =====")
print(f"{wall_angle_deg:.3f} deg")


# =========================
# 정확한 pinhole 모델 기반 focal length(pixel) 계산
#
# wall_pixel_width = 2 * fx * tan(theta_wall / 2)
#
# 따라서
# fx = wall_pixel_width / (2*tan(theta_wall/2))
# =========================

fx_px = wall_pixel_width / (
    2.0 * math.tan(wall_angle_rad / 2.0)
)

print("\n===== Estimated fx =====")
print(f"fx = {fx_px:.3f} px")


# =========================
# 전체 Horizontal FOV 계산
#
# HFOV = 2 atan(image_width / (2 fx))
# =========================

hfov_rad = 2.0 * math.atan(
    IMAGE_WIDTH / (2.0 * fx_px)
)

hfov_deg = math.degrees(hfov_rad)

print("\n===== Estimated Horizontal FOV =====")
print(f"HFOV = {hfov_deg:.3f} deg")


# =========================
# 참고: 24mm / 35.7mm 이론 HFOV
# =========================

sensor_width_mm = 35.7
focal_length_mm = 24.0

theoretical_hfov = math.degrees(
    2.0 * math.atan(
        sensor_width_mm
        / (2.0 * focal_length_mm)
    )
)

print("\n===== Theoretical HFOV =====")
print(f"24mm / 35.7mm = {theoretical_hfov:.3f} deg")


# =========================
# 차이
# =========================

difference = hfov_deg - theoretical_hfov

print("\n===== Difference =====")
print(f"{difference:+.3f} deg")


# =========================
# 결과 시각화
# =========================

result = image.copy()

cv2.line(
    result,
    (LEFT_X, 0),
    (LEFT_X, IMAGE_HEIGHT),
    (0, 0, 255),
    2
)

cv2.line(
    result,
    (RIGHT_X, 0),
    (RIGHT_X, IMAGE_HEIGHT),
    (0, 0, 255),
    2
)

cv2.putText(
    result,
    f"HFOV = {hfov_deg:.3f} deg",
    (50, 70),
    cv2.FONT_HERSHEY_SIMPLEX,
    1.2,
    (0, 255, 255),
    3
)

cv2.imwrite(
    "hfov_result.png",
    result
)

print("\nSaved: hfov_result.png")