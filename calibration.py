import cv2
import numpy as np
import glob
import os

CHECKERBOARD = (27, 8)   # 내부 흰 검 사각형 사이의 내부 교차점 개수: (가로, 세로)
SQUARE_SIZE = 240.0      # 한 칸 크기(mm). 모르면 1.0으로 해도 k1/k2는 계산됨

image_dir = "images"
image_paths = sorted(glob.glob(os.path.join(image_dir, "*.jpg")) +
                     glob.glob(os.path.join(image_dir, "*.png")) +
                     glob.glob(os.path.join(image_dir, "*.jpeg")))

if len(image_paths) == 0:
    raise RuntimeError("images 폴더에 jpg/png 이미지가 없습니다.")

# 체커보드 3D 좌표 준비
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

objpoints = []  # 실제 3D 점
imgpoints = []  # 이미지 2D 점

valid_images = []
image_size = None

for path in image_paths:
    img = cv2.imread(path)
    if img is None:
        print(f"이미지 로드 실패: {path}")
        continue

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    image_size = gray.shape[::-1]  # (width, height)

    flags = (
            cv2.CALIB_CB_NORMALIZE_IMAGE |
            cv2.CALIB_CB_EXHAUSTIVE |
            cv2.CALIB_CB_ACCURACY
    )

    ret, corners = cv2.findChessboardCornersSB(
        gray,
        CHECKERBOARD,
        flags=flags
    )

    if ret:
        corners_sub = corners
        objpoints.append(objp)
        imgpoints.append(corners)
        valid_images.append(path)

        vis = img.copy()
        cv2.drawChessboardCorners(vis, CHECKERBOARD, corners, ret)

        os.makedirs("debug_corners", exist_ok=True)
        cv2.imwrite(
            os.path.join("debug_corners", os.path.basename(path)),
            vis
        )

        print(f"[OK] {path}")

    else:
        print(f"[FAIL] 코너 검출 실패: {path}")
        valid_images.append(path)

        vis = img.copy()
        cv2.drawChessboardCorners(vis, CHECKERBOARD, corners_sub, ret)
        os.makedirs("debug_corners", exist_ok=True)
        cv2.imwrite(os.path.join("debug_corners", os.path.basename(path)), vis)

        print(f"[OK] {path}")

if len(objpoints) < 10:
    raise RuntimeError(f"유효 이미지가 {len(objpoints)}장뿐입니다. 최소 10장 이상 권장합니다.")

ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,
    imgpoints,
    image_size,
    None,
    None
)

print("\n=== Calibration Result ===")
print(f"RMS reprojection error: {ret}")
print("\nCamera Matrix:")
print(camera_matrix)

print("\nDistortion Coefficients:")
print(dist_coeffs)

fx = camera_matrix[0, 0]
fy = camera_matrix[1, 1]
cx = camera_matrix[0, 2]
cy = camera_matrix[1, 2]

k1 = dist_coeffs[0][0]
k2 = dist_coeffs[0][1]
p1 = dist_coeffs[0][2]
p2 = dist_coeffs[0][3]
k3 = dist_coeffs[0][4] if dist_coeffs.shape[1] >= 5 else 0.0

w, h = image_size

center_shift_x = (cx - w / 2.0) / w
center_shift_y = (cy - h / 2.0) / h

print("\n=== Values for Nodos start point ===")
print(f"k1 = {k1}")
print(f"k2 = {k2}")
print(f"centerShift X = {center_shift_x}")
print(f"centerShift Y = {center_shift_y}")
print("distortionScale = 1.0  # 일단 1.0에서 시작 후 Nodos에서 미세 조정")

print("\nImage size:")
print(f"{w} x {h}")

np.savez(
    "calibration_result.npz",
    camera_matrix=camera_matrix,
    dist_coeffs=dist_coeffs,
    image_size=np.array(image_size),
    valid_images=np.array(valid_images)
)

print("\nSaved: calibration_result.npz")
print("Corner debug images saved in: debug_corners/")