# Lens Calibration 결과 검증

LED Wall-based Virtual Production 환경에서 카메라 Lens Calibration 결과를 검증하는 repo.

Checkerboard로 추정한 distortion 계수가 정확한지 확인하고자 

1. LED Wall에 Checkerboard 이미지를 띄워 촬영하고 Checkerboard 의 각 코너가 직선에서 얼마나 벗어나는지 오차 측정
  
2. 위와 같은 방법으로 카메라 내부 Lens Distortion 기능을 켰을 때 직선에서 얼마나 벗어났는지 오차를 측정


## 측정 방법
 
### 원리 
렌즈 왜곡이 없는 Pinhole 카메라에서는 3D 공간의 직선이 이미지에서도 직선으로 투영됨. 따라서 평면인 LED Wall 위 Checkerboard의 한 줄에 있는 코너들이 이미지에서 직선 위에 놓이지 않았을 때, 그 벗어난 정도가 렌즈 왜곡 계수가 됨.
 
### 1. corner 검출 
`cv2.findChessboardCornersSB`로 Checkerboard 내부 코너를 서브픽셀 정확도로 검출하고, 행과 열 단위로 정렬
 
### 2. 직선 fitting 
각 행과 각 열의 코너 $p_i = (x_i, y_i)$ 에 대해, 점과 직선 사이 **수직 거리의 제곱합**이 최소가 되는 직선을 구함 (`cv2.fitLine`, `DIST_L2`).
 
$$
\min_{\mathbf{v},\, \mathbf{p}_0} \sum_i d_i^2
$$
 
직선은 단위 방향 벡터 $\mathbf{v} = (v_x, v_y)$와 직선 위의 한 점 $\mathbf{p}_0 = (x_0, y_0)$로 표현합니다.
 
### 3. 오차 계산 
각 코너와 피팅 직선 사이의 수직 거리는 다음과 같이 계산
 
$$
d_i = \left| v_y (x_i - x_0) - v_x (y_i - y_0) \right|
$$
 
모든 행과 열의 거리를 모아서 아래의 RMSE를 계산한다.

*RMSE란? 
Root Mean Square Error(평균 제곱근 오차). 각 코너마다 fitting된 직선으로부터의 거리를 구하고, 그 거리를 제곱해서 평균을 낸 뒤 다시 제곱근을 씌운 값. 
"코너들이 직선에서 평균적으로 몇 픽셀 벗어났는가"를 측정할 수 있다. 
제곱을 한 뒤 평균을 내는 이유는 일반적 평균과 달리 직선으로부터 많이 벗어난 코너에 더 큰 무게를 주기 때문에 일반적으로 오차를 볼 때 많이 쓰인다고 함.
 
$$
\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N} d_i^2}, \qquad \text{Max} = \max_i d_i
$$
 
### 4. 직선 휨 
렌즈 왜곡이 있으면 가로줄이 활처럼 휜다. 
각 가로줄의 코너에 곡선 $y = ax^2 + bx + c$를 맞추고, 
줄의 양 끝을 이은 직선에 비해 가운데가 얼마나 처졌는지 $s = |a| L^2 / 4$를 구합니다. 
이 처짐 $s$를 줄 길이 $L$로 나눈 값 $s / L$을 백분율로 나타냅니다.

## 필요 라이브러리

```bash
pip install opencv-python numpy matplotlib
```

## 결과

| 조건 | 직선도 RMSE | 최대 오차 | 직선의 휜 정도 |
|---|---|---|---|
| 평평하지 않은 Checkerboard로 추정한 왜곡 계수 적용 결과 | 2.51 px | 8.6 px | 1.09 % |
| 카메라 Lens Distortion 보정 ON 결과 | 0.44 px | 1.9 px | 0.19 % |

- **직선도 RMSE:** Checkerboard 코너가 fitting된 직선에서 평균적으로 벗어난 거리
- **최대 오차:** 직선에서 가장 많이 벗어난 코너까지의 거리
- **직선 휨:** 가로줄이 선 길이 대비 휜 정도. 1 m 길이의 직선이 OFF에서는 약 1.1 cm, ON에서는 약 0.2 cm 휜 것과 같음

아래 이미지에서 빨간색 점은 검출된 Checkerboard 코너, 초록 선과 파란 선은 각각 가로줄과 세로줄 코너로 피팅한 직선. 

평평하지 않은 Checkerboard로 보정한 결과에서 코너가 직선에서 다소 벗어나 있음을 확인할 수 있음.

카메라 내부 Lens Distortion 기능을 ON 한 결과에서는 코너가 직선에 잘 fitting 됨을 확인할 수 있다.

위의 결과표에서도 휜 정도가 5배 정도 차이난다.

| 평평하지 않은 Checkerboard로 보정한 결과 | 카메라 내부 Lens Distortion ON 결과 |
|---|---|
| ![OFF](undistort_check_straightness_result.png) | ![ON](no_undistort_applied_camera_distortion_on_straightness_result.png) |

## 구성

| 파일 | 역할 |
|---|---|
| `calibration.py` | Checkerboard 이미지로 카메라 내부 파라미터와 왜곡 계수(k1, k2) 추정 |
| `check_undistort_success.py` | Checkerboard 코너의 직선 피팅 오차로 렌즈 왜곡 정도 측정 |
| `compare_fov_delta_pixel.py` | 실제 LED Wall과 가상 Wireframe 간 대응점 픽셀 오차 측정 |
| `distance_camera_ledwall.py` | solvePnP로 카메라와 LED Wall 사이의 거리 및 자세 추정 |
| `wireframe_pose.py` | 가상 Wireframe 영상에서 카메라 자세 추정 |
| `calculate_HFOV.py` | LED Wall 폭으로 수평 화각(HFOV)과 fx를 역산하여 이론값과 비교 |
| `calculate_rotation_axis.py` | Pan 이미지 간 상대 회전으로 실제 회전축 계산 |
| `test.py` | 카메라 자세를 FreeD 좌표계로 변환 |
