# ROBOTIS K1 휴머노이드 보행 강화학습: action 변화 벌점 비교
> 이 저장소의 주제는 K1 보행 강화학습입니다. 그 밖에 **2관절 매니퓰레이터 정역학 시뮬레이션(Gazebo, ROS 2), LiDAR와 초음파 센서로 유리창을 감지하는 모바일 로봇 (Raspberry Pi, Arduino)** 경험은 [맨 아래](#그-밖의-로봇-경험)에 정리했습니다.

ROBOTIS의 [cyclo_mjlab](https://github.com/ROBOTIS-GIT/cyclo_mjlab)으로 K1 휴머노이드의 속도 추종 보행 정책을 학습하고, 보상 항 `action_rate_l2`의 weight가 보행에 주는 영향을 비교했습니다. **시뮬레이션(MuJoCo)까지 수행한 실험이며, 실제 로봇에는 적용하지 않았습니다.**

![A/B 비교 영상](media/ab_side_by_side.webp)

왼쪽 A(기본값 -0.1), 오른쪽 B(-0.02). 학습 seed 42이며 같은 초기 조건과 같은 속도 명령입니다. [mp4 내려받기 (1280×720)](https://github.com/doyoonmin/k1-locomotion-reward-study/raw/main/media/ab_side_by_side.mp4)

## 결과 요약

벌점을 1/5로 줄이고, 탐색 노이즈 없이 평가한 결과입니다. (학습 seed 3개, 명령 4개 평균)

| 지표 | A (-0.1) | B (-0.02) | 변화 |
|---|---|---|---|
| 선속도 오차 (m/s) | 0.0855 | 0.0842 | -1.5%, seed 간 차이 안 |
| 회전 속도 오차 (rad/s) | 0.0657 | 0.0724 | +10%, seed 3개 중 2개만 증가 |
| action 변화량 | 0.351 | 0.702 | **2.0배** |
| 관절 가속도 RMS (rad/s²) | 28.7 | 30.3 | +5.5% |
| 넘어진 비율 (20초) | 0% | 0% | 차이 없음 |

- 벌점을 줄여도 **속도 추종은 좋아지지 않았고**, 정책 출력의 변화만 약 2배로 커졌습니다.
- 학습 중 지표에서는 B의 회전 오차가 22% 크고 action 변화량이 2.9배였지만, 탐색 노이즈를 끄자 차이가 각각 10%와 2.0배로 줄었습니다. **학습 중 지표만으로는 정책 차이를 과대평가할 수 있었습니다.**

## 가설

`action_rate_l2`는 연속한 두 step의 action 차이 제곱합에 주는 벌점입니다. 이 벌점을 줄이면 속도는 더 잘 따라가지만 동작은 거칠어질 것으로 예상했습니다.

| 예상 | 결과 |
|---|---|
| 속도 추종이 좋아진다 | 확인되지 않음 |
| 동작이 거칠어진다 | action 변화량은 2.0배, 실제 관절 가속도는 +5.5% |

## 실험 조건

| 항목 | 내용 |
|---|---|
| 태스크 | `Cyclo-Velocity-Flat-K1-Rev2-v0` (평지 속도 추종) |
| 학습 | 4096 envs, 3000 iterations, 실행당 약 37분 |
| A | `action_rate_l2` weight -0.1 (기본값), seed 42, 43, 44 |
| B | `action_rate_l2` weight -0.02, seed 42, 43, 44 |
| 환경 | Ubuntu 22.04, Docker, RTX 4070 Ti |
| 버전 | MuJoCo 3.11.0, MJLab 1.6.1, Python 3.12 |
| cyclo_mjlab 커밋 | `16168d85460ba7a5bbf8212706cef85695489a50` |

원본 코드는 수정하지 않고 명령줄 옵션으로 weight만 바꿨습니다.

## 평가 방법

- 정책 출력의 평균값만 사용해 탐색 노이즈를 제거했습니다.
- 관측 노이즈, 외부 밀기, 커리큘럼을 껐습니다.
- 정지, 전진 0.8 m/s, 옆걸음 0.4 m/s, 회전 0.8 rad/s를 각각 256개 환경에서 20초간 실행했습니다.
- 6개 모델 모두 같은 초기 상태에서 시작했습니다.
- 넘어짐은 처음부터 세고, 나머지 지표는 처음 2초를 제외했습니다.

## 상세 결과

![평가 그래프](results/ab_comparison.png)

### 학습 seed별 (명령 4개 평균)

| 그룹 | seed | 선속도 오차 | 회전 오차 | action 변화량 | 관절 가속도 RMS | 탐색 노이즈 std |
|---|---|---|---|---|---|---|
| A | 42 | 0.0893 | 0.0649 | 0.347 | 27.7 | 0.271 |
| A | 43 | 0.0822 | 0.0661 | 0.353 | 29.2 | 0.269 |
| A | 44 | 0.0852 | 0.0660 | 0.354 | 29.3 | 0.262 |
| B | 42 | 0.0847 | 0.0642 | 0.729 | 31.2 | 0.399 |
| B | 43 | 0.0844 | 0.0770 | 0.700 | 29.5 | 0.393 |
| B | 44 | 0.0836 | 0.0761 | 0.678 | 30.2 | 0.398 |

### 명령별 (학습 seed 3개 평균)

| 명령 | action 변화량 (A) | action 변화량 (B) | 관절 가속도 RMS (A) | 관절 가속도 RMS (B) |
|---|---|---|---|---|
| 정지 | 0.000 | 0.000 | 2.3 | 2.1 |
| 전진 | 0.629 | 1.131 | 51.7 | 50.8 |
| 옆걸음 | 0.424 | 0.886 | 32.3 | 35.3 |
| 회전 | 0.353 | 0.791 | 28.5 | 33.0 |

action 변화량은 움직이는 명령 3개에서 모든 seed가 같은 방향으로 커졌습니다. 관절 가속도는 옆걸음과 회전에서 seed 3개 모두 커졌고, 정지와 전진에서는 평균 기준으로 커지지 않았습니다.

### 학습 중 지표와 비교

| 지표 | 학습 중 (마지막 100 iteration) | 노이즈를 끈 평가 |
|---|---|---|
| 회전 속도 오차 | B가 +22% | B가 +10% |
| action 변화량 | B가 2.9배 | B가 2.0배 |

학습된 탐색 노이즈 std는 B(0.397)가 A(0.267)보다 약 1.5배 컸습니다. 학습 중 지표에는 이 노이즈가 포함되므로 차이가 더 크게 나타난 것으로 해석했습니다. 다만 두 값은 명령 분포와 환경 설정도 다릅니다.

## 한계

- 학습 seed가 그룹당 3개라서 회전 오차의 차이는 확정할 수 없습니다.
- weight를 두 값만 비교했습니다.
- 평지에서 고정된 명령 4개로만 평가했고, 외란과 관측 노이즈는 넣지 않았습니다.
- 실제 로봇에서는 검증하지 않았습니다.

## 재현 방법

[cyclo_mjlab](https://github.com/ROBOTIS-GIT/cyclo_mjlab)을 위 커밋으로 받아 Docker 환경을 만든 뒤, 컨테이너의 `/workspace/cyclo_mjlab`에서 실행합니다.

```bash
# A: 기본값 (seed를 42, 43, 44로 바꿔 실행)
python scripts/reinforcement_learning/train.py Cyclo-Velocity-Flat-K1-Rev2-v0 \
  --env.scene.num-envs 4096 --agent.max-iterations 3000 --agent.seed 42 \
  --agent.logger tensorboard

# B: weight만 -0.02로 변경
python scripts/reinforcement_learning/train.py Cyclo-Velocity-Flat-K1-Rev2-v0 \
  --env.scene.num-envs 4096 --agent.max-iterations 3000 --agent.seed 42 \
  --agent.logger tensorboard --env.rewards.action-rate-l2.weight -0.02
```

평가할 때는 이 저장소의 `scripts/*.py`를 cyclo_mjlab의 `logs/eval/`에 복사하고, 스크립트 안의 실행 폴더 이름을 자신의 것으로 바꿉니다.

```bash
python logs/eval/eval_deterministic.py
```

## 파일

- `scripts/run_baseline.sh`, `scripts/run_sweep.sh`: 학습에 사용한 스크립트
- `scripts/eval_deterministic.py`: 평가
- `scripts/plot_eval.py`, `scripts/render_videos.py`: 그래프와 영상
- `results/eval_results.json`: 평가 원자료

## 출처

학습 환경과 K1 모델은 ROBOTIS의 [cyclo_mjlab](https://github.com/ROBOTIS-GIT/cyclo_mjlab)(Apache License 2.0)을 사용했습니다.

## 도구 사용

실험 실행과 평가·그래프 스크립트 작성, 문서 정리에 AI 도구(Claude, Claude Code)를 사용했습니다.

## 그 밖의 로봇 경험

### 2관절 매니퓰레이터의 정역학 시뮬레이션 (Gazebo, ROS 2, 로봇역학 수업 과제)

코드와 실행 방법: [doyoonmin/rrbot-static-equilibrium](https://github.com/doyoonmin/rrbot-static-equilibrium)

![매니퓰레이터](media/manipulator.webp)

로봇이 홈 위치에서 1 kg 상자까지 이동한 뒤, 상자에 닿은 상태에서 힘의 평형을 유지하는 시뮬레이션입니다. 고정된 기둥(1.9 m) 위에 회전 관절 2개와 링크 2개(0.9 m, 0.5 m)로 된 팔을 SDF로 모델링했습니다. 관절 토크는 ROS 2 노드에서 직접 계산(PD 제어 + 중력 보상, 접촉 후에는 Jᵀ F + 중력 보상)해 `ros2_control`의 effort controller(`update_rate` 100 Hz)로 보냈습니다.

| 단계 | 시간 | 제어 |
|---|---|---|
| 1. 상자 위로 접근 | 0–3초 | 코사인 보간 관절 궤적 + PD 제어 + 중력 보상 |
| 2. 상자 옆면에 밀착 | 3–6초 | 같은 방식으로 팔을 펴며 접촉 |
| 3. 정적 평형 유지 | 6초 이후 | τ = Jᵀ F (수평 2 N) + 중력 보상, 상자는 정지 상태 유지 |

### LiDAR와 초음파 센서로 유리창을 감지하는 모바일 로봇 (창의전공설계 팀 프로젝트)

- RPLiDAR A1과 초음파 센서의 거리 차이로 유리창을 판별하고, 칼만 필터로 거리를 보정해 정지와 주행을 결정 (Raspberry Pi, Arduino)
- 결과를 한국전자통신학회 2026 봄철 종합학술대회 논문집에 게재
