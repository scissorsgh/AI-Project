# 복원 품질 개선 업데이트

이 업데이트는 기존 `best.pt`, `board_inpaint.pt`와 함께 사용할 수 있다. 단, 새 잔차형 판서 모델은 **다시 학습한 뒤** 생긴 가중치에만 적용된다.

## 지금 바로 영상에 적용할 개선

`03_video.ipynb`는 다음을 기본값으로 바꿨다.

- `evidence="either"`: 앞 또는 뒤 프레임 중 한 곳에서 판서가 보이면 실제 픽셀을 복사한다.
- `window_seconds=10`, `max_candidates=20`: 탐색 범위를 넓혀 강사가 지나간 뒤 드러난 판서를 더 많이 찾는다.
- 전체 영상은 `max_frames=0`으로 처리한다.

기존 영상의 결과와 비교할 때는 동일한 `lecture.mp4`로 실행하고, 결과의 `report.json`에서 `pixels_observed_from_video / pixels_removed` 비율이 늘었는지 확인한다. 장면 전환, 지운 판서, 카메라가 크게 이동한 지점은 `--cut-seconds`로 분리해야 이전 판서가 섞이지 않는다.

## 사람 분할 재학습

사람만 라벨링된 데이터는 YAML의 `names: {0: person}` 한 클래스가 맞다. COCO 80 클래스로 바꾸지 않는다. 새 설정은 사전학습 YOLOv8s-seg에 낮은 학습률(`lr0=0.00015`), 1 epoch warm-up, 앞 10개 레이어 고정, cosine schedule을 적용한다.

학습 완료 후에는 반드시 `01_person.ipynb` 마지막 셀에서 **test split**으로 기본 `yolov8s-seg.pt`와 새 `best.pt`를 비교한다. 새 모델의 mask mAP50-95가 기본 모델 0.802보다 높을 때만 영상용 모델로 교체한다. 낮으면 기본 모델을 채택하는 것이 올바른 결과다.

## 판서 채우기 재학습

새 모델은 입력 flat-fill에서 출발해 가려진 곳만 `delta`로 수정한다. 그래서 첫 step의 출력은 기준선과 같고, 기준선보다 실제로 좋아지는 방향만 학습한다.

- 40 epoch cosine learning rate
- 실제 photo 쌍 4배 오버샘플링
- 매 epoch마다 좌우 반전·미세 회전·이동·조명 증강
- flat-fill 대비 전체 MAE와 8px 경계 MAE 개선량으로 최선 가중치 선택

새 `board_inpaint.pt`가 나온 후 `02_board.ipynb`의 `split = "val"`로 설정을 정하고, 마지막에만 `split = "test"`로 바꾸어 결과를 기록한다. test 결과를 보고 다시 설정을 고르지 않는다.

## 주의

AI 채우기는 어느 프레임에도 보이지 않은 부분의 **추정**이며, 실제 판서를 증명하지 않는다. 발표에서는 다른 프레임에서 직접 복원한 비율과 AI 추정 영역을 구분해서 보여 준다.
