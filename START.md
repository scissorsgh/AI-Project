# 녹화 강의 AI

RunPod Terminal에서 저장소를 복제하고 데이터 ZIP 두 개를 푼 다음 설치하세요.

```bash
git clone https://github.com/scissorsgh/AI-Project.git /workspace/lecture_ai_final
cd /workspace/lecture_ai_final
unzip -n person_data.zip
unzip -n board_data.zip
bash setup.sh
```

설치에는 패키지 다운로드를 위한 인터넷 연결이 필요합니다. 서버에서 CUDA 연산이 되는 PyTorch가 있으면 이를 사용하고, 검사에 실패하면 CUDA 12.8용 PyTorch와 TorchVision 설치를 시도합니다. 설치가 중간에 끊기면 해당 폴더에서 bash setup.sh를 다시 실행하세요. 마지막에 ‘준비 완료’가 표시되어야 합니다.

JupyterLab에서 lecture_ai_final 폴더를 열고 Python 3 (ipykernel)을 선택하세요. 노트북 셀을 위에서부터 Shift+Enter로 실행합니다. 노트북이 학습 코드를 전용 환경에서 호출합니다.

- **01_person.ipynb**는 강사의 몸·팔 윤곽을 학습합니다. Open Images 사진 416장과 YOLOv8s-seg 초기 가중치를 포함합니다. 첫 시험은 3 epoch입니다. 결과는 runs/person_…/weights/best.pt입니다.
- **02_board.ipynb**는 가려진 판서의 픽셀을 추정합니다. 학습·검증·테스트용 입력/가림/정답 616쌍을 포함합니다. 첫 시험은 3 epoch이며 결과는 runs/board_…/board_inpaint.pt입니다.
- **03_video.ipynb**는 짧은 녹화본으로 강사를 켜고 끄는 결과를 만듭니다. lecture.mp4라는 이름으로 이 폴더에 영상을 올리세요. 기본값으로 앞뒤 프레임의 판서가 일치하는 위치만 채우고 미확인은 빗금으로 표시합니다. 사람 모델 경로와 선택적인 판서 모델 경로를 직접 지정할 수 있습니다. 검출 셀은 최대 80프레임을 처리하며, 복원 셀만 다시 실행하면 저장된 사람 마스크를 재사용합니다.

학습은 각각 독립적입니다. GPU 한 장에서는 한 번에 한 노트북을 실행하세요. CUDA 메모리가 부족하면 학습 셀의 배치를 4로 낮추세요. 영상 결과의 player.html과 MP4 두 개는 같은 폴더에 저장해 재생하세요.

데이터 파일은 data/person 및 data/board 아래에 있습니다. 분할과 출처는 각 SOURCE.txt 및 저작자 목록을 확인하세요. 판서 자료에는 실제 사진 6장의 부분 이미지와 MathWriting 손글씨로 합성한 장면이 포함됩니다. 현장 성능을 확인하려면 회전 웹캠으로 촬영한 한글 강의에서 강사의 팔 윤곽과 수식의 가는 획을 직접 대조하세요.

PC 녹화 및 아두이노 연동 코드는 camera 폴더에 있습니다. 서버에서 녹화본으로 학습과 복원을 시험할 때 아두이노 연결은 필요하지 않습니다.
