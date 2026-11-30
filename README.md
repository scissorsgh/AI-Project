# AI 강사 추적과 판서 복원

녹화용 PC는 Arduino Uno, MG996R 서보 2개와 USB 웹캠으로 강사를 따라가며 촬영합니다. 녹화본은 사람 윤곽을 검출하고 앞뒤 프레임을 정렬해 판서를 복원합니다.

## RunPod에서 시작

GitHub의 파일 크기 제한에 맞추어 데이터셋을 두 개의 ZIP으로 나누었습니다. 저장소를 /workspace/lecture_ai_final에 복제하고 다음 명령을 실행합니다.

~~~bash
git clone https://github.com/scissorsgh/AI-Project.git /workspace/lecture_ai_final
cd /workspace/lecture_ai_final
unzip -n person_data.zip
unzip -n board_data.zip
bash setup.sh
~~~

01_person.ipynb는 사람 모델, 02_board.ipynb는 판서 모델을 각각 학습합니다. 03_video.ipynb로 녹화본을 처리합니다. 아두이노 제작은 아두이노_회전웹캠_제작_가이드.md를 보세요.

## 저장소에 올리는 파일

수업 제출용 공개 저장소입니다. 실제 강의 녹화본과 개인 접속 정보는 포함하지 않습니다. 검토한 학습 데이터 ZIP 두 개와 YOLO 초기 가중치를 포함합니다. 실제 강의 녹화본, 학습 결과, 압축을 푼 데이터, 가상환경, 비밀키는 `.gitignore`로 제외합니다. 이미 Git으로 추적 중인 파일은 `.gitignore`만으로 제거되지 않으므로 업로드 전 `git status --short`로 목록을 확인하세요.

## 데이터 사용 조건

사람 사진의 원작자와 라이선스는 person_data.zip 안의 attribution.csv 및 SOURCE.txt에 있습니다. 판서 자료의 출처와 라이선스는 board_data.zip 안의 photo_credits.json 및 SOURCE.txt에 있습니다. MathWriting 파생 이미지에는 CC BY-NC-SA 4.0이 적용됩니다.
