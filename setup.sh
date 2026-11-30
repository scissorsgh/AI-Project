#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv --system-site-packages .venv
PY=.venv/bin/python
if ! "$PY" -c 'import torch, torchvision; assert tuple(map(int,torch.__version__.split(".")[:2])) >= (2,5); assert torch.ones(1,device="cuda").sum().item()==1; torchvision.ops.nms(torch.zeros((1,4),device="cuda"),torch.ones(1,device="cuda"),0.5)'; then
  "$PY" -m pip install --upgrade torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
fi
"$PY" -m pip install -r src/requirements.txt
"$PY" src/check_server.py
"$PY" src/check_alignment.py
echo '준비 완료. JupyterLab에서 01_person.ipynb 또는 02_board.ipynb를 여세요.'
