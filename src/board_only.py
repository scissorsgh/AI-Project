"""Evaluate a board checkpoint or fill an explicitly supplied mask without running YOLO."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from board_model import inpaint_bgr, load_board_model
from board_pairs import BoardPairs
from train_models import epoch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task",required=True)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--pairs",type=Path,required=True)
    evaluate.add_argument("--split",choices=["val","test"],default="test")
    evaluate.add_argument("--batch",type=int,default=8)
    fill = sub.add_parser("fill")
    fill.add_argument("--input",type=Path,required=True)
    fill.add_argument("--mask",type=Path,required=True,help="White pixels are hidden and black pixels are observed")
    for cmd in (evaluate,fill):
        cmd.add_argument("--weights",type=Path,required=True)
        cmd.add_argument("--out",type=Path,required=True)
        cmd.add_argument("--device",default="cpu",help="cpu or cuda:0")
    args=p.parse_args()
    model=load_board_model(args.weights,args.device)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.task=="evaluate":
        scaler=torch.amp.GradScaler("cuda",enabled=args.device.startswith("cuda"))
        all_pairs=BoardPairs(args.pairs,args.split)
        out={}
        for kind in sorted({r["kind"] for r in all_pairs.rows}):
            ds=BoardPairs(args.pairs,args.split,kind)
            metrics=epoch(model,DataLoader(ds,batch_size=args.batch),None,scaler,args.device)
            out[kind]={"pairs":len(ds),**metrics}
        args.out.write_text(json.dumps(out,indent=2),encoding="utf-8")
        print(json.dumps(out,indent=2))
    else:
        with Image.open(args.input) as image, Image.open(args.mask) as cover:
            rgb=np.array(image.convert("RGB"))
            mask=np.array(cover.convert("L"))>127
        if rgb.shape[:2]!=mask.shape:
            p.error("Image and mask must have the same dimensions")
        if args.out.suffix.lower() != ".png":
            p.error("Use a .png output to preserve visible pixels exactly")
        bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        result=inpaint_bgr(bgr,mask,model,args.device)
        yy,xx=np.ogrid[:mask.shape[0],:mask.shape[1]]
        result[mask & ((xx+yy)%21==0)]=(65,165,220)
        Image.fromarray(cv2.cvtColor(result,cv2.COLOR_BGR2RGB)).save(args.out)
        print(f"Estimated pixels have an orange hatch: {args.out}")


if __name__=="__main__":
    main()
