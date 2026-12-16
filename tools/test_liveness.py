# -*- coding: utf-8 -*-
"""Python 验证脚本：MiniFASNetV2 活体检测（W4 参考实现）

与后续 Kotlin 移植保持一致（参照 yakhyo/face-anti-spoofing onnx_inference.py）:
  检测框 xyxy -> xywh (x=int(x1), y=int(y1), w=int(x2-x1), h=int(y2-y1))
  scale = min((src_h-1)/box_h, (src_w-1)/box_w, 2.7)   # 浮点除法
  以框中心为中心外扩, 裁剪不超出图像边界 -> cv2.resize 到 80x80
  float32 原始 BGR 0~255, 不做归一化, HWC->CHW
  输出 3 类 logits -> softmax, argmax==1 为 Real, 其余 Fake

用法:
  python test_liveness.py                         # 跑 testdata/liveness 下 3 张图
  python test_liveness.py <img1> [img2 ...]
"""
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

from test_models import DET_MODEL, MODELS, SCRFD

LIVE_MODEL = os.path.join(MODELS, 'MiniFASNetV2.onnx')
CROP_SCALE = 2.7


class MiniFASNet:
    def __init__(self, model_path, scale=CROP_SCALE):
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        inp = self.session.get_inputs()[0]
        self.input_shape = inp.shape            # [batch, 3, 80, 80]
        self.input_hw = tuple(inp.shape[2:])    # (80, 80)
        self.scale = scale

    def crop_face(self, img_bgr, bbox_xyxy):
        src_h, src_w = img_bgr.shape[:2]
        x1, y1, x2, y2 = bbox_xyxy
        x, y = int(x1), int(y1)
        box_w = int(x2 - x1)
        box_h = int(y2 - y1)

        scale = min((src_h - 1) / box_h, (src_w - 1) / box_w, self.scale)
        new_w = box_w * scale
        new_h = box_h * scale
        cx = x + box_w / 2
        cy = y + box_h / 2

        cx1 = max(0, int(cx - new_w / 2))
        cy1 = max(0, int(cy - new_h / 2))
        cx2 = min(src_w - 1, int(cx + new_w / 2))
        cy2 = min(src_h - 1, int(cy + new_h / 2))

        cropped = img_bgr[cy1:cy2 + 1, cx1:cx2 + 1]
        # cv2.resize 尺寸参数是 (宽, 高)
        return cv2.resize(cropped, (self.input_hw[1], self.input_hw[0]))

    def preprocess(self, img_bgr, bbox_xyxy, normalize=False):
        face = self.crop_face(img_bgr, bbox_xyxy).astype(np.float32)
        if normalize:
            face = face / 255.0
        return face.transpose(2, 0, 1)[None]

    def predict(self, img_bgr, bbox_xyxy, normalize=False):
        blob = self.preprocess(img_bgr, bbox_xyxy, normalize=normalize)
        logits = self.session.run(self.output_names, {self.input_name: blob})[0]
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        idx = int(np.argmax(probs[0]))
        label = 'Real' if idx == 1 else 'Fake'
        return label, float(probs[0, idx]), probs[0]


def main():
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

    det = SCRFD(DET_MODEL)
    live = MiniFASNet(LIVE_MODEL)
    print('liveness model input:', live.input_shape, 'crop scale:', live.scale)

    liveness_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'testdata', 'liveness')
    args = sys.argv[1:]
    if not args:
        args = [os.path.join(liveness_dir, f) for f in
                ('image_T1.jpg', 'image_F1.jpg', 'image_F2.jpg')]

    for p in args:
        img = cv2.imread(p)
        if img is None:
            print('cannot read', p)
            continue
        dets, kpss = det.detect(img)
        print(f'[{os.path.basename(p)}] size={img.shape[1]}x{img.shape[0]} faces={len(dets)}')
        if len(dets) == 0:
            print('  no face detected, skip')
            continue
        # 与 Kotlin 一致: 取分数最高的人脸(检测已按 score 降序), bbox 为 xyxy
        bbox = dets[0][:4]
        t0 = time.perf_counter()
        label, score, probs = live.predict(img, bbox)
        ms = (time.perf_counter() - t0) * 1000
        print(f'  bbox=({bbox[0]:.1f},{bbox[1]:.1f},{bbox[2]:.1f},{bbox[3]:.1f}) '
              f'det_score={dets[0][4]:.3f}')
        print(f'  raw[0,255] -> {label} score={score:.4f} '
              f'probs={np.round(probs, 4).tolist()} time={ms:.1f} ms')
        # 对照: 若做 /255 归一化会怎样(仅用于确认模型实际期望的输入范围)
        label_n, score_n, probs_n = live.predict(img, bbox, normalize=True)
        print(f'  norm[/255] -> {label_n} score={score_n:.4f} '
              f'probs={np.round(probs_n, 4).tolist()}')


if __name__ == '__main__':
    main()