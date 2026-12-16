# -*- coding: utf-8 -*-
"""Python 验证脚本：SCRFD 检测 + ArcFace 5点对齐/识别（W2 参考实现）

与后续 Kotlin 移植保持一致：
  检测输入: 640x640, RGB, (x-127.5)/128, 等比缩放后左上角补零
  检测解码: strides [8,16,32], 每中心 2 个锚点(中心重复2次), 阈值 0.5, NMS 0.4
  识别输入: 112x112, RGB, (x-127.5)/127.5, 5点相似变换(Umeyama)对齐

用法:
  python test_models.py                   # 跑 testdata/t1.jpg
  python test_models.py <img1> [img2 ...] # 跑指定图片
"""
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, '..', 'app', 'src', 'main', 'assets', 'models')
DET_MODEL = os.path.join(MODELS, 'det_500m.onnx')
REC_MODEL = os.path.join(MODELS, 'w600k_mbf.onnx')

ARC_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float64)


class SCRFD:
    def __init__(self, model_path, input_size=(640, 640)):
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.input_size = input_size  # (w, h)
        self.fmc = 3
        self.strides = [8, 16, 32]
        self.num_anchors = 2
        self.mean = 127.5
        self.std = 128.0
        self.det_thresh = 0.5
        self.nms_thresh = 0.4

    @staticmethod
    def _anchor_centers(h, w, stride, num_anchors):
        centers = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32)
        centers = (centers * stride).reshape(-1, 2)
        if num_anchors > 1:
            centers = np.stack([centers] * num_anchors, axis=1).reshape(-1, 2)
        return centers

    def detect(self, img_bgr):
        ih, iw = img_bgr.shape[:2]
        in_w, in_h = self.input_size
        im_ratio = ih / iw
        model_ratio = in_h / in_w
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = int(new_h / im_ratio)
        else:
            new_w = in_w
            new_h = int(new_w * im_ratio)
        det_scale = new_h / ih
        resized = cv2.resize(img_bgr, (new_w, new_h))
        canvas = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = resized
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / self.std, (in_w, in_h),
                                     (self.mean,) * 3, swapRB=True)
        outs = self.session.run(self.output_names, {self.input_name: blob})

        scores_l, bbox_l, kps_l = [], [], []
        for i, stride in enumerate(self.strides):
            scores = outs[i]              # (N, 1)
            bbox = outs[i + self.fmc] * stride      # (N, 4)
            kps = outs[i + self.fmc * 2] * stride   # (N, 10)
            h, w = in_h // stride, in_w // stride
            centers = self._anchor_centers(h, w, stride, self.num_anchors)
            pos = np.where(scores >= self.det_thresh)[0]
            if pos.size == 0:
                continue
            c = centers[pos]
            b = np.stack([c[:, 0] - bbox[pos, 0], c[:, 1] - bbox[pos, 1],
                          c[:, 0] + bbox[pos, 2], c[:, 1] + bbox[pos, 3]], axis=-1)
            k = []
            for j in range(0, 10, 2):
                k.append(c[:, 0] + kps[pos, j])
                k.append(c[:, 1] + kps[pos, j + 1])
            k = np.stack(k, axis=-1).reshape(-1, 5, 2)
            scores_l.append(scores[pos, 0])
            bbox_l.append(b)
            kps_l.append(k)

        if not scores_l:
            return (np.zeros((0, 5), np.float32),
                    np.zeros((0, 5, 2), np.float32))
        scores = np.concatenate(scores_l)
        bboxes = np.concatenate(bbox_l) / det_scale
        kpss = np.concatenate(kps_l) / det_scale
        order = np.argsort(-scores, kind='stable')
        scores, bboxes, kpss = scores[order], bboxes[order], kpss[order]
        dets = np.hstack([bboxes, scores[:, None]])
        keep = self._nms(dets)
        return dets[keep], kpss[keep]

    def _nms(self, dets):
        x1, y1, x2, y2 = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3]
        scores = dets[:, 4]
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = np.argsort(-scores, kind='stable')
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            inds = np.where(ovr <= self.nms_thresh)[0]
            order = order[inds + 1]
        return np.array(keep, dtype=int)


def umeyama(src, dst):
    """2D 相似变换(含缩放), 等价于 skimage SimilarityTransform().estimate(src, dst)，返回 2x3 矩阵。"""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    num, dim = src.shape
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean
    A = dst_demean.T @ src_demean / num
    d = np.ones((dim,), dtype=np.float64)
    if np.linalg.det(A) < 0:
        d[dim - 1] = -1
    T = np.eye(dim + 1, dtype=np.float64)
    U, S, V = np.linalg.svd(A)
    rank = np.linalg.matrix_rank(A)
    if rank == 0:
        return np.nan * T[:2]
    elif rank == dim - 1:
        if np.linalg.det(U) * np.linalg.det(V) > 0:
            T[:dim, :dim] = U @ V
        else:
            s = d[dim - 1]
            d[dim - 1] = -1
            T[:dim, :dim] = U @ np.diag(d) @ V
            d[dim - 1] = s
    else:
        T[:dim, :dim] = U @ np.diag(d) @ V
    scale = 1.0 / src_demean.var(axis=0).sum() * (S @ d)
    T[:dim, dim] = dst_mean - scale * (T[:dim, :dim] @ src_mean.T)
    T[:dim, :dim] *= scale
    return T[:2]


def norm_crop(img_bgr, lmk, size=112):
    M = umeyama(lmk, ARC_DST)
    warped = cv2.warpAffine(img_bgr, M, (size, size), borderValue=0.0)
    return warped, M


class ArcFace:
    def __init__(self, model_path):
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.mean = 127.5
        self.std = 127.5

    def get_feat(self, aligned_bgr):
        blob = cv2.dnn.blobFromImage(aligned_bgr, 1.0 / self.std, (112, 112),
                                     (self.mean,) * 3, swapRB=True)
        out = self.session.run(self.output_names, {self.input_name: blob})[0]
        return out.flatten()


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def run_one(det, rec, img_path, save_dir=None):
    img = cv2.imread(img_path)
    if img is None:
        print('cannot read', img_path)
        return None
    t0 = time.perf_counter()
    dets, kpss = det.detect(img)
    t1 = time.perf_counter()
    print(f'[{os.path.basename(img_path)}] size={img.shape[1]}x{img.shape[0]} '
          f'faces={len(dets)} det_time={(t1 - t0) * 1000:.1f} ms')
    for i, (d, k) in enumerate(zip(dets[:5], kpss[:5])):
        print(f'  face{i}: box=({d[0]:.1f},{d[1]:.1f},{d[2]:.1f},{d[3]:.1f}) '
              f'score={d[4]:.3f} kps={np.round(k, 1).tolist()}')
    if save_dir is not None:
        vis = img.copy()
        for d, k in zip(dets, kpss):
            cv2.rectangle(vis, (int(d[0]), int(d[1])), (int(d[2]), int(d[3])), (0, 255, 0), 3)
            for (x, y) in k:
                cv2.circle(vis, (int(x), int(y)), 8, (0, 255, 255), -1)
        base = os.path.splitext(os.path.basename(img_path))[0]
        cv2.imwrite(os.path.join(save_dir, base + '_det.jpg'), vis)
    if len(dets) == 0:
        return None
    aligned, M = norm_crop(img, kpss[0])
    proj = (M @ np.vstack([kpss[0].T, np.ones(5)])).T
    print(f'  align residual max={np.abs(proj - ARC_DST).max():.2f} px')
    t0 = time.perf_counter()
    emb = rec.get_feat(aligned)
    t1 = time.perf_counter()
    print(f'  embedding dim={emb.size} norm={np.linalg.norm(emb):.3f} '
          f'rec_time={(t1 - t0) * 1000:.1f} ms  first5={np.round(emb[:5], 4).tolist()}')
    if save_dir is not None:
        base = os.path.splitext(os.path.basename(img_path))[0]
        cv2.imwrite(os.path.join(save_dir, base + '_aligned.png'), aligned)
    return aligned, emb


def main():
    print('models:', os.path.abspath(DET_MODEL))
    det = SCRFD(DET_MODEL)
    rec = ArcFace(REC_MODEL)
    t1_path = os.path.join(ROOT, 'testdata', 't1.jpg')
    args = sys.argv[1:] or [t1_path]
    results = {}
    for p in args:
        results[p] = run_one(det, rec, p, save_dir=os.path.join(ROOT, 'testdata'))

    # 一致性检查: 同一张图缩到一半再走一遍完整流程, 两次对齐裁剪的 embedding 应高度相似
    if os.path.exists(t1_path):
        img = cv2.imread(t1_path)
        half = cv2.resize(img, None, fx=0.5, fy=0.5)
        dets, kpss = det.detect(half)
        if len(dets) > 0:
            aligned, _ = norm_crop(half, kpss[0])
            emb_half = rec.get_feat(aligned)
            emb_full = rec.get_feat(norm_crop(img, det.detect(img)[1][0])[0])
            print(f'[consistency] full-res vs half-res same face cosine={cosine(emb_full, emb_half):.4f}')
            # 自相似度应为 1
            print(f'[consistency] self cosine={cosine(emb_full, emb_full):.4f}')
        else:
            print('[consistency] half-res: no face detected')


if __name__ == '__main__':
    main()