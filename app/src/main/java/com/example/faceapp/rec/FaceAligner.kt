package com.example.faceapp.rec

import android.graphics.Bitmap
import android.graphics.PointF
import kotlin.math.floor

/**
 * 5 点人脸对齐（ArcFace 标准模板，与 tools/test_models.py 的 umeyama 一致）：
 * 最小二乘相似变换（缩放+旋转+平移），再双线性采样到 112x112，越界补黑。
 */
object FaceAligner {
    private val ARC_DST = floatArrayOf(
        38.2946f, 51.6963f, 73.5318f, 51.5014f, 56.0252f, 71.7366f,
        41.5493f, 92.3655f, 70.7299f, 92.2041f
    )
    const val SIZE = 112

    /** 返回 [a, -b, tx, b, a, ty]，使 ARC_DST ≈ M · src */
    fun similarityTransform(src: List<PointF>): FloatArray {
        var sx = 0f; var sy = 0f; var dx = 0f; var dy = 0f
        for (i in 0 until 5) {
            sx += src[i].x; sy += src[i].y
            dx += ARC_DST[i * 2]; dy += ARC_DST[i * 2 + 1]
        }
        sx /= 5f; sy /= 5f; dx /= 5f; dy /= 5f
        var numA = 0f; var numB = 0f; var den = 0f
        for (i in 0 until 5) {
            val px = src[i].x - sx; val py = src[i].y - sy
            val qx = ARC_DST[i * 2] - dx; val qy = ARC_DST[i * 2 + 1] - dy
            numA += px * qx + py * qy
            numB += px * qy - py * qx
            den += px * px + py * py
        }
        if (den < 1e-6f) return floatArrayOf(1f, 0f, dx - sx, 0f, 1f, dy - sy)
        val a = numA / den
        val b = numB / den
        val tx = dx - (a * sx - b * sy)
        val ty = dy - (b * sx + a * sy)
        return floatArrayOf(a, -b, tx, b, a, ty)
    }

    fun align(src: Bitmap, landmarks: List<PointF>): Bitmap {
        val m = similarityTransform(landmarks)
        val a = m[0]; val nb = m[1]; val tx = m[2]; val b = m[3]; val ty = m[5]
        val det = a * a + b * b
        val sw = src.width
        val sh = src.height
        val pixels = IntArray(sw * sh)
        src.getPixels(pixels, 0, sw, 0, 0, sw, sh)
        val out = IntArray(SIZE * SIZE)
        for (v in 0 until SIZE) {
            for (u in 0 until SIZE) {
                val du = u - tx
                val dv = v - ty
                // 逆变换: [[a, -b],[b, a]]^-1 = [[a, b],[-b, a]] / det
                val fx = (a * du + b * dv) / det
                val fy = (-b * du + a * dv) / det
                val x0 = floor(fx).toInt()
                val y0 = floor(fy).toInt()
                val wx = fx - x0
                val wy = fy - y0
                var r = 0f; var g = 0f; var bl = 0f
                // 双线性采样，越界视为 0（黑边）
                if (x0 in 0 until sw && y0 in 0 until sh) {
                    val p = pixels[y0 * sw + x0]; val wt = (1 - wx) * (1 - wy)
                    r += ((p shr 16) and 0xFF) * wt; g += ((p shr 8) and 0xFF) * wt; bl += (p and 0xFF) * wt
                }
                if (x0 + 1 in 0 until sw && y0 in 0 until sh) {
                    val p = pixels[y0 * sw + x0 + 1]; val wt = wx * (1 - wy)
                    r += ((p shr 16) and 0xFF) * wt; g += ((p shr 8) and 0xFF) * wt; bl += (p and 0xFF) * wt
                }
                if (x0 in 0 until sw && y0 + 1 in 0 until sh) {
                    val p = pixels[(y0 + 1) * sw + x0]; val wt = (1 - wx) * wy
                    r += ((p shr 16) and 0xFF) * wt; g += ((p shr 8) and 0xFF) * wt; bl += (p and 0xFF) * wt
                }
                if (x0 + 1 in 0 until sw && y0 + 1 in 0 until sh) {
                    val p = pixels[(y0 + 1) * sw + x0 + 1]; val wt = wx * wy
                    r += ((p shr 16) and 0xFF) * wt; g += ((p shr 8) and 0xFF) * wt; bl += (p and 0xFF) * wt
                }
                out[v * SIZE + u] = (0xFF shl 24) or
                        (r.toInt().coerceIn(0, 255) shl 16) or
                        (g.toInt().coerceIn(0, 255) shl 8) or
                        bl.toInt().coerceIn(0, 255)
            }
        }
        return Bitmap.createBitmap(out, SIZE, SIZE, Bitmap.Config.ARGB_8888)
    }
}