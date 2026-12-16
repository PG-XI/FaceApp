package com.example.faceapp.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import com.example.faceapp.detect.Detection
import kotlin.math.max

/**
 * 覆盖层：把“正立图像坐标系”下的检测结果映射到 PreviewView 的显示位置。
 * 假设 PreviewView 默认 FILL_CENTER（铺满裁切）且前摄预览水平镜像。
 */
class OverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    var imageWidth: Int = 640
    var imageHeight: Int = 480
    var mirror: Boolean = true

    private var detections: List<Detection> = emptyList()
    private val density = resources.displayMetrics.density

    private val boxPaint = Paint().apply {
        color = 0xFF5AB0FF.toInt()
        style = Paint.Style.STROKE
        strokeWidth = 3f * density
    }

    private val keyPaint = Paint().apply {
        color = 0xFFFFD166.toInt()
        style = Paint.Style.FILL
    }

    private val textPaint = Paint().apply {
        color = 0xFFEAF3FF.toInt()
        textSize = 14f * density
        setShadowLayer(3f * density, 0f, 1f * density, 0xCC000000.toInt())
    }

    fun setDetections(list: List<Detection>) {
        detections = list
        invalidate()
    }

    fun clearDetections() {
        detections = emptyList()
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (detections.isEmpty()) return

        val iw = imageWidth.toFloat()
        val ih = imageHeight.toFloat()
        val scale = max(width / iw, height / ih)
        val dx = (width - iw * scale) / 2f
        val dy = (height - ih * scale) / 2f

        fun mapX(x: Float) = dx + (if (mirror) iw - 1 - x else x) * scale
        fun mapY(y: Float) = dy + y * scale

        for (d in detections) {
            val r = d.rect
            val left = minOf(mapX(r.left), mapX(r.right))
            val right = maxOf(mapX(r.left), mapX(r.right))
            canvas.drawRect(left, mapY(r.top), right, mapY(r.bottom), boxPaint)
            for (p in d.landmarks) {
                canvas.drawCircle(mapX(p.x), mapY(p.y), 4f * density, keyPaint)
            }
            canvas.drawText("%.2f".format(d.score), left, mapY(r.top) - 4f * density, textPaint)
        }
    }
}