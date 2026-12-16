package com.example.faceapp.detect

import android.graphics.PointF
import android.graphics.RectF

data class Detection(
    val rect: RectF,
    val landmarks: List<PointF>,
    val score: Float
)
