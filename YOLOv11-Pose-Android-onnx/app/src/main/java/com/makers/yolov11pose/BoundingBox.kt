// File: BoundingBox.kt (or wherever BoundingBox is defined)

package com.makers.yolov11pose

import android.graphics.RectF

data class BoundingBox(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val w: Float,
    val h: Float,
    val cx: Float,
    val cy: Float,
    val cnf: Float,
    val cls: Int = -1,
    val clsName: String = "",
    // NEW: optional pose keypoints: array of [x, y, conf] for each keypoint (17 points)
    // Coordinates are in detector input coordinate system (0..inputSize) — typically 640
    val pose: Array<FloatArray>? = null
)
