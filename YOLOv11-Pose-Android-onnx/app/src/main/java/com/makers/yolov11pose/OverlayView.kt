package com.makers.yolov11pose

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View

class OverlayView(context: Context?, attrs: AttributeSet?) : View(context, attrs) {

    private var results: MutableList<BoundingBox> = mutableListOf()
    private val boxPaint = Paint()
    private val keypointPaint = Paint()
    private val linePaint = Paint()

    private var overlayWidth = 0
    private var overlayHeight = 0

    // COCO skeleton pairs (17 keypoints: 0–16)
    private val skeletonPairs = arrayOf(
        intArrayOf(5, 7),  // left arm
        intArrayOf(7, 9),
        intArrayOf(6, 8),  // right arm
        intArrayOf(8, 10),
        intArrayOf(5, 6),  // shoulders
        intArrayOf(11, 12),// hips
        intArrayOf(5, 11), // left body
        intArrayOf(6, 12), // right body
        intArrayOf(11, 13),// left leg
        intArrayOf(13, 15),
        intArrayOf(12, 14),// right leg
        intArrayOf(14, 16)
    )

    init {
        initPaints()
    }

    private fun initPaints() {
        // Box
        boxPaint.color = Color.argb(200, 0, 255, 0)
        boxPaint.strokeWidth = 4f
        boxPaint.style = Paint.Style.STROKE
        boxPaint.isAntiAlias = true

        // Keypoints
        keypointPaint.style = Paint.Style.FILL
        keypointPaint.strokeWidth = 6f
        keypointPaint.isAntiAlias = true

        // Skeleton lines
        linePaint.strokeWidth = 4f
        linePaint.style = Paint.Style.STROKE
        linePaint.isAntiAlias = true
    }

    fun clear() {
        results.clear()
        invalidate()
    }

    fun setOverlaySize(width: Int, height: Int) {
        overlayWidth = width
        overlayHeight = height
    }

    fun setResults(boxes: List<BoundingBox>) {
        results.clear()
        if (boxes.isNotEmpty()) {
            results.addAll(boxes)
        }
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (results.isEmpty()) return

        // Calculate proper scaling factors
        val scaleX = width.toFloat() / (overlayWidth.takeIf { it > 0 } ?: width)
        val scaleY = height.toFloat() / (overlayHeight.takeIf { it > 0 } ?: height)

        for (box in results) {
            // --- Draw bounding box ---
            canvas.drawRect(
                box.x1 * scaleX,
                box.y1 * scaleY,
                box.x2 * scaleX,
                box.y2 * scaleY,
                boxPaint
            )

            val pose = box.pose ?: continue
            if (pose.size < 17) continue

            // --- Draw skeleton lines ---
            for (pair in skeletonPairs) {
                val kp1 = pose[pair[0]]
                val kp2 = pose[pair[1]]
                if (kp1[2] < 0.2f || kp2[2] < 0.2f) continue

                linePaint.color = getColorForIndex(pair[0])
                canvas.drawLine(
                    kp1[0] * scaleX,
                    kp1[1] * scaleY,
                    kp2[0] * scaleX,
                    kp2[1] * scaleY,
                    linePaint
                )
            }

            // --- Draw keypoints ---
            for ((i, kp) in pose.withIndex()) {
                if (kp[2] < 0.2f) continue
                keypointPaint.color = getColorForIndex(i)
                canvas.drawCircle(
                    kp[0] * scaleX,
                    kp[1] * scaleY,
                    4f,
                    keypointPaint
                )
            }
        }
    }

    private fun getColorForIndex(i: Int): Int {
        val colors = listOf(
            Color.RED, Color.GREEN, Color.BLUE,
            Color.CYAN, Color.MAGENTA, Color.YELLOW,
            Color.WHITE, Color.LTGRAY, Color.rgb(255, 128, 0),
            Color.rgb(128, 0, 255), Color.rgb(0, 255, 128),
            Color.rgb(255, 0, 128), Color.rgb(128, 255, 0),
            Color.rgb(0, 128, 255), Color.rgb(255, 255, 0),
            Color.rgb(0, 255, 255), Color.rgb(255, 0, 255)
        )
        return colors[i % colors.size]
    }
}
