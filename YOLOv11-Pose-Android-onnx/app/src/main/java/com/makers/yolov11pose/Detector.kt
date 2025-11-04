package com.makers.yolov11pose

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import android.os.SystemClock
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

/**
 * Detector that supports both old detection (box) API and the new pose ONNX model.
 *
 * Keeps constructor signature compatible with older code:
 *   Detector(context, modelPath, labelPath, listener)
 *
 * It will run the pose model and return List<BoundingBox> on onDetect(...).
 * If keypoints are present, they are attached in boundingBox.pose as Array<FloatArray>
 * where each FloatArray = [x, y, conf] in detector input coordinates (0..inputSize).
 */
class Detector(
    private val context: Context,
    private val modelPath: String,
    // keep labelPath for compatibility (unused for pose but harmless)
    private val labelPath: String?,
    private val detectorListener: DetectorListener
) {
    private val inputSize = 640
    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null

    @Volatile
    var isBusy = false
        private set

    companion object {
        private const val TAG = "Detector"
        private const val CONF_THRESHOLD = 0.2f
        private const val IOU_THRESHOLD = 0.4f
    }

    fun setup() {
        try {
            env = OrtEnvironment.getEnvironment()
            val outFile = File(context.filesDir, modelPath)
            if (!outFile.exists()) {
                context.assets.open(modelPath).use { inp ->
                    FileOutputStream(outFile).use { out -> inp.copyTo(out) }
                }
            }
            session = env!!.createSession(outFile.readBytes())
            Log.i(TAG, "Model loaded: $modelPath")
        } catch (e: Exception) {
            Log.e(TAG, "Setup failed", e)
        }
    }

    fun detect(bitmap: Bitmap) {
        if (isBusy) return
        isBusy = true

        val sess = session
        val envLocal = env
        if (sess == null || envLocal == null) {
            isBusy = false
            return
        }

        var inputTensor: OnnxTensor? = null
        var results: OrtSession.Result? = null

        try {
            // --- Preprocess ---
            val scaled = Bitmap.createScaledBitmap(bitmap, inputSize, inputSize, true)
            val pxCount = inputSize * inputSize
            val pixels = IntArray(pxCount)
            scaled.getPixels(pixels, 0, inputSize, 0, 0, inputSize, inputSize)

            val byteBuf = ByteBuffer.allocateDirect(1 * 3 * inputSize * inputSize * 4)
                .order(ByteOrder.nativeOrder())
            val fb = byteBuf.asFloatBuffer()

            // Fill in CHW order
            for (c in 0 until 3) {
                when (c) {
                    0 -> for (i in 0 until pxCount) fb.put(((pixels[i] shr 16) and 0xFF) / 255f)
                    1 -> for (i in 0 until pxCount) fb.put(((pixels[i] shr 8) and 0xFF) / 255f)
                    else -> for (i in 0 until pxCount) fb.put((pixels[i] and 0xFF) / 255f)
                }
            }
            fb.rewind()

            inputTensor = OnnxTensor.createTensor(envLocal, fb, longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong()))

            val start = SystemClock.uptimeMillis()
            results = sess.run(mapOf("images" to inputTensor))
            val inferenceTime = SystemClock.uptimeMillis() - start

            val raw = results[0].value
            val pred = extractOutput(raw)

            if (pred.isEmpty()) {
                detectorListener.onEmptyDetect()
                isBusy = false
                return
            }

            val boxes = mutableListOf<BoundingBox>()

            for (row in pred) {
                if (row.size < 56) continue
                val conf = row[4]
                if (conf < CONF_THRESHOLD) continue

                val cx = row[0]
                val cy = row[1]
                val w = row[2]
                val h = row[3]

                // --- Handle normalized or pixel coordinates automatically ---
                var left = cx - w / 2f
                var top = cy - h / 2f
                var right = cx + w / 2f
                var bottom = cy + h / 2f

                // If coordinates look normalized (0–1 range), scale up
                if (right <= 1.01f && bottom <= 1.01f) {
                    left *= inputSize
                    top *= inputSize
                    right *= inputSize
                    bottom *= inputSize
                }

                // Clamp inside bounds
                left = left.coerceIn(0f, inputSize.toFloat())
                top = top.coerceIn(0f, inputSize.toFloat())
                right = right.coerceIn(0f, inputSize.toFloat())
                bottom = bottom.coerceIn(0f, inputSize.toFloat())

                // --- Keypoints ---
                val kpts = Array(17) { FloatArray(3) }
                for (i in 0 until 17) {
                    var kx = row[5 + i * 3]
                    var ky = row[5 + i * 3 + 1]
                    val kc = row[5 + i * 3 + 2]

                    // Scale normalized keypoints if needed
                    if (kx <= 1.01f && ky <= 1.01f) {
                        kx *= inputSize
                        ky *= inputSize
                    }

                    kx = kx.coerceIn(0f, inputSize.toFloat())
                    ky = ky.coerceIn(0f, inputSize.toFloat())

                    kpts[i][0] = kx
                    kpts[i][1] = ky
                    kpts[i][2] = kc
                }

                val normLeft = (left / inputSize).coerceIn(0f, 1f)
                val normTop = (top / inputSize).coerceIn(0f, 1f)
                val normRight = (right / inputSize).coerceIn(0f, 1f)
                val normBottom = (bottom / inputSize).coerceIn(0f, 1f)
                val bw = (normRight - normLeft).coerceAtLeast(0f)
                val bh = (normBottom - normTop).coerceAtLeast(0f)
                val bcx = (normLeft + normRight) / 2f
                val bcy = (normTop + normBottom) / 2f

                boxes.add(
                    BoundingBox(
                        x1 = normLeft,
                        y1 = normTop,
                        x2 = normRight,
                        y2 = normBottom,
                        w = bw,
                        h = bh,
                        cx = bcx,
                        cy = bcy,
                        cnf = conf,
                        cls = -1,
                        clsName = "person",
                        pose = kpts
                    )
                )
            }

            if (boxes.isEmpty()) {
                detectorListener.onEmptyDetect()
            } else {
                val finalBoxes = nmsNormalized(boxes, IOU_THRESHOLD)
                detectorListener.onDetect(finalBoxes, inferenceTime)
            }

        } catch (e: Exception) {
            Log.e(TAG, "Detection failed", e)
            detectorListener.onEmptyDetect()
        } finally {
            try { inputTensor?.close() } catch (_: Exception) {}
            try { results?.close() } catch (_: Exception) {}
            isBusy = false
        }
    }

    // Very simple NMS over normalized boxes contained in BoundingBox.x1...x2
    private fun nmsNormalized(boxes: List<BoundingBox>, iouThresh: Float): List<BoundingBox> {
        val sorted = boxes.sortedByDescending { it.cnf }.toMutableList()
        val keep = mutableListOf<BoundingBox>()
        while (sorted.isNotEmpty()) {
            val cur = sorted.removeAt(0)
            keep.add(cur)
            val iter = sorted.iterator()
            while (iter.hasNext()) {
                val other = iter.next()
                if (iouNorm(cur, other) > iouThresh) iter.remove()
            }
        }
        return keep
    }

    private fun iouNorm(a: BoundingBox, b: BoundingBox): Float {
        val l = max(a.x1, b.x1)
        val t = max(a.y1, b.y1)
        val r = min(a.x2, b.x2)
        val bo = min(a.y2, b.y2)
        val inter = max(0f, r - l) * max(0f, bo - t)
        val union = (a.w * a.h) + (b.w * b.h) - inter
        return if (union > 0f) inter / union else 0f
    }

    // Robust output extractor: handles (1,8400,56) or (1,56,8400) etc.
    private fun extractOutput(outputRaw: Any?): Array<FloatArray> {
        if (outputRaw == null) return emptyArray()
        try {
            when (outputRaw) {
                is Array<*> -> {
                    val first = outputRaw.firstOrNull()
                    when (first) {
                        is FloatArray -> {
                            // Probably Array<FloatArray> already shaped (N,56)
                            val list = outputRaw.filterIsInstance<FloatArray>()
                            return list.toTypedArray()
                        }
                        is Array<*> -> {
                            // e.g., (1,56,8400) -> first = Array<FloatArray> of size 56
                            val inner = first.filterIsInstance<FloatArray>()
                            if (inner.isEmpty()) return emptyArray()
                            val rows = inner[0].size // e.g., 8400
                            val cols = inner.size    // e.g., 56
                            val transposed = Array(rows) { FloatArray(cols) }
                            for (i in 0 until rows) {
                                for (j in 0 until cols) {
                                    transposed[i][j] = inner[j][i]
                                }
                            }
                            return transposed
                        }
                        else -> {
                            // unknown structure
                        }
                    }
                }
                is FloatArray -> {
                    return arrayOf(outputRaw)
                }
            }
        } catch (e: Exception) {
            Log.e(TAG, "extractOutput error", e)
        }
        return emptyArray()
    }

    fun clear() {
        try {
            session?.close(); session = null
            env?.close(); env = null
        } catch (e: Exception) {
            Log.e(TAG, "clear error", e)
        }
    }

    interface DetectorListener {
        fun onEmptyDetect()
        fun onDetect(boundingBoxes: List<BoundingBox>, inferenceTime: Long)
    }
}
