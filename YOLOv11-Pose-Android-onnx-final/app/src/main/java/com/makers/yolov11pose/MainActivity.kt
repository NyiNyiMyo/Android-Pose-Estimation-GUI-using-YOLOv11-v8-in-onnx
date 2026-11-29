package com.makers.yolov11pose

// =====================================================================================
//  📟 Makers - YOLO Pose ONNX
//  Everything (ONNX detector, drawing, image/video/live logic, Compose UI) lives here.
//  Delete: Detector.kt, OverlayView.kt, BoundingBox.kt, Constants.kt, res/layout/activity_main.xml
// =====================================================================================

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.Manifest
import android.content.ContentValues
import android.content.Context
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas as AndroidCanvas
import android.graphics.Color as AColor
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.Toast
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.AspectRatio
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Autorenew
import androidx.compose.material.icons.rounded.Delete
import androidx.compose.material.icons.rounded.FlipCameraAndroid
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PhotoCamera
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Save
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.Videocam
import androidx.compose.material.icons.rounded.VideoLibrary
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.exifinterface.media.ExifInterface
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.math.min

// =====================================================================================
//  CONSTANTS
// =====================================================================================

private const val TAG = "MakersPose"
private const val APP_TITLE = "📟 Makers - YOLO Pose ONNX"
private const val MODEL_PATH = "yolo11n-pose.onnx"   // app/src/main/assets/
private const val INPUT_SIZE = 640
private const val DETECT_FLOOR = 0.10f               // detector keeps >= this; slider filters on top
private const val NMS_IOU = 0.45f
private const val KEYPOINT_VISIBLE = 0.2f            // same as your original keypoint threshold
private const val SAVE_FOLDER = "MakersPose"
private const val DROP_LATE_MS = 60L        // frame later than this behind the video clock => skipped
private const val VIDEO_MAX_DIM = 720       // decoded video frames are subsampled to this (model input is 640 anyway)

// UI palette
private val Ink = Color(0xFF0E1024)
private val Panel = Color(0xFF1A1D3F)
private val PanelHi = Color(0xFF252A57)
private val Muted = Color(0xFF9AA3D6)
private val Cyan = Color(0xFF2DD4F3)
private val Violet = Color(0xFF8B5CF6)
private val Pink = Color(0xFFFF5CA8)
private val Lime = Color(0xFFB6F23C)
private val Amber = Color(0xFFFFC53D)
private val Coral = Color(0xFFFF6B6B)

// =====================================================================================
//  DATA
// =====================================================================================

/** One person. All coordinates normalized 0..1 relative to the (upright) source frame. */
class Pose(
    val x1: Float, val y1: Float, val x2: Float, val y2: Float,
    val score: Float,
    /** 17 keypoints * [x, y, confidence] */
    val kpts: FloatArray
)

class Detections(val poses: List<Pose>, val frameW: Int, val frameH: Int, val inferMs: Long)

private class FrameSnap(val raw: Bitmap, val rotation: Int, val poses: List<Pose>)

enum class Mode(val label: String, val emoji: String) {
    IMAGE("Image", "🖼️"), VIDEO("Video", "🎬"), LIVE("Live", "📷")
}

enum class Level { INFO, OK, BUSY, WARN, ERROR }
enum class VideoState { NONE, PLAYING, PAUSED, STOPPED, ENDED }

class CamInfo(val id: String, val label: String, val front: Boolean)

/** What one mode currently shows. */
class Surface {
    var bitmap by mutableStateOf<Bitmap?>(null)
    var poses by mutableStateOf<List<Pose>>(emptyList())
    var frameW by mutableStateOf(0)
    var frameH by mutableStateOf(0)
    var fps by mutableStateOf(0f)
    var inferMs by mutableStateOf(0L)
    var mirror by mutableStateOf(false)
    var skipped by mutableStateOf(0)        // NEW: frames skipped to stay real-time
}

// =====================================================================================
//  ONNX DETECTOR  (YOLOv8 / YOLO11 pose, output [1, 56, 8400] or [1, 8400, 56])
// =====================================================================================

private class PoseDetector(context: Context) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var inputName = "images"
    var error: String? = null
        private set
    val ready: Boolean get() = session != null

    private val S = INPUT_SIZE
    private val letterBmp = Bitmap.createBitmap(S, S, Bitmap.Config.ARGB_8888)
    private val letterCanvas = AndroidCanvas(letterBmp)
    private val bmpPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val pixels = IntArray(S * S)
    private val inBuf = ByteBuffer.allocateDirect(3 * S * S * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val floatArr = FloatArray(3 * S * S)
    private val inv255 = 1f / 255f

    init {
        try {
            val bytes = context.assets.open(MODEL_PATH).use { it.readBytes() }
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(min(4, Runtime.getRuntime().availableProcessors()))
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val s = env.createSession(bytes, opts)
            inputName = s.inputNames.first()
            session = s
            Log.i(TAG, "Model loaded: $MODEL_PATH (input=$inputName)")
        } catch (e: Exception) {
            error = "Cannot load $MODEL_PATH: ${e.message}"
            Log.e(TAG, "Model load failed", e)
        }
    }

    /**
     * Runs the model on [src] after rotating it by [rotationDeg] (CameraX rotationDegrees).
     * The image is letterboxed (no stretching) and results are mapped back to normalized
     * coordinates of the rotated frame.
     */
    @Synchronized
    fun detect(src: Bitmap, rotationDeg: Int, minConf: Float): Detections? {
        val sess = session ?: return null
        val swap = rotationDeg % 180 != 0
        val fw = if (swap) src.height else src.width
        val fh = if (swap) src.width else src.height
        val scale = min(S.toFloat() / fw, S.toFloat() / fh)
        val padX = (S - fw * scale) / 2f
        val padY = (S - fh * scale) / 2f

        letterCanvas.drawColor(AColor.rgb(114, 114, 114))
        val m = Matrix().apply {
            postTranslate(-src.width / 2f, -src.height / 2f)
            postRotate(rotationDeg.toFloat())
            postScale(scale, scale)
            postTranslate(S / 2f, S / 2f)
        }
        letterCanvas.drawBitmap(src, m, bmpPaint)
        letterBmp.getPixels(pixels, 0, S, 0, 0, S, S)

        val n = S * S
        val arr = floatArr
        for (i in 0 until n) {
            val p = pixels[i]
            arr[i] = ((p shr 16) and 0xFF) * inv255
            arr[n + i] = ((p shr 8) and 0xFF) * inv255
            arr[2 * n + i] = (p and 0xFF) * inv255
        }
        inBuf.rewind()
        inBuf.put(arr)       // one bulk copy instead of 1.2M single puts
        inBuf.rewind()

        val t0 = SystemClock.uptimeMillis()
        return OnnxTensor.createTensor(env, inBuf, longArrayOf(1, 3, S.toLong(), S.toLong())).use { input ->
            sess.run(mapOf(inputName to input)).use { res ->
                val out = res[0] as OnnxTensor
                val ms = SystemClock.uptimeMillis() - t0
                val poses = parse(out.info.shape, out.floatBuffer, minConf, scale, padX, padY, fw, fh)
                Detections(poses, fw, fh, ms)
            }
        }
    }

    private fun parse(
        shape: LongArray, fb: java.nio.FloatBuffer, minConf: Float,
        scale: Float, padX: Float, padY: Float, fw: Int, fh: Int
    ): List<Pose> {
        if (shape.size < 3) return emptyList()
        val d1 = shape[1].toInt()
        val d2 = shape[2].toInt()
        val channelsFirst = d1 < d2
        val ch = if (channelsFirst) d1 else d2
        val n = if (channelsFirst) d2 else d1
        val nk = (ch - 5) / 3
        if (nk < 17) return emptyList()

        fun v(i: Int, c: Int): Float = if (channelsFirst) fb.get(c * n + i) else fb.get(i * ch + c)

        val cand = ArrayList<Int>()
        for (i in 0 until n) if (v(i, 4) >= minConf) cand.add(i)
        if (cand.isEmpty()) return emptyList()
        cand.sortByDescending { v(it, 4) }
        val top = if (cand.size > 300) cand.subList(0, 300) else cand

        // Some exports give normalized (0..1) values, most give 640-pixel values.
        var maxWh = 0f
        for (i in top) maxWh = max(maxWh, max(v(i, 2), v(i, 3)))
        val k = if (maxWh <= 2f) S.toFloat() else 1f

        fun nx(px: Float) = (((px * k) - padX) / scale / fw).coerceIn(0f, 1f)
        fun ny(py: Float) = (((py * k) - padY) / scale / fh).coerceIn(0f, 1f)

        val list = ArrayList<Pose>(top.size)
        for (i in top) {
            val cx = v(i, 0); val cy = v(i, 1); val w = v(i, 2); val h = v(i, 3)
            val kp = FloatArray(17 * 3)
            for (j in 0 until 17) {
                kp[j * 3] = nx(v(i, 5 + j * 3))
                kp[j * 3 + 1] = ny(v(i, 5 + j * 3 + 1))
                kp[j * 3 + 2] = v(i, 5 + j * 3 + 2)
            }
            list.add(Pose(nx(cx - w / 2f), ny(cy - h / 2f), nx(cx + w / 2f), ny(cy + h / 2f), v(i, 4), kp))
        }
        return nms(list)
    }

    private fun nms(list: MutableList<Pose>): List<Pose> {
        list.sortByDescending { it.score }
        val dead = BooleanArray(list.size)
        val keep = ArrayList<Pose>()
        for (i in list.indices) {
            if (dead[i]) continue
            keep.add(list[i])
            for (j in i + 1 until list.size) if (!dead[j] && iou(list[i], list[j]) > NMS_IOU) dead[j] = true
        }
        return keep
    }

    private fun iou(a: Pose, b: Pose): Float {
        val l = max(a.x1, b.x1); val t = max(a.y1, b.y1)
        val r = min(a.x2, b.x2); val bo = min(a.y2, b.y2)
        val inter = max(0f, r - l) * max(0f, bo - t)
        val union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
        return if (union > 0f) inter / union else 0f
    }

    fun close() {
        try { session?.close() } catch (_: Exception) {}
        session = null
    }
}

// =====================================================================================
//  DRAWING  (your skeleton + keypoint colors, shared by screen and saved images)
// =====================================================================================

private val SKELETON = arrayOf(
    intArrayOf(5, 7), intArrayOf(7, 9),        // left arm
    intArrayOf(6, 8), intArrayOf(8, 10),       // right arm
    intArrayOf(5, 6),                          // shoulders
    intArrayOf(11, 12),                        // hips
    intArrayOf(5, 11), intArrayOf(6, 12),      // body
    intArrayOf(11, 13), intArrayOf(13, 15),    // left leg
    intArrayOf(12, 14), intArrayOf(14, 16)     // right leg
)

private val KP_COLORS = intArrayOf(
    AColor.RED, AColor.GREEN, AColor.BLUE,
    AColor.CYAN, AColor.MAGENTA, AColor.YELLOW,
    AColor.WHITE, AColor.LTGRAY, AColor.rgb(255, 128, 0),
    AColor.rgb(128, 0, 255), AColor.rgb(0, 255, 128),
    AColor.rgb(255, 0, 128), AColor.rgb(128, 255, 0),
    AColor.rgb(0, 128, 255), AColor.rgb(255, 255, 0),
    AColor.rgb(0, 255, 255), AColor.rgb(255, 0, 255)
)

private class PoseRenderer {
    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; color = AColor.argb(200, 0, 255, 0)
    }
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE; strokeCap = Paint.Cap.ROUND
    }
    private val kpPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val tagPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = AColor.argb(215, 0, 255, 0) }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = AColor.rgb(10, 16, 30); typeface = Typeface.DEFAULT_BOLD
    }
    private val rect = RectF()

    /** Draws into the rectangle (left, top, w, h). [unit] = pixels per design unit (≈ 1dp). */
    fun draw(
        c: AndroidCanvas, poses: List<Pose>, conf: Float,
        left: Float, top: Float, w: Float, h: Float, unit: Float, mirror: Boolean
    ) {
        boxPaint.strokeWidth = 2.5f * unit
        linePaint.strokeWidth = 2.5f * unit
        textPaint.textSize = 11f * unit
        fun px(x: Float) = left + (if (mirror) 1f - x else x) * w
        fun py(y: Float) = top + y * h

        for (p in poses) {
            if (p.score < conf) continue
            val a = px(p.x1); val b = px(p.x2)
            rect.set(min(a, b), py(p.y1), max(a, b), py(p.y2))
            c.drawRect(rect, boxPaint)

            // score tag
            val label = "person ${(p.score * 100).toInt()}%"
            val tw = textPaint.measureText(label)
            val th = textPaint.textSize
            val tagTop = max(0f, rect.top - th - 4f * unit)
            c.drawRoundRect(
                rect.left, tagTop, rect.left + tw + 8f * unit, tagTop + th + 4f * unit,
                4f * unit, 4f * unit, tagPaint
            )
            c.drawText(label, rect.left + 4f * unit, tagTop + th, textPaint)

            if (p.kpts.size < 17 * 3) continue
            for (pair in SKELETON) {
                val i = pair[0]; val j = pair[1]
                if (p.kpts[i * 3 + 2] < KEYPOINT_VISIBLE || p.kpts[j * 3 + 2] < KEYPOINT_VISIBLE) continue
                linePaint.color = KP_COLORS[i % KP_COLORS.size]
                c.drawLine(
                    px(p.kpts[i * 3]), py(p.kpts[i * 3 + 1]),
                    px(p.kpts[j * 3]), py(p.kpts[j * 3 + 1]), linePaint
                )
            }
            for (i in 0 until 17) {
                if (p.kpts[i * 3 + 2] < KEYPOINT_VISIBLE) continue
                kpPaint.color = KP_COLORS[i % KP_COLORS.size]
                c.drawCircle(px(p.kpts[i * 3]), py(p.kpts[i * 3 + 1]), 3.5f * unit, kpPaint)
            }
        }
    }
}

// =====================================================================================
//  BITMAP / FILE HELPERS
// =====================================================================================

private fun rotateBitmap(src: Bitmap, deg: Int): Bitmap {
    if (deg % 360 == 0) return src
    val m = Matrix().apply { postRotate(deg.toFloat()) }
    return Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
}

private fun flipHorizontal(src: Bitmap): Bitmap {
    val m = Matrix().apply { postScale(-1f, 1f, src.width / 2f, src.height / 2f) }
    return Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
}

private fun downscale(src: Bitmap, maxDim: Int): Bitmap {
    val big = max(src.width, src.height)
    if (big <= maxDim) return src
    val f = maxDim.toFloat() / big
    return Bitmap.createScaledBitmap(src, (src.width * f).toInt(), (src.height * f).toInt(), true)
}

private fun decodeImage(ctx: Context, uri: Uri, maxDim: Int): Bitmap? {
    val cr = ctx.contentResolver
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    cr.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
    var sample = 1
    while (max(bounds.outWidth, bounds.outHeight) / sample > maxDim) sample *= 2
    val opts = BitmapFactory.Options().apply {
        inSampleSize = sample; inPreferredConfig = Bitmap.Config.ARGB_8888
    }
    val bmp = cr.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) } ?: return null
    val orientation = try {
        cr.openInputStream(uri)?.use {
            ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
        } ?: ExifInterface.ORIENTATION_NORMAL
    } catch (_: Exception) { ExifInterface.ORIENTATION_NORMAL }
    val m = Matrix()
    when (orientation) {
        ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
        ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
        ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
        ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
        ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
        ExifInterface.ORIENTATION_TRANSPOSE -> { m.postRotate(90f); m.postScale(-1f, 1f) }
        ExifInterface.ORIENTATION_TRANSVERSE -> { m.postRotate(270f); m.postScale(-1f, 1f) }
        else -> return bmp
    }
    return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
}

/** Source bitmap + skeleton overlay burned into a new bitmap (what you see is what you save). */
private fun renderComposite(src: Bitmap, poses: List<Pose>, conf: Float, mirror: Boolean): Bitmap {
    val base = if (mirror) flipHorizontal(src) else src
    val out = base.copy(Bitmap.Config.ARGB_8888, true)
    val w = out.width.toFloat(); val h = out.height.toFloat()
    PoseRenderer().draw(AndroidCanvas(out), poses, conf, 0f, 0f, w, h, max(w, h) / 650f, mirror)
    return out
}

private fun saveToGallery(ctx: Context, bmp: Bitmap, prefix: String): Uri? {
    val name = "${prefix}_${SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())}.jpg"
    val values = ContentValues().apply {
        put(MediaStore.Images.Media.DISPLAY_NAME, name)
        put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
        if (Build.VERSION.SDK_INT >= 29) {
            put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/$SAVE_FOLDER")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
    }
    val resolver = ctx.contentResolver
    val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: return null
    resolver.openOutputStream(uri)?.use { bmp.compress(Bitmap.CompressFormat.JPEG, 95, it) }
    if (Build.VERSION.SDK_INT >= 29) {
        values.clear()
        values.put(MediaStore.Images.Media.IS_PENDING, 0)
        resolver.update(uri, values, null, null)
    }
    return uri
}

private fun planeBytes(b: ByteBuffer): ByteArray {
    val a = ByteArray(b.remaining()); b.duplicate().get(a); return a
}

/** YUV_420_888 decoder output -> ARGB bitmap, subsampled so the longest side is <= maxDim. */
private fun yuvToBitmap(img: Image, maxDim: Int): Bitmap {
    val crop = img.cropRect
    val w = crop.width(); val h = crop.height()
    val step = max(1, (max(w, h) + maxDim - 1) / maxDim)
    val ow = w / step; val oh = h / step
    val yP = img.planes[0]; val uP = img.planes[1]; val vP = img.planes[2]
    val yA = planeBytes(yP.buffer); val uA = planeBytes(uP.buffer); val vA = planeBytes(vP.buffer)
    val yRow = yP.rowStride; val yPix = yP.pixelStride
    val uvRow = uP.rowStride; val uvPix = uP.pixelStride
    val out = IntArray(ow * oh)
    var o = 0
    for (j in 0 until oh) {
        val sy = crop.top + j * step
        val yBase = sy * yRow
        val cBase = (sy shr 1) * uvRow
        for (i in 0 until ow) {
            val sx = crop.left + i * step
            val y = (yA[yBase + sx * yPix].toInt() and 0xFF) - 16
            val ci = cBase + (sx shr 1) * uvPix
            val u = (uA[ci].toInt() and 0xFF) - 128
            val v = (vA[ci].toInt() and 0xFF) - 128
            val yy = 298 * (if (y < 0) 0 else y)
            var r = (yy + 409 * v + 128) shr 8
            var g = (yy - 100 * u - 208 * v + 128) shr 8
            var b = (yy + 516 * u + 128) shr 8
            if (r < 0) r = 0 else if (r > 255) r = 255
            if (g < 0) g = 0 else if (g > 255) g = 255
            if (b < 0) b = 0 else if (b > 255) b = 255
            out[o++] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
    }
    return Bitmap.createBitmap(out, ow, oh, Bitmap.Config.ARGB_8888)
}

private fun fmtTime(ms: Long): String {
    val s = (ms / 1000).coerceAtLeast(0)
    return "%d:%02d".format(s / 60, s % 60)
}

// =====================================================================================
//  CONTROLLER  (all app logic: image / video / live, state for the UI)
// =====================================================================================

class PoseController(private val activity: AppCompatActivity) {

    // ---- UI state ----
    var mode by mutableStateOf(Mode.IMAGE)
    var conf by mutableStateOf(0.35f)
    var statusText by mutableStateOf("Pick a mode and load something to start")
    var statusLevel by mutableStateOf(Level.INFO)

    var videoState by mutableStateOf(VideoState.NONE)
    var videoProgress by mutableStateOf(0f)
    var videoTime by mutableStateOf("0:00 / 0:00")

    var cams by mutableStateOf<List<CamInfo>>(emptyList())
    var camIndex by mutableStateOf(0)
    var liveRunning by mutableStateOf(false)

    private val surfaces = Mode.values().associateWith { Surface() }
    fun surf(m: Mode): Surface = surfaces.getValue(m)

    // ---- hooks wired by the activity (permissions) ----
    var askCamera: (onGranted: () -> Unit) -> Unit = { it() }
    var askStorage: (onGranted: () -> Unit) -> Unit = { it() }

    // ---- internals ----
    private val detector = PoseDetector(activity)
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
    private val inferExecutor = Executors.newSingleThreadExecutor()
    private val inferDispatcher = inferExecutor.asCoroutineDispatcher()
    private val camExecutor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    // video
    private var videoUri: Uri? = null
    private var videoDurationMs = 0L
    private var videoJob: Job? = null
    @Volatile private var videoPosMs = 0L

    // live
    private var cameraProvider: ProcessCameraProvider? = null
    private var previewView: PreviewView? = null
    private var analysis: ImageAnalysis? = null
    @Volatile private var liveGen = 0
    @Volatile private var lastSnap: FrameSnap? = null
    private var liveFps = 0f
    private var liveLastTick = 0L

    init {
        if (!detector.ready) say(detector.error ?: "Model not ready", Level.ERROR)
        getProvider { refreshCams(it) }   // fills the camera list (no permission needed)
    }

    // ------------------------------------------------------------------ general

    fun say(text: String, level: Level = Level.INFO) {
        statusText = text; statusLevel = level
    }

    private fun toast(text: String) = Toast.makeText(activity, text, Toast.LENGTH_SHORT).show()

    fun switchMode(m: Mode) {
        if (m == mode) return
        if (mode == Mode.LIVE && liveRunning) stopLive()
        if (mode == Mode.VIDEO && videoState == VideoState.PLAYING) pauseVideo()
        mode = m
        say(
            when (m) {
                Mode.IMAGE -> "Image mode: select a photo to analyse"
                Mode.VIDEO -> "Video mode: select a video to track poses"
                Mode.LIVE -> if (cams.isEmpty()) "Live mode: no camera found yet, try Rescan"
                else "Live mode: ${cams.size} camera(s) ready"
            }
        )
    }

    fun onBackground() {
        if (videoState == VideoState.PLAYING) pauseVideo()
    }

    fun onConfigChanged() {
        if (liveRunning) bindCamera()   // refresh target rotation
    }

    fun release() {
        scope.cancel()
        stopLiveQuiet()
        detector.close()
        inferExecutor.shutdown()
        camExecutor.shutdown()
    }

    // ------------------------------------------------------------------ IMAGE

    fun loadImage(uri: Uri) {
        if (!detector.ready) { say(detector.error ?: "Model not ready", Level.ERROR); return }
        val s = surf(Mode.IMAGE)
        scope.launch {
            say("Loading image…", Level.BUSY)
            val bmp = try {
                withContext(Dispatchers.IO) { decodeImage(activity, uri, 2048) }
            } catch (e: Exception) { null }
            if (bmp == null) { say("Could not read that image", Level.ERROR); return@launch }
            s.bitmap = bmp
            s.poses = emptyList()
            s.frameW = bmp.width; s.frameH = bmp.height
            say("Detecting poses…", Level.BUSY)
            val det = withContext(inferDispatcher) { detector.detect(bmp, 0, DETECT_FLOOR) }
            if (det == null) { say("Detection failed", Level.ERROR); return@launch }
            s.poses = det.poses
            s.inferMs = det.inferMs
            val n = det.poses.count { it.score >= conf }
            say("Image ${bmp.width}×${bmp.height}: $n person(s) found in ${det.inferMs} ms", Level.OK)
        }
    }

    fun clearImage() {
        val s = surf(Mode.IMAGE)
        s.bitmap = null; s.poses = emptyList(); s.frameW = 0; s.frameH = 0
        say("Image cleared")
    }

    fun saveImage() {
        val s = surf(Mode.IMAGE)
        val bmp = s.bitmap ?: return
        val poses = s.poses
        val c = conf
        askStorage {
            scope.launch {
                say("Saving…", Level.BUSY)
                val uri = withContext(Dispatchers.IO) {
                    try { saveToGallery(activity, renderComposite(bmp, poses, c, false), "pose") }
                    catch (e: Exception) { Log.e(TAG, "save", e); null }
                }
                if (uri != null) { say("Saved to Pictures/$SAVE_FOLDER", Level.OK); toast("Saved to gallery") }
                else say("Could not save the result", Level.ERROR)
            }
        }
    }

    // ------------------------------------------------------------------ VIDEO

    private fun durLabel() = if (videoDurationMs > 0) fmtTime(videoDurationMs) else "--:--"

    /** Duration fallback for files whose metadata has none (uses MediaExtractor). Returns 0 if unknown. */
    private fun probeDurationMs(uri: Uri): Long {
        val ex = android.media.MediaExtractor()
        return try {
            try {
                ex.setDataSource(activity, uri, null)
            } catch (e: Exception) {
                activity.contentResolver.openFileDescriptor(uri, "r")?.use { ex.setDataSource(it.fileDescriptor) }
            }
            var best = 0L
            for (i in 0 until ex.trackCount) {
                val f = ex.getTrackFormat(i)
                if (f.containsKey(android.media.MediaFormat.KEY_DURATION)) {
                    best = max(best, f.getLong(android.media.MediaFormat.KEY_DURATION) / 1000)
                }
            }
            best
        } catch (e: Exception) { 0L } finally { try { ex.release() } catch (_: Exception) {} }
    }

    /** Opens a retriever for [uri]; falls back to a file descriptor if the Uri overload fails. */
    private fun openRetriever(uri: Uri): MediaMetadataRetriever {
        val r = MediaMetadataRetriever()
        try {
            r.setDataSource(activity, uri)
        } catch (e: Exception) {
            Log.w(TAG, "setDataSource(uri) failed, trying fd", e)
            try {
                activity.contentResolver.openFileDescriptor(uri, "r")?.use { r.setDataSource(it.fileDescriptor) }
                    ?: throw IllegalStateException("cannot open file descriptor")
            } catch (e2: Exception) {
                r.release(); throw e2
            }
        }
        return r
    }

    private class VideoOpen(val durationMs: Long, val frame: Bitmap?, val poses: List<Pose>, val error: String?)

    fun loadVideo(uri: Uri) {
        if (!detector.ready) { say(detector.error ?: "Model not ready", Level.ERROR); return }
        scope.launch {
            killVideoJob()
            say("Opening video…", Level.BUSY)
            val s = surf(Mode.VIDEO)
            val res = withContext(inferDispatcher) {
                try {
                    val r = openRetriever(uri)
                    try {
                        var dur = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
                        if (dur <= 0) dur = probeDurationMs(uri)   // 0 = still unknown, handled in playback
                        val raw = r.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
                            ?: r.getFrameAtTime(-1)
                            ?: r.getFrameAtTime(0, MediaMetadataRetriever.OPTION_CLOSEST)
                        if (raw == null) VideoOpen(dur, null, emptyList(), "no decodable frame (codec unsupported?)")
                        else {
                            val f = downscale(raw, 1280)
                            val det = try { detector.detect(f, 0, DETECT_FLOOR) } catch (e: Exception) { Log.e(TAG, "first frame detect", e); null }
                            VideoOpen(dur, f, det?.poses ?: emptyList(), null)
                        }
                    } finally { r.release() }
                } catch (e: Exception) {
                    Log.e(TAG, "open video", e)
                    VideoOpen(0, null, emptyList(), e.message ?: e.javaClass.simpleName)
                }
            }
            val frame = res.frame
            if (frame == null) {
                say("Could not open video: ${res.error ?: "no frame"}", Level.ERROR); return@launch
            }
            videoUri = uri
            videoDurationMs = res.durationMs
            videoPosMs = 0
            videoState = VideoState.STOPPED
            videoProgress = 0f
            videoTime = "0:00 / ${durLabel()}"
            s.bitmap = frame
            s.frameW = frame.width; s.frameH = frame.height
            s.poses = res.poses
            s.fps = 0f
            startVideoJob()          // auto-start inference right after selecting
        }
    }

    fun toggleVideo() {
        when (videoState) {
            VideoState.PLAYING -> pauseVideo()
            VideoState.NONE -> say("Select a video first", Level.WARN)
            else -> startVideoJob()
        }
    }

    private fun pauseVideo() {
        videoJob?.cancel(); videoJob = null
        videoState = VideoState.PAUSED
        surf(Mode.VIDEO).fps = 0f
        say("Paused at ${fmtTime(videoPosMs)}", Level.INFO)
    }

    fun stopVideo() {
        if (videoUri == null) return
        videoJob?.cancel(); videoJob = null
        videoPosMs = 0
        videoState = VideoState.STOPPED
        videoProgress = 0f
        videoTime = "0:00 / ${durLabel()}"
        surf(Mode.VIDEO).fps = 0f
        say("Stopped. Play restarts from the beginning", Level.INFO)
    }

    fun clearVideo() {
        videoJob?.cancel(); videoJob = null
        videoUri = null; videoDurationMs = 0; videoPosMs = 0
        videoState = VideoState.NONE
        videoProgress = 0f
        videoTime = "0:00 / 0:00"
        val s = surf(Mode.VIDEO)
        s.bitmap = null; s.poses = emptyList(); s.fps = 0f; s.frameW = 0; s.frameH = 0
        say("Video cleared")
    }

    private fun killVideoJob() {
        videoJob?.cancel(); videoJob = null
    }

    private fun openExtractor(ex: MediaExtractor, uri: Uri) {
        try {
            ex.setDataSource(activity, uri, null)
        } catch (e: Exception) {
            activity.contentResolver.openFileDescriptor(uri, "r")?.use { ex.setDataSource(it.fileDescriptor) }
                ?: throw e
        }
    }

    /**
     * Sequential hardware decode (MediaExtractor + MediaCodec) with REAL-TIME playback.
     * The video clock runs on its own. When inference is slower than the video fps, late frames
     * are dropped BEFORE the expensive steps (YUV->RGB, letterbox, model), so the video keeps its
     * true speed and shows as many analysed frames as the device can handle.
     */
    private fun startVideoJob() {
        val uri = videoUri ?: return
        videoJob?.cancel()
        videoState = VideoState.PLAYING
        say("Playing…", Level.BUSY)
        val s = surf(Mode.VIDEO)
        s.skipped = 0
        if (videoDurationMs > 0 && videoPosMs >= videoDurationMs - 50) videoPosMs = 0
        val startMs = videoPosMs

        videoJob = scope.launch(inferDispatcher) {
            val ex = MediaExtractor()
            var codec: MediaCodec? = null
            try {
                openExtractor(ex, uri)
                var track = -1
                var fmt: MediaFormat? = null
                for (i in 0 until ex.trackCount) {
                    val f = ex.getTrackFormat(i)
                    if ((f.getString(MediaFormat.KEY_MIME) ?: "").startsWith("video/")) { track = i; fmt = f; break }
                }
                if (track < 0 || fmt == null) throw IllegalStateException("no video track found")
                ex.selectTrack(track)
                val rotation = if (fmt.containsKey("rotation-degrees")) fmt.getInteger("rotation-degrees") else 0

                fmt.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
                val dec = MediaCodec.createDecoderByType(fmt.getString(MediaFormat.KEY_MIME)!!)
                codec = dec
                dec.configure(fmt, null, null, 0)
                dec.start()
                if (startMs > 0) ex.seekTo(startMs * 1000, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)

                val info = MediaCodec.BufferInfo()
                var clockStart = 0L            // wall-clock time at which media time 0 "would have" played
                var clockSet = false
                var lastTick = SystemClock.elapsedRealtime()
                var fps = 0f
                var skipped = 0
                var inputDone = false
                var ended = false

                while (isActive && !ended) {
                    if (!inputDone) {
                        val ii = dec.dequeueInputBuffer(5000)
                        if (ii >= 0) {
                            val buf = dec.getInputBuffer(ii)!!
                            val n = ex.readSampleData(buf, 0)
                            if (n < 0) {
                                dec.queueInputBuffer(ii, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                inputDone = true
                            } else {
                                dec.queueInputBuffer(ii, 0, n, ex.sampleTime, 0)
                                ex.advance()
                            }
                        }
                    }

                    val oi = dec.dequeueOutputBuffer(info, 5000)
                    if (oi < 0) continue
                    val eos = (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                    val ptsMs = info.presentationTimeUs / 1000

                    var frame: Bitmap? = null
                    if (info.size > 0 && ptsMs >= startMs) {
                        val nowMs = SystemClock.elapsedRealtime()
                        if (!clockSet) { clockStart = nowMs - ptsMs; clockSet = true }   // start clock at first shown frame
                        val wall = nowMs - clockStart
                        if (wall - ptsMs > DROP_LATE_MS) {
                            skipped++                                   // too late: skip it (almost free)
                        } else {
                            if (ptsMs > wall) delay(min(ptsMs - wall, 1000L))   // early: wait for its time
                            val img = dec.getOutputImage(oi)
                            if (img != null) {
                                try { frame = rotateBitmap(yuvToBitmap(img, VIDEO_MAX_DIM), rotation) } finally { img.close() }
                            }
                        }
                    }
                    dec.releaseOutputBuffer(oi, false)

                    val f = frame
                    if (f != null) {
                        val det = try { detector.detect(f, 0, DETECT_FLOOR) } catch (e: Exception) { Log.e(TAG, "detect", e); null }
                        val now = SystemClock.elapsedRealtime()
                        val inst = 1000f / (now - lastTick).coerceAtLeast(1)
                        lastTick = now
                        fps = if (fps == 0f) inst else 0.85f * fps + 0.15f * inst
                        videoPosMs = ptsMs
                        val sk = skipped
                        withContext(Dispatchers.Main) {
                            s.bitmap = f
                            s.frameW = f.width; s.frameH = f.height
                            s.poses = det?.poses ?: emptyList()
                            s.inferMs = det?.inferMs ?: 0
                            s.fps = fps
                            s.skipped = sk
                            videoProgress = if (videoDurationMs > 0) (ptsMs.toFloat() / videoDurationMs).coerceIn(0f, 1f) else 0f
                            videoTime = "${fmtTime(ptsMs)} / ${durLabel()}"
                        }
                    }
                    if (eos) ended = true
                }
                if (ended && isActive) withContext(Dispatchers.Main) {
                    videoPosMs = 0
                    videoState = VideoState.ENDED
                    videoProgress = 1f
                    s.fps = 0f
                    say("Finished. Press Play to watch again", Level.OK)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "video loop", e)
                withContext(Dispatchers.Main) {
                    videoState = VideoState.PAUSED
                    s.fps = 0f
                    say("Video error: ${e.message ?: e.javaClass.simpleName}", Level.ERROR)
                }
            } finally {
                try { codec?.stop() } catch (_: Exception) {}
                try { codec?.release() } catch (_: Exception) {}
                try { ex.release() } catch (_: Exception) {}
            }
        }
    }

    // ------------------------------------------------------------------ LIVE

    fun obtainPreviewView(): PreviewView {
        val pv = previewView ?: PreviewView(activity).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }.also { previewView = it }
        (pv.parent as? ViewGroup)?.removeView(pv)
        return pv
    }

    private fun getProvider(block: (ProcessCameraProvider) -> Unit) {
        cameraProvider?.let { block(it); return }
        val f = ProcessCameraProvider.getInstance(activity)
        f.addListener({
            try {
                val p = f.get()
                cameraProvider = p
                block(p)
            } catch (e: Exception) {
                Log.e(TAG, "camera provider", e)
                say("Camera service unavailable", Level.ERROR)
            }
        }, ContextCompat.getMainExecutor(activity))
    }

    @androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
    private fun refreshCams(p: ProcessCameraProvider) {
        val list = ArrayList<CamInfo>()
        for (ci in p.availableCameraInfos) {
            val id = try { Camera2CameraInfo.from(ci).cameraId } catch (_: Exception) { null } ?: continue
            val facing = try { ci.lensFacing } catch (_: Exception) { -1 }
            val name = when (facing) {
                CameraSelector.LENS_FACING_BACK -> "Back"
                CameraSelector.LENS_FACING_FRONT -> "Front"
                CameraSelector.LENS_FACING_EXTERNAL -> "USB"
                else -> "Camera"
            }
            list.add(CamInfo(id, "$name #$id", facing == CameraSelector.LENS_FACING_FRONT))
        }
        cams = list
        if (camIndex >= list.size) camIndex = 0
    }

    fun startLive() {
        if (!detector.ready) { say(detector.error ?: "Model not ready", Level.ERROR); return }
        if (liveRunning) return
        askCamera {
            getProvider { p ->
                if (cams.isEmpty()) refreshCams(p)
                if (cams.isEmpty()) { say("No camera found. Plug one in and press Rescan", Level.ERROR); return@getProvider }
                val s = surf(Mode.LIVE)
                s.bitmap = null; s.poses = emptyList(); lastSnap = null
                liveRunning = true
                bindCamera()
            }
        }
    }

    @androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
    @Suppress("DEPRECATION")
    private fun bindCamera() {
        val p = cameraProvider ?: return
        val cam = cams.getOrNull(camIndex) ?: return
        val rotation = activity.windowManager.defaultDisplay.rotation
        val s = surf(Mode.LIVE)
        s.mirror = cam.front
        liveGen++
        liveFps = 0f
        liveLastTick = SystemClock.elapsedRealtime()

        try {
            val selector = CameraSelector.Builder()
                .addCameraFilter { infos ->
                    infos.filter {
                        try { Camera2CameraInfo.from(it).cameraId == cam.id } catch (_: Exception) { false }
                    }
                }.build()

            val preview = Preview.Builder()
                .setTargetAspectRatio(AspectRatio.RATIO_4_3)
                .setTargetRotation(rotation)
                .build()
                .also { it.setSurfaceProvider(obtainPreviewViewNoDetach().surfaceProvider) }

            val ia = ImageAnalysis.Builder()
                .setTargetAspectRatio(AspectRatio.RATIO_4_3)
                .setTargetRotation(rotation)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            ia.setAnalyzer(camExecutor) { proxy -> analyze(proxy) }
            analysis = ia

            p.unbindAll()
            p.bindToLifecycle(activity, selector, preview, ia)
            say("Live: ${cam.label} (${camIndex + 1}/${cams.size})", Level.BUSY)
        } catch (e: Exception) {
            Log.e(TAG, "bind camera", e)
            liveRunning = false
            say("Could not open ${cam.label}: ${e.message}", Level.ERROR)
        }
    }

    private fun obtainPreviewViewNoDetach(): PreviewView =
        previewView ?: PreviewView(activity).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }.also { previewView = it }

    private fun analyze(proxy: ImageProxy) {
        val gen = liveGen
        var bmp: Bitmap? = null
        var rot = 0
        try {
            rot = proxy.imageInfo.rotationDegrees
            bmp = proxy.toBitmap()
        } catch (e: Exception) {
            Log.e(TAG, "frame convert", e)
        } finally {
            proxy.close()
        }
        val frame = bmp ?: return
        if (gen != liveGen) return
        val det = detector.detect(frame, rot, DETECT_FLOOR) ?: return

        val now = SystemClock.elapsedRealtime()
        val inst = 1000f / (now - liveLastTick).coerceAtLeast(1)
        liveLastTick = now
        liveFps = if (liveFps == 0f) inst else 0.85f * liveFps + 0.15f * inst
        val fps = liveFps
        lastSnap = FrameSnap(frame, rot, det.poses)

        val s = surf(Mode.LIVE)
        mainHandler.post {
            if (gen == liveGen && liveRunning) {
                s.frameW = det.frameW; s.frameH = det.frameH
                s.poses = det.poses
                s.inferMs = det.inferMs
                s.fps = fps
            }
        }
    }

    private fun stopLiveQuiet() {
        liveRunning = false
        liveGen++
        try { analysis?.clearAnalyzer() } catch (_: Exception) {}
        try { cameraProvider?.unbindAll() } catch (_: Exception) {}
    }

    fun stopLive() {
        if (!liveRunning) return
        val snap = lastSnap
        stopLiveQuiet()
        val s = surf(Mode.LIVE)
        s.fps = 0f
        if (snap != null) {            // keep the last frame on screen (frozen)
            val bmp = rotateBitmap(snap.raw, snap.rotation)
            s.bitmap = bmp
            s.frameW = bmp.width; s.frameH = bmp.height
            s.poses = snap.poses
        }
        say("Camera stopped. Last frame kept, use Capture to save it", Level.INFO)
    }

    fun clearLive() {
        val s = surf(Mode.LIVE)
        s.poses = emptyList(); s.fps = 0f
        lastSnap = null
        if (liveRunning) {
            liveFps = 0f
            say("Overlay cleared (camera still running)")
        } else {
            s.bitmap = null; s.frameW = 0; s.frameH = 0; s.mirror = false
            say("Live view cleared")
        }
    }

    fun selectCamera(index: Int) {
        if (index !in cams.indices) return
        camIndex = index
        if (liveRunning) bindCamera() else say("Selected ${cams[index].label}", Level.INFO)
    }

    fun swapCamera() {
        if (cams.isEmpty()) { say("No camera listed. Press Rescan", Level.WARN); return }
        if (cams.size == 1) { say("Only one camera detected. Plug in another and press Rescan", Level.WARN); return }
        selectCamera((camIndex + 1) % cams.size)
    }

    fun rescanCameras() {
        say("Scanning cameras…", Level.BUSY)
        getProvider { p ->
            refreshCams(p)
            if (liveRunning) {
                if (cams.isEmpty()) { stopLive(); say("No camera found", Level.ERROR) }
                else bindCamera()
            } else {
                say("Found ${cams.size} camera(s): ${cams.joinToString { it.label }}", if (cams.isEmpty()) Level.WARN else Level.OK)
            }
        }
    }

    fun captureLive() {
        val s = surf(Mode.LIVE)
        val snap = lastSnap
        val frozen = s.bitmap
        val bmp: Bitmap
        val poses: List<Pose>
        if (liveRunning && snap != null) {
            bmp = rotateBitmap(snap.raw, snap.rotation); poses = snap.poses
        } else if (frozen != null) {
            bmp = frozen; poses = s.poses
        } else {
            say("Nothing to capture yet", Level.WARN); return
        }
        val mirror = s.mirror
        val c = conf
        askStorage {
            scope.launch {
                val uri = withContext(Dispatchers.IO) {
                    try { saveToGallery(activity, renderComposite(bmp, poses, c, mirror), "live") }
                    catch (e: Exception) { Log.e(TAG, "capture", e); null }
                }
                if (uri != null) { say("📸 Captured to Pictures/$SAVE_FOLDER", Level.OK); toast("Captured") }
                else say("Could not save the capture", Level.ERROR)
            }
        }
    }
}

// =====================================================================================
//  ACTIVITY
// =====================================================================================

class MainActivity : AppCompatActivity() {

    private lateinit var controller: PoseController
    private var pendingCamera: (() -> Unit)? = null
    private var pendingStorage: (() -> Unit)? = null

    private val pickImage = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        uri?.let { controller.loadImage(it) }
    }
    private val pickVideo = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        uri?.let { controller.loadVideo(it) }
    }
    private val cameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) pendingCamera?.invoke() else controller.say("Camera permission denied", Level.ERROR)
        pendingCamera = null
    }
    private val storagePermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) pendingStorage?.invoke() else controller.say("Storage permission denied", Level.ERROR)
        pendingStorage = null
    }

    @Suppress("DEPRECATION")
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        supportActionBar?.hide()
        WindowCompat.setDecorFitsSystemWindows(window, false)
        window.statusBarColor = android.graphics.Color.TRANSPARENT
        window.navigationBarColor = android.graphics.Color.TRANSPARENT
        WindowCompat.getInsetsController(window, window.decorView).apply {
            isAppearanceLightStatusBars = false
            isAppearanceLightNavigationBars = false
        }
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        controller = PoseController(this)
        controller.askCamera = { onOk ->
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) onOk()
            else { pendingCamera = onOk; cameraPermission.launch(Manifest.permission.CAMERA) }
        }
        controller.askStorage = { onOk ->
            if (Build.VERSION.SDK_INT >= 29 ||
                ContextCompat.checkSelfPermission(this, Manifest.permission.WRITE_EXTERNAL_STORAGE) == PackageManager.PERMISSION_GRANTED
            ) onOk()
            else { pendingStorage = onOk; storagePermission.launch(Manifest.permission.WRITE_EXTERNAL_STORAGE) }
        }

        setContent {
            MaterialTheme(
                colorScheme = darkColorScheme(primary = Cyan, secondary = Violet, tertiary = Pink, background = Ink, surface = Panel)
            ) {
                AppUi(
                    c = controller,
                    onPickImage = { pickImage.launch("image/*") },
                    onPickVideo = { pickVideo.launch("video/*") }
                )
            }
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        controller.onConfigChanged()
    }

    override fun onStop() {
        super.onStop()
        controller.onBackground()
    }

    override fun onDestroy() {
        super.onDestroy()
        controller.release()
    }
}

// =====================================================================================
//  COMPOSE UI
// =====================================================================================

@Composable
private fun AppUi(c: PoseController, onPickImage: () -> Unit, onPickVideo: () -> Unit) {
    Box(
        Modifier
            .fillMaxSize()
            .background(Brush.verticalGradient(listOf(Color(0xFF0B0D22), Color(0xFF1A1245), Color(0xFF0C2A44))))
    ) {
        BoxWithConstraints(
            Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .navigationBarsPadding()
                .padding(horizontal = 12.dp, vertical = 8.dp)
        ) {
            val wide = maxWidth > maxHeight && maxWidth >= 600.dp
            Column(Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Header()
                ModeTabs(c)
                if (wide) {
                    Row(Modifier.weight(1f), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                        Viewport(c, Modifier.weight(1f).fillMaxSize())
                        Column(
                            Modifier.width(360.dp).fillMaxSize().verticalScroll(rememberScrollState()),
                            verticalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            ConfidenceCard(c)
                            Controls(c, onPickImage, onPickVideo)
                        }
                    }
                } else {
                    Viewport(c, Modifier.weight(1f).fillMaxWidth())
                    Column(
                        Modifier.fillMaxWidth().heightIn(max = 270.dp).verticalScroll(rememberScrollState()),
                        verticalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        ConfidenceCard(c)
                        Controls(c, onPickImage, onPickVideo)
                    }
                }
                StatusBar(c)
            }
        }
    }
}

@Composable
private fun Header() {
    Column(Modifier.fillMaxWidth().padding(horizontal = 4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(
            APP_TITLE,
            modifier = Modifier.fillMaxWidth(),
            maxLines = 2,
            style = TextStyle(
                brush = Brush.horizontalGradient(listOf(Cyan, Violet, Pink)),
                fontSize = 21.sp,
                fontWeight = FontWeight.ExtraBold
            )
        )
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Box(Modifier.clip(RoundedCornerShape(50)).background(Panel).padding(horizontal = 10.dp, vertical = 3.dp)) {
                Text(MODEL_PATH.removeSuffix(".onnx"), color = Lime, fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
            }
            Text("on-device pose tracking", color = Muted, fontSize = 11.sp)
        }
    }
}

@Composable
private fun ModeTabs(c: PoseController) {
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(20.dp)).background(Panel).padding(4.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp)
    ) {
        Mode.values().forEach { m ->
            val sel = c.mode == m
            Box(
                Modifier
                    .weight(1f)
                    .clip(RoundedCornerShape(16.dp))
                    .background(
                        if (sel) Brush.horizontalGradient(listOf(Violet, Pink)) else SolidColor(Color.Transparent)
                    )
                    .clickable { c.switchMode(m) }
                    .padding(vertical = 10.dp),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    "${m.emoji}  ${m.label}",
                    color = if (sel) Color.White else Muted,
                    fontWeight = FontWeight.Bold,
                    fontSize = 14.sp
                )
            }
        }
    }
}

@Composable
private fun Viewport(c: PoseController, modifier: Modifier) {
    val s = c.surf(c.mode)
    val showPreview = c.mode == Mode.LIVE && c.liveRunning
    val bmp = s.bitmap
    val density = LocalDensity.current.density
    val renderer = remember { PoseRenderer() }

    Box(
        modifier
            .clip(RoundedCornerShape(24.dp))
            .background(Color(0xFF080A18))
            .border(1.5.dp, Brush.linearGradient(listOf(Cyan.copy(alpha = .7f), Violet.copy(alpha = .7f), Pink.copy(alpha = .7f))), RoundedCornerShape(24.dp))
    ) {
        if (showPreview) {
            AndroidView(factory = { c.obtainPreviewView() }, modifier = Modifier.fillMaxSize())
        } else if (bmp != null) {
            val img = remember(bmp) { bmp.asImageBitmap() }
            Image(
                bitmap = img,
                contentDescription = null,
                contentScale = ContentScale.Fit,
                modifier = Modifier.fillMaxSize().graphicsLayer { scaleX = if (s.mirror) -1f else 1f }
            )
        } else {
            EmptyState(c.mode)
        }

        // skeleton overlay: maps normalized frame coordinates onto the fitted image rectangle
        Canvas(Modifier.fillMaxSize()) {
            val fw = s.frameW; val fh = s.frameH
            val poses = s.poses
            if (fw <= 0 || fh <= 0 || poses.isEmpty()) return@Canvas
            val sc = min(size.width / fw, size.height / fh)
            val dw = fw * sc; val dh = fh * sc
            val left = (size.width - dw) / 2f; val top = (size.height - dh) / 2f
            drawIntoCanvas { cv ->
                renderer.draw(cv.nativeCanvas, poses, c.conf, left, top, dw, dh, density, s.mirror)
            }
        }

        // chips
        if (c.mode != Mode.IMAGE) {
            val fpsText = if (s.fps > 0f) "%.1f".format(s.fps) else "–"
            val skip = if (c.mode == Mode.VIDEO && s.skipped > 0) "  ·  skipped ${s.skipped}" else ""
            Chip("⚡ FPS $fpsText  ·  ${s.inferMs} ms$skip", Lime, Modifier.align(Alignment.TopStart).padding(12.dp))
        }
        if (bmp != null || showPreview) {
            val n = s.poses.count { it.score >= c.conf }
            Chip("🧍 $n", Cyan, Modifier.align(Alignment.TopEnd).padding(12.dp))
        }
        if (c.mode == Mode.LIVE && c.cams.isNotEmpty()) {
            val cam = c.cams.getOrNull(c.camIndex)
            if (cam != null) Chip("📷 ${cam.label}  (${c.camIndex + 1}/${c.cams.size})", Amber, Modifier.align(Alignment.BottomStart).padding(12.dp))
        }
    }
}

@Composable
private fun EmptyState(mode: Mode) {
    val (title, hint) = when (mode) {
        Mode.IMAGE -> "Pick a photo" to "Select an image to find people and draw their skeletons."
        Mode.VIDEO -> "Pick a video" to "Poses are tracked frame by frame, with a live FPS counter."
        Mode.LIVE -> "Start a camera" to "Start Camera for real-time pose tracking. Swap Cam switches between devices."
    }
    Column(
        Modifier.fillMaxSize().padding(24.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text(mode.emoji, fontSize = 54.sp)
        Spacer(Modifier.size(10.dp))
        Text(title, color = Color.White, fontSize = 20.sp, fontWeight = FontWeight.Bold)
        Spacer(Modifier.size(4.dp))
        Text(hint, color = Muted, fontSize = 13.sp, textAlign = TextAlign.Center)
    }
}

@Composable
private fun Chip(text: String, accent: Color, modifier: Modifier) {
    Box(
        modifier
            .clip(RoundedCornerShape(50))
            .background(Ink.copy(alpha = .78f))
            .border(1.dp, accent.copy(alpha = .8f), RoundedCornerShape(50))
            .padding(horizontal = 10.dp, vertical = 4.dp)
    ) { Text(text, color = accent, fontSize = 12.sp, fontWeight = FontWeight.Bold) }
}

@Composable
private fun ConfidenceCard(c: PoseController) {
    Column(Modifier.fillMaxWidth().clip(RoundedCornerShape(20.dp)).background(Panel).padding(horizontal = 14.dp, vertical = 8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("🎯 Confidence threshold", color = Color.White, fontWeight = FontWeight.SemiBold, fontSize = 13.sp, modifier = Modifier.weight(1f))
            Text("${(c.conf * 100).toInt()}%", color = Cyan, fontWeight = FontWeight.ExtraBold, fontSize = 15.sp)
        }
        Slider(
            value = c.conf,
            onValueChange = { c.conf = it },
            valueRange = 0.10f..0.90f,
            colors = SliderDefaults.colors(
                thumbColor = Cyan, activeTrackColor = Cyan, inactiveTrackColor = Color.White.copy(alpha = .15f)
            )
        )
    }
}

private class BtnSpec(
    val label: String, val icon: ImageVector, val accent: Color,
    val enabled: Boolean = true, val onClick: () -> Unit
)

/** Full-width grid: up to 3 items = one row, 4 = 2+2, 5 or more = 3 per row. Rows always fill the width. */
@Composable
private fun <T> EvenGrid(items: List<T>, spacing: Dp = 8.dp, cell: @Composable (T, Modifier) -> Unit) {
    val n = items.size
    if (n == 0) return
    val per = when { n <= 3 -> n; n == 4 -> 2; else -> 3 }
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(spacing)) {
        items.chunked(per).forEach { row ->
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(spacing)) {
                row.forEach { cell(it, Modifier.weight(1f)) }
            }
        }
    }
}

@Composable
private fun ButtonGrid(specs: List<BtnSpec>) {
    EvenGrid(specs) { sp, mod ->
        Button(
            onClick = sp.onClick,
            enabled = sp.enabled,
            modifier = mod,
            shape = RoundedCornerShape(14.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = sp.accent, contentColor = Ink,
                disabledContainerColor = sp.accent.copy(alpha = .16f), disabledContentColor = Color.White.copy(alpha = .35f)
            ),
            contentPadding = PaddingValues(horizontal = 6.dp, vertical = 10.dp)
        ) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                Icon(sp.icon, contentDescription = null, modifier = Modifier.size(20.dp))
                Spacer(Modifier.size(2.dp))
                Text(sp.label, fontWeight = FontWeight.Bold, fontSize = 12.sp, maxLines = 1, textAlign = TextAlign.Center)
            }
        }
    }
}

@Composable
private fun Controls(c: PoseController, onPickImage: () -> Unit, onPickVideo: () -> Unit) {
    Column(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(20.dp)).background(Panel).padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        val s = c.surf(c.mode)
        when (c.mode) {
            Mode.IMAGE -> ButtonGrid(
                listOf(
                    BtnSpec("Select Image", Icons.Rounded.PhotoLibrary, Cyan, true, onPickImage),
                    BtnSpec("Clear", Icons.Rounded.Delete, Amber, s.bitmap != null) { c.clearImage() },
                    BtnSpec("Save Result", Icons.Rounded.Save, Lime, s.bitmap != null) { c.saveImage() }
                )
            )

            Mode.VIDEO -> {
                val playing = c.videoState == VideoState.PLAYING
                val loaded = c.videoState != VideoState.NONE
                ButtonGrid(
                    listOf(
                        BtnSpec("Select Video", Icons.Rounded.VideoLibrary, Violet, true, onPickVideo),
                        BtnSpec(
                            if (playing) "Pause" else if (c.videoState == VideoState.PAUSED) "Resume" else "Play",
                            if (playing) Icons.Rounded.Pause else Icons.Rounded.PlayArrow,
                            if (playing) Amber else Lime, loaded
                        ) { c.toggleVideo() },
                        BtnSpec("Stop", Icons.Rounded.Stop, Coral,
                            c.videoState == VideoState.PLAYING || c.videoState == VideoState.PAUSED) { c.stopVideo() },
                        BtnSpec("Clear", Icons.Rounded.Delete, Amber, loaded) { c.clearVideo() }
                    )
                )
                if (c.videoState != VideoState.NONE) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        LinearProgressIndicator(
                            progress = c.videoProgress,
                            modifier = Modifier.weight(1f).height(6.dp),
                            color = Pink,
                            trackColor = Color.White.copy(alpha = .12f)
                        )
                        Spacer(Modifier.width(10.dp))
                        Text(c.videoTime, color = Muted, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
                    }
                }
            }

            Mode.LIVE -> {
                ButtonGrid(
                    listOf(
                        BtnSpec("Start Camera", Icons.Rounded.Videocam, Lime, !c.liveRunning) { c.startLive() },
                        BtnSpec("Swap Cam", Icons.Rounded.FlipCameraAndroid, Violet, true) { c.swapCamera() },
                        BtnSpec("Stop", Icons.Rounded.Stop, Coral, c.liveRunning) { c.stopLive() },
                        BtnSpec("Clear", Icons.Rounded.Delete, Amber,
                            c.liveRunning || s.bitmap != null || s.poses.isNotEmpty()) { c.clearLive() },
                        BtnSpec("Capture", Icons.Rounded.PhotoCamera, Pink, c.liveRunning || s.bitmap != null) { c.captureLive() },
                        BtnSpec("Rescan", Icons.Rounded.Autorenew, Cyan, true) { c.rescanCameras() }
                    )
                )
                if (c.cams.isNotEmpty()) {
                    EvenGrid(c.cams.indices.toList(), spacing = 6.dp) { i, mod ->
                        val sel = i == c.camIndex
                        Box(
                            mod
                                .clip(RoundedCornerShape(50))
                                .background(if (sel) Amber else PanelHi)
                                .clickable { c.selectCamera(i) }
                                .padding(horizontal = 8.dp, vertical = 8.dp),
                            contentAlignment = Alignment.Center
                        ) {
                            Text(
                                c.cams[i].label, color = if (sel) Ink else Muted, fontSize = 12.sp,
                                fontWeight = FontWeight.Bold, maxLines = 1, overflow = TextOverflow.Ellipsis
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun StatusBar(c: PoseController) {
    val color = when (c.statusLevel) {
        Level.INFO -> Muted
        Level.OK -> Lime
        Level.BUSY -> Cyan
        Level.WARN -> Amber
        Level.ERROR -> Coral
    }
    val pulse by rememberInfiniteTransition(label = "pulse").animateFloat(
        initialValue = 0.35f, targetValue = 1f,
        animationSpec = infiniteRepeatable(tween(700), RepeatMode.Reverse), label = "pulseAlpha"
    )
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp)).background(Panel).padding(horizontal = 14.dp, vertical = 10.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            Modifier.size(10.dp).clip(CircleShape).background(color)
                .alpha(if (c.statusLevel == Level.BUSY) pulse else 1f)
        )
        Spacer(Modifier.width(10.dp))
        Text(
            c.statusText, color = Color.White, fontSize = 13.sp,
            maxLines = 2, overflow = TextOverflow.Ellipsis, modifier = Modifier.weight(1f)
        )
        Spacer(Modifier.width(8.dp))
        Text("ONNX · ≥${(c.conf * 100).toInt()}%", color = Muted, fontSize = 11.sp, fontWeight = FontWeight.SemiBold)
    }
}