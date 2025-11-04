package com.makers.yolov11pose

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.util.Log
import android.view.View
import android.net.Uri
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.AspectRatio
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.makers.yolov11pose.Constants.LABELS_PATH
import com.makers.yolov11pose.Constants.MODEL_PATH
import com.makers.yolov11pose.databinding.ActivityMainBinding
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import androidx.camera.core.ImageProxy
import android.graphics.Canvas
import android.content.Intent
import android.app.Activity
import android.provider.MediaStore
import android.graphics.BitmapFactory
import android.widget.ImageView
import android.widget.Button

class MainActivity : AppCompatActivity(), Detector.DetectorListener {
    private lateinit var binding: ActivityMainBinding
    private val isFrontCamera = false

    private var preview: Preview? = null
    private var imageAnalyzer: ImageAnalysis? = null
    private var camera: Camera? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private lateinit var detector: Detector

    private var detectorRunning = false

    private lateinit var cameraExecutor: ExecutorService

    // add under other fields in MainActivity
    private var lastFrameWidth: Int = 0
    private var lastFrameHeight: Int = 0

    private var lastLetterboxOffsetX = 0f // offset in detector input
    private var lastLetterboxOffsetY = 0f
    private var lastLetterboxScale = 1f   // scale factor used in letterbox

    private var isVideoSource = false

    private val PICK_IMAGE_REQUEST = 101

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        isVideoSource = false
        cameraProviderFuture.addListener({
            cameraProvider  = cameraProviderFuture.get()
            bindCameraUseCases()
        }, ContextCompat.getMainExecutor(this))
    }

    private fun bindCameraUseCases() {
        val cameraProvider = cameraProvider ?: throw IllegalStateException("Camera initialization failed.")

        lastLetterboxScale = 1f
        lastLetterboxOffsetX = 0f
        lastLetterboxOffsetY = 0f

        val rotation = binding.viewFinder.display.rotation

        val cameraSelector = CameraSelector
            .Builder()
            .requireLensFacing(CameraSelector.LENS_FACING_BACK)
            .build()

        preview =  Preview.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_4_3)
            .setTargetRotation(rotation)
            .build()

        imageAnalyzer = ImageAnalysis.Builder()
            .setTargetAspectRatio(AspectRatio.RATIO_4_3)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setTargetRotation(binding.viewFinder.display.rotation)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()

        imageAnalyzer?.setAnalyzer(cameraExecutor) { imageProxy ->
            // capture rotation BEFORE closing imageProxy
            val rotationDegrees = imageProxy.imageInfo.rotationDegrees

            val bitmap = imageProxyToBitmap(imageProxy)
            // close imageProxy as soon as possible
            imageProxy.close()

            // rotate / flip as needed
            val matrix = Matrix().apply {
                postRotate(rotationDegrees.toFloat())
                if (isFrontCamera) {
                    postScale(-1f, 1f, bitmap.width.toFloat(), bitmap.height.toFloat())
                }
            }
            val rotatedBitmap = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)

            // store exact size that we pass to the detector (for correct scaling later)
            lastFrameWidth = rotatedBitmap.width
            lastFrameHeight = rotatedBitmap.height

            detector.detect(rotatedBitmap)
        }



        cameraProvider.unbindAll()

        try {
            camera = cameraProvider.bindToLifecycle(
                this,
                cameraSelector,
                preview,
                imageAnalyzer
            )

            preview?.setSurfaceProvider(binding.viewFinder.surfaceProvider)

            // ensure overlay matches preview view size once laid out
            binding.viewFinder.post {
                val w = binding.viewFinder.width.takeIf { it > 0 } ?: binding.overlay.width
                val h = binding.viewFinder.height.takeIf { it > 0 } ?: binding.overlay.height
                binding.overlay.layoutParams.width = w
                binding.overlay.layoutParams.height = h
                binding.overlay.requestLayout()
                binding.overlay.setOverlaySize(w, h)
            }

        } catch(exc: Exception) {
            Log.e(TAG, "Use case binding failed", exc)
        }
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }
    private fun stopCamera() {
    try {
        cameraProvider?.unbindAll()
        Log.d(TAG, "Camera stopped successfully.")
    } catch (e: Exception) {
        Log.e(TAG, "Error stopping camera", e)
    }
}

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()) {
        if (it[Manifest.permission.CAMERA] == true) { startCamera() }
    }

    private val pickVideoLauncher = registerForActivityResult(
    ActivityResultContracts.GetContent()
) { uri ->
    uri?.let {
        startVideoInference(uri)
        binding.btnStopVideo.visibility = View.VISIBLE
        binding.btnSelectVideo.visibility = View.GONE
    }
}


    private fun imageProxyToBitmap(imageProxy: ImageProxy): Bitmap {
        return if (imageProxy.format == android.graphics.ImageFormat.YUV_420_888) {
            val yBuffer = imageProxy.planes[0].buffer
            val uBuffer = imageProxy.planes[1].buffer
            val vBuffer = imageProxy.planes[2].buffer

            val ySize = yBuffer.remaining()
            val uSize = uBuffer.remaining()
            val vSize = vBuffer.remaining()

            val nv21 = ByteArray(ySize + uSize + vSize)
            yBuffer.get(nv21, 0, ySize)
            vBuffer.get(nv21, ySize, vSize)
            uBuffer.get(nv21, ySize + vSize, uSize)

            val yuvImage = android.graphics.YuvImage(
                nv21,
                android.graphics.ImageFormat.NV21,
                imageProxy.width,
                imageProxy.height,
                null
            )

            val out = java.io.ByteArrayOutputStream()
            yuvImage.compressToJpeg(android.graphics.Rect(0, 0, imageProxy.width, imageProxy.height), 100, out)
            val imageBytes = out.toByteArray()
            android.graphics.BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
        } else {
            // RGBA_8888 or other formats — just copy the buffer
            val bitmap = Bitmap.createBitmap(imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888)
            imageProxy.planes[0].buffer.rewind()
            bitmap.copyPixelsFromBuffer(imageProxy.planes[0].buffer)
            bitmap
        }
    }


    private var videoDecoderExecutor: ExecutorService? = null
    private var stopVideoFlag = false

    private fun startVideoInference(videoUri: Uri) {
        binding.viewFinder.visibility = View.GONE
        binding.videoPreview.visibility = View.VISIBLE
        binding.videoPreview.setImageBitmap(null)
        stopVideoFlag = false
        isVideoSource = true

        binding.videoPreview.post {
            val overlayWidth = binding.videoPreview.width.takeIf { it > 0 } ?: 1
            val overlayHeight = binding.videoPreview.height.takeIf { it > 0 } ?: 1

            // ✅ Ensure overlay knows video preview dimensions
            binding.overlay.setOverlaySize(overlayWidth, overlayHeight)
            binding.overlay.clear()

            videoDecoderExecutor = Executors.newSingleThreadExecutor()
            videoDecoderExecutor?.execute {
                decodeVideoFramesFast(videoUri)
            }
        }
    }

    private fun decodeVideoFramesFast(videoUri: Uri, frameSkip: Int = 1) {
        val retriever = android.media.MediaMetadataRetriever()
        try {
            retriever.setDataSource(this, videoUri)
            val durationMs = retriever.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: 0L

            var timeUs = 0L
            val frameIntervalUs = 33_000L
            var frameCount = 0

            while (timeUs < durationMs * 1000 && !stopVideoFlag) {
                if (frameSkip > 0 && frameCount % (frameSkip + 1) != 0) {
                    timeUs += frameIntervalUs
                    frameCount++
                    continue
                }

                val frameBitmap = retriever.getFrameAtTime(timeUs, android.media.MediaMetadataRetriever.OPTION_CLOSEST)
                frameBitmap?.let { bitmap ->

                    // Keep original size for overlay mapping
                    lastFrameWidth = bitmap.width
                    lastFrameHeight = bitmap.height

                    // Letterbox to detector input size
                    val inputSize = 640
                    val scale = minOf(inputSize.toFloat() / bitmap.width, inputSize.toFloat() / bitmap.height)
                    val dx = (inputSize - bitmap.width * scale) / 2f
                    val dy = (inputSize - bitmap.height * scale) / 2f

                    lastLetterboxScale = scale // Scale factor from original to 640x640 letterbox
                    lastLetterboxOffsetX = dx   // Padding in 640x640 space
                    lastLetterboxOffsetY = dy

                    val preprocessed = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
                    val canvas = Canvas(preprocessed)
                    val matrix = Matrix().apply {
                        postScale(scale, scale)
                        postTranslate(dx, dy)
                    }
                    canvas.drawBitmap(bitmap, matrix, null)

                    detector.detect(preprocessed)

                    runOnUiThread {
                        binding.videoPreview.setImageBitmap(bitmap)
                        //binding.overlay.setOverlaySize(binding.videoPreview.width, binding.videoPreview.height)
                    }
                }

                timeUs += frameIntervalUs
                frameCount++
            }

        } catch (e: Exception) {
            Log.e(TAG, "Video inference error", e)
        } finally {
            retriever.release()
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == PICK_IMAGE_REQUEST && resultCode == Activity.RESULT_OK) {
            val uri = data?.data ?: return
            runImageInference(uri)
        }
    }

    private fun runImageInference(uri: Uri) {
        try {
            val inputStream = contentResolver.openInputStream(uri)
            val srcBitmap = BitmapFactory.decodeStream(inputStream)
            inputStream?.close()

            if (srcBitmap == null) {
                Log.e(TAG, "Failed to decode bitmap from uri")
                return
            }

            // Display the chosen image in your ImageView (fitCenter)
            binding.videoPreview.visibility = View.VISIBLE
            binding.viewFinder.visibility = View.GONE
            binding.videoPreview.setImageBitmap(srcBitmap)

            // Make overlay match the displayed view size
            binding.overlay.setOverlaySize(binding.videoPreview.width.takeIf { it > 0 } ?: srcBitmap.width,
                binding.videoPreview.height.takeIf { it > 0 } ?: srcBitmap.height)
            binding.overlay.clear()

            // Prepare letterboxed 640x640 image exactly like your video path
            val inputSize = 640
            // compute scale / padding from original -> inputSize letterbox
            val scale = minOf(inputSize.toFloat() / srcBitmap.width.toFloat(),
                inputSize.toFloat() / srcBitmap.height.toFloat())
            val dx = (inputSize - srcBitmap.width * scale) / 2f
            val dy = (inputSize - srcBitmap.height * scale) / 2f

            // Save these so onDetect() can inverse the letterbox mapping correctly
            lastLetterboxScale = scale
            lastLetterboxOffsetX = dx
            lastLetterboxOffsetY = dy

            // lastFrameWidth/Height must hold the ORIGINAL frame size (used when mapping back)
            lastFrameWidth = srcBitmap.width
            lastFrameHeight = srcBitmap.height

            // Create preprocessed 640x640 letterboxed bitmap
            val preprocessed = Bitmap.createBitmap(inputSize, inputSize, Bitmap.Config.ARGB_8888)
            val c = Canvas(preprocessed)
            val matrix = Matrix().apply {
                postScale(scale, scale)
                postTranslate(dx, dy)
            }
            c.drawBitmap(srcBitmap, matrix, null)

            // Ensure mapping branch uses video-like mapping
            isVideoSource = true
            detectorRunning = true

            // Run detection on preprocessed image (off main thread)
            Thread {
                detector.detect(preprocessed)
            }.start()

        } catch (e: Exception) {
            Log.e(TAG, "Error running image inference", e)
        }
    }


    override fun onDestroy() {
        super.onDestroy()
        detector.clear()
        cameraExecutor.shutdown()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    binding = ActivityMainBinding.inflate(layoutInflater)
    setContentView(binding.root)

    detector = Detector(baseContext, MODEL_PATH, LABELS_PATH, this)
    detector.setup()

    cameraExecutor = Executors.newSingleThreadExecutor()

    // Request permissions first
    if (!allPermissionsGranted()) {
        ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS)
    }

    // Start camera only when button clicked

        binding.btnStart.setOnClickListener {
            if (allPermissionsGranted()) {
                detectorRunning = true

                // --- Reset UI before starting camera ---
                stopVideoFlag = true
                videoDecoderExecutor?.shutdownNow()
                videoDecoderExecutor = null

                // Hide all non-camera views
                binding.videoPreview.visibility = View.GONE
                binding.btnStopVideo.visibility = View.GONE
                binding.btnSelectVideo.visibility = View.GONE
                binding.btnSelectImage.visibility = View.GONE
                binding.startSelectContainer.visibility = View.GONE

                // Clear old overlays and images
                binding.videoPreview.setImageBitmap(null)
                binding.overlay.apply {
                    clear()
                    setResults(emptyList())
                    invalidate()
                }

                // Show camera preview
                binding.viewFinder.visibility = View.VISIBLE

                // Start the actual camera
                startCamera()

                // Toggle buttons
                binding.btnStart.visibility = View.GONE
                binding.btnStop.visibility = View.VISIBLE
            } else {
                ActivityCompat.requestPermissions(this, REQUIRED_PERMISSIONS, REQUEST_CODE_PERMISSIONS)
            }
        }

        binding.btnSelectVideo.setOnClickListener {
    pickVideoLauncher.launch("video/*")
        detectorRunning = true
    binding.startSelectContainer.visibility = View.GONE
    binding.btnStopVideo.visibility = View.VISIBLE
}

        binding.btnStop.setOnClickListener {
            detectorRunning = false
            stopCamera()

            // Clear overlay completely
            binding.overlay.apply {
                clear()
                setResults(emptyList())
                invalidate()
            }

            // Hide camera preview
            binding.viewFinder.visibility = View.GONE

            // Reset buttons and show select options again
            binding.btnStart.visibility = View.VISIBLE
            binding.btnStop.visibility = View.GONE
            binding.btnSelectVideo.visibility = View.VISIBLE
            binding.btnSelectImage.visibility = View.VISIBLE
            binding.startSelectContainer.visibility = View.VISIBLE

            // Ensure image preview stays hidden until user chooses
            binding.videoPreview.visibility = View.GONE
        }

binding.btnStopVideo.setOnClickListener {
    detectorRunning = false
    stopVideoFlag = true
    videoDecoderExecutor?.shutdownNow()
    videoDecoderExecutor = null

    // Hide video, show camera
    binding.videoPreview.visibility = View.GONE
    binding.viewFinder.visibility = View.VISIBLE

        // Clear last frame and bounding boxes
    binding.videoPreview.setImageBitmap(null)
    binding.overlay.apply {
        clear()           // clear any stored results
        setResults(emptyList())  // ensure no boxes remain
        invalidate()      // redraw
    }
    binding.overlay.clear()
    binding.overlay.setOverlaySize(0, 0)
    // Reset buttons
    binding.btnSelectVideo.visibility = View.VISIBLE
    binding.btnStopVideo.visibility = View.GONE
    binding.startSelectContainer.visibility = View.VISIBLE
}

        findViewById<Button>(R.id.btnSelectImage).setOnClickListener {
            val intent = Intent(Intent.ACTION_PICK, MediaStore.Images.Media.EXTERNAL_CONTENT_URI)
            startActivityForResult(intent, PICK_IMAGE_REQUEST)
        }

}

    companion object {
        private const val TAG = "Camera"
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = mutableListOf (
            Manifest.permission.CAMERA
        ).toTypedArray()
    }

    override fun onEmptyDetect() {
        runOnUiThread {
            binding.overlay.clear()
        }
        binding.overlay.invalidate()
    }
    //Log.d(TAG, "Overlay size - W: ${overlayW}, H: ${overlayH}")

    //Log.d(TAG, "videopreview size - W: ${binding.videoPreview.width.toFloat()}, H: ${binding.videoPreview.height.toFloat()}")
    //Log.d(TAG, "lastframe size - W: ${lastFrameWidth.toFloat()}, H: ${lastFrameHeight.toFloat()}")

    //Log.d(TAG, "ori box - x1: ${box.x1}, y1: ${box.y1}, x2: ${box.x2}, y2: ${box.y2}")
    //Log.d(TAG, "orig box - x1: ${origX1}, y1: ${origY1}, x2: ${origX2}, y2: ${origY2}")



    override fun onDetect(boundingBoxes: List<BoundingBox>, inferenceTime: Long) {
        if (!detectorRunning) return

        // quick guard: overlay must be laid out
        if (binding.overlay.width == 0 || binding.overlay.height == 0) return

        val INPUT_SIZE = 640f

        // Detect whether incoming boxes are normalized (0..1) or already in detector pixels (>1)
        val maxCoord = boundingBoxes.fold(0f) { acc, b ->
            maxOf(acc, maxOf(maxOf(b.x1, b.y1), maxOf(b.x2, b.y2)))
        }
        val coordsAreNormalized = maxCoord <= 1.01f

        if (isVideoSource) {
            // --- Video mode: need letterbox inverse mapping ---
            val frameAspect = if (lastFrameHeight > 0) lastFrameWidth.toFloat() / lastFrameHeight.toFloat() else 1f
            val previewWidth = binding.videoPreview.width.toFloat()
            val previewHeight = binding.videoPreview.height.toFloat()
            val previewAspect = if (previewHeight > 0f) previewWidth / previewHeight else 1f

            val displayedWidth: Float
            val displayedHeight: Float
            val offsetX: Float
            val offsetY: Float

            if (frameAspect > previewAspect) {
                // width fills, letterbox top/bottom
                displayedWidth = previewWidth
                displayedHeight = previewWidth / frameAspect
                offsetX = 0f
                offsetY = (previewHeight - displayedHeight) / 2f
            } else {
                // height fills, letterbox left/right
                displayedHeight = previewHeight
                displayedWidth = previewHeight * frameAspect
                offsetY = 0f
                offsetX = (previewWidth - displayedWidth) / 2f
            }

            val mapped = boundingBoxes.mapNotNull { box ->
                try {
                    // 1) Convert incoming box to detector-pixel coords (0..INPUT_SIZE)
                    val b_x1_px = if (coordsAreNormalized) box.x1 * INPUT_SIZE else box.x1
                    val b_y1_px = if (coordsAreNormalized) box.y1 * INPUT_SIZE else box.y1
                    val b_x2_px = if (coordsAreNormalized) box.x2 * INPUT_SIZE else box.x2
                    val b_y2_px = if (coordsAreNormalized) box.y2 * INPUT_SIZE else box.y2

                    // 2) Remove the letterbox padding that was applied when creating the model input:
                    //    lastLetterboxOffsetX/Y are in detector-pixel coords (0..INPUT_SIZE) and lastLetterboxScale
                    val noletter_x1 = (b_x1_px - lastLetterboxOffsetX) / lastLetterboxScale
                    val noletter_y1 = (b_y1_px - lastLetterboxOffsetY) / lastLetterboxScale
                    val noletter_x2 = (b_x2_px - lastLetterboxOffsetX) / lastLetterboxScale
                    val noletter_y2 = (b_y2_px - lastLetterboxOffsetY) / lastLetterboxScale

                    // 3) Now noletter_* are in original-frame pixels (width = lastFrameWidth, height = lastFrameHeight)
                    //    map to displayed video area
                    val x1Disp = (noletter_x1 / lastFrameWidth.toFloat()) * displayedWidth + offsetX
                    val y1Disp = (noletter_y1 / lastFrameHeight.toFloat()) * displayedHeight + offsetY
                    val x2Disp = (noletter_x2 / lastFrameWidth.toFloat()) * displayedWidth + offsetX
                    val y2Disp = (noletter_y2 / lastFrameHeight.toFloat()) * displayedHeight + offsetY

                    // Clamp to preview bounds
                    val x1c = x1Disp.coerceIn(0f, binding.videoPreview.width.toFloat())
                    val y1c = y1Disp.coerceIn(0f, binding.videoPreview.height.toFloat())
                    val x2c = x2Disp.coerceIn(0f, binding.videoPreview.width.toFloat())
                    val y2c = y2Disp.coerceIn(0f, binding.videoPreview.height.toFloat())

                    // Remap pose (if present) the same way
                    val mappedPose: Array<FloatArray>? = box.pose?.let { poseArr ->
                        val out = Array(poseArr.size) { FloatArray(3) }
                        for (i in poseArr.indices) {
                            val kx_px = poseArr[i][0]  // already stored as detector pixels (0..INPUT_SIZE)
                            val ky_px = poseArr[i][1]
                            val kc = poseArr[i].getOrNull(2) ?: 0f

                            val kx_nl = (kx_px - lastLetterboxOffsetX) / lastLetterboxScale
                            val ky_nl = (ky_px - lastLetterboxOffsetY) / lastLetterboxScale

                            val kx_disp = (kx_nl / lastFrameWidth.toFloat()) * displayedWidth + offsetX
                            val ky_disp = (ky_nl / lastFrameHeight.toFloat()) * displayedHeight + offsetY

                            out[i][0] = kx_disp.coerceIn(0f, binding.videoPreview.width.toFloat())
                            out[i][1] = ky_disp.coerceIn(0f, binding.videoPreview.height.toFloat())
                            out[i][2] = kc
                        }
                        out
                    }

                    BoundingBox(
                        x1 = x1c,
                        y1 = y1c,
                        x2 = x2c,
                        y2 = y2c,
                        w = (x2c - x1c).coerceAtLeast(0f),
                        h = (y2c - y1c).coerceAtLeast(0f),
                        cx = (x1c + x2c) / 2f,
                        cy = (y1c + y2c) / 2f,
                        cnf = box.cnf,
                        cls = box.cls,
                        clsName = box.clsName,
                        pose = mappedPose
                    )
                } catch (e: Exception) {
                    Log.e(TAG, "video mapping error", e)
                    null
                }
            }

            runOnUiThread {
                binding.overlay.setOverlaySize(binding.videoPreview.width, binding.videoPreview.height)
                binding.overlay.setResults(mapped)
            }

        } else {
            // --- CameraX live mode: simpler, no letterbox offsets involved ---
            val overlayW = binding.overlay.width.toFloat()
            val overlayH = binding.overlay.height.toFloat()

            val mapped = boundingBoxes.mapNotNull { box ->
                try {
                    if (coordsAreNormalized) {
                        // normalized 0..1 -> overlay pixels
                        val x1 = (box.x1 * overlayW).coerceIn(0f, overlayW)
                        val y1 = (box.y1 * overlayH).coerceIn(0f, overlayH)
                        val x2 = (box.x2 * overlayW).coerceIn(0f, overlayW)
                        val y2 = (box.y2 * overlayH).coerceIn(0f, overlayH)

                        val mappedPose = box.pose?.let { poseArr ->
                            val out = Array(poseArr.size) { FloatArray(3) }
                            for (i in poseArr.indices) {
                                val kx = poseArr[i][0]
                                val ky = poseArr[i][1]
                                val kc = poseArr[i].getOrNull(2) ?: 0f
                                // pose are detector pixels (0..INPUT_SIZE) -> map to overlay pixels
                                out[i][0] = (kx / INPUT_SIZE) * overlayW
                                out[i][1] = (ky / INPUT_SIZE) * overlayH
                                out[i][2] = kc
                            }
                            out
                        }

                        BoundingBox(
                            x1 = x1, y1 = y1, x2 = x2, y2 = y2,
                            w = (x2 - x1).coerceAtLeast(0f),
                            h = (y2 - y1).coerceAtLeast(0f),
                            cx = (x1 + x2) / 2f, cy = (y1 + y2) / 2f,
                            cnf = box.cnf, cls = box.cls, clsName = box.clsName,
                            pose = mappedPose
                        )
                    } else {
                        // incoming box already in detector pixels (0..INPUT_SIZE)
                        val x1 = ((box.x1 / INPUT_SIZE) * overlayW).coerceIn(0f, overlayW)
                        val y1 = ((box.y1 / INPUT_SIZE) * overlayH).coerceIn(0f, overlayH)
                        val x2 = ((box.x2 / INPUT_SIZE) * overlayW).coerceIn(0f, overlayW)
                        val y2 = ((box.y2 / INPUT_SIZE) * overlayH).coerceIn(0f, overlayH)

                        val mappedPose = box.pose?.let { poseArr ->
                            val out = Array(poseArr.size) { FloatArray(3) }
                            for (i in poseArr.indices) {
                                val kx = poseArr[i][0]
                                val ky = poseArr[i][1]
                                val kc = poseArr[i].getOrNull(2) ?: 0f
                                out[i][0] = (kx / INPUT_SIZE) * overlayW
                                out[i][1] = (ky / INPUT_SIZE) * overlayH
                                out[i][2] = kc
                            }
                            out
                        }

                        BoundingBox(
                            x1 = x1, y1 = y1, x2 = x2, y2 = y2,
                            w = (x2 - x1).coerceAtLeast(0f),
                            h = (y2 - y1).coerceAtLeast(0f),
                            cx = (x1 + x2) / 2f, cy = (y1 + y2) / 2f,
                            cnf = box.cnf, cls = box.cls, clsName = box.clsName,
                            pose = mappedPose
                        )
                    }
                } catch (e: Exception) {
                    Log.e(TAG, "camera mapping error", e)
                    null
                }
            }

            runOnUiThread {
                binding.overlay.setOverlaySize(binding.overlay.width, binding.overlay.height)
                binding.overlay.setResults(mapped)
            }
        }

        Log.d(TAG, "onDetect: inferenceTime=${inferenceTime}ms, boxes=${boundingBoxes.size}")

        // Debug: print first mapped box coordinates so we can see final numbers
        if (boundingBoxes.isNotEmpty()) {
            val b = boundingBoxes[0]
            Log.d(TAG, "ori box - x1: ${b.x1}, y1: ${b.y1}, x2: ${b.x2}, y2: ${b.y2}")
        }
    }



}
