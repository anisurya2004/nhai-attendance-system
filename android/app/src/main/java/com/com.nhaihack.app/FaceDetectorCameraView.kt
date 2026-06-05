package com.nhaihack.app

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.util.AttributeSet
import android.util.Log
import android.widget.FrameLayout
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.ReactContext
import android.content.ContextWrapper
import com.facebook.react.bridge.WritableMap
import com.facebook.react.uimanager.UIManagerHelper
import com.facebook.react.uimanager.events.Event
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class FaceDetectorCameraView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : FrameLayout(context, attrs, defStyleAttr) {

    private val TAG = "FaceDetectorCamera"
    private var previewView: PreviewView = PreviewView(context)
    private var cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()

    private fun getLifecycleOwner(): LifecycleOwner? {
        var ctx = context
        while (ctx is ContextWrapper) {
            if (ctx is LifecycleOwner) {
                return ctx
            }
            ctx = ctx.baseContext
        }
        return null
    }

    override fun requestLayout() {
        super.requestLayout()
        post(measureAndLayout)
    }

    private val measureAndLayout = Runnable {
        measure(
            MeasureSpec.makeMeasureSpec(width, MeasureSpec.EXACTLY),
            MeasureSpec.makeMeasureSpec(height, MeasureSpec.EXACTLY)
        )
        layout(left, top, right, bottom)
    }

    private var ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var ortSession: OrtSession? = null
    private var recognitionSession: OrtSession? = null
    private var livenessSession: OrtSession? = null

    private var inputName: String = "input"
    private var inputWidth: Int = 128
    private var inputHeight: Int = 128
    
    private val DET_INPUT_SIZE = 128
    private val REC_INPUT_SIZE = 112
    private var recInputName: String = "input"
    private var livenessInputName: String = "input"
    
    private var isShuttingDown = false

    // UltraFace (RFB-320) Anchor structure
    private class Anchor(val x: Float, val y: Float, val w: Float, val h: Float)
    private val anchors = ArrayList<Anchor>()

    init {
        Log.d(TAG, "init: Initializing FaceDetectorCameraView")
        previewView.layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT)
        previewView.scaleType = PreviewView.ScaleType.FILL_CENTER
        addView(previewView)

        initModel()
        generateBlazeAnchors()

        post {
            startCamera()
        }
    }

    private fun initModel() {
        try {
            val assetManager = context.assets
            // 1. Load Detection Model (BlazeFace)
            val inputStream: InputStream = assetManager.open("blaze_face_short_range.onnx")
            val modelBytes = inputStream.readBytes()
            inputStream.close()

            ortSession = ortEnv.createSession(modelBytes)
            Log.d(TAG, "ONNX Model BlazeFace loaded successfully.")

            ortSession?.let { session ->
                val inputInfo = session.inputInfo
                if (inputInfo.isNotEmpty()) {
                    inputName = inputInfo.keys.first()
                }
            }
            
            // 2. Load Recognition Model (MobileFaceNet)
            val recStream: InputStream = assetManager.open("mobilefacenet_fp32.onnx")
            val recBytes = recStream.readBytes()
            recStream.close()
            
            recognitionSession = ortEnv.createSession(recBytes)
            Log.d(TAG, "ONNX Model MobileFaceNet loaded successfully.")
            
            recognitionSession?.let { session ->
                val inputInfo = session.inputInfo
                if (inputInfo.isNotEmpty()) {
                    recInputName = inputInfo.keys.first()
                }
            }

            // 3. Load Liveness Model
            val liveStream: InputStream = assetManager.open("liveness_model.onnx")
            val liveBytes = liveStream.readBytes()
            liveStream.close()
            
            livenessSession = ortEnv.createSession(liveBytes)
            Log.d(TAG, "ONNX Model Liveness ViT loaded successfully.")
            
            livenessSession?.let { session ->
                val inputInfo = session.inputInfo
                if (inputInfo.isNotEmpty()) {
                    livenessInputName = inputInfo.keys.first()
                }
            }
            
        } catch (e: Exception) {
            Log.e(TAG, "Error loading ONNX models: ${e.message}", e)
        }
    }

    private fun generateBlazeAnchors() {
        anchors.clear()
        // 16x16 grid with 2 anchors
        for (y in 0 until 16) {
            for (x in 0 until 16) {
                val cx = (x + 0.5f) / 16f
                val cy = (y + 0.5f) / 16f
                anchors.add(Anchor(cx, cy, 1f, 1f))
                anchors.add(Anchor(cx, cy, 1f, 1f))
            }
        }
        // 8x8 grid with 6 anchors
        for (y in 0 until 8) {
            for (x in 0 until 8) {
                val cx = (x + 0.5f) / 8f
                val cy = (y + 0.5f) / 8f
                for (i in 0 until 6) {
                    anchors.add(Anchor(cx, cy, 1f, 1f))
                }
            }
        }
    }

    private fun startCamera() {
        Log.d(TAG, "startCamera: Requesting CameraProvider")
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        cameraProviderFuture.addListener({
            val cameraProvider: ProcessCameraProvider = cameraProviderFuture.get()
            val cameraSelector = CameraSelector.Builder()
                .requireLensFacing(CameraSelector.LENS_FACING_FRONT)
                .build()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(previewView.surfaceProvider)
            }

            val imageAnalysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()

            imageAnalysis.setAnalyzer(cameraExecutor) { imageProxy ->
                processFrame(imageProxy)
            }

            try {
                val lifecycleOwner = getLifecycleOwner()
                if (lifecycleOwner == null) {
                    Log.e(TAG, "startCamera: LifecycleOwner is null, cannot bind camera")
                    return@addListener
                }

                Log.d(TAG, "startCamera: Unbinding all and binding to lifecycle")
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(
                    lifecycleOwner,
                    cameraSelector,
                    preview,
                    imageAnalysis
                )
            } catch (e: Exception) {
                Log.e(TAG, "Failed to bind CameraX use cases: ${e.message}", e)
            }
        }, ContextCompat.getMainExecutor(context))
    }

    private fun processFrame(imageProxy: ImageProxy) {
        if (isShuttingDown) {
            imageProxy.close()
            return
        }
        
        val session = ortSession
        if (session == null) {
            imageProxy.close()
            return
        }

        try {
            val bitmap = imageProxy.toBitmap()
            imageProxy.close()

            if (bitmap == null) return

            val rotationDegrees = imageProxy.imageInfo.rotationDegrees
            val matrix = Matrix()
            matrix.postRotate(rotationDegrees.toFloat())
            matrix.postScale(-1f, 1f) // Mirror
            
            val rotatedBitmap = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
            val resizedBitmap = Bitmap.createScaledBitmap(rotatedBitmap, DET_INPUT_SIZE, DET_INPUT_SIZE, true)

            val numPixels = DET_INPUT_SIZE * DET_INPUT_SIZE
            val floatBuffer = ByteBuffer.allocateDirect(numPixels * 3 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
            val intValues = IntArray(numPixels)
            resizedBitmap.getPixels(intValues, 0, resizedBitmap.width, 0, 0, resizedBitmap.width, resizedBitmap.height)

            for (i in 0 until numPixels) {
                val color = intValues[i]
                val r = ((color shr 16) and 0xFF) / 127.5f - 1.0f
                val g = ((color shr 8) and 0xFF) / 127.5f - 1.0f
                val b = (color and 0xFF) / 127.5f - 1.0f
                floatBuffer.put(r).put(g).put(b)
            }
            floatBuffer.rewind()
                        
            val inputShape = longArrayOf(1, DET_INPUT_SIZE.toLong(), DET_INPUT_SIZE.toLong(), 3)
            val inputTensor = OnnxTensor.createTensor(ortEnv, floatBuffer, inputShape)
            val inputMap = HashMap<String, OnnxTensor>()
            inputMap[inputName] = inputTensor
            
            val outputs = session.run(inputMap)
            inputTensor.close()

            if (outputs.size() == 0) return

            val outputMap = HashMap<String, OnnxTensor>()
            for (entry in outputs) {
                outputMap[entry.key] = entry.value as OnnxTensor
            }

            val scoreName = outputMap.keys.find { it.contains("classificator") } ?: outputMap.keys.elementAt(1)
            val boxName = outputMap.keys.find { it.contains("regressor") } ?: outputMap.keys.elementAt(0)
                        
            val scoreBuffer = outputMap[scoreName]!!.floatBuffer
            val boxBuffer = outputMap[boxName]!!.floatBuffer
                        
            var maxProb = -1.0f
            var bestIdx = -1
                        
            for (i in 0 until 896) {
                val logit = scoreBuffer.get(i)
                val prob = (1.0 / (1.0 + Math.exp(-logit.toDouble()))).toFloat()
                if (prob > maxProb) {
                    maxProb = prob
                    bestIdx = i
                }
            }

            if (maxProb > 0.65f && bestIdx != -1) {
                val rawDx = boxBuffer.get(bestIdx * 16)
                val rawDy = boxBuffer.get(bestIdx * 16 + 1)
                val rawDw = boxBuffer.get(bestIdx * 16 + 2)
                val rawDh = boxBuffer.get(bestIdx * 16 + 3)
                
                val anchor = anchors[bestIdx]
                val cx = rawDx / 128f + anchor.x
                val cy = rawDy / 128f + anchor.y
                val w = rawDw / 128f
                val h = rawDh / 128f

                var left = (cx - (w / 2f)).coerceIn(0.0f, 1.0f)
                var top = (cy - (h / 2f)).coerceIn(0.0f, 1.0f)
                var right = (cx + (w / 2f)).coerceIn(0.0f, 1.0f)
                var bottom = (cy + (h / 2f)).coerceIn(0.0f, 1.0f)

                val normX = left
                val normY = top
                val normW = (right - left)
                val normH = (bottom - top)
                
                // Save state for on-demand verification
                FaceAuthManager.latestFrame = rotatedBitmap
                FaceAuthManager.latestBBox = floatArrayOf(normX, normY, normW, normH)

                post {
                    dispatchFaceEvent(normX, normY, normW, normH, maxProb)
                }
            } else {
                FaceAuthManager.latestFrame = null
                FaceAuthManager.latestBBox = null
                FaceAuthManager.latestEmbedding = null
                post {
                    dispatchFaceEvent(0f, 0f, 0f, 0f, 0f)
                }
            }

            outputs.close()
        } catch (e: Exception) {
            Log.e(TAG, "Error running ONNX inference", e)
            imageProxy.close()
        }
    }

    inner class FaceDetectedEvent(surfaceId: Int, viewId: Int, private val eventMap: WritableMap) : Event<FaceDetectedEvent>(surfaceId, viewId) {
        override fun getEventName() = "onFaceDetected"
        override fun getEventData() = eventMap
    }

    private fun dispatchFaceEvent(x: Float, y: Float, w: Float, h: Float, confidence: Float) {
        val reactContext = context as? ReactContext ?: return
        val event: WritableMap = Arguments.createMap()
        
        event.putDouble("x", x.toDouble())
        event.putDouble("y", y.toDouble())
        event.putDouble("width", w.toDouble())
        event.putDouble("height", h.toDouble())
        event.putDouble("confidence", confidence.toDouble())

        val dispatcher = UIManagerHelper.getEventDispatcherForReactTag(reactContext, id)
        dispatcher?.dispatchEvent(FaceDetectedEvent(-1, id, event))
    }

    fun onDestroy() {
        Log.d(TAG, "onDestroy: Shutting down FaceDetectorCameraView")
        isShuttingDown = true
        cameraExecutor.shutdown()
        
        try {
            Log.d(TAG, "onDestroy: Unbinding CameraProvider")
            val cameraProvider = ProcessCameraProvider.getInstance(context).get()
            cameraProvider.unbindAll()
        } catch (e: Exception) {
            Log.e(TAG, "onDestroy: Failed to unbind camera", e)
        }

        try {
            ortSession?.close()
            recognitionSession?.close()
            livenessSession?.close()
        } catch (e: Exception) { 
            Log.e(TAG, "onDestroy: Error closing ONNX sessions", e)
        }
    }
}
