package com.nhaihack.app

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

object FaceOnnxEngine {
    private const val TAG = "FaceOnnxEngine"
    
    private var ortEnv: OrtEnvironment? = null
    private var detSession: OrtSession? = null
    private var recSession: OrtSession? = null
    private var livenessV2Session: OrtSession? = null
    private var livenessV1SESession: OrtSession? = null

    private var detInputName = "input"
    private var recInputName = "input"
    private var livenessV2InputName = "input"
    private var livenessV1SEInputName = "input"

    private const val DET_WIDTH = 128
    private const val DET_HEIGHT = 128
    private const val REC_SIZE = 112

    private class Anchor(val x: Float, val y: Float, val w: Float, val h: Float)
    private val anchors = ArrayList<Anchor>()

    fun init(context: Context) {
        if (ortEnv != null) return
        try {
            ortEnv = OrtEnvironment.getEnvironment()
            
            // Detection
            var stream = context.assets.open("blaze_face_short_range.onnx")
            var bytes = stream.readBytes()
            stream.close()
            detSession = ortEnv!!.createSession(bytes)
            detInputName = detSession!!.inputInfo.keys.first()

            // Recognition
            stream = context.assets.open("w600k_mbf.onnx")
            bytes = stream.readBytes()
            stream.close()
            recSession = ortEnv!!.createSession(bytes)
            recInputName = recSession!!.inputInfo.keys.first()

            // Liveness V2
            stream = context.assets.open("minifasnet_v2.onnx")
            bytes = stream.readBytes()
            stream.close()
            livenessV2Session = ortEnv!!.createSession(bytes)
            livenessV2InputName = livenessV2Session!!.inputInfo.keys.first()

            // Liveness V1SE
            stream = context.assets.open("minifasnet_v1se.onnx")
            bytes = stream.readBytes()
            stream.close()
            livenessV1SESession = ortEnv!!.createSession(bytes)
            livenessV1SEInputName = livenessV1SESession!!.inputInfo.keys.first()

            generateBlazeAnchors()
            Log.d(TAG, "FaceOnnxEngine Initialized Successfully with MiniFASNet models.")
        } catch (e: Exception) {
            Log.e(TAG, "Error initializing ONNX Engine", e)
        }
    }

    private fun generateBlazeAnchors() {
        anchors.clear()
        for (y in 0 until 16) {
            for (x in 0 until 16) {
                val cx = (x + 0.5f) / 16f
                val cy = (y + 0.5f) / 16f
                anchors.add(Anchor(cx, cy, 1f, 1f))
                anchors.add(Anchor(cx, cy, 1f, 1f))
            }
        }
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

    private fun runMiniFASNet(bitmap: Bitmap, cx: Float, cy: Float, maxSide: Float, scale: Float, session: OrtSession, inputName: String): Float {
        val newSide = maxSide * scale
        val newX = (cx - newSide / 2f).toInt()
        val newY = (cy - newSide / 2f).toInt()
        val newSideInt = newSide.toInt()

        var startX = newX
        var startY = newY
        var endX = newX + newSideInt
        var endY = newY + newSideInt

        startX = Math.max(0, startX)
        startY = Math.max(0, startY)
        endX = Math.min(bitmap.width, endX)
        endY = Math.min(bitmap.height, endY)

        val cropW = endX - startX
        val cropH = endY - startY

        if (cropW <= 0 || cropH <= 0) return 0f

        val cropped = Bitmap.createBitmap(bitmap, startX, startY, cropW, cropH)
        val resized = Bitmap.createScaledBitmap(cropped, 80, 80, true)

        val numPixels = 80 * 80
        val floatBuffer = ByteBuffer.allocateDirect(numPixels * 3 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val intValues = IntArray(numPixels)
        resized.getPixels(intValues, 0, 80, 0, 0, 80, 80)

        val rChan = FloatArray(numPixels)
        val gChan = FloatArray(numPixels)
        val bChan = FloatArray(numPixels)

        for (i in 0 until numPixels) {
            val color = intValues[i]
            rChan[i] = ((color shr 16) and 0xFF).toFloat()
            gChan[i] = ((color shr 8) and 0xFF).toFloat()
            bChan[i] = (color and 0xFF).toFloat()
        }

        // MiniFASNet models trained with OpenCV (cv2.imread) expect BGR channel order
        floatBuffer.put(bChan).put(gChan).put(rChan).rewind()

        val inputShape = longArrayOf(1, 3, 80, 80)
        val inputTensor = OnnxTensor.createTensor(ortEnv, floatBuffer, inputShape)
        val inputMap = mapOf(inputName to inputTensor)

        val outputs = session.run(inputMap)
        inputTensor.close()

        var realFaceProb = 0f
        if (outputs.size() > 0) {
            val outTensor = outputs.first().value as OnnxTensor
            val logits = outTensor.floatBuffer
            val numClasses = logits.capacity()
            
            var maxLogit = Double.NEGATIVE_INFINITY
            for (i in 0 until numClasses) {
                if (logits.get(i).toDouble() > maxLogit) maxLogit = logits.get(i).toDouble()
            }
            
            var sumExp = 0.0
            for (i in 0 until numClasses) {
                sumExp += Math.exp(logits.get(i).toDouble() - maxLogit)
            }
            // Index 1 is Real Face
            realFaceProb = (Math.exp(logits.get(1).toDouble() - maxLogit) / sumExp).toFloat()
        }
        outputs.close()
        return realFaceProb
    }

    private fun checkLiveness(bitmap: Bitmap, cx: Float, cy: Float, maxSide: Float) {
        if (livenessV2Session != null && livenessV1SESession != null) {
            val probV2 = runMiniFASNet(bitmap, cx, cy, maxSide, 2.7f, livenessV2Session!!, livenessV2InputName)
            val probV1SE = runMiniFASNet(bitmap, cx, cy, maxSide, 4.0f, livenessV1SESession!!, livenessV1SEInputName)
            
            val avgProb = (probV2 + probV1SE) / 2f
            Log.d(TAG, "Liveness Average RealFace Prob: $avgProb (V2: $probV2, V1SE: $probV1SE)")
            
            if (avgProb < 0.85f) {
                Log.w(TAG, "Spoof Detected! Score: $avgProb")
                throw RuntimeException("SPOOF_DETECTED")
            }
        }
    }
    
    class FaceDetectionResult(val bbox: FloatArray, val landmarks: FloatArray)

    private fun detectFace(bitmap: Bitmap): FaceDetectionResult? {
        if (detSession == null) return null

        val resized = Bitmap.createScaledBitmap(bitmap, DET_WIDTH, DET_HEIGHT, true)
        val numPixels = DET_WIDTH * DET_HEIGHT
        val floatBuffer = ByteBuffer.allocateDirect(numPixels * 3 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val intValues = IntArray(numPixels)
        resized.getPixels(intValues, 0, DET_WIDTH, 0, 0, DET_WIDTH, DET_HEIGHT)

        for (i in 0 until numPixels) {
            val color = intValues[i]
            val r = ((color shr 16) and 0xFF) / 127.5f - 1.0f
            val g = ((color shr 8) and 0xFF) / 127.5f - 1.0f
            val b = (color and 0xFF) / 127.5f - 1.0f
            floatBuffer.put(r).put(g).put(b)
        }
        floatBuffer.rewind()

        val inputShape = longArrayOf(1, DET_HEIGHT.toLong(), DET_WIDTH.toLong(), 3)
        val inputTensor = OnnxTensor.createTensor(ortEnv, floatBuffer, inputShape)
        val inputMap = mapOf(detInputName to inputTensor)

        val outputs = detSession!!.run(inputMap)
        inputTensor.close()

        if (outputs.size() == 0) return null

        val outputMap = HashMap<String, OnnxTensor>()
        for (entry in outputs) outputMap[entry.key] = entry.value as OnnxTensor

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

        outputs.close()

        if (maxProb < 0.60f || bestIdx == -1) return null

        val rawDx = boxBuffer.get(bestIdx * 16)
        val rawDy = boxBuffer.get(bestIdx * 16 + 1)
        val rawDw = boxBuffer.get(bestIdx * 16 + 2)
        val rawDh = boxBuffer.get(bestIdx * 16 + 3)

        val anchor = anchors[bestIdx]
        val cxDet = rawDx / 128f + anchor.x
        val cyDet = rawDy / 128f + anchor.y
        val w = rawDw / 128f
        val h = rawDh / 128f

        val normX = (cxDet - (w / 2f)).coerceIn(0.0f, 1.0f)
        val normY = (cyDet - (h / 2f)).coerceIn(0.0f, 1.0f)
        val normW = (w).coerceIn(0.0f, 1.0f - normX)
        val normH = (h).coerceIn(0.0f, 1.0f - normY)
        
        // Extract 4 landmarks (RightEye, LeftEye, Nose, Mouth)
        val pts = FloatArray(8)
        for (i in 0 until 4) {
            pts[2 * i] = boxBuffer.get(bestIdx * 16 + 4 + 2 * i) / 128f + anchor.x
            pts[2 * i + 1] = boxBuffer.get(bestIdx * 16 + 4 + 2 * i + 1) / 128f + anchor.y
        }

        return FaceDetectionResult(floatArrayOf(normX, normY, normW, normH, maxProb), pts)
    }

    private fun getRecognitionEmbedding(bitmap: Bitmap, rawX: Float, rawY: Float, rawW: Float, rawH: Float, pts: FloatArray?): FloatArray? {
        if (recSession == null) return null

        var alignedFace: Bitmap? = null
        if (pts != null) {
            val imgW = bitmap.width
            val imgH = bitmap.height
            // src: Image Left Eye, Image Right Eye, Mouth
            val src = floatArrayOf(
                pts[0] * imgW, pts[1] * imgH, // index 0: Right Eye (Image Left)
                pts[2] * imgW, pts[3] * imgH, // index 1: Left Eye (Image Right)
                pts[6] * imgW, pts[7] * imgH  // index 3: Mouth
            )
            // dst: Standard ArcFace 112x112 coordinates
            val dst = floatArrayOf(
                38.2946f, 51.6963f, // Image Left Eye
                73.5318f, 51.5014f, // Image Right Eye
                56.0252f, 92.2848f  // Mouth
            )
            val matrix = android.graphics.Matrix()
            matrix.setPolyToPoly(src, 0, dst, 0, 3)
            
            alignedFace = Bitmap.createBitmap(REC_SIZE, REC_SIZE, Bitmap.Config.ARGB_8888)
            val canvas = android.graphics.Canvas(alignedFace)
            canvas.drawBitmap(bitmap, matrix, android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG))
        }

        if (alignedFace == null) {
            val cx = rawX + rawW / 2f
            val cy = rawY + rawH / 2f
            val side = Math.max(rawW, rawH) * 1.5f
            
            val cropX = (cx - side / 2f).toInt().coerceIn(0, bitmap.width - 1)
            val cropY = (cy - side / 2f).toInt().coerceIn(0, bitmap.height - 1)
            val cropW = (side).toInt().coerceIn(1, bitmap.width - cropX)
            val cropH = (side).toInt().coerceIn(1, bitmap.height - cropY)
            val croppedFace = Bitmap.createBitmap(bitmap, cropX, cropY, cropW, cropH)
            alignedFace = Bitmap.createScaledBitmap(croppedFace, REC_SIZE, REC_SIZE, true)
        }

        val recPixels = REC_SIZE * REC_SIZE
        val recBuffer = ByteBuffer.allocateDirect(recPixels * 3 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        val recInts = IntArray(recPixels)
        alignedFace.getPixels(recInts, 0, REC_SIZE, 0, 0, REC_SIZE, REC_SIZE)

        // w600k_mbf.onnx requires NCHW format (Channels First) and BGR color space
        val recShape = longArrayOf(1, 3, REC_SIZE.toLong(), REC_SIZE.toLong())
        
        val bChan = FloatArray(recPixels)
        val gChan = FloatArray(recPixels)
        val rChan = FloatArray(recPixels)
        
        for (i in 0 until recPixels) {
            val color = recInts[i]
            // Normalization: (val - 127.5f) / 127.5f
            rChan[i] = (((color shr 16) and 0xFF) - 127.5f) / 127.5f
            gChan[i] = (((color shr 8) and 0xFF) - 127.5f) / 127.5f
            bChan[i] = ((color and 0xFF) - 127.5f) / 127.5f
        }
        recBuffer.put(bChan).put(gChan).put(rChan).rewind()
        val recTensor = OnnxTensor.createTensor(ortEnv, recBuffer, recShape)
        val recMap = mapOf(recInputName to recTensor)

        val recOutputs = recSession!!.run(recMap)
        recTensor.close()

        var embedArray: FloatArray? = null
        if (recOutputs.size() > 0) {
            val tensor = recOutputs.first().value as OnnxTensor
            val type = tensor.info.type
            
            if (type == ai.onnxruntime.OnnxJavaType.FLOAT) {
                val embedBuffer = tensor.floatBuffer
                embedArray = FloatArray(embedBuffer.capacity())
                embedBuffer.get(embedArray)
            } else if (type == ai.onnxruntime.OnnxJavaType.INT8 || type == ai.onnxruntime.OnnxJavaType.UINT8) {
                val embedBuffer = tensor.byteBuffer
                embedArray = FloatArray(embedBuffer.capacity())
                for (i in 0 until embedArray.size) {
                    embedArray[i] = embedBuffer.get(i).toFloat()
                }
            } else {
                Log.e(TAG, "Unsupported output tensor type: $type")
            }
        }
        recOutputs.close()
        return embedArray
    }

    // Called on-demand for Verification
    fun verifyLivenessAndGetEmbedding(bitmap: Bitmap, bbox: FloatArray): FloatArray? {
        try {
            // First run BlazeFace to extract landmarks for alignment
            val detResult = detectFace(bitmap)
            
            // If BlazeFace fails, fallback to the bbox provided
            val normX = detResult?.bbox?.get(0) ?: bbox[0]
            val normY = detResult?.bbox?.get(1) ?: bbox[1]
            val normW = detResult?.bbox?.get(2) ?: bbox[2]
            val normH = detResult?.bbox?.get(3) ?: bbox[3]
            val pts = detResult?.landmarks

            val imgW = bitmap.width
            val imgH = bitmap.height

            val rawX = normX * imgW
            val rawY = normY * imgH
            val rawW = normW * imgW
            val rawH = normH * imgH

            val cx = rawX + rawW / 2f
            val cy = rawY + rawH / 2f
            val maxSide = Math.max(rawW, rawH)

            checkLiveness(bitmap, cx, cy, maxSide)

            return getRecognitionEmbedding(bitmap, rawX, rawY, rawW, rawH, pts)
        } catch (e: Exception) {
            if (e.message == "SPOOF_DETECTED") {
                throw e
            }
            Log.e(TAG, "verifyLivenessAndGetEmbedding: Error", e)
            return null
        }
    }

    // Called for Registration
    fun processBitmap(bitmap: Bitmap): Pair<FloatArray, FloatArray>? {
        if (detSession == null || recSession == null) return null

        try {
            val detResult = detectFace(bitmap) ?: return null
            val boxArr = detResult.bbox
            val pts = detResult.landmarks
            
            val imgW = bitmap.width
            val imgH = bitmap.height
            val rawX = boxArr[0] * imgW
            val rawY = boxArr[1] * imgH
            val rawW = boxArr[2] * imgW
            val rawH = boxArr[3] * imgH

            val embedArray = getRecognitionEmbedding(bitmap, rawX, rawY, rawW, rawH, pts)
            
            if (embedArray != null) {
                return Pair(boxArr, embedArray)
            }
            return null
        } catch (e: Exception) {
            if (e.message == "SPOOF_DETECTED") throw e
            Log.e(TAG, "processBitmap: Error", e)
            return null
        }
    }
}
