package com.nhaihack.app

import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod
import com.facebook.react.bridge.Arguments
import android.util.Log

class FaceAuthModule(reactContext: ReactApplicationContext) : ReactContextBaseJavaModule(reactContext) {

    private val dbHelper = FaceDatabaseHelper(reactContext)

    override fun getName(): String {
        return "FaceAuthModule"
    }
    
    private val TAG = "FaceAuthModule"

    @ReactMethod
    fun registerFromImage(imageUri: String, name: String, promise: Promise) {
        Log.d(TAG, "registerFromImage: Started for name=$name, uri=$imageUri")
        try {
            FaceOnnxEngine.init(reactApplicationContext)
            
            val uri = android.net.Uri.parse(imageUri)
            val inputStream = reactApplicationContext.contentResolver.openInputStream(uri)
            val bitmap = android.graphics.BitmapFactory.decodeStream(inputStream)
            inputStream?.close()

            if (bitmap == null) {
                Log.e(TAG, "registerFromImage: Failed to decode image")
                promise.reject("IMG_ERROR", "Failed to decode image from URI.")
                return
            }

            Log.d(TAG, "registerFromImage: Image decoded successfully. Processing face...")
            val result = FaceOnnxEngine.processBitmap(bitmap)
            if (result == null) {
                Log.e(TAG, "registerFromImage: No face detected in image")
                promise.reject("NO_FACE", "No face detected in the selected image.")
                return
            }

            val embedding = result.second
            val success = dbHelper.registerFace(name, embedding)
            if (success > -1) {
                Log.d(TAG, "registerFromImage: Successfully registered $name to DB")
                promise.resolve("Successfully registered face for $name from image!")
            } else {
                Log.e(TAG, "registerFromImage: DB save failed")
                promise.reject("DB_ERROR", "Failed to save face to local database.")
            }
        } catch (e: Exception) {
            Log.e(TAG, "registerFromImage: Exception caught", e)
            if (e.message == "SPOOF_DETECTED") {
                promise.reject("SPOOF_DETECTED", "Liveness check failed: Spoofed image detected!")
            } else {
                promise.reject("ERROR", e.message)
            }
        }
    }

    @ReactMethod
    fun extractEmbeddingFromImage(imageUri: String, promise: Promise) {
        Log.d(TAG, "extractEmbeddingFromImage: Started for uri=$imageUri")
        try {
            FaceOnnxEngine.init(reactApplicationContext)
            
            val uri = android.net.Uri.parse(imageUri)
            val inputStream = reactApplicationContext.contentResolver.openInputStream(uri)
            val bitmap = android.graphics.BitmapFactory.decodeStream(inputStream)
            inputStream?.close()

            if (bitmap == null) {
                promise.reject("IMG_ERROR", "Failed to decode image from URI.")
                return
            }

            val result = FaceOnnxEngine.processBitmap(bitmap)
            if (result == null) {
                promise.reject("NO_FACE", "No face detected in the selected image.")
                return
            }

            val embedding = result.second
            val writableArray = Arguments.createArray()
            for (value in embedding) {
                writableArray.pushDouble(value.toDouble())
            }

            promise.resolve(writableArray)
        } catch (e: Exception) {
            Log.e(TAG, "extractEmbeddingFromImage: Exception caught", e)
            if (e.message == "SPOOF_DETECTED") {
                promise.reject("SPOOF_DETECTED", "Liveness check failed: Spoofed image detected!")
            } else {
                promise.reject("ERROR", e.message)
            }
        }
    }

    @ReactMethod
    fun registerFace(name: String, promise: Promise) {
        Log.d(TAG, "registerFace: Started for live camera frame, name=$name")
        val embedding = FaceAuthManager.latestEmbedding
        if (embedding == null) {
            Log.e(TAG, "registerFace: FaceAuthManager.latestEmbedding is null")
            promise.reject("NO_FACE", "No face currently detected in the camera frame.")
            return
        }

        val success = dbHelper.registerFace(name, embedding)
        if (success > -1) {
            Log.d(TAG, "registerFace: Successfully registered live face for $name")
            promise.resolve("Successfully registered face for $name!")
        } else {
            Log.e(TAG, "registerFace: DB save failed")
            promise.reject("DB_ERROR", "Failed to save face to local database.")
        }
    }

    @ReactMethod
    fun syncProfileEmbedding(empId: String, embeddingArray: com.facebook.react.bridge.ReadableArray, promise: Promise) {
        try {
            if (embeddingArray.size() != 512) {
                promise.reject("SYNC_ERROR", "Embedding array must have exactly 512 elements. Got ${embeddingArray.size()}")
                return
            }
            val embedding = FloatArray(512)
            for (i in 0 until 512) {
                embedding[i] = embeddingArray.getDouble(i).toFloat()
            }
            
            // Clear existing faces so this device becomes a dedicated 1:1 personal device
            dbHelper.clearDatabase()
            
            // Insert the downloaded profile
            val rowId = dbHelper.registerFace(empId, embedding)
            if (rowId != -1L) {
                Log.d(TAG, "syncProfileEmbedding: Successfully synced profile for $empId")
                promise.resolve("Profile synchronized securely.")
            } else {
                promise.reject("SYNC_ERROR", "Failed to insert into local database")
            }
        } catch (e: Exception) {
            Log.e(TAG, "syncProfileEmbedding: Exception caught", e)
            promise.reject("SYNC_ERROR", e.message, e)
        }
    }

    @ReactMethod
    fun authenticateFace(promise: Promise) {
        Log.d(TAG, "authenticateFace: Started")
        FaceOnnxEngine.init(reactApplicationContext)
        val bitmap = FaceAuthManager.latestFrame
        val bbox = FaceAuthManager.latestBBox
        
        if (bitmap == null || bbox == null) {
            Log.e(TAG, "authenticateFace: Failed! latestFrame or latestBBox is null.")
            promise.reject("NO_FACE", "No live face currently detected in the camera frame.")
            return
        }

        try {
            Log.d(TAG, "authenticateFace: Passing bitmap to verifyLivenessAndGetEmbedding...")
            val currentEmbedding = FaceOnnxEngine.verifyLivenessAndGetEmbedding(bitmap, bbox)
            if (currentEmbedding == null) {
                Log.e(TAG, "authenticateFace: verifyLivenessAndGetEmbedding returned null")
                promise.reject("NO_FACE", "Failed to extract face embedding.")
                return
            }

            Log.d(TAG, "authenticateFace: Face embedding extracted successfully. Fetching DB...")
            val allFaces = dbHelper.getAllFaces()
            if (allFaces.isEmpty()) {
                Log.e(TAG, "authenticateFace: DB is empty")
                promise.reject("DB_EMPTY", "No registered faces found in the database.")
                return
            }

            var bestMatchName: String? = null
            var bestSimilarity = -1.0f

            Log.d(TAG, "authenticateFace: Comparing against ${allFaces.size} registered users")
            for (face in allFaces) {
                val similarity = cosineSimilarity(currentEmbedding, face.second)
                if (similarity > bestSimilarity) {
                    bestSimilarity = similarity
                    bestMatchName = face.first
                }
            }
            
            Log.d(TAG, "authenticateFace: Best match is $bestMatchName with similarity $bestSimilarity")
            if (bestSimilarity > 0.40f && bestMatchName != null) {
                Log.d(TAG, "authenticateFace: SUCCESS! Matched $bestMatchName")
                promise.resolve(bestMatchName)
            } else {
                Log.w(TAG, "authenticateFace: FAILED. Similarity too low ($bestSimilarity)")
                promise.reject("AUTH_FAILED", "Authentication failed. Face not recognized or similarity too low ($bestSimilarity).")
            }
        } catch (e: Exception) {
            Log.e(TAG, "authenticateFace: Exception caught", e)
            if (e.message == "SPOOF_DETECTED") {
                promise.reject("SPOOF_DETECTED", "Liveness check failed: Spoofed face detected!")
            } else {
                promise.reject("ENGINE_ERROR", "Error during face verification: ${e.message}")
            }
        }
    }

    private fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        if (a.size != b.size) return 0f
        var dotProduct = 0.0f
        var normA = 0.0f
        var normB = 0.0f
        for (i in a.indices) {
            dotProduct += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }
        if (normA == 0.0f || normB == 0.0f) return 0f
        return dotProduct / (Math.sqrt(normA.toDouble()) * Math.sqrt(normB.toDouble())).toFloat()
    }
}
