package com.nhaihack.app

import android.graphics.Bitmap

class FaceAuthManager {
    companion object {
        // Holds the 128D face embedding from the most recent camera frame
        var latestEmbedding: FloatArray? = null
        
        // Holds the raw camera frame for on-demand processing
        var latestFrame: Bitmap? = null
        
        // Holds the normalized [x, y, w, h] of the detected face
        var latestBBox: FloatArray? = null
    }
}
