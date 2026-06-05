package com.nhaihack.app

import com.facebook.react.common.MapBuilder
import com.facebook.react.uimanager.SimpleViewManager
import com.facebook.react.uimanager.ThemedReactContext

class FaceDetectorCameraViewManager : SimpleViewManager<FaceDetectorCameraView>() {

    override fun getName(): String {
        return "FaceDetectorCameraView"
    }

    override fun createViewInstance(reactContext: ThemedReactContext): FaceDetectorCameraView {
        return FaceDetectorCameraView(reactContext)
    }

    override fun getExportedCustomDirectEventTypeConstants(): Map<String, Any>? {
        // Expose custom direct event type so JS can receive onFaceDetected events
        return MapBuilder.builder<String, Any>()
            .put(
                "onFaceDetected",
                MapBuilder.of("registrationName", "onFaceDetected")
            )
            .build()
    }

    override fun onDropViewInstance(view: FaceDetectorCameraView) {
        super.onDropViewInstance(view)
        view.onDestroy()
    }
}
