# NHAI Attendance App

A lightweight, secure facial recognition and liveness detection application built with React Native (Kotlin native bridge) and ONNX Runtime.

---

## Prerequisites

Ensure you have the Android SDK, JDK 17, and Node.js installed on your system.

---

## Getting Started

### 1. Install Dependencies
Install all package dependencies from the root directory:
```bash
npm install
```

### 2. Run the Application in Development
To start the app on a connected device/emulator:
```bash
# Terminal 1: Start Metro server
npx react-native start

# Terminal 2: Run on Android
npx react-native run-android
```

### 3. Build Release APK
To compile the standalone production APK:
```bash
# Navigate to the Android directory
cd android

# Clean and build the release APK
./gradlew clean
./gradlew assembleRelease
```
The generated APK will be available at:
`android/app/build/outputs/apk/release/app-release.apk`
