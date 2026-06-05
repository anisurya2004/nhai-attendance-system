import React, { useEffect, useState } from 'react';
import {
  ActivityIndicator,
  PermissionsAndroid,
  Platform,
  SafeAreaView,
  StatusBar,
  StyleSheet,
  Text,
  useColorScheme,
  View,
  requireNativeComponent,
  HostComponent,
  NativeModules,
  Alert,
  TouchableOpacity,
  Modal,
} from 'react-native';
import { LoginScreen } from './src/screens/LoginScreen';
import { RegisterScreen } from './src/screens/RegisterScreen';
import { getDBConnection, createTable, getUserProfile, UserProfile, logAttendance, updateUserLastAction, clearUserProfile } from './src/database/Database';
import { syncAndPurge } from './src/services/SyncService';

interface FaceData {
  x: number;
  y: number;
  width: number;
  height: number;
  confidence: number;
}
interface NativeFaceEvent {
  nativeEvent: FaceData;
}

const FaceDetectorCameraView = requireNativeComponent('FaceDetectorCameraView') as HostComponent<any>;
const { FaceAuthModule } = NativeModules;

function App(): React.JSX.Element {
  const isDarkMode = useColorScheme() === 'dark';
  
  // App Initialization State
  const [isCheckingLogin, setIsCheckingLogin] = useState(true);
  const [userProfile, setUserProfile] = useState<UserProfile | null>(null);
  const [hasPermission, setHasPermission] = useState<boolean | null>(null);
  const [isRegistering, setIsRegistering] = useState(false);
  
  // Camera State
  const [verifyingAction, setVerifyingAction] = useState<'LOGIN' | 'LOGOUT' | null>(null);
  const [face, setFace] = useState<FaceData | null>(null);
  const [containerSize, setContainerSize] = useState({ width: 0, height: 0 });

  useEffect(() => {
    const initializeApp = async () => {
      try {
        // 1. Initialize SQLite Database
        const db = await getDBConnection();
        await createTable(db);

        // 2. Try to sync any offline records hanging around
        syncAndPurge();

        // 3. Check if user profile is already downloaded
        const profile = await getUserProfile(db);
        setUserProfile(profile);
      } catch (e) {
        console.error("Initialization Error", e);
      } finally {
        setIsCheckingLogin(false);
      }

      // 4. Request Camera Permissions
      if (Platform.OS === 'android') {
        try {
          const granted = await PermissionsAndroid.request(
            PermissionsAndroid.PERMISSIONS.CAMERA,
            {
              title: 'Camera Permission Required',
              message: 'This application requires access to the camera to perform face detection.',
              buttonPositive: 'Grant Permission',
            }
          );
          setHasPermission(granted === PermissionsAndroid.RESULTS.GRANTED);
        } catch (err) {
          console.warn(err);
          setHasPermission(false);
        }
      } else {
        setHasPermission(true);
      }
    };
    initializeApp();
  }, []);

  const handleFaceDetected = (event: NativeFaceEvent) => {
    const { x, y, width, height, confidence } = event.nativeEvent;
    if (width === 0 && height === 0 && confidence === 0) {
      setFace(null);
    } else {
      setFace({ x, y, width, height, confidence });
    }
  };

  const handleLayout = (event: any) => {
    const { width, height } = event.nativeEvent.layout;
    setContainerSize({ width, height });
  };

  const performLiveVerification = async (actionType: 'LOGIN' | 'LOGOUT') => {
    try {
      if (!userProfile) return;
      
      // Execute Native Kotlin ONNX Verification!
      const result = await FaceAuthModule.authenticateFace();

      // Log the event securely into Offline SQLite Database
      const db = await getDBConnection();
      await logAttendance(db, userProfile.emp_id, actionType);
      
      // Immediately toggle the offline state
      await updateUserLastAction(db, userProfile.emp_id, actionType);
      
      // Attempt to sync immediately just in case we have internet
      syncAndPurge();

      // Dismiss modal AFTER state logic to prevent UI race conditions causing abrupt crashes
      setVerifyingAction(null);
      setUserProfile({ ...userProfile, last_action: actionType });
      
    } catch (e: any) {
      setVerifyingAction(null);
      if (e.code === "AUTH_FAILED") {
          Alert.alert("Verification Failed", "Face did not match profile.");
      } else if (e.code === "SPOOF_DETECTED") {
          Alert.alert("Liveness Failed", "Spoofing detected.");
      } else {
          Alert.alert("Error", "Unexpected verification error.");
      }
    }
  };

  const handleSignOut = async () => {
    const db = await getDBConnection();
    await clearUserProfile(db);
    setUserProfile(null);
  };

  const handleLoginSuccess = async () => {
    const db = await getDBConnection();
    const profile = await getUserProfile(db);
    setUserProfile(profile);
  };

  if (isCheckingLogin || hasPermission === null) {
    return (
      <View style={[styles.centeredContainer, isDarkMode && styles.darkBackground]}>
        <ActivityIndicator size="large" color="#00E676" />
        <Text style={[styles.statusText, isDarkMode && styles.whiteText]}>Initializing Secure Engine...</Text>
      </View>
    );
  }

  if (hasPermission === false) {
    return (
      <View style={[styles.centeredContainer, isDarkMode && styles.darkBackground]}>
        <Text style={styles.errorText}>Camera permission was denied.</Text>
      </View>
    );
  }

  // Route 1: Not logged in yet
  if (!userProfile) {
    if (isRegistering) {
      return <RegisterScreen onBackToLogin={() => setIsRegistering(false)} />;
    }
    return <LoginScreen 
             onLoginSuccess={handleLoginSuccess} 
             onSwitchToRegister={() => setIsRegistering(true)} 
           />;
  }

  // Route 2: Logged in and ready for offline attendance
  return (
    <SafeAreaView style={styles.container}>
      <StatusBar barStyle="light-content" backgroundColor="#121212" />
      
      <View style={styles.homeContainer}>
        <View style={styles.header}>
          <View style={{flex: 1}}>
            <Text style={styles.title}>NHAI Attendance</Text>
          </View>
          <TouchableOpacity onPress={handleSignOut} style={styles.signOutBtn}>
            <Text style={styles.signOutText}>Logout</Text>
          </TouchableOpacity>
        </View>

        <View style={styles.homeContent}>
          <View style={styles.profileBox}>
             <Text style={styles.welcomeText}>Device Bound To:</Text>
             <Text style={styles.empIdText}>{userProfile.emp_id}</Text>
          </View>

          <Text style={styles.instructionText}>
            Point the camera at your face to clock in or out.
          </Text>

          {/* We provide both buttons to simulate the "Toggle" flow. */}
          <TouchableOpacity 
            style={[styles.button, styles.verifyButton, { marginBottom: 20 }, userProfile.last_action === 'LOGIN' && { opacity: 0.4 }]} 
            onPress={() => setVerifyingAction('LOGIN')}
            disabled={userProfile.last_action === 'LOGIN'}
          >
            <Text style={styles.buttonText}>Clock IN (Login)</Text>
          </TouchableOpacity>

          <TouchableOpacity 
            style={[styles.button, { backgroundColor: '#ff1744' }, userProfile.last_action !== 'LOGIN' && { opacity: 0.4 }]} 
            onPress={() => setVerifyingAction('LOGOUT')}
            disabled={userProfile.last_action !== 'LOGIN'}
          >
            <Text style={styles.buttonText}>Clock OUT (Logout)</Text>
          </TouchableOpacity>
        </View>
      </View>

      {/* Camera Verification Modal */}
      <Modal visible={verifyingAction !== null} animationType="slide" onRequestClose={() => setVerifyingAction(null)}>
        <SafeAreaView style={styles.container}>
          <View style={styles.header}>
            <Text style={styles.title}>Liveness & Verification</Text>
            <TouchableOpacity onPress={() => setVerifyingAction(null)} style={styles.closeBtn}>
              <Text style={styles.closeBtnText}>Cancel</Text>
            </TouchableOpacity>
          </View>

          <View style={styles.previewContainer} onLayout={handleLayout}>
            <FaceDetectorCameraView
              style={StyleSheet.absoluteFill}
              onFaceDetected={handleFaceDetected}
            />

            {/* Bounding Box Overlay */}
            {face && containerSize.width > 0 && containerSize.height > 0 && (
              <View
                style={[
                  styles.boundingBox,
                  {
                    left: face.x * containerSize.width,
                    top: face.y * containerSize.height,
                    width: face.width * containerSize.width,
                    height: face.height * containerSize.height,
                  },
                ]}
              >
                <View style={[styles.bracket, styles.topLeftBracket]} />
                <View style={[styles.bracket, styles.topRightBracket]} />
                <View style={[styles.bracket, styles.bottomLeftBracket]} />
                <View style={[styles.bracket, styles.bottomRightBracket]} />
                <View style={styles.boxLabel}>
                  <Text style={styles.boxLabelText}>
                    Face {(face.confidence * 100).toFixed(0)}%
                  </Text>
                </View>
              </View>
            )}
          </View>

          <View style={styles.actionPanel}>
            <TouchableOpacity 
              style={[styles.button, face ? styles.verifyButton : {backgroundColor: '#555'}]} 
              onPress={() => verifyingAction && performLiveVerification(verifyingAction)}
              disabled={!face}
            >
              <Text style={styles.buttonText}>Verify {verifyingAction === 'LOGIN' ? 'IN' : 'OUT'}</Text>
            </TouchableOpacity>
          </View>
        </SafeAreaView>
      </Modal>

    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#121212',
  },
  homeContainer: {
    flex: 1,
  },
  homeContent: {
    flex: 1,
    padding: 24,
    justifyContent: 'center',
    alignItems: 'center',
  },
  profileBox: {
    padding: 20,
    backgroundColor: '#1e1e1e',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#333',
    width: '100%',
    alignItems: 'center',
    marginBottom: 40,
  },
  welcomeText: {
    color: '#b0bec5',
    fontSize: 16,
  },
  empIdText: {
    color: '#00E676',
    fontSize: 32,
    fontWeight: 'bold',
    marginTop: 5,
  },
  instructionText: {
    color: '#b0bec5',
    fontSize: 16,
    textAlign: 'center',
    marginBottom: 40,
  },
  centeredContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    padding: 24,
    backgroundColor: '#ffffff',
  },
  statusText: {
    marginTop: 16,
    fontSize: 16,
    color: '#121212',
  },
  darkBackground: {
    backgroundColor: '#121212',
  },
  whiteText: {
    color: '#ffffff',
  },
  header: {
    padding: 16,
    backgroundColor: '#1e1e1e',
    borderBottomWidth: 1,
    borderBottomColor: '#2d2d2d',
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  signOutBtn: {
    backgroundColor: '#ff1744',
    paddingVertical: 6,
    paddingHorizontal: 12,
    borderRadius: 4,
  },
  signOutText: {
    color: '#fff',
    fontWeight: 'bold',
    fontSize: 12,
  },
  closeBtn: {
    position: 'absolute',
    right: 16,
  },
  closeBtnText: {
    color: '#ff1744',
    fontWeight: 'bold',
  },
  title: {
    fontSize: 20,
    fontWeight: 'bold',
    color: '#00E676',
    letterSpacing: 0.5,
  },
  subtitle: {
    fontSize: 12,
    color: '#b0bec5',
    marginTop: 4,
  },
  previewContainer: {
    flex: 1,
    overflow: 'hidden',
    position: 'relative',
  },
  actionPanel: {
    backgroundColor: '#1e1e1e',
    paddingVertical: 20,
    paddingHorizontal: 16,
    alignItems: 'center',
  },
  button: {
    backgroundColor: '#2979ff',
    paddingVertical: 14,
    paddingHorizontal: 32,
    borderRadius: 8,
    width: '80%',
    alignItems: 'center',
  },
  verifyButton: {
    backgroundColor: '#00E676',
  },
  buttonText: {
    color: '#ffffff',
    fontWeight: 'bold',
    fontSize: 16,
  },
  errorText: {
    fontSize: 18,
    color: '#ff1744',
    fontWeight: 'bold',
  },
  boundingBox: {
    position: 'absolute',
    borderWidth: 2,
    borderColor: '#00E676',
    borderRadius: 8,
  },
  bracket: {
    position: 'absolute',
    width: 16,
    height: 16,
    borderColor: '#00FF00',
  },
  topLeftBracket: {
    top: -2,
    left: -2,
    borderTopWidth: 4,
    borderLeftWidth: 4,
    borderTopLeftRadius: 6,
  },
  topRightBracket: {
    top: -2,
    right: -2,
    borderTopWidth: 4,
    borderRightWidth: 4,
    borderTopRightRadius: 6,
  },
  bottomLeftBracket: {
    bottom: -2,
    left: -2,
    borderBottomWidth: 4,
    borderLeftWidth: 4,
    borderBottomLeftRadius: 6,
  },
  bottomRightBracket: {
    bottom: -2,
    right: -2,
    borderBottomWidth: 4,
    borderRightWidth: 4,
    borderBottomRightRadius: 6,
  },
  boxLabel: {
    position: 'absolute',
    top: -25,
    left: -2,
    backgroundColor: '#00E676',
    paddingHorizontal: 8,
    paddingVertical: 2,
    borderRadius: 4,
  },
  boxLabelText: {
    color: '#121212',
    fontSize: 12,
    fontWeight: 'bold',
  },
});

export default App;
