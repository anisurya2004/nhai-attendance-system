import React, { useState } from 'react';
import { View, TextInput, Button, Alert, StyleSheet, Text, ActivityIndicator, NativeModules, Image } from 'react-native';
import { launchCamera } from 'react-native-image-picker';

const { FaceAuthModule } = NativeModules;

// Target NHAI AWS Datalake 3.0 / Render Endpoint
const API_ENDPOINT = "https://nhai-backend.onrender.com/register";

export const RegisterScreen = ({ onBackToLogin }: { onBackToLogin: () => void }) => {
  const [name, setName] = useState('');
  const [empId, setEmpId] = useState('');
  const [password, setPassword] = useState('');
  const [photoUri, setPhotoUri] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const takePhoto = async () => {
    try {
      const result = await launchCamera({
        mediaType: 'photo',
        cameraType: 'front',
        quality: 1,
      });

      if (result.assets && result.assets.length > 0) {
        setPhotoUri(result.assets[0].uri || null);
      }
    } catch (err) {
      Alert.alert('Camera Error', 'Could not open camera');
    }
  };

  const handleRegister = async () => {
    if (!empId || !password || !name) {
      Alert.alert('Error', 'Please fill out all text fields');
      return;
    }
    if (!photoUri) {
      Alert.alert('Error', 'Please take a clear selfie for facial recognition');
      return;
    }

    setLoading(true);
    try {
      // 1. Run ONNX Model natively to extract the 512-float vector instantly
      const faceEmbedding = await FaceAuthModule.extractEmbeddingFromImage(photoUri);
      
      // 2. Post the lightweight JSON to Python FastApi
      const response = await fetch(API_ENDPOINT, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          emp_id: empId, 
          name, 
          password, 
          face_embedding: faceEmbedding 
        }),
      });

      if (response.ok) {
        Alert.alert('Success', 'Employee registered to cloud database successfully!');
        onBackToLogin();
      } else {
        const errData = await response.json();
        Alert.alert('Registration Failed', errData.detail || 'Could not register user');
      }
    } catch (error: any) {
      Alert.alert('Process Failed', error.message || 'Could not extract face or connect to server');
      console.error(error);
    } finally {
      setLoading(false);
    }
  };

  return (
    <View style={styles.container}>
      <Text style={styles.title}>Register New Employee</Text>
      
      <TextInput
        style={styles.input}
        placeholder="Full Name"
        placeholderTextColor="#888"
        value={name}
        onChangeText={setName}
      />
      <TextInput
        style={styles.input}
        placeholder="Employee ID"
        placeholderTextColor="#888"
        value={empId}
        onChangeText={setEmpId}
        autoCapitalize="none"
      />
      <TextInput
        style={styles.input}
        placeholder="Password"
        placeholderTextColor="#888"
        secureTextEntry
        value={password}
        onChangeText={setPassword}
      />
      
      <View style={styles.photoContainer}>
        {photoUri ? (
          <Image source={{ uri: photoUri }} style={styles.previewImage} />
        ) : (
          <View style={styles.placeholderBox}>
            <Text style={{color: '#888'}}>No Photo Taken</Text>
          </View>
        )}
        <Button title="Take Selfie" onPress={takePhoto} />
      </View>

      {loading ? (
        <ActivityIndicator size="large" color="#0000ff" />
      ) : (
        <View style={styles.buttonRow}>
          <Button title="Register" onPress={handleRegister} color="#00E676" />
          <View style={{ width: 10 }} />
          <Button title="Cancel" onPress={onBackToLogin} color="#ff1744" />
        </View>
      )}
    </View>
  );
};

const styles = StyleSheet.create({
  container: { 
    flex: 1, 
    justifyContent: 'center', 
    padding: 30,
    backgroundColor: '#fff'
  },
  title: { 
    fontSize: 24, 
    fontWeight: 'bold', 
    marginBottom: 20, 
    textAlign: 'center',
    color: '#333'
  },
  input: { 
    height: 50, 
    borderColor: '#ccc', 
    borderWidth: 1, 
    marginBottom: 15, 
    paddingHorizontal: 15, 
    borderRadius: 8,
    fontSize: 16,
    color: '#333'
  },
  photoContainer: {
    alignItems: 'center',
    marginBottom: 20,
  },
  previewImage: {
    width: 120,
    height: 120,
    borderRadius: 60,
    marginBottom: 10,
  },
  placeholderBox: {
    width: 120,
    height: 120,
    borderRadius: 60,
    backgroundColor: '#eee',
    justifyContent: 'center',
    alignItems: 'center',
    marginBottom: 10,
  },
  buttonRow: {
    flexDirection: 'row',
    justifyContent: 'center',
    marginTop: 10
  }
});
