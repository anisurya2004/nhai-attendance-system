import React, { useState } from 'react';
import { View, TextInput, Button, Alert, StyleSheet, Text, ActivityIndicator, NativeModules } from 'react-native';
import { getDBConnection, saveUserProfile } from '../database/Database';

const { FaceAuthModule } = NativeModules;

// Target NHAI AWS Datalake 3.0 / Render Endpoint
const API_ENDPOINT = "https://nhai-backend.onrender.com/login";

export const LoginScreen = ({ 
  onLoginSuccess, 
  onSwitchToRegister 
}: { 
  onLoginSuccess: () => void,
  onSwitchToRegister: () => void 
}) => {
  const [empId, setEmpId] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);

  const handleLogin = async () => {
    if (!empId || !password) {
      Alert.alert('Error', 'Please enter both Employee ID and Password');
      return;
    }

    setLoading(true);
    try {
      // 1. Fetch the face embedding from the Python FastAPI server
      const response = await fetch(API_ENDPOINT, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ emp_id: empId, password }),
      });

      if (response.ok) {
        const data = await response.json();
        // Parse the embedding if Python returned it as a string (pgvector default)
        let embeddingArray = data.face_embedding;
        if (typeof data.face_embedding === 'string') {
           try {
              embeddingArray = JSON.parse(data.face_embedding);
           } catch (e) {
              console.error("Failed to parse embedding string", e);
           }
        }
        
        // 2. Save the embedding to the local SQLite database (JS side)
        const db = await getDBConnection();
        await saveUserProfile(db, empId, embeddingArray, data.last_action);
        
        // 3. Inject the embedding into the Kotlin Native Database for 1:1 Offline Verification
        try {
           await FaceAuthModule.syncProfileEmbedding(empId, embeddingArray);
        } catch(nativeError) {
           console.error("Native sync error:", nativeError);
           Alert.alert('Device Sync Failed', 'Failed to inject security profile into Native storage.');
           setLoading(false);
           return;
        }

        Alert.alert('Success', 'Profile downloaded securely. Device is now configured for offline attendance.');
        
        // 4. Trigger the callback to navigate to the Main Camera Screen
        onLoginSuccess();
      } else {
        const errData = await response.json();
        Alert.alert('Login Failed', errData.detail || 'Invalid credentials');
      }
    } catch (error) {
      Alert.alert('Network Error', 'Could not connect to the server. Ensure your PC IP is correct and FastAPI is running.');
      console.error("Login fetch error:", error);
    } finally {
      setLoading(false);
    }
  };

  return (
    <View style={styles.container}>
      <Text style={styles.title}>NHAI Offline Attendance</Text>
      <Text style={styles.subtitle}>Enter your credentials to download your secure face profile to this device.</Text>
      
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
      
      {loading ? (
        <ActivityIndicator size="large" color="#0000ff" />
      ) : (
        <View>
          <Button title="Login & Download Profile" onPress={handleLogin} />
          <View style={{ height: 15 }} />
          <Button title="New Employee? Register Here" onPress={onSwitchToRegister} color="#888" />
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
    fontSize: 26, 
    fontWeight: 'bold', 
    marginBottom: 10, 
    textAlign: 'center',
    color: '#333'
  },
  subtitle: {
    fontSize: 14,
    color: '#666',
    textAlign: 'center',
    marginBottom: 30
  },
  input: { 
    height: 50, 
    borderColor: '#ccc', 
    borderWidth: 1, 
    marginBottom: 20, 
    paddingHorizontal: 15, 
    borderRadius: 8,
    fontSize: 16,
    color: '#333'
  }
});
