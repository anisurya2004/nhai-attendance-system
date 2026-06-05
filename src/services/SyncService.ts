import NetInfo from '@react-native-community/netinfo';
import { getDBConnection, getPendingAttendance, deleteAttendanceRecords } from '../database/Database';

// API Endpoint for Python FastAPI Backend
// Target NHAI AWS Datalake 3.0 / Render Endpoint
const API_ENDPOINT = "https://nhai-backend.onrender.com/sync";

/**
 * Syncs pending attendance records to AWS and purges them locally upon success.
 * Implements "Jitter" to prevent Thundering Herd on connection restore.
 */
export const syncAndPurge = async () => {
  const netInfo = await NetInfo.fetch();
  if (!netInfo.isConnected) {
    console.log("Device is offline. Skipping sync.");
    return;
  }

  const db = await getDBConnection();
  const pendingRecords = await getPendingAttendance(db);

  if (pendingRecords.length === 0) {
    console.log("No pending records to sync.");
    return;
  }

  // 1. Thundering Herd Protection: Random Jitter (0 to 5 seconds delay)
  const jitterMs = Math.floor(Math.random() * 5000);
  console.log(`Connection restored! Waiting ${jitterMs}ms before syncing to prevent server overload...`);
  
  await new Promise<void>(resolve => setTimeout(() => resolve(), jitterMs));

  try {
    // 2. Batch Send to Python FastAPI Server
    const response = await fetch(API_ENDPOINT, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ 
        records: pendingRecords 
      })
    });

    if (response.status === 200) {
      // 3. PURGE: Delete from local SQLite only if Server successfully received it (HTTP 200 OK)
      const idsToDelete = pendingRecords.map(record => record.id);
      await deleteAttendanceRecords(db, idsToDelete);
      
      console.log(`[SUCCESS] Synced and purged ${idsToDelete.length} records!`);
    } else {
      console.error("[ERROR] Backend rejected the sync payload. Status:", response.status);
    }
  } catch (error) {
    console.error("[ERROR] Network failure during sync. Will retry later.", error);
  }
};
