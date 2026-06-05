import SQLite, { SQLiteDatabase } from 'react-native-sqlite-storage';

SQLite.enablePromise(true);

export interface AttendanceRecord {
  id: number;
  emp_id: string;
  timestamp: string;
  action_type: 'LOGIN' | 'LOGOUT';
}

export interface UserProfile {
  emp_id: string;
  face_embedding: number[]; // Stored as JSON string in SQLite
  last_action?: 'LOGIN' | 'LOGOUT' | null;
}

export const getDBConnection = async (): Promise<SQLiteDatabase> => {
  return SQLite.openDatabase({ name: 'attendance.db', location: 'default' });
};

export const createTable = async (db: SQLiteDatabase) => {
  const attendanceQuery = `CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    emp_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    action_type TEXT NOT NULL
  );`;
  
  const usersQuery = `CREATE TABLE IF NOT EXISTS users (
    emp_id TEXT PRIMARY KEY,
    face_embedding TEXT NOT NULL,
    last_action TEXT
  );`;
  
  await db.executeSql(attendanceQuery);
  await db.executeSql(usersQuery);

  // Safe migration for existing local databases
  try {
    await db.executeSql(`ALTER TABLE users ADD COLUMN last_action TEXT`);
  } catch (e) {
    // Column already exists, safe to ignore
  }
};

export const saveUserProfile = async (db: SQLiteDatabase, empId: string, embedding: number[], lastAction: string | null = null) => {
  const query = `INSERT OR REPLACE INTO users (emp_id, face_embedding, last_action) VALUES (?, ?, ?)`;
  await db.executeSql(query, [empId, JSON.stringify(embedding), lastAction]);
};

export const getUserProfile = async (db: SQLiteDatabase): Promise<UserProfile | null> => {
  const results = await db.executeSql(`SELECT * FROM users LIMIT 1`);
  if (results[0].rows.length > 0) {
    const row = results[0].rows.item(0);
    return {
      emp_id: row.emp_id,
      face_embedding: JSON.parse(row.face_embedding),
      last_action: row.last_action || null
    };
  }
  return null;
};

export const clearUserProfile = async (db: SQLiteDatabase) => {
  await db.executeSql(`DELETE FROM users`);
};

export const updateUserLastAction = async (db: SQLiteDatabase, empId: string, lastAction: 'LOGIN' | 'LOGOUT') => {
  const query = `UPDATE users SET last_action = ? WHERE emp_id = ?`;
  await db.executeSql(query, [lastAction, empId]);
};

export const logAttendance = async (db: SQLiteDatabase, empId: string, actionType: 'LOGIN' | 'LOGOUT') => {
  const insertQuery = `INSERT INTO attendance (emp_id, timestamp, action_type) VALUES (?, ?, ?)`;
  const timestamp = new Date().toISOString();
  await db.executeSql(insertQuery, [empId, timestamp, actionType]);
};

export const getPendingAttendance = async (db: SQLiteDatabase): Promise<AttendanceRecord[]> => {
  const records: AttendanceRecord[] = [];
  const results = await db.executeSql(`SELECT * FROM attendance`);
  
  results.forEach(result => {
    for (let index = 0; index < result.rows.length; index++) {
      records.push(result.rows.item(index));
    }
  });
  return records;
};

export const deleteAttendanceRecords = async (db: SQLiteDatabase, ids: number[]) => {
  if (ids.length === 0) return;
  const placeholders = ids.map(() => '?').join(',');
  const deleteQuery = `DELETE FROM attendance WHERE id IN (${placeholders})`;
  await db.executeSql(deleteQuery, ids);
};
