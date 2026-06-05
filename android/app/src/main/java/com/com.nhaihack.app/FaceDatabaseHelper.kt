package com.nhaihack.app

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import java.nio.ByteBuffer
import java.nio.ByteOrder

class FaceDatabaseHelper(context: Context) : SQLiteOpenHelper(context, DATABASE_NAME, null, DATABASE_VERSION) {

    companion object {
        private const val DATABASE_VERSION = 1
        private const val DATABASE_NAME = "FaceAuth.db"
        private const val TABLE_FACES = "Faces"
        private const val COLUMN_ID = "id"
        private const val COLUMN_NAME = "name"
        private const val COLUMN_EMBEDDING = "embedding"
    }

    override fun onCreate(db: SQLiteDatabase) {
        val createTable = ("CREATE TABLE " + TABLE_FACES + "("
                + COLUMN_ID + " INTEGER PRIMARY KEY AUTOINCREMENT,"
                + COLUMN_NAME + " TEXT,"
                + COLUMN_EMBEDDING + " BLOB" + ")")
        db.execSQL(createTable)
    }

    override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
        db.execSQL("DROP TABLE IF EXISTS " + TABLE_FACES)
        onCreate(db)
    }

    fun clearDatabase() {
        val db = this.writableDatabase
        db.delete(TABLE_FACES, null, null)
        db.close()
    }

    fun registerFace(name: String, embedding: FloatArray): Long {
        val db = this.writableDatabase
        
        // Convert FloatArray to ByteArray (Blob)
        val byteBuffer = ByteBuffer.allocate(embedding.size * 4).order(ByteOrder.nativeOrder())
        val floatBuffer = byteBuffer.asFloatBuffer()
        floatBuffer.put(embedding)
        val byteArray = byteBuffer.array()

        val values = ContentValues()
        values.put(COLUMN_NAME, name)
        values.put(COLUMN_EMBEDDING, byteArray)

        val success = db.insert(TABLE_FACES, null, values)
        db.close()
        return success
    }

    fun getAllFaces(): List<Pair<String, FloatArray>> {
        val faceList = ArrayList<Pair<String, FloatArray>>()
        val selectQuery = "SELECT * FROM $TABLE_FACES"
        val db = this.readableDatabase
        val cursor = db.rawQuery(selectQuery, null)

        if (cursor.moveToFirst()) {
            do {
                val nameIndex = cursor.getColumnIndex(COLUMN_NAME)
                val embeddingIndex = cursor.getColumnIndex(COLUMN_EMBEDDING)
                
                if (nameIndex != -1 && embeddingIndex != -1) {
                    val name = cursor.getString(nameIndex)
                    val blob = cursor.getBlob(embeddingIndex)
                    
                    // Convert Blob back to FloatArray
                    val byteBuffer = ByteBuffer.wrap(blob).order(ByteOrder.nativeOrder())
                    val floatBuffer = byteBuffer.asFloatBuffer()
                    val floatArray = FloatArray(floatBuffer.capacity())
                    floatBuffer.get(floatArray)
                    
                    faceList.add(Pair(name, floatArray))
                }
            } while (cursor.moveToNext())
        }
        cursor.close()
        db.close()
        return faceList
    }
}
