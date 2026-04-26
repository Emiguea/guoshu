import sqlite3
import os
from datetime import datetime


class Database:
    def __init__(self, db_path="fruit_veg.db"):
        self.db_path = db_path
        self.init_db()

    def get_connection(self):
        return sqlite3.connect(self.db_path)

    def init_db(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS recognition_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                timestamp TEXT NOT NULL
            )
        ''')
        conn.commit()
        conn.close()

    def add_record(self, image_path, predicted_class, confidence):
        conn = self.get_connection()
        cursor = conn.cursor()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute('''
            INSERT INTO recognition_history (image_path, predicted_class, confidence, timestamp)
            VALUES (?, ?, ?, ?)
        ''', (image_path, predicted_class, confidence, timestamp))
        conn.commit()
        conn.close()

    def get_all_records(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            SELECT id, image_path, predicted_class, confidence, timestamp
            FROM recognition_history
            ORDER BY timestamp DESC
        ''')
        records = cursor.fetchall()
        conn.close()
        return records

    def search_records(self, keyword="", start_date=None, end_date=None):
        conn = self.get_connection()
        cursor = conn.cursor()
        
        query = '''
            SELECT id, image_path, predicted_class, confidence, timestamp
            FROM recognition_history
            WHERE 1=1
        '''
        params = []
        
        if keyword:
            query += " AND (predicted_class LIKE ? OR image_path LIKE ?)"
            params.extend([f"%{keyword}%", f"%{keyword}%"])
        
        if start_date:
            query += " AND timestamp >= ?"
            params.append(f"{start_date} 00:00:00")
        
        if end_date:
            query += " AND timestamp <= ?"
            params.append(f"{end_date} 23:59:59")
        
        query += " ORDER BY timestamp DESC"
        
        cursor.execute(query, params)
        records = cursor.fetchall()
        conn.close()
        return records

    def delete_record(self, record_id):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('DELETE FROM recognition_history WHERE id = ?', (record_id,))
        conn.commit()
        conn.close()

    def clear_all_records(self):
        conn = self.get_connection()
        cursor = conn.cursor()
        cursor.execute('DELETE FROM recognition_history')
        conn.commit()
        conn.close()
