import sqlite3

import pytest


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "school #1.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
    CREATE TABLE students(id INTEGER PRIMARY KEY, name TEXT, gender TEXT, region TEXT);
    CREATE TABLE courses(id INTEGER PRIMARY KEY, course_name TEXT);
    CREATE TABLE enrollment(student_id INTEGER REFERENCES students(id), course_id INTEGER REFERENCES courses(id));
    INSERT INTO students VALUES (1, 'Alice', 'F', 'HK'), (2,'Bob','M','CN'), (3,'Carol','F','HK');
    INSERT INTO courses VALUES (101,'Artificial Intelligence'), (102,'Database Systems');
    INSERT INTO enrollment VALUES (1,101),(2,102),(3,101);
    """)
    conn.close()
    return path
