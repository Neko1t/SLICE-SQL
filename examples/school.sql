CREATE TABLE students(id INTEGER PRIMARY KEY, name TEXT, gender TEXT, region TEXT);
CREATE TABLE courses(id INTEGER PRIMARY KEY, course_name TEXT);
CREATE TABLE enrollment(
    student_id INTEGER REFERENCES students(id),
    course_id INTEGER REFERENCES courses(id),
    PRIMARY KEY(student_id, course_id)
);
INSERT INTO students VALUES
    (1,'Alice','F','HK'), (2,'Bob','M','CN'), (3,'Carol','F','HK'),
    (4,'Dave','M','HK'), (5,'Eve','F','CN'), (6,'Faye','F','HK');
INSERT INTO courses VALUES (101,'Artificial Intelligence'),(102,'Database Systems');
INSERT INTO enrollment VALUES (1,101),(2,102),(3,101),(4,101),(5,101),(6,102);
