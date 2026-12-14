import dayone.student;

public class Maink {
    public static void main(String[] args) {
        student s1 = new student("Jane Smith", 100, 85);
        s1.setname("John Doe");
        s1.setId(101);  
        s1.setgrade(90);

        System.out.println("Student Name: " + s1.getname());
        System.out.println("Student Age: " + s1.getId());
        System.out.println("Student Grade: " + s1.getgrade());
    }
}