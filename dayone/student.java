package dayone;

public class student {
    //fields or also they called attributes
    private String name;
    private int id;
    private int grade;

    public student(String name, int id, int grade) {
        this.name = name;
        this.id = id;
        this.grade = grade;
    }

    public String getname() {
        return name;
    }
    public void setname(String name) {
        this.name = name;
    }

    public int getId() {
        return id;
    }
    public void setId(int id) {
        this.id = id;
    }

    public int getgrade() {
        return grade;
    }
    public void setgrade(int grade) {
        this.grade = grade;
    }
}