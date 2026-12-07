package org.penux.callnotes;
import java.util.*;
public class UnitChecks {
 static void check(boolean b){if(!b)throw new AssertionError();}
 static void reject(String s){try{ProjectRules.parse(s);throw new AssertionError("invalid mapping accepted");}catch(IllegalArgumentException ok){}}
 public static void main(String[] args){
  Map<String,String> m=ProjectRules.parse("99=+12025550101\n100=+97235550102\n110=+97235550110\n199=+12025550103");
  check(m.size()==4);check(!ProjectRules.research(m,"99"));check(ProjectRules.research(m,"100"));check(ProjectRules.research(m,"110"));check(!ProjectRules.research(m,"101"));
  check(ProjectRules.parse(ProjectRules.format(m)).equals(m));reject("98=+12025550123");reject("200=+12025550123");reject("100=+12025550123");reject("110=+12025550123");reject("100=911");reject("199=+12025550123;22");reject("111=+12025550123\n112=+12025550123");
  String s=ProjectRules.summarize("האם אפשר לבצע תיקוף חיצוני? לא אוכל להתחייב לתפקיד חוקר ראשי. אשלח את הפרוטוקול.");
  check(s.contains("לא אוכל להתחייב לתפקיד חוקר ראשי."));check(s.contains("אשלח את הפרוטוקול."));check(s.contains("אימות אנושי"));
  System.out.println("Unit checks passed");
 }
}
