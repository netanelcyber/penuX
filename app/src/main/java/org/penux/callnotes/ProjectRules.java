package org.penux.callnotes;
import java.util.*;
final class ProjectRules {
 static boolean valid(String e){return e.matches("99|1[0-9]{2}");}
 static boolean research(Map<String,String> m,String e){return e.matches("1[0-9]{2}")&&m.containsKey(e);}
 static Map<String,String> parse(String text){
  Map<String,String> m=new TreeMap<>();Set<String> nums=new HashSet<>();
  for(String row:text.split("\\R")){
   if(row.trim().isEmpty())continue;
   String[] p=row.split("=",-1);
   if(p.length!=2)throw new IllegalArgumentException("שלוחה=מספר בינלאומי");
   String e=p[0].trim(),n=p[1].trim().replaceAll("[ ()-]","");
   if(!valid(e)||!n.matches("\\+[1-9][0-9]{6,14}")||m.containsKey(e)||!nums.add(n))
     throw new IllegalArgumentException("שלוחה או מספר לא תקינים או כפולים");
   if(e.matches("10[0-9]|110")&&!n.startsWith("+972"))
     throw new IllegalArgumentException("שלוחות 100–110 שמורות למספרי ישראל (+972)");
   m.put(e,n);
  }return m;
 }
 static String format(Map<String,String> m){StringBuilder b=new StringBuilder();for(Map.Entry<String,String> e:m.entrySet())b.append(e.getKey()).append('=').append(e.getValue()).append('\n');return b.toString();}
 static String summarize(String text){
  StringBuilder b=new StringBuilder("תקציר חילוץ קטעים — נדרש אימות אנושי.\n");
  String[][] groups={{"מחקר ותיקוף","תיקוף","ולידציה","לבלב","נתונים","מדגם","חיזוי"},{"שאלות","?","האם","כיצד","כמה","מדוע"},{"שיתוף פעולה ו-PI","שיתוף פעולה","חוקר ראשי","ביוסטטיסט","סטטיסט","מוסד","site pi"},{"פעולות אפשריות","אשלח","נבדוק","אפשר","אישור","פגישה","פרוטוקול","אתיקה"},{"הסתייגויות","לא אוכל","לא ניתן","לא נוכל","אין אפשרות","סירוב","מגבלה","לא מסכים"}};
  String[] lines=text.split("(?<=[.!?])\\s+|\\R+");boolean found=false;
  for(String[] g:groups){b.append('\n').append(g[0]).append(":\n");int count=0;
   for(String line:lines){String s=line.trim();if(s.isEmpty())continue;
    boolean match=false;for(int i=1;i<g.length;i++)if(s.toLowerCase(Locale.ROOT).contains(g[i]))match=true;
    if(match){b.append("• ").append(s).append('\n');found=true;if(++count==3)break;}
   }if(count==0)b.append("לא זוהה קטע מתאים.\n");
  }
  if(!found){b.append("\nקטעים ראשונים לבדיקה:\n");for(int i=0;i<Math.min(3,lines.length);i++)b.append(lines[i]).append('\n');}
  return b.append("\nאין להסיק הסכמה או התחייבות בלי אימות אנושי.").toString();
 }
}
