package org.penux.callnotes;
import android.app.*;
import android.content.*;
import android.database.Cursor;
import android.net.Uri;
import android.os.*;
import android.provider.*;
import android.text.*;
import android.view.*;
import android.widget.*;
import com.google.android.gms.tasks.Tasks;
import com.google.mlkit.common.model.DownloadConditions;
import com.google.mlkit.nl.translate.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;

public class MainActivity extends Activity {
 static {System.loadLibrary("penux_whisper");}
 private static native byte[] transcribeNative(String model,float[] pcm,String language,int threads);
 private static final int PICK=11,SAVE=12,IMPORT_MAP=13;
 private static final long TTL=30L*60*1000;
 private static final String MODEL="ggml-base-q5_1.bin";
 private final ExecutorService worker=Executors.newSingleThreadExecutor();
 private final Handler timer=new Handler(Looper.getMainLooper());
 private Map<String,String> numbers=new TreeMap<>();
 private EditText ext,original,hebrew,summary;
 private TextView status,source,mapStatus;
 private CheckBox consent;
 private Spinner language;
 private Button config,importMap,dial,pick,run,translate,export,reset;
 private Uri selected;
 private boolean fromPicker,busy,exporting,mapLoadFailed;
 private long deadline;
 private String selectedExt="",resultExt="",sourceName="",exportText="",resultLanguage="";
 private final Runnable expire=()->{
   selected=null;fromPicker=false;deadline=0;selectedExt="";
   if(consent!=null)consent.setChecked(false);
   if(source!=null)source.setText("פג תוקף הגישה להקלטה; המקור לא נמחק אוטומטית.");
   refresh();
 };
 @Override public void onCreate(Bundle state){
  super.onCreate(state);getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);
  try{numbers=EncryptedNumbers.load(this);}catch(Exception e){mapLoadFailed=true;numbers=new TreeMap<>();Toast.makeText(this,"לא ניתן לפתוח את המיפוי המוצפן",Toast.LENGTH_LONG).show();}
  ScrollView scroll=new ScrollView(this);LinearLayout l=new LinearLayout(this);l.setOrientation(1);
  int p=(int)(16*getResources().getDisplayMetrics().density);l.setPadding(p,p*3,p,p*2);scroll.addView(l);setContentView(scroll);
  TextView title=label(l,"PenuX Call Notes 0.2.2");title.setTextSize(25);
  label(l,"99 — אבא (חיוג בלבד). 100–110 — יעדי מחקר בישראל. 111–199 — יעדי מחקר נוספים. המיפוי נשמר מוצפן במכשיר בלבד.");
  mapStatus=label(l,"");
  config=button(l,"ניהול מיפוי מוצפן",this::configure);
  importMap=button(l,"טען קובץ מיפוי מוצפן (.pnxmap)",this::chooseMap);
  ext=new EditText(this);ext.setHint("שלוחה");ext.setSingleLine();ext.setInputType(android.text.InputType.TYPE_CLASS_NUMBER);ext.setFilters(new InputFilter[]{new InputFilter.LengthFilter(3)});l.addView(ext);
  ext.addTextChangedListener(new TextWatcher(){public void beforeTextChanged(CharSequence s,int st,int c,int a){}public void onTextChanged(CharSequence s,int st,int b,int c){if(consent!=null)consent.setChecked(false);refresh();}public void afterTextChanged(Editable e){}});
  dial=button(l,"חיוג לשלוחה דרך מערכת Android",()->{
    String n=numbers.get(extension());if(n==null||busy)return;
    try{startActivity(new Intent(Intent.ACTION_DIAL,Uri.fromParts("tel",n,null)));}catch(Exception e){status.setText("לא נמצא חייגן מערכת");}
  });
  label(l,"הקלטה: לאחר הסכמה, השתמש בהקלטה של Samsung אם זמינה ורק למספרי מחקר שנבחרו גם בחייגן. האפליקציה אינה שולטת בהקלטת מערכת או מאמתת את זהות הדוברים.");
  source=label(l,"לא נבחרה הקלטה");
  pick=button(l,"בחירת הקלטה מורשית",()->{if(!research())return;Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT);i.setType("audio/*");i.addCategory(Intent.CATEGORY_OPENABLE);startActivityForResult(i,PICK);});
  consent=new CheckBox(this);consent.setText("אני מאשר שההקלטה שייכת לשלוחה שנבחרה ושכל המשתתפים הסכימו להקלטה ולתמלול");consent.setOnCheckedChangeListener((b,c)->refresh());l.addView(consent);
  language=new Spinner(this);language.setAdapter(new ArrayAdapter<String>(this,android.R.layout.simple_spinner_dropdown_item,new String[]{"עברית","English → עברית"}));l.addView(language);
  run=button(l,"תמלל במכשיר",this::transcribe);
  status=label(l,"מוכן");
  original=editor(l,"תמליל מקורי");
  hebrew=editor(l,"תמליל בעברית");
  translate=button(l,"תרגם אנגלית לעברית (הורדת מודל ב-Wi-Fi בעת הצורך)",this::translate);
  summary=editor(l,"תקציר מחקרי בעברית");
  button(l,"רענן תקציר מהטקסט בעברית",()->{if(!busy&&!exporting&&research()&&resultExt.equals(extension()))summary.setText(ProjectRules.summarize(hebrew.getText().toString()));});
  export=button(l,"ייצא תמליל ותקציר TXT",this::export);
  reset=button(l,"נקה שיחה ונתונים זמניים",this::clear);
  label(l,"אין עותק שמע קבוע בתוך האפליקציה. הגישה לקובץ המקור פגה לאחר 30 דקות או ניקוי. לאחר ייצוא ניתן לאשר מחיקת המקור אם ספק הקבצים מאפשר זאת. ההקלטה בחייגן עצמו אינה נמחקת אוטומטית.");
  receive(getIntent());refresh();
  if(state==null && numbers.isEmpty() && !mapLoadFailed && !Intent.ACTION_SEND.equals(getIntent().getAction())) {
   if(importBundledMap())return;
   new AlertDialog.Builder(this).setTitle("הגדרה ראשונית").setMessage("טען קובץ מיפוי מוצפן פעם אחת. לאחר הפענוח המיפוי נשמר ב-Keystore ונטען אוטומטית בכל פתיחה.").setPositiveButton("בחר קובץ",(d,w)->chooseMap()).setNegativeButton("אחר כך",null).show();
  }
 }
 private TextView label(LinearLayout l,String s){TextView v=new TextView(this);v.setText(s);v.setTextDirection(View.TEXT_DIRECTION_FIRST_STRONG);l.addView(v);return v;}
 private EditText editor(LinearLayout l,String s){EditText v=new EditText(this);v.setHint(s);v.setMinLines(5);v.setGravity(Gravity.TOP|Gravity.START);v.setTextDirection(View.TEXT_DIRECTION_FIRST_STRONG);v.setSaveEnabled(false);l.addView(v);return v;}
 private Button button(LinearLayout l,String s,Runnable r){Button b=new Button(this);b.setText(s);b.setAllCaps(false);b.setOnClickListener(v->r.run());l.addView(b);return b;}
 private String extension(){return ext==null?"":ext.getText().toString().trim();}
 private boolean research(){return ProjectRules.research(numbers,extension());}
 private boolean sourceValid(){return selected!=null&&SystemClock.elapsedRealtime()<deadline&&selectedExt.equals(extension());}
 private void refresh(){
  if(reset==null)return;
  boolean idle=!busy&&!exporting, project=research(), result=project&&resultExt.equals(extension())&&!original.getText().toString().trim().isEmpty();
  mapStatus.setText("שלוחות שמורות: "+numbers.size()+(mapLoadFailed?" — שגיאת טעינה":" — טעינה אוטומטית"));
  config.setEnabled(idle);importMap.setEnabled(idle);ext.setEnabled(idle);dial.setEnabled(idle&&numbers.containsKey(extension()));pick.setEnabled(idle&&project);consent.setEnabled(idle&&project&&sourceValid());language.setEnabled(idle);
  run.setEnabled(idle&&project&&sourceValid()&&consent.isChecked());
  translate.setEnabled(idle&&result&&"en".equals(resultLanguage));
  export.setEnabled(idle&&result&&!hebrew.getText().toString().trim().isEmpty());reset.setEnabled(idle);
  original.setEnabled(idle);hebrew.setEnabled(idle);summary.setEnabled(idle);
 }
 private byte[] readPackage(InputStream stream)throws IOException{
  if(stream==null)throw new IOException("Missing file");
  try(InputStream in=stream;ByteArrayOutputStream out=new ByteArrayOutputStream()){
   byte[] buf=new byte[4096];int n;
   while((n=in.read(buf))!=-1){if(out.size()+n>MapPackage.MAX_BYTES)throw new IOException("File too large");out.write(buf,0,n);}
   return out.toByteArray();
  }
 }
 private String embeddedKey(){
  try(InputStream in=getAssets().open("private-provision.key")){
   byte[] buf=new byte[128];int n=in.read(buf);if(n<=0||n>=128||in.read()!=-1)return null;
   String k=new String(buf,0,n,StandardCharsets.US_ASCII).trim();Arrays.fill(buf,(byte)0);
   return k.matches("[A-Za-z0-9_-]{43}")?k:null;
  }catch(IOException e){return null;}
 }
 private void applyMap(byte[] data,String key)throws Exception{
  Map<String,String> m=MapPackage.decrypt(data,key);
  EncryptedNumbers.save(this,m);numbers=m;mapLoadFailed=false;clear();
  status.setText("נטענו "+m.size()+" שלוחות. המיפוי נשמר במפתח המכשיר.");
 }
 private boolean importBundledMap(){
  String key=embeddedKey();if(key==null)return false;
  try{applyMap(readPackage(getAssets().open("private-provision.pnxmap")),key);return true;}
  catch(Exception e){status.setText("לא נטען מיפוי אישי מצורף; ניתן לבחור קובץ ידנית");return false;}
 }
 private void chooseMap(){
  if(busy||exporting)return;
  Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT);i.setType("*/*");i.addCategory(Intent.CATEGORY_OPENABLE);
  try{startActivityForResult(i,IMPORT_MAP);}catch(Exception e){status.setText("לא ניתן לפתוח בורר קבצים");}
 }
 private void promptMapKey(Uri uri){
  if(busy||exporting||!"content".equals(uri.getScheme()))return;
  String embedded=embeddedKey();
  if(embedded!=null){
   new AlertDialog.Builder(this).setTitle("טעינת מיפוי אישי").setMessage("הקובץ יפוענח באמצעות המפתח האישי המוטמע. טעינה מוצלחת תחליף את המיפוי הקיים.").setPositiveButton("טען",(d,w)->{try{applyMap(readPackage(getContentResolver().openInputStream(uri)),embedded);}catch(Exception e){status.setText("טעינת מיפוי נכשלה; המיפוי הקיים לא שונה");}}).setNegativeButton("ביטול",null).show();return;
  }
  EditText k=new EditText(this);k.setSingleLine(true);k.setInputType(android.text.InputType.TYPE_CLASS_TEXT|android.text.InputType.TYPE_TEXT_VARIATION_PASSWORD|android.text.InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);k.setSaveEnabled(false);
  AlertDialog d=new AlertDialog.Builder(this).setTitle("פתיחת מיפוי מוצפן").setMessage("הדבק את מפתח הפענוח הנפרד. טעינה מוצלחת תחליף את כל המיפוי הקיים ותשמור אותו מחדש במפתח המכשיר.").setView(k).setNegativeButton("ביטול",null).setPositiveButton("פענח ושמור",null).create();
  d.setOnShowListener(a->d.getButton(-1).setOnClickListener(v->{
   try{
    byte[] blob;
    try(InputStream in=getContentResolver().openInputStream(uri);ByteArrayOutputStream out=new ByteArrayOutputStream()){
     if(in==null)throw new IOException("Missing file");byte[] buf=new byte[4096];int n;
     while((n=in.read(buf))!=-1){if(out.size()+n>MapPackage.MAX_BYTES)throw new IOException("File too large");out.write(buf,0,n);}
     blob=out.toByteArray();
    }
    Map<String,String> m=MapPackage.decrypt(blob,k.getText().toString());
    EncryptedNumbers.save(this,m);numbers=m;mapLoadFailed=false;k.setText("");clear();status.setText("נטענו "+m.size()+" שלוחות. המיפוי ייטען אוטומטית בפתיחה הבאה.");d.dismiss();
   }catch(Exception e){k.setError("הקובץ או המפתח אינם תקינים; המיפוי לא שונה");}
  }));
  d.show();
 }
 private void configure(){
  EditText input=new EditText(this);input.setText(ProjectRules.format(numbers));input.setHint("99=+972...\n100=+972...\n110=+972...");
  input.setMinLines(5);input.setInputType(android.text.InputType.TYPE_CLASS_TEXT|android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE|android.text.InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);input.setSaveEnabled(false);
  AlertDialog d=new AlertDialog.Builder(this).setTitle("מיפוי מקומי מוצפן").setMessage("שורה לכל שלוחה, מספר בינלאומי. 100–110 דורשות +972. אין להוסיף את אבא לרשימת ההקלטה בחייגן.").setView(input).setNegativeButton("ביטול",null).setPositiveButton("הצפן ושמור",null).create();
  d.setOnShowListener(a->d.getButton(-1).setOnClickListener(v->{
   try{Map<String,String> m=ProjectRules.parse(input.getText().toString());EncryptedNumbers.save(this,m);numbers=m;mapLoadFailed=false;clear();d.dismiss();}
   catch(IllegalArgumentException e){input.setError(e.getMessage());}
   catch(Exception e){input.setError("שמירת המיפוי המוצפן נכשלה");}
  }));d.show();
 }
 private void clear(){
  if(busy||exporting)return;
  timer.removeCallbacks(expire);selected=null;deadline=0;fromPicker=false;selectedExt="";resultExt="";resultLanguage="";sourceName="";exportText="";
  consent.setChecked(false);original.setText("");hebrew.setText("");summary.setText("");source.setText("לא נבחרה הקלטה");status.setText("מוכן");refresh();
 }
 private void receive(Intent i){
  if(i==null||!Intent.ACTION_SEND.equals(i.getAction())||busy||exporting)return;
  Uri u=i.getParcelableExtra(Intent.EXTRA_STREAM);
  if(u==null&&i.getClipData()!=null&&i.getClipData().getItemCount()>0)u=i.getClipData().getItemAt(0).getUri();
  if(u==null)return;
  final Uri audio=u;
  EditText e=new EditText(this);e.setHint("שלוחת מחקר 100–199");e.setInputType(android.text.InputType.TYPE_CLASS_NUMBER);
  new AlertDialog.Builder(this).setTitle("שייך הקלטה משותפת לשלוחה").setView(e).setNegativeButton("ביטול",null).setPositiveButton("בחר",(d,w)->{
    String x=e.getText().toString().trim();if(!ProjectRules.research(numbers,x)){status.setText("שלוחה לא מורשית");return;}ext.setText(x);select(audio,false);
  }).show();
 }
 @Override protected void onNewIntent(Intent i){super.onNewIntent(i);setIntent(i);receive(i);}
 private void select(Uri u,boolean picker){
  if(busy||exporting||!research()||!"content".equals(u.getScheme()))return;
  clear();selected=u;fromPicker=picker;selectedExt=extension();deadline=SystemClock.elapsedRealtime()+TTL;
  sourceName="הקלטה";try(Cursor c=getContentResolver().query(u,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)){if(c!=null&&c.moveToFirst())sourceName=c.getString(0);}catch(Exception ignored){}
  source.setText("שלוחה "+selectedExt+" — "+sourceName);status.setText("אשר שיוך והסכמה");timer.postDelayed(expire,TTL);refresh();
 }
 private File modelFile()throws IOException{
  File f=new File(getFilesDir(),MODEL);if(f.isFile()&&f.length()==59707625L)return f;
  File tmp=new File(getFilesDir(),MODEL+".tmp");
  try(InputStream in=getAssets().open(MODEL);OutputStream out=new FileOutputStream(tmp)){byte[] b=new byte[65536];int n;while((n=in.read(b))!=-1)out.write(b,0,n);}
  if(tmp.length()!=59707625L){tmp.delete();throw new IOException("Model size error");}
  if(f.exists()&&!f.delete())throw new IOException("Cannot replace model");
  if(!tmp.renameTo(f))throw new IOException("Cannot store model");return f;
 }
 private void transcribe(){
  if(busy||exporting||!research()||!sourceValid()||!consent.isChecked())return;
  final Uri u=selected;final String x=extension(),lang=language.getSelectedItemPosition()==0?"he":"en";
  original.setText("");hebrew.setText("");summary.setText("");resultExt="";resultLanguage="";begin("Whisper מתמלל במכשיר...");
  worker.execute(()->{float[] pcm=null;try{
   File model=modelFile();pcm=PcmDecoder.decode(this,u);
   byte[] data=transcribeNative(model.getAbsolutePath(),pcm,lang,4);if(data==null)throw new IOException("Whisper failed");
   String text=new String(data,StandardCharsets.UTF_8).trim();Arrays.fill(data,(byte)0);
   runOnUiThread(()->{if(isDestroyed())return;resultExt=x;resultLanguage=lang;original.setText(text);
    if("he".equals(lang)){hebrew.setText(text);summary.setText(ProjectRules.summarize(text));}
    finish("he".equals(lang)?"תמליל ותקציר מוכנים לבדיקה":"התמליל באנגלית מוכן; לחץ תרגום לעברית");
   });
  }catch(Exception|OutOfMemoryError e){runOnUiThread(()->{if(!isDestroyed())finish("שגיאת תמלול");});}finally{if(pcm!=null)Arrays.fill(pcm,0f);}});
 }
 private void translate(){
  if(busy||exporting||!research()||!resultExt.equals(extension())||!"en".equals(resultLanguage))return;
  final String text=original.getText().toString().trim();if(text.isEmpty())return;
  begin("מכין מודל תרגום מקומי...");
  worker.execute(()->{Translator t=Translation.getClient(new TranslatorOptions.Builder().setSourceLanguage(TranslateLanguage.ENGLISH).setTargetLanguage(TranslateLanguage.HEBREW).build());
   try{Tasks.await(t.downloadModelIfNeeded(new DownloadConditions.Builder().requireWifi().build()),180,TimeUnit.SECONDS);
    StringBuilder b=new StringBuilder();for(int start=0;start<text.length();){
     int end=Math.min(text.length(),start+1500);if(end<text.length()){int cut=text.lastIndexOf(' ',end);if(cut>start)end=cut;else if(Character.isHighSurrogate(text.charAt(end-1)))end--;}
     b.append(Tasks.await(t.translate(text.substring(start,end)),90,TimeUnit.SECONDS)).append('\n');start=end;
    }
    String he=b.toString().trim();runOnUiThread(()->{if(!isDestroyed()){hebrew.setText(he);summary.setText(ProjectRules.summarize(he));finish("תרגום ותקציר מוכנים לבדיקה");}});
   }catch(Exception e){runOnUiThread(()->{if(!isDestroyed())finish("תרגום נכשל; בדוק Wi-Fi ונסה שוב");});}finally{t.close();}
  });
 }
 private void begin(String msg){busy=true;getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);status.setText(msg);refresh();}
 private void finish(String msg){busy=false;getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);status.setText(msg);refresh();}
 private void export(){
  if(busy||exporting||!research()||!resultExt.equals(extension())||hebrew.getText().toString().trim().isEmpty())return;
  exportText="PenuX — שלוחה "+resultExt+"\nתמליל מקורי:\n"+original.getText()+"\n\nתמליל בעברית:\n"+hebrew.getText()+"\n\nתקציר:\n"+summary.getText()+"\n";
  exporting=true;refresh();Intent i=new Intent(Intent.ACTION_CREATE_DOCUMENT);i.setType("text/plain");i.addCategory(Intent.CATEGORY_OPENABLE);i.putExtra(Intent.EXTRA_TITLE,"PenuX-"+resultExt+"-notes.txt");
  try{startActivityForResult(i,SAVE);}catch(Exception e){exporting=false;exportText="";refresh();}
 }
 private void confirmDelete(Uri u,String name){
  if(!DocumentsContract.isDocumentUri(this,u))return;
  new AlertDialog.Builder(this).setTitle("מחיקת הקלטת המקור?").setMessage("התמליל יוצא. למחוק לצמיתות את "+name+"? המחיקה תלויה בספק הקבצים.")
    .setNegativeButton("השאר",null).setPositiveButton("מחק",(d,w)->{
     try{if(DocumentsContract.deleteDocument(getContentResolver(),u)){timer.removeCallbacks(expire);expire.run();status.setText("הקלטת המקור נמחקה");}else status.setText("הספק לא אישר מחיקה");}
     catch(Exception ex){status.setText("אין הרשאה למחיקה; מחק ידנית בחייגן");}
    }).show();
 }
 @Override protected void onActivityResult(int req,int res,Intent data){
  super.onActivityResult(req,res,data);
  if(req==IMPORT_MAP){if(res==RESULT_OK&&data!=null&&data.getData()!=null)promptMapKey(data.getData());return;}
  if(req==PICK){if(res==RESULT_OK&&data!=null&&data.getData()!=null)select(data.getData(),true);return;}
  if(req!=SAVE)return;exporting=false;refresh();
  if(res!=RESULT_OK||data==null||data.getData()==null){exportText="";return;}
  boolean saved=false;
  try(OutputStream os=getContentResolver().openOutputStream(data.getData(),"wt")){if(os==null)throw new IOException();os.write(exportText.getBytes(StandardCharsets.UTF_8));saved=true;}
  catch(Exception e){status.setText("ייצוא נכשל");}
  exportText="";
  if(saved){status.setText("התמליל נשמר");if(fromPicker&&sourceValid()&&selected!=null&&!selected.equals(data.getData()))confirmDelete(selected,sourceName);}
 }
 @Override protected void onResume(){super.onResume();if(selected!=null&&SystemClock.elapsedRealtime()>=deadline){timer.removeCallbacks(expire);expire.run();}}
 @Override protected void onDestroy(){timer.removeCallbacks(expire);worker.shutdown();super.onDestroy();}
}
