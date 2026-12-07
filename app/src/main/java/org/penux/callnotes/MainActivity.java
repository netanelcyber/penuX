package org.penux.callnotes;

import android.app.Activity;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.view.Gravity;
import android.view.WindowManager;
import android.widget.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.*;

public class MainActivity extends Activity {
    static { System.loadLibrary("penux_whisper"); }
    private static native byte[] transcribeNative(String model, float[] samples, String language, int threads);
    private static final int PICK=11, SAVE=12;
    private final ExecutorService worker=Executors.newSingleThreadExecutor();
    private Uri selected;
    private EditText output;
    private TextView status, source;
    private CheckBox consent;
    private Spinner language;
    private Button pick, transcribe, save, reset;
    private boolean busy=false;
    private String exportText="";
    private static final String MODEL="ggml-base-q5_1.bin";

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);
        ScrollView scroll=new ScrollView(this);
        LinearLayout l=new LinearLayout(this);
        l.setOrientation(LinearLayout.VERTICAL);
        int pad=(int)(16*getResources().getDisplayMetrics().density);
        l.setPadding(pad,pad*3,pad,pad);
        scroll.addView(l); setContentView(scroll);
        TextView title=new TextView(this);
        title.setText("PenuX Call Notes"); title.setTextSize(25); l.addView(title);
        TextView intro=new TextView(this);
        intro.setText("תמלול שיחות מקומי בעברית ובאנגלית\n1. הקלט את השיחה דרך חייגן Samsung, אם האפשרות קיימת, לאחר קבלת הסכמה.\n2. שתף את ההקלטה אל PenuX Call Notes או בחר קובץ שמע.\n3. אשר תמלול ובחר שפה. אין גישה לאינטרנט ואין הקלטה סמויה. עד 15 דקות לקובץ.");
        intro.setTextDirection(android.view.View.TEXT_DIRECTION_FIRST_STRONG); l.addView(intro);
        source=new TextView(this); source.setText("לא נבחרה הקלטה"); l.addView(source);
        pick=button(l,"בחירת הקלטה / Import",()->{
            Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT);
            i.setType("audio/*"); i.addCategory(Intent.CATEGORY_OPENABLE);
            startActivityForResult(i,PICK);
        });
        consent=new CheckBox(this);
        consent.setText("התקבלה הסכמת המשתתפים להקלטה ולתמלול");
        consent.setOnCheckedChangeListener((b,c)->refresh()); l.addView(consent);
        language=new Spinner(this);
        ArrayAdapter<String> a=new ArrayAdapter<>(this,android.R.layout.simple_spinner_dropdown_item,new String[]{"עברית (he)","English (en)","זיהוי אוטומטי / Auto"});
        language.setAdapter(a); l.addView(language);
        transcribe=button(l,"תמלל במכשיר / Transcribe",this::startTranscription);
        status=new TextView(this); status.setText("מוכן"); l.addView(status);
        output=new EditText(this);
        output.setHint("התמליל יופיע כאן; ניתן לערוך לפני ייצוא");
        output.setMinLines(9); output.setGravity(Gravity.TOP|Gravity.START);
        output.setTextDirection(android.view.View.TEXT_DIRECTION_FIRST_STRONG);
        l.addView(output);
        save=button(l,"ייצוא תמליל TXT",()->{
            exportText=output.getText().toString();
            if(exportText.trim().isEmpty()) { status.setText("אין תמליל לייצוא"); return; }
            Intent i=new Intent(Intent.ACTION_CREATE_DOCUMENT);
            i.setType("text/plain"); i.addCategory(Intent.CATEGORY_OPENABLE);
            i.putExtra(Intent.EXTRA_TITLE,"PenuX-transcript.txt"); startActivityForResult(i,SAVE);
        });
        reset=button(l,"נקה שיחה",()->{
            selected=null; output.setText(""); exportText=""; consent.setChecked(false);
            source.setText("לא נבחרה הקלטה"); status.setText("מוכן"); refresh();
        });
        receive(getIntent()); refresh();
    }
    private Button button(LinearLayout l,String label,Runnable r) {
        Button b=new Button(this); b.setText(label); b.setAllCaps(false); b.setOnClickListener(v->r.run()); l.addView(b); return b;
    }
    private void refresh() {
        if(transcribe==null || save==null || reset==null) return;
        transcribe.setEnabled(!busy && selected!=null && consent.isChecked());
        pick.setEnabled(!busy); consent.setEnabled(!busy); language.setEnabled(!busy);
        save.setEnabled(!busy); reset.setEnabled(!busy); output.setEnabled(!busy);
    }
    private void receive(Intent i) {
        if(i!=null && Intent.ACTION_SEND.equals(i.getAction())) {
            Uri u=i.getParcelableExtra(Intent.EXTRA_STREAM);
            if(u==null && i.getClipData()!=null && i.getClipData().getItemCount()>0)
                u=i.getClipData().getItemAt(0).getUri();
            if(u!=null) select(u);
        }
    }
    private void select(Uri u) {
        if(busy) return;
        if(!"content".equals(u.getScheme())) { status.setText("נדרש קובץ שנבחר דרך Android"); return; }
        selected=u; consent.setChecked(false); output.setText(""); exportText="";
        String name="קובץ שמע";
        try(Cursor c=getContentResolver().query(u,new String[]{OpenableColumns.DISPLAY_NAME},null,null,null)) {
            if(c!=null && c.moveToFirst()) name=c.getString(0);
        } catch(Exception ignored){}
        source.setText(name); status.setText("בחר שפה ואשר תמלול"); refresh();
    }
    private File modelFile() throws IOException {
        File f=new File(getFilesDir(),MODEL);
        if(f.isFile() && f.length()==59707625L) return f;
        File temp=new File(getFilesDir(),MODEL+".tmp");
        try(InputStream in=getAssets().open(MODEL); OutputStream out=new FileOutputStream(temp)) {
            byte[] b=new byte[65536]; int n;
            while((n=in.read(b))!=-1) out.write(b,0,n);
        }
        if(temp.length()!=59707625L) { temp.delete(); throw new IOException("Model integrity/size error"); }
        if(f.exists() && !f.delete()) throw new IOException("Cannot replace model");
        if(!temp.renameTo(f)) throw new IOException("Cannot store model");
        return f;
    }
    private void startTranscription() {
        if(busy || selected==null || !consent.isChecked()) return;
        busy=true; refresh(); output.setText(""); status.setText("מפענח שמע...");
        final Uri u=selected;
        final String lang=new String[]{"he","en","auto"}[language.getSelectedItemPosition()];
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        worker.execute(()->{
            try {
                File model=modelFile();
                float[] pcm=PcmDecoder.decode(this,u);
                runOnUiThread(()->status.setText("Whisper מתמלל במכשיר..."));
                byte[] bytes=transcribeNative(model.getAbsolutePath(),pcm,lang,4);
                if(bytes==null) throw new IOException("Whisper failed");
                final String result=new String(bytes,StandardCharsets.UTF_8).trim();
                runOnUiThread(()->{ if(!isDestroyed()) {
                    output.setText(result); finishWork(result.isEmpty()?"לא זוהה דיבור":"התמלול הסתיים; יש לבדוק שגיאות לפני שימוש מחקרי");
                }});
            } catch(Exception | OutOfMemoryError ex) {
                runOnUiThread(()->{ if(!isDestroyed()) finishWork("שגיאה: "+ex.getMessage()); });
            }
        });
    }
    private void finishWork(String s) {
        busy=false; getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        status.setText(s); refresh();
    }
    @Override protected void onActivityResult(int req,int res,Intent data) {
        super.onActivityResult(req,res,data);
        if(res!=RESULT_OK || data==null || data.getData()==null) return;
        Uri u=data.getData();
        if(req==PICK) select(u);
        else if(req==SAVE) {
            try(OutputStream os=getContentResolver().openOutputStream(u,"wt")) {
                if(os==null) throw new IOException("Cannot open output");
                os.write(exportText.getBytes(StandardCharsets.UTF_8)); status.setText("התמליל נשמר");
            } catch(Exception ex){ status.setText("שגיאת ייצוא: "+ex.getMessage()); }
            exportText="";
        }
    }
    @Override protected void onDestroy(){ worker.shutdown(); super.onDestroy(); }
}
