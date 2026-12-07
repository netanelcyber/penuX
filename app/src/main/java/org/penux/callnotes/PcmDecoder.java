package org.penux.callnotes;
import android.content.Context;
import android.media.*;
import android.net.Uri;
import java.io.IOException;
import java.nio.*;
import java.util.Arrays;

final class PcmDecoder {
    private static final int LIMIT = 16000 * 60 * 15;
    private static final class Collector {
        float[] samples = new float[16000 * 30];
        int size, rate = 16000, channels = 1, encoding = AudioFormat.ENCODING_PCM_16BIT;
        long phase;
        float sum;
        int count;
        void format(MediaFormat f) throws IOException {
            int r = f.getInteger(MediaFormat.KEY_SAMPLE_RATE);
            int c = f.getInteger(MediaFormat.KEY_CHANNEL_COUNT);
            if (r < 1000 || r > 192000 || c < 1 || c > 8) throw new IOException("פורמט שמע לא נתמך");
            if (r != rate) { phase=0; sum=0; count=0; }
            rate=r; channels=c;
            encoding = f.containsKey(MediaFormat.KEY_PCM_ENCODING) ? f.getInteger(MediaFormat.KEY_PCM_ENCODING) : AudioFormat.ENCODING_PCM_16BIT;
            if (encoding != AudioFormat.ENCODING_PCM_16BIT && encoding != AudioFormat.ENCODING_PCM_FLOAT)
                throw new IOException("Unsupported PCM encoding");
        }
        void add(float x) throws IOException {
            if(size >= LIMIT) throw new IOException("ההקלטה ארוכה מ-15 דקות. יש לפצל אותה.");
            if(size == samples.length) samples = Arrays.copyOf(samples, Math.min(LIMIT, samples.length * 2));
            samples[size++] = x;
        }
        void accept(ByteBuffer b) throws IOException {
            b.order(ByteOrder.LITTLE_ENDIAN);
            int bytes = encoding == AudioFormat.ENCODING_PCM_FLOAT ? 4 : 2;
            while (b.remaining() >= bytes*channels) {
                float x=0;
                for(int i=0;i<channels;i++) x += bytes==4 ? b.getFloat() : b.getShort()/32768f;
                x /= channels;
                if(!Float.isFinite(x)) x=0;
                x=Math.max(-1f,Math.min(1f,x));
                sum += x; count++; phase += 16000;
                if (phase >= rate) {
                    float avg=sum/count;
                    do { add(avg); phase-=rate; } while(phase>=rate);
                    sum=0; count=0;
                }
            }
        }
    }
    static float[] decode(Context ctx, Uri uri) throws Exception {
        MediaExtractor ext=new MediaExtractor();
        MediaCodec codec=null;
        boolean started=false;
        try {
            ext.setDataSource(ctx,uri,null);
            MediaFormat fmt=null;
            for(int i=0;i<ext.getTrackCount();i++) {
                MediaFormat f=ext.getTrackFormat(i);
                String mime=f.getString(MediaFormat.KEY_MIME);
                if(mime!=null && mime.startsWith("audio/")) { ext.selectTrack(i); fmt=f; break; }
            }
            if(fmt==null) throw new IOException("לא נמצא ערוץ שמע");
            if(fmt.containsKey(MediaFormat.KEY_DURATION) && fmt.getLong(MediaFormat.KEY_DURATION)>900000000L)
                throw new IOException("הקלטה ארוכה מ-15 דקות");
            Collector c=new Collector();
            c.format(fmt);
            codec=MediaCodec.createDecoderByType(fmt.getString(MediaFormat.KEY_MIME));
            codec.configure(fmt,null,null,0); codec.start(); started=true;
            MediaCodec.BufferInfo info=new MediaCodec.BufferInfo();
            boolean inDone=false,outDone=false;
            long last=System.nanoTime();
            while(!outDone) {
                if(!inDone) {
                    int i=codec.dequeueInputBuffer(10000);
                    if(i>=0) {
                        ByteBuffer in=codec.getInputBuffer(i);
                        in.clear();
                        int n=ext.readSampleData(in,0);
                        if(n<0) { codec.queueInputBuffer(i,0,0,0,MediaCodec.BUFFER_FLAG_END_OF_STREAM); inDone=true; }
                        else { codec.queueInputBuffer(i,0,n,Math.max(0,ext.getSampleTime()),0); ext.advance(); }
                        last=System.nanoTime();
                    }
                }
                int o=codec.dequeueOutputBuffer(info,10000);
                if(o==MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) { c.format(codec.getOutputFormat()); last=System.nanoTime(); }
                else if(o>=0) {
                    ByteBuffer b=codec.getOutputBuffer(o);
                    if(b!=null && info.size>0 && (info.flags&MediaCodec.BUFFER_FLAG_CODEC_CONFIG)==0) {
                        b.position(info.offset); b.limit(info.offset+info.size);
                        c.accept(b.slice());
                    }
                    outDone=(info.flags&MediaCodec.BUFFER_FLAG_END_OF_STREAM)!=0;
                    codec.releaseOutputBuffer(o,false); last=System.nanoTime();
                }
                if(System.nanoTime()-last>30000000000L) throw new IOException("Audio decoder timed out");
            }
            if(c.size<1600) throw new IOException("הקלטה קצרה מדי");
            return Arrays.copyOf(c.samples,c.size);
        } finally {
            if(codec!=null) {
                if(started) { try { codec.stop(); } catch(Exception ignored) {} }
                codec.release();
            }
            ext.release();
        }
    }
}
