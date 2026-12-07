package org.penux.callnotes;
import java.nio.charset.StandardCharsets;
import java.util.*;
import javax.crypto.Cipher;
import javax.crypto.spec.GCMParameterSpec;
import javax.crypto.spec.SecretKeySpec;
final class MapPackage {
 static final byte[] HEADER="PENUXMAP1\n".getBytes(StandardCharsets.US_ASCII);
 static final int MAX_BYTES=32768;
 static Map<String,String> decrypt(byte[] data,String encodedKey)throws Exception {
  if(data.length<HEADER.length+12+16||data.length>MAX_BYTES||!Arrays.equals(HEADER,Arrays.copyOf(data,HEADER.length)))throw new IllegalArgumentException("Invalid package");
  byte[] key=Base64.getUrlDecoder().decode(encodedKey.trim());
  byte[] plain=null;
  try {
   if(key.length!=32)throw new IllegalArgumentException("Invalid key");
   Cipher c=Cipher.getInstance("AES/GCM/NoPadding");
   c.init(Cipher.DECRYPT_MODE,new SecretKeySpec(key,"AES"),new GCMParameterSpec(128,Arrays.copyOfRange(data,HEADER.length,HEADER.length+12)));
   c.updateAAD(HEADER);
   plain=c.doFinal(Arrays.copyOfRange(data,HEADER.length+12,data.length));
   Map<String,String> m=ProjectRules.parse(new String(plain,StandardCharsets.UTF_8));
   if(m.isEmpty())throw new IllegalArgumentException("Empty mapping");
   return m;
  }finally { Arrays.fill(key,(byte)0); if(plain!=null)Arrays.fill(plain,(byte)0); }
 }
}
