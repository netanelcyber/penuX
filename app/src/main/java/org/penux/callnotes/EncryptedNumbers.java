package org.penux.callnotes;
import android.content.Context;
import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;
import android.util.Base64;
import java.nio.charset.StandardCharsets;
import java.security.KeyStore;
import java.util.*;
import javax.crypto.*;
import javax.crypto.spec.GCMParameterSpec;
final class EncryptedNumbers {
 private static final String ALIAS="penux.extensions.v1", PREF="project_numbers_v1", FIELD="ciphertext";
 private static final byte[] AAD="penux-number-map-v1".getBytes(StandardCharsets.UTF_8);
 private static SecretKey key(boolean create)throws Exception{
  KeyStore ks=KeyStore.getInstance("AndroidKeyStore");ks.load(null);
  if(ks.containsAlias(ALIAS))return (SecretKey)ks.getKey(ALIAS,null);
  if(!create)throw new IllegalStateException("Missing key");
  KeyGenerator gen=KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES,"AndroidKeyStore");
  gen.init(new KeyGenParameterSpec.Builder(ALIAS,KeyProperties.PURPOSE_ENCRYPT|KeyProperties.PURPOSE_DECRYPT)
   .setKeySize(256).setBlockModes(KeyProperties.BLOCK_MODE_GCM).setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
   .setRandomizedEncryptionRequired(true).build());return gen.generateKey();
 }
 static Map<String,String> load(Context ctx)throws Exception{
  String v=ctx.getSharedPreferences(PREF,Context.MODE_PRIVATE).getString(FIELD,null);
  if(v==null)return new TreeMap<>();
  byte[] all=Base64.decode(v,Base64.NO_WRAP);if(all.length<28)throw new IllegalStateException("Invalid encrypted map");
  Cipher cipher=Cipher.getInstance("AES/GCM/NoPadding");
  cipher.init(Cipher.DECRYPT_MODE,key(false),new GCMParameterSpec(128,Arrays.copyOfRange(all,0,12)));cipher.updateAAD(AAD);
  byte[] plain=cipher.doFinal(Arrays.copyOfRange(all,12,all.length));
  try{return ProjectRules.parse(new String(plain,StandardCharsets.UTF_8));}finally{Arrays.fill(plain,(byte)0);}
 }
 static void save(Context ctx,Map<String,String> m)throws Exception{
  Cipher cipher=Cipher.getInstance("AES/GCM/NoPadding");cipher.init(Cipher.ENCRYPT_MODE,key(true));cipher.updateAAD(AAD);
  byte[] plain=ProjectRules.format(m).getBytes(StandardCharsets.UTF_8);
  try{byte[] iv=cipher.getIV();if(iv.length!=12)throw new IllegalStateException("Invalid IV");
   byte[] enc=cipher.doFinal(plain),all=new byte[iv.length+enc.length];
   System.arraycopy(iv,0,all,0,iv.length);System.arraycopy(enc,0,all,iv.length,enc.length);
   if(!ctx.getSharedPreferences(PREF,Context.MODE_PRIVATE).edit().putString(FIELD,Base64.encodeToString(all,Base64.NO_WRAP)).commit())
    throw new IllegalStateException("Save failed");
  }finally{Arrays.fill(plain,(byte)0);}
 }
}
