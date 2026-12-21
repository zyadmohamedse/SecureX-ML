package com.securex.core.ml.sms;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.regex.*;

/** Combines a previous decision with aggregate text evidence. Input is already masked upstream. */
public final class SmsReviewer {
    public static final int QUIET=0, ALERT=1, REVIEW=2, PROMOTION=3;
    private final boolean arabic;
    boolean isArabic(){return arabic;}
    private final byte[] weights=new byte[65536*12];
    private final double[] scale=new double[12], bias=new double[12];
    private final double[] gate=new double[21];
    public SmsReviewer(InputStream stream,boolean ar) throws IOException {
        DataInputStream in=new DataInputStream(stream);
        arabic=ar;
        if(in.readInt()!=119 || in.readInt()!=(ar?1:0))throw new IOException("version or language");
        for(int i=0;i<12;i++){
            scale[i]=in.readDouble();
            if(!(scale[i]>0 && scale[i]<=1))throw new IOException("scale");
        }
        for(int i=0;i<12;i++){
            bias[i]=in.readDouble();
            if(!(Math.abs(bias[i])<100))throw new IOException("bias");
        }
        in.readFully(weights);
        if(!ar)for(int i=0;i<gate.length;i++){
            gate[i]=in.readDouble();
            if(!Double.isFinite(gate[i]))throw new IOException("gate");
        }
        if(in.read()!=-1)throw new IOException("trailing data");
    }
    private static final Pattern WORD=Pattern.compile("[\\p{L}\\p{N}_]{2,}");
    private static final Pattern TOKEN=Pattern.compile("\\b(?:urlmark|telmark|nummark)\\b");
    private static int hash(String s){
        byte[] d=s.getBytes(StandardCharsets.UTF_8);
        int h=0,n=d.length;
        for(int i=0;i<n;i+=4){
            int k=d[i]&255;
            if(i+1<n)k|=(d[i+1]&255)<<8;
            if(i+2<n)k|=(d[i+2]&255)<<16;
            if(i+3<n)k|=d[i+3]<<24;
            h^=Integer.rotateLeft(k*0xcc9e2d51,15)*0x1b873593;
            if(i+3<n)h=Integer.rotateLeft(h,13)*5+0xe6546b64;
        }
        h^=n; h^=h>>>16; h*=0x85ebca6b;h^=h>>>13; h*=0xc2b2ae35;h^=h>>>16;
        return Math.abs(h)&32767;
    }
    static BitSet encode(String masked){
        String s=TOKEN.matcher(masked.replace('ة','ه').replace('أ','ا').replace('إ','ا').replace('آ','ا').replace('ى','ي')).replaceAll(" ").toLowerCase(Locale.ROOT);
        BitSet bits=new BitSet(65536);
        Matcher m=WORD.matcher(s);
        String prior=null;
        while(m.find()){
            String w=m.group();
            bits.set(hash(w));
            if(prior!=null)bits.set(hash(prior+" "+w));
            prior=w;
        }
        for(String word:s.split("[\\s\\p{Z}]+")){
            if(word.isEmpty())continue;
            String pad=" "+word+" ";
            int size=pad.codePointCount(0,pad.length());
            for(int n=3;n<=5;n++){
                if(n>=size){bits.set(32768+hash(pad));break;}
                int begin=0;
                for(int i=0;i<=size-n;i++){
                    bits.set(32768+hash(pad.substring(begin,pad.offsetByCodePoints(begin,n))));
                    begin=pad.offsetByCodePoints(begin,1);
                }
            }
        }
        return bits;
    }
    public int assess(String masked,int flags){
        if(masked==null||masked.trim().isEmpty()||masked.length()>4096||!bit(flags,1))
            return bit(flags,0)?ALERT:QUIET;
        return evaluate(encode(masked),flags);
    }
    private static boolean bit(int f,int n){return (f&(1<<n))!=0;}
    private static double margin(double[] scores,int base,int c){
        return scores[base+c]-Math.max(scores[base+(c+1)%3],scores[base+(c+2)%3]);
    }
    int evaluate(BitSet bits,int flags){
        if((flags&~2047)!=0||bits.length()>65536)throw new IllegalArgumentException("features");
        double[] x=scores(bits);
        return resolve(x,flags);
    }
    public int silentClass(String masked){
        if(masked==null || masked.length()>4096)return 3;
        BitSet bits=encode(masked);
        if(bits.isEmpty())return 3;
        double[] x=scores(bits);
        return x[1]>x[0] && x[1]>x[2]?1:(x[2]>x[0] && x[2]>x[1]?2:0);
    }
    double[] scores(BitSet bits){
        int[] sum=new int[24],count=new int[2];
        for(int i=bits.nextSetBit(0);i>=0;i=bits.nextSetBit(i+1)){
            int part=i>>>15;
            count[part]++;
            for(int j=0;j<12;j++)sum[12*part+j]+=weights[i*12+j];
        }
        double[] x=new double[12];
        for(int i=0;i<12;i++)x[i]=bias[i]+scale[i]*(sum[i]/Math.sqrt(Math.max(1,count[0]))+sum[12+i]/Math.sqrt(Math.max(1,count[1])));
        return x;
    }
    private int resolve(double[] x,int flags){
        double a=margin(x,0,1),b=margin(x,3,1),c=margin(x,6,1),t=margin(x,9,1);
        double u=margin(x,0,2),v=margin(x,3,2),w=margin(x,6,2),s=margin(x,9,2);
        boolean z=bit(flags,0),known=bit(flags,1),sale=bit(flags,2),protect=bit(flags,3),act=bit(flags,4),live=bit(flags,5),notice=bit(flags,6),link=bit(flags,7);
        boolean add,down,tag;
        if(arabic){
            add=(a>.5&&b>.4&&!link&&t>.75)||(a>.25&&b>.25&&t>1);
            down=u>.1&&v>0&&!link&&s>1.75;
            tag=u>.5&&v>.5&&s>1.75;
        }else{
            add=(a>1&&b>1&&protect&&act)||(a>1.2&&b>1.2&&act&&t>.5&&c>0&&!sale)||(link&&a>.2&&b>.2&&c>2&&t>1.2&&!sale);
            down=(u>.4&&v>1.6&&w>4)||(u>.8&&v>.5&&w>0&&!sale);
            tag=u>.8&&v>1.8&&s>1.5&&w>0;
        }
        if(z&&known&&!protect&&down)return REVIEW;
        if(z||(known&&live&&add)){
            if(!arabic&&known&&!protect){
                double logit=gate[0];
                for(int i=1;i<=10;i++)if(bit(flags,i))logit+=gate[i];
                double[] evidence={a,b,c,t,u,v,w,s,a*b,u*v};
                for(int i=0;i<10;i++)logit+=gate[i+11]*evidence[i];
                if(logit<Math.log(1.0/9))return REVIEW;
            }
            return ALERT;
        }
        return known&&!protect&&!notice&&tag?PROMOTION:QUIET;
    }
}
