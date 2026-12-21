package com.securex.core.ml.sms;
import java.io.*;
import java.util.BitSet;

/** Compact local shadow inference. Class 1 is a proposed warning only. */
public final class Bridge121 {
    private final byte[] weights=new byte[65536*12];
    private final double[] scale=new double[12],bias=new double[12];
    public final boolean arabic;
    public Bridge121(InputStream input, boolean ar) throws IOException {
        DataInputStream in=new DataInputStream(input);
        arabic=ar;
        if(in.readInt()!=121 || in.readInt()!=(ar?1:0) || in.readInt()!=12)throw new IOException("model type");
        for(int i=0;i<12;i++){
            scale[i]=in.readDouble();
            if(!(scale[i]>0 && scale[i]<=1))throw new IOException("invalid scale");
        }
        for(int i=0;i<12;i++){
            bias[i]=in.readDouble();
            if(!(Math.abs(bias[i])<100))throw new IOException("invalid bias");
        }
        in.readFully(weights);
        if(in.read()!=-1)throw new IOException("trailing weights");
    }
    public int assess(String masked,int unused){
        if(masked==null||masked.length()>4096)return 3;
        return evaluate(SmsReviewer.encode(masked),unused);
    }
    int evaluate(BitSet bits,int unused){
        if(bits.isEmpty()||bits.length()>65536)return 3;
        return route(scores(bits));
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
    // For the full shadow path only. Never manufacture flags from an unavailable upstream.
    public int reviewMasked(SmsReviewer prior,String masked,int flags){
        if(masked==null||masked.length()>4096||masked.trim().isEmpty()||(flags&2)==0)return 3;
        BitSet bits=SmsReviewer.encode(masked);
        return bits.isEmpty()?3:review(prior,bits,flags);
    }
    int review(SmsReviewer prior,BitSet bits,int flags){
        if(prior.isArabic()!=arabic)throw new IllegalArgumentException("language mismatch");
        int state=prior.evaluate(bits,flags);
        boolean alert=state==SmsReviewer.ALERT, tag=state==SmsReviewer.PROMOTION;
        boolean known=(flags&2)!=0,sale=(flags&4)!=0,protect=(flags&8)!=0;
        boolean act=(flags&16)!=0,live=(flags&32)!=0,notice=(flags&64)!=0,danger=(flags&1024)!=0;
        double[] x=scores(bits);
        if(known && !arabic){
            if(live&&act&&!sale&&!tag&&protect&&!notice&&margin(x,0,1)>0&&Math.min(margin(x,6,1),margin(x,9,1))>.75)alert=true;
            if(!act&&!protect&&margin(x,0,0)>0&&Math.min(margin(x,6,0),margin(x,9,0))>.75)alert=false;
        }
        if(known&&arabic&&!alert&&!danger&&margin(x,0,2)>.75&&Math.min(margin(x,6,2),margin(x,9,2))>1)tag=true;
        return alert?(known&&margin(x,6,1)>.5?1:3):(tag?2:0);
    }
    private static double margin(double[] x,int b,int c){
        return x[b+c]-Math.max(x[b+(c+1)%3],x[b+(c+2)%3]);
    }
    private int route(double[] x){
        double risk=margin(x,6,1), ad=Math.min(margin(x,6,2),margin(x,9,2));
        if(risk>.5)return 1;
        if(ad>.75)return 2;
        return risk>0?3:0;
    }
}
