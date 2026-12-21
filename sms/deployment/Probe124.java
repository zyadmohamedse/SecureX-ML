import java.io.*;
import java.nio.charset.StandardCharsets;
import com.securex.core.ml.sms.Local124;

public final class Probe124 {
    static Local124 model(String root,String lang)throws Exception{
        try(InputStream a=new BufferedInputStream(new FileInputStream(new File(root,lang+".119")));
            InputStream b=new BufferedInputStream(new FileInputStream(new File(root,lang+".121")))){
            return new Local124(a,b,lang.equals("msa"));
        }
    }
    public static void main(String[] args)throws Exception{
        Local124 en=model(args[0],"en"),ar=model(args[0],"msa");
        DataInputStream input=new DataInputStream(new BufferedInputStream(System.in));
        DataOutputStream output=new DataOutputStream(new BufferedOutputStream(System.out));
        int count=input.readInt();
        for(int i=0;i<count;i++){
            int n=input.readInt();
            if(n<=0||n>24000)throw new IOException();
            byte[] bytes=new byte[n];input.readFully(bytes);
            String s=new String(bytes,StandardCharsets.UTF_8);
            output.writeByte((Local124.arabic(s)?ar:en).run(s));
        }
        output.flush();
    }
}
