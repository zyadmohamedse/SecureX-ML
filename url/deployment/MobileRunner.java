package com.securex.core.ml.e8;
import java.io.*;
import java.nio.file.*;
import java.util.Base64;
import java.nio.charset.StandardCharsets;

final class MobileRunner {
    public static void main(String[] args) throws Exception {
        Path assets = Path.of(args[0]);
        try (var input = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.US_ASCII));
             var tf = Files.newBufferedReader(assets.resolve("tree.txt"));
             var lf = Files.newInputStream(assets.resolve("lexical.bin"));
             var cf = new DataInputStream(new BufferedInputStream(Files.newInputStream(assets.resolve("cnn.bin"))));
             var pf = new DataInputStream(new BufferedInputStream(Files.newInputStream(assets.resolve("policy.bin"))));
             var sf = Files.newBufferedReader(assets.resolve("suffixes.dat"))) {
            E8UrlFeatures f = new E8UrlFeatures(sf);
            E8TreeScorer t = new E8TreeScorer(tf,args[1]);
            E8LexicalScorer l = new E8LexicalScorer(lf);
            E8CnnScorer c = new E8CnnScorer(cf);
            E8Policy model = new E8Policy(pf);
            String line;
            while ((line=input.readLine())!=null) {
                String url = new String(Base64.getDecoder().decode(line),StandardCharsets.UTF_8);
                float[] x=f.extract(url);
                double[] extra=new double[44];
                E8Policy.structure(url,extra);
                boolean warn=model.warns(url,x,t.score(x),l.score(url),c.score(url));
                StringBuilder row=new StringBuilder(warn?"1":"0");
                for(int i=22;i<44;i++)row.append(' ').append((int)extra[i]);
                System.out.println(row);
            }
        }
    }
}
