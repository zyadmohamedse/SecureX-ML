package com.securex.core.ml.sms;
import java.util.BitSet;
import java.util.regex.Pattern;
import java.util.Locale;
import java.text.Normalizer;
import java.io.*;

/** Retained 119 and 121 text weights with local evidence extracted at runtime.
 * No assumption that the historical upstream decisions can be reproduced. */
public final class Local124 {
    public static final int LOW=0, REVIEW=1, HIGH=2, UNKNOWN=3;
    private final SmsReviewer prior;
    private final Bridge121 bridge;
    public Local124(InputStream a,InputStream b,boolean arabic)throws IOException{
        prior=new SmsReviewer(a,arabic);
        bridge=new Bridge121(b,arabic);
    }
    private static Pattern term(String s){
        return Pattern.compile("(?<![\\p{L}\\p{N}])(?:"+s+")(?![\\p{L}\\p{N}])");
    }
    static final Pattern AR=Pattern.compile("[ء-ي]");
    private static final Pattern LINK=Pattern.compile("https?://\\S+|www\\.\\S+|\\[(?:url|link|رابط)]|<url>|\\b[\\p{L}\\p{N}_-]+\\.(?:com|org|net|info|co|vip|xyz|top|me|ly|io|sa|eg)\\b\\S*");
    private static final Pattern PHONE=Pattern.compile("\\[(?:phone|contact)]|\\+?\\p{Nd}(?:[ .-]?\\p{Nd}){7,}");
    private static final Pattern NUMBER=Pattern.compile("\\[[^\\]]{1,35}]|\\p{Nd}+");
    private static final Pattern MARKS=Pattern.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]");
    private static final Pattern SEPARATORS=Pattern.compile("[^\\p{L}\\p{N}]+");
    private static final Pattern SALE=term("sale|discount|coupon|voucher|promo|shop|offers?|unsubscribe|خصم|تخفيضات|عروض|عرض|تسوق|كوبون");
    private static final Pattern SECRET=term("password|pin|otp|passcode|verification code|card number|كلمه المرور|رمز التحقق|رمز التاكيد|الرقم السري|رقم البطاقه");
    private static final Pattern REQUEST=term("send|share|give|provide|reply with|enter|forward|ارسل|شارك|زودنا|ادخل|ارسال|ارسلوا");
    private static final Pattern ACTION=term("verify|confirm|update|approve|pay|transfer|click|call|reply|sign in|log in|login|تحديث|تاكيد|تسجيل الدخول|اضغط|اتصل|ادفع|حول|سداد|تفعيل");
    private static final Pattern THREAT=term("urgent|immediately|suspended|blocked|restricted|overdue|unpaid|final notice|locked|avoid|فورا|عاجل|موقوف|تعليق|حظر|غرامه|ايقاف|تجنب");
    private static final Pattern NEG=term("never|do not|don t|will not ask|beware|scam warning|will never|لا تشارك|لا ترسل|لا تفصح|لن نطلب|احذر|تحذير من|عدم مشاركه|عدم الافصاح");
    private static final Pattern RECEIPT=term("successfully|has been credited|was debited|your code is|completed|receipt|تم بنجاح|تم خصم|تم ايداع|رمز التحقق الخاص بك");
    private static final Pattern CONTACT=term("telmark|whatsapp|telegram|call|واتساب|اتصل");
    public static boolean arabic(String s){return AR.matcher(s).find();}
    private static double margin(double[] z,int offset,int cls){
        return z[offset+cls]-Math.max(z[offset+(cls+1)%3],z[offset+(cls+2)%3]);
    }
    // Keep alert eligibility on the original, conservative path.
    public int run(String message){ return classify(message,false); }
    public int manual(String message){ return classify(message,true); }

    private static final Pattern THEFT=term("steal your (?:money|password|funds|account|identity|credentials)|take over your account|سرقه (?:اموالك|حسابك|مالك|بياناتك)|لاسرق (?:اموالك|حسابك|مالك|بياناتك)");
    private static final Pattern EDUCATION=term("example|training|scammers?|fraudsters?|scam|can steal|could steal|may steal|trying to steal|تحذير|مثال|تدريب|توعيه|المحتالون|قد يسرق");
    private static final Pattern SIGN_IN=term("login|log in|sign in|سجل الدخول|سجل دخولك|تسجيل الدخول|تسجيل دخول|log on");
    private static final Pattern ROUTINE=term("has been credited|was debited|payment completed|transaction completed|payment receipt|appointment is scheduled|appointment reminder|meeting is scheduled|order has been delivered|تم خصم|تم ايداع|تم الدفع بنجاح|تم السداد بنجاح|تم تسليم طلبك|تم حجز موعدك|تذكير بموعدك");
    private static final Pattern SCHEDULE=term("opens|closes|starts|ends|meeting|appointment|تفتح|تغلق|يبدا|ينتهي|موعد|الاجتماع");
    private static final Pattern WHEN=term("today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|اليوم|غدا|الساعه");
    private static final Pattern FOLLOW_UP=term("visit|open|tap|send|share|provide|request|download|collect|claim|text|forward|respond|contact|code|password|pin|otp|ارسل|افتح|اضغط|شارك|حمل|تواصل|رمز|كلمه المرور");
    private int classify(String message,boolean manual){
        if(message==null||message.length()>6000||message.trim().isEmpty())return UNKNOWN;
        String s=MARKS.matcher(Normalizer.normalize(message,Normalizer.Form.NFKC).toLowerCase(Locale.ROOT)).replaceAll("").replace('ٱ','ا');
        s=LINK.matcher(s).replaceAll(" urlmark ");
        s=PHONE.matcher(s).replaceAll(" telmark ");
        s=NUMBER.matcher(s).replaceAll(" nummark ");
        s=SEPARATORS.matcher(s).replaceAll(" ").trim();
        BitSet bits=SmsReviewer.encode(s);
        if(bits.isEmpty())return UNKNOWN;
        s=s.replace('ة','ه').replace('أ','ا').replace('إ','ا').replace('آ','ا').replace('ى','ي');
        boolean link=s.contains("urlmark"),contact=CONTACT.matcher(s).find(),sale=SALE.matcher(s).find();
        boolean neg=NEG.matcher(s).find(),receipt=RECEIPT.matcher(s).find();
        boolean secret=SECRET.matcher(s).find()&&REQUEST.matcher(s).find();
        boolean threat=THREAT.matcher(s).find(),action=ACTION.matcher(s).find();
        boolean direct=secret||(threat&&action&&(link||contact));
        boolean protect=secret||threat,request=secret||action||contact||link;
        double[] x=bridge.scores(bits);
        double local=margin(x,0,1),mixed=margin(x,6,1),external=margin(x,9,1);
        boolean model=(local+mixed+margin(x,3,1))>0;
        int flags=2|(model?1:0)|(sale?4:0)|(protect?8:0)|(request?16:0)|(!neg&&!receipt?32:0)|
            (neg||receipt?64:0)|(link?128:0)|(contact?256:0)|(direct?512:0)|(secret?1024:0);
        int risk=bridge.review(prior,bits,flags);
        if(manual){
            // Manual review weighs the requested action separately from interruption cost.
            boolean caution=neg||EDUCATION.matcher(s).find();
            boolean theft=(action||secret||SIGN_IN.matcher(s).find())&&THEFT.matcher(s).find();
            boolean corroborated=risk==1&&local>0&&external>0;
            if(!caution&&!sale&&!receipt&&(theft||
                (corroborated&&(direct||(link&&action&&mixed>1)))))return HIGH;
            if(risk==1||risk==3||(!neg&&(direct||theft||(SIGN_IN.matcher(s).find()&&link))))return REVIEW;
            // Ordinary-looking text alone is not enough to reassure on unfamiliar templates.
            boolean routine=ROUTINE.matcher(s).find()||
                (SCHEDULE.matcher(s).find()&&WHEN.matcher(s).find());
            if(risk==0&&routine&&!request&&!SIGN_IN.matcher(s).find()&&!protect&&!sale&&!caution&&
                !FOLLOW_UP.matcher(s).find()&&margin(x,0,0)>0&&margin(x,6,0)>0)return LOW;
            return UNKNOWN;
        }
        boolean directedLink=link&&action&&mixed>1.25&&local>1&&external>1;
        if(!neg&&!receipt&&(direct||directedLink)&&risk==1&&local>.5&&external>.5&&!sale)return HIGH;
        if(risk==1||risk==3||(!neg&&direct))return REVIEW;
        // Require a positive completion cue before offering even a low-risk assessment.
        if(receipt&&!request&&!protect&&!sale&&!neg&&margin(x,0,0)>.5&&margin(x,6,0)>.5)return LOW;
        return UNKNOWN;
    }
}
