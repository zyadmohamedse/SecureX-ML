package com.securex.core.ml.e8;

import java.io.DataInputStream;
import java.io.IOException;
import java.util.Locale;

/** Evaluates Cycle 19 exported by export19.py. No network or URL storage. */
final class E8Policy {
    private final Forest https;
    private final Forest http;

    private final Forest blend;
    private final double plainCut, secureCut, intercept;
    private final float[] weights = new float[1 << 18];
    private static final java.util.regex.Pattern TOKEN = java.util.regex.Pattern.compile("[a-z0-9]+");
    private static final java.util.regex.Pattern SPACE = java.util.regex.Pattern.compile("[\\p{IsWhite_Space}\\x1c-\\x1f]{2,}");

    E8Policy(DataInputStream input) throws IOException {
        if (input.readInt() != 0x53585032) throw new IOException("Unknown policy format");
        https = new Forest(input, 22, 80);
        http = new Forest(input, 44, 120);
        blend = new Forest(input, 61, 135);
        plainCut = input.readDouble();
        secureCut = input.readDouble();
        intercept = input.readDouble();
        if (!Double.isFinite(plainCut) || !Double.isFinite(secureCut) || !Double.isFinite(intercept))
            throw new IOException("Invalid Cycle 19 parameters");
        byte[] bytes = new byte[weights.length * 4];
        input.readFully(bytes);
        java.nio.ByteBuffer.wrap(bytes).asFloatBuffer().get(weights);
        for (float w : weights) if (!Float.isFinite(w)) throw new IOException("Invalid weight");
        if (input.read() != -1) throw new IOException("Unexpected policy data");
    }

    boolean warns(String url, float[] features, double tree, double lexical, double cnn) {
        if (features.length != 19) throw new IllegalArgumentException("Unexpected feature count");
        boolean plain = features[16] == 0;
        double[] x = new double[61];
        x[0] = tree;
        x[1] = lexical;
        x[2] = cnn;
        for (int i = 0; i < features.length; i++) x[i + 3] = features[i];
        String text = structure(url, x);
        x[60] = expert(text);
        for (double value : x) {
            if (!Double.isFinite(value)) throw new IllegalArgumentException("Invalid model input");
        }
        if (plain) return http.margin(x) + 0.4 * x[60] >= plainCut;
        return (https.margin(x) + blend.margin(x)) * 0.5 >= secureCut;
    }

    // Only query length enters the extra structural features.
    static String structure(String url, double[] x) {
        int start = url.indexOf("://") + 3;
        int end = url.length();
        int query = url.indexOf('?', start);
        int fragment = url.indexOf('#', start);
        if (query >= 0) end = query;
        if (fragment >= 0) end = Math.min(end, fragment);
        int slash = url.indexOf('/', start);
        int split = slash < 0 ? end : Math.min(slash, end);
        String authority = url.substring(start, split);
        String host = authority.substring(authority.lastIndexOf('@') + 1).toLowerCase(Locale.ROOT);
        int port = host.indexOf(':');
        if (port >= 0) host = host.substring(0, port);
        String path = url.substring(split, end);
        String lower = path.toLowerCase(Locale.ROOT);
        x[22] = host.startsWith("www.") ? 1 : 0;
        int label = 0;
        for (int i = 0; i < host.length(); i++) {
            char c = host.charAt(i);
            label = c == '.' ? 0 : label + 1;
            if (c == '-') x[24]++;
            if (c >= '0' && c <= '9') x[25]++;
            x[26] = Math.max(x[26], label);
        }
        x[23] = label;
        int segment = 0;
        int digits = 0;
        for (int i = 0; i < path.length();) {
            int c = path.codePointAt(i);
            i += Character.charCount(c);
            if (c == '/') segment = 0;
            else {
                if (++segment == 1) x[27]++;
                x[28] = Math.max(x[28], segment);
                x[29] = segment;
            }
            if (c >= 'A' && c <= 'Z') x[30]++;
            if (c >= '0' && c <= '9') {
                x[31]++;
                x[43] = Math.max(x[43], ++digits);
            } else digits = 0;
            if (c == '-') x[32]++;
            if (c == '_') x[33]++;
            if (c == '.') x[34]++;
            if (c == '%') x[35]++;
        }
        x[36] = path.endsWith("/") ? 1 : 0;
        x[37] = lower.contains(".php") ? 1 : 0;
        x[38] = lower.contains(".htm") ? 1 : 0;
        x[39] = lower.contains("index.") ? 1 : 0;
        x[40] = lower.contains("login") || lower.contains("signin") ? 1 : 0;
        x[41] = lower.contains("wp-") ? 1 : 0;
        x[42] = path.contains("//") ? 1 : 0;
        StringBuilder text = new StringBuilder("^").append(host).append("$ /").append(lower).append("$ ");
        java.util.regex.Matcher tokens = TOKEN.matcher(lower);
        java.util.Set<String> unique = new java.util.HashSet<>();
        int count = 0;
        while (tokens.find()) {
            if (count++ > 0) text.append(' ');
            text.append("p:").append(tokens.group());
            unique.add(tokens.group());
        }
        if (x.length >= 61) {
            stats(host, x, 44);
            stats(lower, x, 48);
            x[52] = count;
            x[53] = unique.size();
            String[] parts = host.split("\\.", -1);
            x[54] = parts.length > 1 ? parts[parts.length - 2].length() : 0;
            x[55] = parts.length;
            x[56] = (double) lower.codePointCount(0, lower.length()) / Math.max(1, host.length());
            x[57] = query < 0 || (fragment >= 0 && fragment < query) ? 0 :
                    url.codePointCount(query + 1, fragment < 0 ? url.length() : fragment);
            for (int i = 0; i < lower.length(); i++) {
                if (lower.charAt(i) == '=') x[58]++;
                if (lower.charAt(i) == '+') x[59]++;
            }
        }
        return text.toString();
    }

    private static void stats(String s, double[] x, int index) {
        java.util.Map<Integer,Integer> freq = new java.util.LinkedHashMap<>();
        int run = 0;
        for (int i = 0; i < s.length();) {
            int c = s.codePointAt(i);
            i += Character.charCount(c);
            freq.merge(c, 1, Integer::sum);
            if ("aeiou".indexOf(c) >= 0) x[index + 1]++;
            run = c >= 'a' && c <= 'z' ? run + 1 : 0;
            x[index + 2] = Math.max(x[index + 2], run);
        }
        x[index] = freq.size();
        double size = s.codePointCount(0, s.length());
        for (int n : freq.values()) {
            double p = n / size;
            x[index + 3] -= p * Math.log(p) / Math.log(2);
        }
    }

    // Binary character n-grams, sorted once for deduplication and L2 normalization.
    private double expert(String text) {
        int[] cp = SPACE.matcher(text).replaceAll(" ").codePoints().toArray();
        int[] bins = new int[cp.length * 3];
        int n = 0;
        for (int len = 3; len <= 5; len++) {
            for (int i = 0; i + len <= cp.length; i++) {
                byte[] b = new String(cp, i, len).getBytes(java.nio.charset.StandardCharsets.UTF_8);
                bins[n++] = Math.abs(E8LexicalScorer.murmur3(b)) & (weights.length - 1);
            }
        }
        java.util.Arrays.sort(bins, 0, n);
        int distinct = 0;
        for (int i = 0; i < n; i++) {
            if (i == 0 || bins[i] != bins[i - 1]) bins[distinct++] = bins[i];
        }
        float scale = (float) (1.0 / Math.sqrt(Math.max(1, distinct)));
        float sum = 0;
        for (int i = 0; i < distinct; i++) sum += weights[bins[i]] * scale;
        return sum + intercept;
    }

    private static final class Forest {
        final double bias;
        final int[] roots;
        final byte[] feature;
        final int[] left;
        final int[] right;
        final double[] value;

        Forest(DataInputStream in, int width, int count) throws IOException {
            bias = in.readDouble();
            if (!Double.isFinite(bias) || in.readInt() != count) throw new IOException("Invalid forest");
            roots = new int[count];
            int capacity = count * 33;
            feature = new byte[capacity];
            left = new int[capacity];
            right = new int[capacity];
            value = new double[capacity];
            int offset = 0;
            for (int t = 0; t < count; t++) {
                int n = in.readInt();
                if (n < 1 || n > 33) throw new IOException("Invalid node count");
                roots[t] = offset;
                for (int j = 0; j < n; j++) {
                    int i = offset + j;
                    feature[i] = in.readByte();
                    int l = in.readShort();
                    int r = in.readShort();
                    value[i] = in.readDouble();
                    if (!Double.isFinite(value[i]) || feature[i] < -1 || feature[i] >= width ||
                            (feature[i] >= 0 && (l <= j || r <= j || l >= n || r >= n))) {
                        throw new IOException("Invalid policy node");
                    }
                    left[i] = offset + l;
                    right[i] = offset + r;
                }
                offset += n;
            }
        }

        double margin(double[] x) {
            double score = bias;
            for (int root : roots) {
                int i = root;
                while (feature[i] >= 0) i = x[feature[i]] <= value[i] ? left[i] : right[i];
                score += value[i];
            }
            return score;
        }
    }
}
