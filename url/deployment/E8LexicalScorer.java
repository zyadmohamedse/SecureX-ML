package com.securex.core.ml.e8;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Standalone JVM scorer for the E8L1 lexical export. */
final class E8LexicalScorer {
    private static final Pattern AUTHORITY = Pattern.compile("^(https?)://([^/?#]*)", Pattern.CASE_INSENSITIVE);
    private static final Pattern ASCII_HOST = Pattern.compile("[A-Za-z0-9_.-]+");
    private static final Pattern WHITESPACE = Pattern.compile("[\\p{IsWhite_Space}\\x1c-\\x1f]{2,}");

    private final float[] idf;
    private final float[] coefficients;
    private final double intercept;

    E8LexicalScorer(InputStream input) throws IOException {
        ByteBuffer buffer = ByteBuffer.wrap(readModel(input)).order(ByteOrder.LITTLE_ENDIAN);
        int bins = 1 << 20;
        if (buffer.remaining() != 24 + 8 * bins || buffer.getInt() != 0x314c3845
                || buffer.getInt() != bins || buffer.getInt() != 3 || buffer.getInt() != 6) {
            throw new IOException("Unexpected E8L1 model format");
        }
        intercept = buffer.getDouble();
        idf = new float[bins];
        coefficients = new float[bins];
        buffer.asFloatBuffer().get(idf).get(coefficients);
    }

    private static byte[] readModel(InputStream input) throws IOException {
        byte[] bytes = new byte[24 + 8 * (1 << 20)];
        new java.io.DataInputStream(input).readFully(bytes);
        if (input.read() != -1) throw new IOException("Unexpected lexical trailing data");
        return bytes;
    }

    double score(String url) {
        if (url.isEmpty()) throw new IllegalArgumentException("Empty URL");
        int[] points = WHITESPACE.matcher(modelView(url)).replaceAll(" ").codePoints().toArray();
        Map<Integer, Integer> counts = new TreeMap<>();
        for (int length = 3; length <= 6; length++) {
            for (int start = 0; start <= points.length - length; start++) {
                byte[] bytes = new String(points, start, length).getBytes(StandardCharsets.UTF_8);
                int bin = (int) (Math.abs((long) murmur3(bytes)) % idf.length);
                counts.merge(bin, 1, Integer::sum);
            }
        }
        double decision = intercept;
        float squareSum = 0;
        Map<Integer, Float> values = new TreeMap<>();
        for (Map.Entry<Integer, Integer> entry : counts.entrySet()) {
            int bin = entry.getKey();
            float value = ((float) Math.log(entry.getValue()) + 1) * idf[bin];
            squareSum += value * value;
            values.put(bin, value);
        }
        if (squareSum > 0) {
            double norm = Math.sqrt(squareSum);
            for (Map.Entry<Integer, Float> entry : values.entrySet()) {
                float normalized = (float) (entry.getValue() / norm);
                decision += normalized * coefficients[entry.getKey()];
            }
        }
        return 1 / (1 + Math.exp(-decision));
    }

    static String modelView(String url) {
        Matcher matcher = AUTHORITY.matcher(url);
        if (!matcher.find()) return url;
        String authority = matcher.group(2);
        int hostStart = authority.lastIndexOf('@') + 1;
        String hostPort = authority.substring(hostStart);
        int colon = hostPort.lastIndexOf(':');
        int hostEnd = colon >= 0 && !hostPort.startsWith("[") ? colon : hostPort.length();
        String host = hostPort.substring(0, hostEnd);
        if (ASCII_HOST.matcher(host).matches()) host = host.toLowerCase(Locale.ROOT);
        return matcher.group(1).toLowerCase(Locale.ROOT) + "://" + authority.substring(0, hostStart)
                + host + hostPort.substring(hostEnd) + url.substring(matcher.end());
    }

    static int murmur3(byte[] bytes) {
        int hash = 0;
        int end = bytes.length & ~3;
        for (int i = 0; i < end; i += 4) {
            int block = (bytes[i] & 255) | ((bytes[i + 1] & 255) << 8)
                    | ((bytes[i + 2] & 255) << 16) | ((bytes[i + 3] & 255) << 24);
            hash ^= mix(block);
            hash = Integer.rotateLeft(hash, 13) * 5 + 0xe6546b64;
        }
        int tail = 0;
        for (int i = end; i < bytes.length; i++) tail |= (bytes[i] & 255) << (8 * (i - end));
        hash ^= mix(tail);
        hash ^= bytes.length;
        hash ^= hash >>> 16;
        hash *= 0x85ebca6b;
        hash ^= hash >>> 13;
        hash *= 0xc2b2ae35;
        return hash ^ (hash >>> 16);
    }

    private static int mix(int value) {
        return Integer.rotateLeft(value * 0xcc9e2d51, 15) * 0x1b873593;
    }
}
