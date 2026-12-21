package com.securex.core.ml.e8;

import java.io.BufferedReader;
import java.io.IOException;
import java.net.IDN;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Pattern;

/** Offline feature extraction for HTTP(S) URLs with DNS hostnames. */
final class E8UrlFeatures {
    private static final Pattern URL = Pattern.compile("^(https?)://([^/?#]+)([^?#]*)(?:\\?([^#]*))?(?:#.*)?$",
            Pattern.CASE_INSENSITIVE | Pattern.DOTALL);
    private static final Pattern SPACE = Pattern.compile("^[\\p{IsWhite_Space}\\x1c-\\x1f]+|[\\p{IsWhite_Space}\\x1c-\\x1f]+$");
    private static final Pattern IPV4 = Pattern.compile("(?:0|[1-9][0-9]{0,2})(?:\\.(?:0|[1-9][0-9]{0,2})){3}");
    private static final String SYMBOLS = ".-_/?=&%";
    private static final String[] WORDS = {"login", "signin", "verify", "verification", "account", "secure",
            "security", "update", "password", "bank", "payment", "confirm"};
    private final Node root = new Node();

    E8UrlFeatures(BufferedReader suffixes) throws IOException {
        String rule;
        while ((rule = suffixes.readLine()) != null) {
            rule = rule.trim();
            if (rule.isEmpty() || rule.startsWith("//")) continue;
            String[] labels = rule.split("\\.");
            Node node = root;
            for (int i = labels.length - 1; i >= 0; i--) {
                node = node.children.computeIfAbsent(labels[i], key -> new Node());
            }
            node.end = true;
        }
    }

    float[] extract(String raw) {
        String url = SPACE.matcher(raw).replaceAll("");
        String parsed = url.replace("\t", "").replace("\r", "").replace("\n", "");
        var match = URL.matcher(parsed);
        if (!match.matches()) throw new IllegalArgumentException("Expected an HTTP(S) URL with an authority");
        String authority = match.group(2);
        String host = authority.substring(authority.lastIndexOf('@') + 1);
        if (host.indexOf('[') >= 0 || host.indexOf(']') >= 0) {
            throw new IllegalArgumentException("IP literals in brackets require additional parity testing");
        }
        int colon = host.indexOf(':');
        if (colon >= 0) host = host.substring(0, colon);
        if (host.isEmpty()) throw new IllegalArgumentException("Empty URL host");
        host = host.toLowerCase(Locale.ROOT);
        String query = match.group(4);
        float[] values = new float[19];
        values[0] = length(url);
        values[1] = length(host);
        values[2] = length(match.group(3));
        values[3] = query == null ? 0 : length(query);
        for (int i = 0; i < url.length(); i++) {
            char c = url.charAt(i);
            int symbol = SYMBOLS.indexOf(c);
            if (symbol >= 0) values[4 + symbol]++;
            if (c >= '0' && c <= '9') values[12]++;
            if (c == '@') values[13] = 1;
        }
        boolean ip = IPV4.matcher(host).matches()
                && java.util.Arrays.stream(host.split("\\.")).mapToInt(Integer::parseInt).allMatch(n -> n <= 255);
        values[14] = ip ? 1 : 0;
        values[15] = host.contains("xn--") ? 1 : 0;
        values[16] = match.group(1).equalsIgnoreCase("https") ? 1 : 0;
        values[17] = ip ? 0 : subdomains(host);
        String lower = url.toLowerCase(Locale.ROOT);
        for (String word : WORDS) {
            if (lower.contains(word)) values[18]++;
        }
        return values;
    }

    private int subdomains(String host) {
        String normalized = host.replace('\u3002', '.').replace('\uff0e', '.').replace('\uff61', '.');
        if (normalized.endsWith(".")) normalized = normalized.substring(0, normalized.length() - 1);
        String[] labels = normalized.split("\\.", -1);
        int suffixStart = labels.length;
        Node node = root;
        for (int i = labels.length - 1; i >= 0; i--) {
            String label = labels[i].startsWith("xn--") ? IDN.toUnicode(labels[i]) : labels[i];
            Node next = node.children.get(label);
            if (next == null) {
                if (node.children.containsKey("*")) {
                    suffixStart = node.children.containsKey("!" + label) ? i + 1 : i;
                }
                break;
            }
            node = next;
            if (node.end) suffixStart = i;
        }
        return Math.max(0, suffixStart - 1);
    }

    private static int length(String text) {
        return text.codePointCount(0, text.length());
    }

    private static final class Node {
        final Map<String, Node> children = new HashMap<>();
        boolean end;
    }
}
