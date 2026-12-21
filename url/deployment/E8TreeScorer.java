package com.securex.core.ml.e8;

import java.io.BufferedReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Evaluates the numeric, binary LightGBM v4 model used by E8. */
final class E8TreeScorer {
    private final List<Tree> trees = new ArrayList<>();
    private final int featureCount;

    E8TreeScorer(BufferedReader model, String expectedFeatures) throws IOException {
        if (!"tree".equals(model.readLine())) throw new IOException("Expected a LightGBM tree model");
        var header = new HashMap<String, String>();
        Map<String, String> fields = header;
        String line;
        while ((line = model.readLine()) != null && !line.equals("end of trees")) {
            if (line.startsWith("Tree=")) {
                if (fields != header) trees.add(new Tree(fields));
                fields = new HashMap<>();
            } else {
                int separator = line.indexOf('=');
                if (separator > 0) fields.put(line.substring(0, separator), line.substring(separator + 1));
            }
        }
        if (line == null || fields == header || !"v4".equals(header.get("version"))
                || !"1".equals(header.get("num_tree_per_iteration"))
                || !"binary sigmoid:1".equals(header.get("objective"))
                || !expectedFeatures.equals(header.get("feature_names"))) {
            throw new IOException("Unsupported or incomplete E8 tree model");
        }
        trees.add(new Tree(fields));
        if (trees.size() != header.get("tree_sizes").split(" ").length) {
            throw new IOException("Tree count differs from the model header");
        }
        featureCount = expectedFeatures.split(" ").length;
    }

    double score(float[] features) {
        if (features.length != featureCount) throw new IllegalArgumentException("Wrong feature count");
        for (float value : features) {
            if (!Float.isFinite(value)) throw new IllegalArgumentException("Expected finite URL features");
        }
        double total = 0;
        for (Tree tree : trees) total += tree.leaf(features);
        return 1 / (1 + Math.exp(-total));
    }

    private static final class Tree {
        final int[] features;
        final int[] left;
        final int[] right;
        final double[] thresholds;
        final double[] leaves;

        Tree(Map<String, String> fields) throws IOException {
            if (!"0".equals(fields.get("num_cat"))) throw new IOException("Categorical splits are unsupported");
            for (int type : integers(fields, "decision_type")) {
                if (type != 2) throw new IOException("Unsupported E8 tree decision type");
            }
            features = integers(fields, "split_feature");
            left = integers(fields, "left_child");
            right = integers(fields, "right_child");
            thresholds = decimals(fields, "threshold");
            leaves = decimals(fields, "leaf_value");
        }

        double leaf(float[] values) {
            int node = 0;
            while (node >= 0) {
                node = values[features[node]] <= thresholds[node] ? left[node] : right[node];
            }
            return leaves[~node];
        }

        private static int[] integers(Map<String, String> fields, String key) {
            return java.util.Arrays.stream(fields.get(key).split(" ")).mapToInt(Integer::parseInt).toArray();
        }

        private static double[] decimals(Map<String, String> fields, String key) {
            return java.util.Arrays.stream(fields.get(key).split(" ")).mapToDouble(Double::parseDouble).toArray();
        }
    }
}
