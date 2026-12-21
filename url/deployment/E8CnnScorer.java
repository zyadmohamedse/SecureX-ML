package com.securex.core.ml.e8;

import java.io.DataInputStream;
import java.io.IOException;
import java.util.HashMap;
import java.util.Map;

/** CPU reference implementation of the frozen E8 character CNN. */
final class E8CnnScorer {
    private final Map<Integer, Integer> alphabet = new HashMap<>();
    private final float[][] embedding;
    private final float[][][] branches = new float[3][][];
    private final float[][] branchBiases = new float[3][];
    private final float[][] conv;
    private final float[] convBias;
    private final float[][] hidden;
    private final float[] hiddenBias;
    private final float[] output;
    private final float outputBias;

    E8CnnScorer(DataInputStream input) throws IOException {
        if (input.readInt() != 0x45384331) throw new IOException("Expected E8C1");
        int count = input.readInt();
        if (count <= 0 || count > 65533) throw new IOException("Invalid CNN alphabet size");
        for (int i = 0; i < count; i++) alphabet.put(input.readInt(), i + 3);
        embedding = matrix(input, count + 3, 16);
        for (int branch = 0; branch < 3; branch++) {
            branches[branch] = matrix(input, 16, 16 * (3 + 2 * branch));
            branchBiases[branch] = vector(input, 16);
        }
        conv = matrix(input, 64, 48 * 3);
        convBias = vector(input, 64);
        hidden = matrix(input, 32, 128);
        hiddenBias = vector(input, 32);
        output = vector(input, 32);
        outputBias = input.readFloat();
        if (input.read() != -1) throw new IOException("Unexpected CNN trailing bytes");
    }

    double score(String url) {
        int[] chars = E8LexicalScorer.modelView(url).codePoints().toArray();
        int length = Math.min(chars.length, 256);
        if (length == 0) throw new IllegalArgumentException("Empty URL");
        int[] tokens = new int[length];
        for (int i = 0; i < length; i++) {
            if (chars.length > 256 && i == 191) {
                tokens[i] = 2;
            } else {
                int source = chars.length > 256 && i > 191 ? chars.length - (256 - i) : i;
                tokens[i] = alphabet.getOrDefault(chars[source], 1);
            }
        }
        float[][] sequence = new float[16][length];
        for (int t = 0; t < length; t++) {
            for (int channel = 0; channel < 16; channel++) sequence[channel][t] = embedding[tokens[t]][channel];
        }
        int steps = (length + 1) / 2;
        float[][] joined = new float[48][steps];
        for (int branch = 0; branch < 3; branch++) {
            convolve(sequence, branches[branch], branchBiases[branch], 3 + 2 * branch, joined, branch * 16);
        }
        int pooledSteps = (steps + 1) / 2;
        float[][] values = new float[64][pooledSteps];
        convolve(joined, conv, convBias, 3, values, 0);
        float[] pooled = new float[128];
        for (int c = 0; c < 64; c++) {
            float sum = 0;
            for (float value : values[c]) {
                pooled[c] = Math.max(pooled[c], value);
                sum += value;
            }
            pooled[c + 64] = sum / pooledSteps;
        }
        float logit = outputBias;
        for (int i = 0; i < hidden.length; i++) {
            logit += output[i] * Math.max(0, hiddenBias[i] + dot(hidden[i], pooled));
        }
        return 1 / (1 + Math.exp(-logit));
    }

    private static void convolve(float[][] input, float[][] weights, float[] bias, int kernel,
                                 float[][] result, int offset) {
        int width = input[0].length;
        for (int c = 0; c < weights.length; c++) {
            float[] target = result[offset + c];
            for (int t = 0; t < target.length; t++) {
                int start = 2 * t - kernel / 2;
                int first = Math.max(0, -start);
                int last = Math.min(kernel, width - start);
                float sum = bias[c];
                for (int channel = 0; channel < input.length; channel++) {
                    for (int k = first; k < last; k++) {
                        sum += input[channel][start + k] * weights[c][channel * kernel + k];
                    }
                }
                target[t] = Math.max(0, sum);
            }
        }
    }

    private static float dot(float[] left, float[] right) {
        float sum = 0;
        for (int i = 0; i < left.length; i++) sum += left[i] * right[i];
        return sum;
    }

    private static float[] vector(DataInputStream input, int size) throws IOException {
        float[] values = new float[size];
        for (int i = 0; i < size; i++) values[i] = input.readFloat();
        return values;
    }

    private static float[][] matrix(DataInputStream input, int rows, int columns) throws IOException {
        float[][] values = new float[rows][];
        for (int i = 0; i < rows; i++) values[i] = vector(input, columns);
        return values;
    }
}
