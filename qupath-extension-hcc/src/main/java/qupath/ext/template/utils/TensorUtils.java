package qupath.ext.template.utils;

import java.awt.Color;
import java.awt.image.BufferedImage;

public class TensorUtils {

     /**
     * Flattens a {@link BufferedImage} into a CHW-ordered float array suitable
     * for ONNX ingestion.
     *
     * <p>
     * Two normalisation modes are supported:
     * </p>
     * <ul>
     * <li><b>mask/edge</b> ({@code isMask = true}): values are only scaled to
     * {@code [0, 1]} by dividing by 255,</li>
     * <li><b>image</b> ({@code isMask = false}): values are additionally
     * standardised with ImageNet mean/std statistics.</li>
     * </ul>
     *
     * @param image       the image to convert
     * @param numChannels 1 for single-channel input (mask/edge), 3 for RGB
     * @param isMask      {@code true} for the mask/edge normalisation,
     *                    {@code false} for image normalisation
     * @return a flat float array laid out in channel-first (CHW) order
     */
    public static float[] extractChannels(BufferedImage image, int numChannels, boolean isMask) {
        int w = image.getWidth();
        int h = image.getHeight();
        float[] tensor = new float[numChannels * w * h];

        float[] mean = { 0.485f, 0.456f, 0.406f };
        float[] std = { 0.229f, 0.224f, 0.225f };

        // Pre-compute the starting offset of each channel plane in the flat array.
        int[] indices = new int[numChannels];
        for (int i = 0; i < numChannels; i++) {
            indices[i] = i * w * h;
        }

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                Color c = new Color(image.getRGB(x, y));
                float[] rgbVals = { c.getRed(), c.getGreen(), c.getBlue() };

                for (int i = 0; i < numChannels; i++) {
                    float val;
                    if (isMask) {
                        // Masks and edges are scaled to [0, 1] only.
                        val = rgbVals[i] / 255.0f;
                    } else {
                        // Natural images are standardised with ImageNet statistics.
                        val = (((rgbVals[i] / 255.0f) - mean[i]) / std[i]);
                    }
                    tensor[indices[i]++] = val;
                }
            }
        }
        return tensor;
    }

}
