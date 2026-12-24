package qupath.ext.template.inference;

import java.nio.FloatBuffer;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtSession;
import qupath.ext.template.utils.TensorUtils;

import java.awt.Color;
import java.awt.image.BufferedImage;
import java.util.HashMap;
import java.util.Map;

public class DualUnetInferenceRunner {

    /**
     * Executes the DualUNet segmentation network to refine the final HCC mask.
     *
     * <p>
     * The model accepts two concatenated inputs:
     * </p>
     * <ul>
     * <li><b>inputs_1</b>: RGB + edge + intensity (7 channels),</li>
     * <li><b>inputs_2</b>: RGB + auxiliary mask (4 channels).</li>
     * </ul>
     * <p>
     * The raw output tensor is thresholded to a binary mask and returned as a
     * grayscale {@link BufferedImage} of the same dimensions as the input.
     * </p>
     *
     * @param rgb       the padded RGB image
     * @param edge      the edge map (single channel)
     * @param intensity the grayscale intensity map
     * @param auxMask   the coarse auxiliary mask produced by
     *                  {@link #runAuxiliaryInference}
     * @return the refined binary mask, or {@code null} if the model is not loaded
     *         or inference fails
     */
    public static BufferedImage runDualUnetInference(BufferedImage rgb, BufferedImage edge, BufferedImage intensity,
            BufferedImage auxMask) {
        if (OnnxModelManager.dualUnetSession == null || rgb == null)
            return null;

        int w = rgb.getWidth();
        int h = rgb.getHeight();

        try {
            // Build the channel tensors for each modality using the shared extraction
            // helper.
            float[] rgbT = TensorUtils.extractChannels(rgb, 3, false);
            float[] edgeT = TensorUtils.extractChannels(edge, 1, true);
            float[] intensityT = TensorUtils.extractChannels(intensity, 3, false);
            float[] maskT = TensorUtils.extractChannels(auxMask, 1, true);

            // Concatenate into the two model inputs (equivalent to torch.cat along the
            // channel axis).
            // Input 1: RGB (3) + Edge (1) + Intensity (3) = 7 channels.
            float[] input1Data = new float[7 * w * h];
            System.arraycopy(rgbT, 0, input1Data, 0, rgbT.length);
            System.arraycopy(edgeT, 0, input1Data, rgbT.length, edgeT.length);
            System.arraycopy(intensityT, 0, input1Data, rgbT.length + edgeT.length, intensityT.length);

            // Input 2: RGB (3) + Mask (1) = 4 channels.
            float[] input2Data = new float[4 * w * h];
            System.arraycopy(rgbT, 0, input2Data, 0, rgbT.length);
            System.arraycopy(maskT, 0, input2Data, rgbT.length, maskT.length);

            long[] shape1 = { 1, 7, h, w };
            OnnxTensor tensor1 = OnnxTensor.createTensor(OnnxModelManager.env, FloatBuffer.wrap(input1Data), shape1);

            long[] shape2 = { 1, 4, h, w };
            OnnxTensor tensor2 = OnnxTensor.createTensor(OnnxModelManager.env, FloatBuffer.wrap(input2Data), shape2);

            // Bind tensors to the input names agreed upon during Python export.
            var inputMap = new java.util.HashMap<String, OnnxTensor>();
            inputMap.put("inputs_1", tensor1);
            inputMap.put("inputs_2", tensor2);

            var results = OnnxModelManager.dualUnetSession.run(inputMap);

            // Threshold the raw logits into a binary {0, 255} grayscale mask.
            float[][][][] outMask = (float[][][][]) results.get(0).getValue();

            BufferedImage finalMask = new BufferedImage(w, h, BufferedImage.TYPE_BYTE_GRAY);
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    float val = outMask[0][0][y][x];
                    int pixelVal = Math.round(val);
                    if (pixelVal < 0)
                        pixelVal = 0;
                    if (pixelVal > 1)
                        pixelVal = 1;
                    pixelVal = pixelVal * 255;

                    Color grayColor = new Color(pixelVal, pixelVal, pixelVal);
                    finalMask.setRGB(x, y, grayColor.getRGB());
                }
            }

            tensor1.close();
            tensor2.close();
            results.close();

            return finalMask;

        } catch (Exception e) {
            e.printStackTrace();
            return null;
        }
    }


}
