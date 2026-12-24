package qupath.ext.template.utils;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.IOException;
import org.opencv.core.Mat;
import org.opencv.imgproc.Imgproc;
import qupath.ext.template.classes.RoiContext;
import qupath.lib.regions.RegionRequest;
import qupath.opencv.tools.OpenCVTools;


public class ImageProcessingUtils {

    /**
     * Reads the region defined by {@code roicontext}, resizes it to fit within
     * the target dimensions while preserving aspect ratio, and pads the result
     * to exactly {@code targetWidth x targetHeight}.
     *
     * <p>
     * A coarse downsample is applied first purely to keep the pixel region
     * within a safe RAM budget (capped at ~16384 px on the longest side). The
     * final scaling and padding replicate the reference Python logic
     * {@code scale = min(target_w / w, target_h / h)} with nearest-neighbour
     * interpolation.
     * </p>
     *
     * @param roicontext   the ROI and server describing the pixels to read
     * @param targetWidth  desired output width (e.g. 1024)
     * @param targetHeight desired output height (e.g. 1024)
     * @param padValue     grayscale value (0-255) used to fill padding, 0 = black /
     *                     255 = white
     * @return the resized and padded image, or {@code null} if the input is invalid
     *         or unreadable
     */
    public static BufferedImage resizeAndPad(RoiContext roicontext, int targetWidth, int targetHeight, int padValue) {
        if (roicontext == null)
            return null;

        // Compute a downsample factor solely to avoid out-of-memory errors on huge
        // ROIs.
        double roiWidth = roicontext.roi().getBoundsWidth();
        double roiHeight = roicontext.roi().getBoundsHeight();

        if (roiWidth <= 0 || roiHeight <= 0)
            return null;

        // Cap the longest side at ~16384 px before requesting pixels from the server.
        double ramDownsample = Math.max(roiWidth / 16384.0, roiHeight / 16384.0);
        if (ramDownsample < 1.0) {
            ramDownsample = 1.0;
        }

        var request = RegionRequest.createInstance(roicontext.server().getPath(), ramDownsample, roicontext.roi());

        BufferedImage image = null;
        try {
            image = roicontext.server().readRegion(request);
        } catch (IOException e) {
            e.printStackTrace();
            return null;
        }

        if (image == null)
            return null;

        // Scale to fit inside the target box while keeping the aspect ratio (matches
        // the Python reference).
        int w = image.getWidth();
        int h = image.getHeight();
        double scale = Math.min((double) targetWidth / w, (double) targetHeight / h);
        int newW = (int) (w * scale);
        int newH = (int) (h * scale);

        // Prepare the output canvas and flood it with the requested pad colour.
        BufferedImage paddedImage = new BufferedImage(targetWidth, targetHeight, BufferedImage.TYPE_INT_RGB);
        Graphics2D g2d = paddedImage.createGraphics();

        Color padColor = new Color(padValue, padValue, padValue);
        g2d.setColor(padColor);
        g2d.fillRect(0, 0, targetWidth, targetHeight);

        // Nearest-neighbour interpolation mirrors cv2.INTER_NEAREST for exact pixel
        // reproduction.
        g2d.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_NEAREST_NEIGHBOR);
        g2d.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_SPEED);

        // Centre the scaled image within the padded canvas.
        int top = (targetHeight - newH) / 2;
        int left = (targetWidth - newW) / 2;

        // Draw with explicit target dimensions so Java performs the resize, matching
        // cv2.resize.
        g2d.drawImage(image, left, top, newW, newH, null);

        g2d.dispose();

        return paddedImage;
    }

    /**
     * Converts an RGB image to a single-channel grayscale image.
     *
     * <p>
     * This is the Java AWT equivalent of
     * {@code cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)}.
     * The source is drawn onto a {@code TYPE_BYTE_GRAY} canvas, which performs the
     * luminance weighting.
     * </p>
     *
     * @param image the source RGB image
     * @return a grayscale image of the same dimensions, or {@code null} if the
     *         input is null
     */
    public static BufferedImage convertToGrayscale(BufferedImage image) {
        if (image == null)
            return null;

        // A TYPE_BYTE_GRAY canvas forces Java to apply its luminance conversion on
        // draw.
        BufferedImage grayImage = new BufferedImage(image.getWidth(), image.getHeight(), BufferedImage.TYPE_BYTE_GRAY);

        Graphics2D g2d = grayImage.createGraphics();
        g2d.drawImage(image, 0, 0, null);
        g2d.dispose();

        return grayImage;
    }

    /**
     * Detects edges in an image using OpenCV's Canny algorithm.
     *
     * <p>
     * The image is converted to grayscale and then passed through
     * {@link Imgproc#Canny}, reproducing {@code cv2.Canny}. Pixels with gradient
     * magnitudes between the two thresholds are retained as edges.
     * </p>
     *
     * @param image      the source RGB image
     * @param threshold1 lower hysteresis threshold (e.g. 100)
     * @param threshold2 upper hysteresis threshold (e.g. 200)
     * @return a grayscale image whose edge pixels are white, or {@code null} if the
     *         input is null
     */
    public static BufferedImage detectEdgesCanny(BufferedImage image, int threshold1, int threshold2) {
        if (image == null)
            return null;

        Mat src = OpenCVUtils.bufferedImageToMat(image);

        Mat gray = new Mat();
        Imgproc.cvtColor(src, gray, Imgproc.COLOR_BGR2GRAY);

        Mat edges = new Mat();
        Imgproc.Canny(gray, edges, threshold1, threshold2);

        BufferedImage edgeImage = OpenCVUtils.matToBufferedImage(edges);

        // Release the native OpenCV allocations to avoid leaking memory.
        src.release();
        gray.release();
        edges.release();

        return edgeImage;
    }


    /**
     * Swaps the red and blue channels of an image.
     *
     * <p>
     * This deliberately reproduces a quirk observed in the reference Python
     * pipeline (a BGR/RGB swap introduced by {@code cv2.imwrite}) so that the
     * Java preprocessing stays numerically aligned with how the models were
     * trained.
     * </p>
     *
     * @param original the source RGB image
     * @return a new image with red and blue exchanged, or {@code null} if the input
     *         is null
     */
    public static BufferedImage swapRedAndBlue(BufferedImage original) {
        if (original == null)
            return null;
        int w = original.getWidth();
        int h = original.getHeight();
        BufferedImage swapped = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int rgb = original.getRGB(x, y);
                // Unpack the ARGB int into its components.
                int a = (rgb >> 24) & 0xFF;
                int r = (rgb >> 16) & 0xFF;
                int g = (rgb >> 8) & 0xFF;
                int b = rgb & 0xFF;

                // Re-pack with red and blue exchanged.
                int newBgr = (a << 24) | (b << 16) | (g << 8) | r;
                swapped.setRGB(x, y, newBgr);
            }
        }
        return swapped;
    }

}
