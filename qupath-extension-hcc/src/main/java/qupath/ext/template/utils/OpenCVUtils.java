package qupath.ext.template.utils;

import org.opencv.core.CvType;
import org.opencv.core.Mat;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.awt.image.DataBufferByte;


public class OpenCVUtils {

// Load native libraries using JavaCPP's loader
    static {
        try {
            // Tell JavaCPP to explicitly load the native library for the official org.opencv.* API
            org.bytedeco.javacpp.Loader.load(org.bytedeco.opencv.opencv_java.class);
        } catch (Exception e) {
            throw new RuntimeException("Failed to load opencv_java native library", e);
        }
    }

    // --- OpenCV / BufferedImage bridge helpers ---

    /**
     * Converts a {@link BufferedImage} into an OpenCV {@link Mat} in 3-byte BGR
     * layout, which is the format expected by most OpenCV routines.
     *
     * @param image the source image (any standard RGB type)
     * @return a new BGR Mat sharing no memory with the source
     */
    static Mat bufferedImageToMat(BufferedImage image) {
        // Re-draw onto a 3-byte BGR canvas so the raw byte order matches OpenCV's
        // expectation.
        BufferedImage bgrImage = new BufferedImage(image.getWidth(), image.getHeight(), BufferedImage.TYPE_3BYTE_BGR);
        Graphics2D g = bgrImage.createGraphics();
        g.drawImage(image, 0, 0, null);
        g.dispose();

        byte[] data = ((DataBufferByte) bgrImage.getRaster().getDataBuffer()).getData();
        Mat mat = new Mat(bgrImage.getHeight(), bgrImage.getWidth(), CvType.CV_8UC3);
        mat.put(0, 0, data);
        return mat;
    }

    /**
     * Converts a single-channel OpenCV {@link Mat} (e.g. the output of Canny)
     * back into a grayscale {@link BufferedImage}.
     *
     * @param mat a single-channel 8-bit Mat
     * @return a grayscale image of the same dimensions
     */
    static BufferedImage matToBufferedImage(Mat mat) {
        int width = mat.cols();
        int height = mat.rows();
        byte[] data = new byte[width * height * (int) (mat.total() / width / height)];
        mat.get(0, 0, data);

        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY);
        image.getRaster().setDataElements(0, 0, width, height, data);
        return image;
    }

}
