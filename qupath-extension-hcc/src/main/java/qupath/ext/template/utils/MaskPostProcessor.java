package qupath.ext.template.utils;

import java.util.ArrayList;
import java.util.List;

import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfPoint;
import org.opencv.core.Point;
import org.opencv.imgproc.Imgproc;
import qupath.ext.template.classes.RoiContext;
import qupath.lib.common.ColorTools;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.ROIs;
import qupath.lib.roi.interfaces.ROI;

import java.awt.Graphics2D;
import java.awt.image.BufferedImage;

public class MaskPostProcessor {
    /**
     * Removes the padding added by {@link #resizeAndPad} so the mask matches the
     * original ROI aspect ratio.
     *
     * <p>
     * This is the Java counterpart of the Python function
     * {@code post_process_seg_mask_per}: the scale and offset used during padding
     * are recomputed and the relevant sub-region is extracted and deep-copied.
     * </p>
     *
     * @param paddedMask the target-sized mask produced by the model
     * @param roiContext the original ROI context used to compute the padding
     *                   geometry
     * @param targetSize the size the image was padded to (e.g. 1024)
     * @return the cropped mask, or {@code null} if either input is null
     */
    public static BufferedImage cropPaddedMask(BufferedImage paddedMask, RoiContext roiContext, int targetSize) {
        if (paddedMask == null || roiContext == null)
            return null;

        double roiW = roiContext.roi().getBoundsWidth();
        double roiH = roiContext.roi().getBoundsHeight();

        // Re-derive the same scale and centre offsets used when padding.
        double scale = Math.min((double) targetSize / roiW, (double) targetSize / roiH);
        int newW = (int) (roiW * scale);
        int newH = (int) (roiH * scale);
        int top = (targetSize - newH) / 2;
        int left = (targetSize - newW) / 2;

        // getSubimage shares the underlying buffer, so deep-copy into a standalone
        // image.
        BufferedImage subImage = paddedMask.getSubimage(left, top, newW, newH);

        BufferedImage croppedMask = new BufferedImage(newW, newH, BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D g = croppedMask.createGraphics();
        g.drawImage(subImage, 0, 0, null);
        g.dispose();

        return croppedMask;

    }

    /**
     * Converts a binary mask back into QuPath annotation objects.
     *
     * <p>
     * Contours are extracted with OpenCV, mapped from mask coordinates back to
     * whole-slide coordinates using the inverse of the padding scale, and turned
     * into polygon ROIs. Each polygon is wrapped in an annotation tagged with the
     * {@code "HCC"} class for display in the QuPath viewer.
     * </p>
     *
     * @param mask       the binary mask cropped to the scaled ROI dimensions
     * @param roiContext the original context providing the ROI bounds and image
     *                   plane
     * @param targetSize the size the image was originally padded to (e.g. 1024)
     * @return a list of QuPath annotation objects (possibly empty, never null)
     */
    public static List<PathObject> createAnnotationsFromMask(BufferedImage mask, RoiContext roiContext,
            int targetSize) {
        List<PathObject> annotations = new ArrayList<>();
        if (mask == null || roiContext == null)
            return annotations;

        // 1. Convert the Java BufferedImage into an OpenCV Mat
        Mat maskMat = convertMaskToMat(mask);

        // 2. Extract raw contours using OpenCV
        List<MatOfPoint> contours = new ArrayList<>();
        Mat hierarchy = new Mat();
        Imgproc.findContours(maskMat, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);

        // 3. Convert OpenCV contours into QuPath ROI geometry objects
        List<ROI> allRois = extractRoisFromContours(contours, roiContext, targetSize);

        // 4. Filter out tiny speckles (keep only ROIs >= 5% of the largest ROI's area)
        List<ROI> filteredRois = filterSmallRois(allRois, 0.05);

        // 5. Wrap the surviving ROIs into QuPath Annotation objects
        for (ROI roi : filteredRois) {
            annotations.add(createAnnotationFromRoi(roi));
        }

        // Free native OpenCV memory
        maskMat.release();
        hierarchy.release();

        return annotations;
    }

    /**
     * Copies a BufferedImage into an OpenCV 8-bit single-channel Mat,
     * binarising as it goes.
     */
    private static Mat convertMaskToMat(BufferedImage mask) {
        int width = mask.getWidth();
        int height = mask.getHeight();
        Mat maskMat = new Mat(height, width, CvType.CV_8UC1);
        byte[] data = new byte[width * height];

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int b = mask.getRGB(x, y) & 0xFF;
                data[y * width + x] = (byte) (b > 127 ? 255 : 0);
            }
        }
        maskMat.put(0, 0, data);
        return maskMat;
    }

    /**
     * Maps OpenCV contour points from mask space back to whole-slide
     * coordinate space.
     */
    private static List<ROI> extractRoisFromContours(List<MatOfPoint> contours, RoiContext roiContext, int targetSize) {
        List<ROI> rois = new ArrayList<>();

        double roiW = roiContext.roi().getBoundsWidth();
        double roiH = roiContext.roi().getBoundsHeight();
        double startX = roiContext.roi().getBoundsX();
        double startY = roiContext.roi().getBoundsY();
        ImagePlane plane = roiContext.roi().getImagePlane();

        // Recreate the scale factor applied during padding.
        double scale = Math.min((double) targetSize / roiW, (double) targetSize / roiH);

        for (MatOfPoint contour : contours) {
            Point[] points = contour.toArray();
            if (points.length < 3)
                continue; // A polygon requires at least three vertices.

            double[] xCoords = new double[points.length];
            double[] yCoords = new double[points.length];

            for (int i = 0; i < points.length; i++) {
                // Invert the padding scale to return to whole-slide coordinates.
                xCoords[i] = startX + (points[i].x / scale);
                yCoords[i] = startY + (points[i].y / scale);
            }
            rois.add(ROIs.createPolygonROI(xCoords, yCoords, plane));
        }
        return rois;
    }

    /**
     * Keeps only the ROIs that are at least the specified fraction of the
     * largest ROI's area.
     */
    private static List<ROI> filterSmallRois(List<ROI> rois, double minAreaFraction) {
        if (rois.isEmpty()) {
            return new ArrayList<>();
        }

        // Find the largest area in the list
        double maxArea = 0.0;
        for (ROI roi : rois) {
            if (roi.getArea() > maxArea) {
                maxArea = roi.getArea();
            }
        }

        // Filter based on the threshold
        double areaThreshold = minAreaFraction * maxArea;
        List<ROI> filteredRois = new ArrayList<>();
        for (ROI roi : rois) {
            if (roi.getArea() >= areaThreshold) {
                filteredRois.add(roi);
            }
        }
        return filteredRois;
    }

    /**
     *Wraps a QuPath ROI into an Annotation object tagged with the "Tumor"
     * class.
     */
    private static PathObject createAnnotationFromRoi(ROI roi) {
        PathObject annotation = PathObjects.createAnnotationObject(roi);
        annotation.setName("Tumor");
        PathClass tumorClass = PathClass.getInstance("Tumor", ColorTools.packRGB(255, 0, 0));
        annotation.setPathClass(tumorClass);
        return annotation;
    }

}