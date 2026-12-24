package qupath.ext.template.classes;

import java.awt.image.BufferedImage;
import qupath.lib.images.servers.ImageServer;
import qupath.lib.roi.interfaces.ROI;

/**
 * Lightweight, immutable carrier that bundles together the two pieces of
 * information needed to read pixel data for a user-drawn region of interest:
 * the {@link ImageServer} that can supply pixels and the {@link ROI} that
 * defines the spatial bounds.
 *
 * <p>It is implemented as a Java {@code record} so the components can be
 * accessed through the auto-generated {@link #server()} and {@link #roi()}
 * accessors and passed around as a single value object.</p>
 *
 * @param server the image server providing the underlying whole-slide image pixels
 * @param roi    the region of interest describing the area to process
 */
public record RoiContext(ImageServer<BufferedImage> server, ROI roi) {
}
