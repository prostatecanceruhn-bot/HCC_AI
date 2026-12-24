package qupath.ext.template.classes;

import java.awt.image.BufferedImage;

/**
 * Helper record that bundles a valid image tile together with the tile-local
 * coordinates (relative to the top-left of the ROI) so the pair can be passed
 * through the producer/consumer {@link java.util.concurrent.BlockingQueue}
 * safely between the reader threads and the inference thread.
 *
 * <p>
 * This is an immutable carrier type: once a tile has been read and validated
 * its coordinates never change, which avoids the synchronisation issues that
 * would arise from sharing mutable objects across threads.
 * </p>
 *
 * @param x     the tile's column offset, in pixels, measured from the ROI's
 *              left edge (i.e. the local X coordinate within the ROI bounds)
 * @param y     the tile's row offset, in pixels, measured from the ROI's top
 *              edge (i.e. the local Y coordinate within the ROI bounds)
 * @param patch the decoded pixel data for the tile; must not be {@code null}
 */
public record TileWorkUnit(int x, int y, BufferedImage patch) {
}
