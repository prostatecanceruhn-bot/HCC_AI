package qupath.ext.template.classes;

import java.awt.image.BufferedImage;
import java.util.List;

import qupath.lib.objects.PathObject;

public record PatchResult(
                BufferedImage overlayImage,
                double fibrosisPct,
                double necrosisPct,
                double viablePct,
                double dyingPct,
                double hemPct,
                List<PathObject> annotations) {
}
