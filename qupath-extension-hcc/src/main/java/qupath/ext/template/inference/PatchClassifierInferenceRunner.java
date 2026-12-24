package qupath.ext.template.inference;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import qupath.ext.template.classes.PatchResult;
import qupath.ext.template.classes.RoiContext;
import qupath.ext.template.classes.TileWorkUnit;
import qupath.ext.template.utils.TensorUtils;
import qupath.lib.common.ColorTools;
import qupath.lib.images.servers.ImageServer;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.regions.ImagePlane;
import qupath.lib.regions.RegionRequest;
import qupath.lib.roi.RoiTools;
import qupath.lib.roi.ROIs;
import qupath.lib.roi.interfaces.ROI;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

public class PatchClassifierInferenceRunner {

    // Exact class colors matching your Python script
    private static final Color[] CLASS_COLORS = {
            new Color(255, 0, 0), // 0: Viable (Red)
            new Color(0, 255, 0), // 1: Fibrosis (Green)
            new Color(255, 255, 0), // 2: Necrosis (Yellow)
            new Color(255, 0, 255), // 3: Hemorrhage (Magenta)
            // new Color(255, 255, 0) // Changed to yellow, necrosis == dying
    };

    // Class names for the legend
    private static final String[] CLASS_NAMES = {
            "Viable Tumor",
            "Fibrosis",
            "Necrosis",
            "Hemorrhage" 
            // necrosis == dying
    };


    /**
     * Heuristic validity check used to skip tiles that contain no useful tissue.
     */
    private static boolean isValidPatch(BufferedImage patch) {
        int w = patch.getWidth(), h = patch.getHeight();
        double sum = 0, sumSq = 0;
        int count = w * h * 3;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                Color c = new Color(patch.getRGB(x, y));
                sum += c.getRed() + c.getGreen() + c.getBlue();
                sumSq += (c.getRed() * c.getRed()) + (c.getGreen() * c.getGreen()) + (c.getBlue() * c.getBlue());
            }
        }
        double mean = sum / count;
        double std = Math.sqrt((sumSq / count) - (mean * mean));
        return mean < 235 && std > 3.6;
    }

    /**
     * Draws a color-coded legend in the top-left corner of the image.
     */
    private static void drawLegend(Graphics2D g) {
        int x = 20;
        int y = 30;
        int boxSize = 15;
        int spacing = 25;

        // Use fully qualified name here instead of importing
        g.setFont(new Font("SansSerif", Font.BOLD, 16));

        // Draw a semi-transparent background so the text is readable over the patches
        g.setColor(new Color(0, 0, 0, 180)); // 70% opaque black
        g.fillRect(x - 10, y - 20, 160, spacing * CLASS_NAMES.length + 10);

        for (int i = 0; i < CLASS_NAMES.length; i++) {
            // Draw the color box
            g.setColor(CLASS_COLORS[i]);
            g.fillRect(x, y - 12, boxSize, boxSize);

            // Draw the class name
            g.setColor(Color.WHITE);
            g.drawString(CLASS_NAMES[i], x + boxSize + 10, y);

            y += spacing;
        }
    }

    /**
     * Turns class counts into fractions rounded to 0.01% that still add up to
     * exactly 100% (largest remainder method). Rounding each one on its own can
     * give totals such as 100.01%. All zeros if nothing was counted.
     */
    private static double[] roundedFractions(int... counts) {
        long total = 0;
        for (int count : counts) {
            total += count;
        }
        double[] fractions = new double[counts.length];
        if (total == 0) {
            return fractions;
        }

        // Work in whole units of 0.01% (10,000 units = 100%), rounding down.
        long[] units = new long[counts.length];
        long[] remainders = new long[counts.length];
        long leftover = 10_000;
        for (int i = 0; i < counts.length; i++) {
            units[i] = counts[i] * 10_000L / total;
            remainders[i] = counts[i] * 10_000L % total;
            leftover -= units[i];
        }

        // Give the leftover units to the classes that lost the most by rounding down.
        for (; leftover > 0; leftover--) {
            int largest = 0;
            for (int i = 1; i < counts.length; i++) {
                if (remainders[i] > remainders[largest]) {
                    largest = i;
                }
            }
            units[largest]++;
            remainders[largest] = -1;
        }

        for (int i = 0; i < counts.length; i++) {
            fractions[i] = units[i] / 10_000.0;
        }
        return fractions;
    }

    /**
     * Main orchestrator. Sets up the canvas, starts the producer and consumer,
     * and calculates the final percentages.
     */
    public static PatchResult runInference(RoiContext roiContext) {
        if (roiContext == null || roiContext.server() == null || roiContext.roi() == null)
            return null;

        int patchSize = 224;
        ROI mainRoi = roiContext.roi();
        int roiW = (int) mainRoi.getBoundsWidth();
        int roiH = (int) mainRoi.getBoundsHeight();

        // Create a memory-safe target-sized canvas
        int targetWidth = 1024;
        int targetHeight = 1024;
        double scale = Math.min((double) targetWidth / roiW, (double) targetHeight / roiH);
        int newW = (int) (roiW * scale);
        int newH = (int) (roiH * scale);
        int top = (targetHeight - newH) / 2;
        int left = (targetWidth - newW) / 2;

        BufferedImage maskOut = new BufferedImage(targetWidth, targetHeight, BufferedImage.TYPE_INT_RGB);
        Graphics2D gMask = maskOut.createGraphics();
        gMask.setColor(Color.BLACK);
        gMask.fillRect(0, 0, targetWidth, targetHeight);

        int[] classCounts = new int[5];
        int batchSize = 16;
        int numReaders = 4;


        // Create a list to hold the raw ROIs for each class
        List<List<ROI>> classRois = new ArrayList<>();
        for (int i = 0; i < CLASS_NAMES.length; i++) {
            classRois.add(new ArrayList<>());
        }
        ImagePlane plane = mainRoi.getImagePlane();
        double startX = mainRoi.getBoundsX();
        double startY = mainRoi.getBoundsY();

        // Concurrency setup
        ExecutorService readerPool = Executors.newFixedThreadPool(numReaders);
        BlockingQueue<TileWorkUnit> queue = new ArrayBlockingQueue<>(64);
        AtomicInteger submittedTasks = new AtomicInteger(0);

        try {
            // Start producing tiles in the background
            readPatchesProducer(roiContext, patchSize, readerPool, queue, submittedTasks);

            // Start consuming tiles on the main thread
            analysePatchesConsumer(queue, submittedTasks, readerPool, batchSize, patchSize, gMask, classCounts, left,
                    top, scale, classRois, startX, startY, plane);

            drawLegend(gMask);

            gMask.dispose();


            // Merge the collected squares into solid "Topo Map" annotations
            List<PathObject> generatedAnnotations = new ArrayList<>();
            for (int i = 0; i < CLASS_NAMES.length; i++) {
                List<ROI> roisForThisClass = classRois.get(i);
                if (!roisForThisClass.isEmpty()) {
                    // Union merges all adjacent/overlapping squares into a single complex polygon
                    ROI combinedRoi = RoiTools.union(roisForThisClass);
                    
                    if (combinedRoi != null && !combinedRoi.isEmpty()) {
                        PathObject annotation = PathObjects.createAnnotationObject(combinedRoi);
                        PathClass pathClass = PathClass.getInstance(CLASS_NAMES[i], CLASS_COLORS[i].getRGB());
                        annotation.setPathClass(pathClass);
                        generatedAnnotations.add(annotation);
                    }
                }
            }
            // Calculate Percentages ("Dying" was already counted as Necrosis in processBatch)
            double[] fractions = roundedFractions(classCounts[0], classCounts[1], classCounts[2], classCounts[3]);
            double viablePct = fractions[0], fibrosisPct = fractions[1], necrosisPct = fractions[2],
                    hemPct = fractions[3], dyingPct = 0;

            return new PatchResult(maskOut, fibrosisPct, necrosisPct, viablePct, dyingPct, hemPct, generatedAnnotations);
        } catch (Exception e) {
            e.printStackTrace();
            gMask.dispose();
            readerPool.shutdownNow(); // Force shutdown threads if we crashed
            return null;
        }
    }

    /**
     * THE PRODUCER.
     * Loops through the X/Y coordinates, reads pixels from the image server,
     * enforces the 5% intersection rule, and puts valid tiles into the
     * BlockingQueue.
     */
    private static void readPatchesProducer(RoiContext roiContext, int patchSize,
            ExecutorService readerPool, BlockingQueue<TileWorkUnit> queue,
            AtomicInteger submittedTasks) {

        ROI mainRoi = roiContext.roi();
        ImageServer<BufferedImage> server = roiContext.server();
        ImagePlane plane = mainRoi.getImagePlane();

        double startX = (int) mainRoi.getBoundsX();
        double startY = (int) mainRoi.getBoundsY();
        int roiW = (int) mainRoi.getBoundsWidth();
        int roiH = (int) mainRoi.getBoundsHeight();

        for (int y = 0; y <= roiH - patchSize; y += patchSize) {
            for (int x = 0; x <= roiW - patchSize; x += patchSize) {

                submittedTasks.incrementAndGet();
                final int tileX = x;
                final int tileY = y;

                // Submit the reading task to a background thread
                readerPool.submit(() -> {
                    try {
                        double absX = startX + tileX;
                        double absY = startY + tileY;
                        ROI patchRoi = ROIs.createRectangleROI(absX, absY, patchSize, patchSize, plane);

                        // Equivalent to Python's np.sum(mask_patch) < 224*224*0.05
                        ROI intersection = RoiTools.intersection(mainRoi, patchRoi);
                        double intersectionArea = intersection.getArea();

                        if (intersectionArea >= 0.05 * patchSize * patchSize) {
                            RegionRequest req = RegionRequest.createInstance(server.getPath(), 1.0, patchRoi);
                            BufferedImage patch = server.readRegion(req);

                            if (isValidPatch(patch)) {
                                // .put() will wait automatically if the queue is full (backpressure)
                                queue.put(new TileWorkUnit(tileX, tileY, patch));
                            }
                        }

                    } catch (Exception e) {
                        e.printStackTrace();
                    }
                });
            }
        }

        // Tell the pool to stop accepting new tasks, but finish the existing ones.
        readerPool.shutdown();
    }

    /**
     * THE CONSUMER.
     * Pulls valid tiles from the queue, batches them, and sends them to the GPU.
     */
    private static void analysePatchesConsumer(BlockingQueue<TileWorkUnit> queue, AtomicInteger submittedTasks,
            ExecutorService readerPool, int batchSize, int patchSize,
            Graphics2D gMask, int[] classCounts, int left, int top, double scale, 
            List<List<ROI>> classRois, double startX, double startY, ImagePlane plane) throws InterruptedException {

        List<BufferedImage> tileBatch = new ArrayList<>(batchSize);
        List<int[]> tileCoords = new ArrayList<>(batchSize);
        int processedTasks = 0;

        // Keep consuming until all submitted tasks have been processed
        while (processedTasks < submittedTasks.get()) {

            // Poll with a 100ms timeout so we don't freeze forever if something goes wrong
            TileWorkUnit unit = queue.poll(100, TimeUnit.MILLISECONDS);

            if (unit == null) {
                // If we timed out but all readers are done and queue is empty, break to avoid
                // infinite loop
                if (readerPool.isTerminated() && queue.isEmpty()) {
                    break;
                }
                continue;
            }

            // We got a valid tile! Add it to our batch
            tileBatch.add(unit.patch());
            tileCoords.add(new int[] { unit.x(), unit.y() });
            processedTasks++;

            // If batch is full, run inference and clear the batch
            if (tileBatch.size() == batchSize) {
                processBatch(tileBatch, tileCoords, patchSize, gMask, classCounts, left, top, scale, classRois, startX, startY, plane);
                tileBatch.clear();
                tileCoords.clear();
            }
        }

        // AFTER THE LOOPS: Process any leftover tiles that didn't fill the final batch
        if (!tileBatch.isEmpty()) {
            processBatch(tileBatch, tileCoords, patchSize, gMask, classCounts, left, top, scale, classRois, startX, startY, plane);
            tileBatch.clear();
            tileCoords.clear();
        }
    }

    /**
     * Runs a single batch of tiles through the ONNX classifier and paints the
     * predictions onto the shared output mask.
     */
    private static void processBatch(List<BufferedImage> tileBatch, List<int[]> tileCoords, int patchSize,
            Graphics2D gMask, int[] classCounts, int left, int top, double scale,
             List<List<ROI>> classRois, double startX, double startY, ImagePlane plane) {

        if (OnnxModelManager.patchClassifierSession == null || OnnxModelManager.env == null)
            return;

        int batchSz = tileBatch.size();
        float[] batchData = new float[batchSz * 3 * patchSize * patchSize];
        for (int i = 0; i < batchSz; i++) {
            float[] tensor = TensorUtils.extractChannels(tileBatch.get(i), 3, false);
            System.arraycopy(tensor, 0, batchData, i * tensor.length, tensor.length);
        }

        long[] shape = { batchSz, 3, patchSize, patchSize };
        try (OnnxTensor inputTensor = OnnxTensor.createTensor(OnnxModelManager.env, FloatBuffer.wrap(batchData), shape);
                OrtSession.Result res = OnnxModelManager.patchClassifierSession.run(
                        Collections.singletonMap(
                                OnnxModelManager.patchClassifierSession.getInputNames().iterator().next(),
                                inputTensor))) {

            float[][] output = (float[][]) res.get(0).getValue();
            for (int i = 0; i < batchSz; i++) {
                int predClass = 0;
                float maxVal = -Float.MAX_VALUE;
                for (int j = 0; j < output[i].length; j++) {
                    if (output[i][j] > maxVal) {
                        maxVal = output[i][j];
                        predClass = j;
                    }
                }

                if (predClass == 4) { // If the predicted class is "Dying", treat it as "Necrosis"
                    predClass = 2;
                }

                classCounts[predClass]++;

                // Paint onto the scaled mask
                int tileX = tileCoords.get(i)[0];
                int tileY = tileCoords.get(i)[1];

                // Calculate absolute coordinates on the whole slide
                double absX = startX + tileX;
                double absY = startY + tileY;

                // Create the QuPath Tile ROI
                ROI tileRoi = ROIs.createRectangleROI(absX, absY, patchSize, patchSize, plane);
                classRois.get(predClass).add(tileRoi);
    

                int maskX = left + (int) (tileX * scale);
                int maskY = top + (int) (tileY * scale);
                int maskPatchW = (int) (patchSize * scale) + 1;
                int maskPatchH = (int) (patchSize * scale) + 1;

                gMask.setColor(CLASS_COLORS[predClass]);
                gMask.fillRect(maskX, maskY, maskPatchW, maskPatchH);
            }
        } catch (OrtException e) {
            e.printStackTrace();
        }
    }
}