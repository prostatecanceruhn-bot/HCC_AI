package qupath.ext.template.inference;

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

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.awt.Color;
import qupath.ext.template.classes.RoiContext;
import qupath.ext.template.classes.TileWorkUnit;
import qupath.ext.template.utils.TensorUtils;
import qupath.lib.regions.ImagePlane;
import qupath.lib.regions.RegionRequest;
import qupath.lib.roi.ROIs;
import qupath.lib.roi.interfaces.ROI;

public class AuxiliaryInferenceRunner {


    /**
     * Heuristic validity check used to skip tiles that contain no useful tissue.
     *
     * <p>
     * A patch is considered valid only when its mean intensity is below 235
     * (i.e. not mostly background white) and its standard deviation exceeds 3.6
     * (i.e. it contains enough structural variation).
     * </p>
     *
     * @param patch the candidate tile to evaluate
     * @return {@code true} if the patch should be processed, {@code false}
     *         otherwise
     */
    private static boolean isValidPatch(BufferedImage patch) {
        int w = patch.getWidth();
        int h = patch.getHeight();
        double sum = 0;
        double sumSq = 0;
        int count = w * h * 3; // 3 channels per pixel

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                Color c = new Color(patch.getRGB(x, y));

                sum += c.getRed() + c.getGreen() + c.getBlue();
                sumSq += (c.getRed() * c.getRed()) +
                        (c.getGreen() * c.getGreen()) +
                        (c.getBlue() * c.getBlue());
            }
        }
        double mean = sum / count;
        double std = Math.sqrt((sumSq / count) - (mean * mean));
        return mean < 235 && std > 3.6;
    }



  /**
     * Runs a single batch of tiles through the auxiliary ViT classifier and
     * paints the positive predictions onto the shared output mask.
     *
     * <p>
     * The tiles in {@code tileBatch} are flattened into one contiguous NCHW
     * float buffer (normalised with ImageNet statistics by
     * {@link #extractChannels}), wrapped in an {@link OnnxTensor} of shape
     * {@code [batchSize, 3, patchSize, patchSize]} and fed to the ViT session
     * in a single forward pass. For every tile whose predicted class is one of
     * the tissue-positive classes (5, 6 or 7) the corresponding rectangle is
     * filled white on {@code gMask} at the scaled, offset coordinates so that
     * it lands in the correct location of the target-sized mask.
     * </p>
     *
     * @param tileBatch   the batch of equally-sized tiles to classify; the list
     *                    is not modified here (the caller clears it)
     * @param tileCoords  parallel list of {@code {x, y}} local tile coordinates
     *                    matching {@code tileBatch} element-for-element
     * @param patchSize   the square edge length of each tile (e.g. 224)
     * @param gMask       the graphics context of the output mask to paint on
     * @param left        horizontal offset of the ROI within the padded mask
     * @param top         vertical offset of the ROI within the padded mask
     * @param scale       factor mapping ROI pixels to mask pixels
     */
    public static void processBatch(List<BufferedImage> tileBatch, List<int[]> tileCoords, int patchSize,
            Graphics2D gMask, int left, int top, double scale) {

        // Guard against the model/session not being loaded yet; without this the
        // tensor creation below would throw an unhelpful NullPointerException.
        if (OnnxModelManager.vitSession == null || OnnxModelManager.env == null) {
            return;
        }

        int currentBatchSize = tileBatch.size();

        // Allocate a massive flat array to hold all images in the batch
        float[] batchedTensorData = new float[currentBatchSize * 3 * patchSize * patchSize];

        // Fill the flat array with each tile's CHW data
        for (int i = 0; i < currentBatchSize; i++) {
            float[] tensorData = TensorUtils.extractChannels(tileBatch.get(i), 3, false);
            System.arraycopy(tensorData, 0, batchedTensorData, i * tensorData.length,
                    tensorData.length);
        }

        // create onnx tensor of shape [batchSize, 3, patchSize, patchSize]
        long[] shape = { currentBatchSize, 3, patchSize, patchSize };
        try (OnnxTensor inputTensor = OnnxTensor.createTensor(OnnxModelManager.env, FloatBuffer.wrap(batchedTensorData),
                shape);
                OrtSession.Result results = OnnxModelManager.vitSession.run(Collections
                        .singletonMap(OnnxModelManager.vitSession.getInputNames().iterator().next(), inputTensor))) {
            // output is of shape [batchSize, numClasses]
            float[][] output = (float[][]) results.get(0).getValue();
            for (int i = 0; i < currentBatchSize; i++) {
                int predictedClass = 0;
                float maxVal = -Float.MAX_VALUE;
                for (int j = 0; j < output[i].length; j++) {
                    if (output[i][j] > maxVal) {
                        maxVal = output[i][j];
                        predictedClass = j;
                    }
                }

                if (predictedClass == 5 || predictedClass == 6 || predictedClass == 7) {
                    int tileX = tileCoords.get(i)[0];
                    int tileY = tileCoords.get(i)[1];
                    // Translate the tile coordinates into mask space and paint the region white.
                    int maskX = left + (int) (tileX * scale);
                    int maskY = top + (int) (tileY * scale);
                    int maskPatchW = (int) (patchSize * scale) + 1;
                    int maskPatchH = (int) (patchSize * scale) + 1;

                    gMask.setColor(Color.WHITE);
                    gMask.fillRect(maskX, maskY, maskPatchW, maskPatchH);
                }

            }

        } catch (OrtException e) {
            // TODO Auto-generated catch block
            e.printStackTrace();
        }

    }

    /**
     * Runs the auxiliary ViT classifier across the ROI in fixed 224x224 tiles
     * and paints the coarse positive predictions directly onto a target-sized
     * mask.
     *
     * <p>
     * Reading tiles directly from the whole-slide image (rather than resizing
     * a single huge region) keeps memory usage low. Each valid tile is classified
     * and, when the predicted class is one of the tissue-positive classes
     * (5, 6 or 7), the corresponding area is filled white on the output mask at
     * the scaled coordinates.
     * </p>
     *
     * @param roiContext   the ROI and server describing the pixels to scan
     * @param targetWidth  width of the output mask (e.g. 1024)
     * @param targetHeight height of the output mask (e.g. 1024)
     * @return a target-sized grayscale mask where positive regions are white, or
     *         {@code null} on failure
     */
    public static BufferedImage runAuxiliaryInference(RoiContext roiContext, int targetWidth, int targetHeight) {
        if (roiContext.server() == null || roiContext.roi() == null)
            return null;

        int patchSize = 224;
        int roiW = (int) roiContext.roi().getBoundsWidth();
        int roiH = (int) roiContext.roi().getBoundsHeight();

        // Map ROI coordinates into the smaller target mask space
        double scale = Math.min((double) targetWidth / roiW, (double) targetHeight / roiH);
        int newW = (int) (roiW * scale);
        int newH = (int) (roiH * scale);
        int top = (targetHeight - newH) / 2;
        int left = (targetWidth - newW) / 2;

        // Allocate the output mask
        BufferedImage maskOut = new BufferedImage(targetWidth, targetHeight, BufferedImage.TYPE_BYTE_GRAY);
        Graphics2D gMask = maskOut.createGraphics();
        gMask.setColor(Color.BLACK);
        gMask.fillRect(0, 0, targetWidth, targetHeight);

        int batchSize = 16;
        int numReaders = 4;

        // Concurrency setup
        ExecutorService readerPool = Executors.newFixedThreadPool(numReaders);
        BlockingQueue<TileWorkUnit> queue = new ArrayBlockingQueue<>(64);
        AtomicInteger submittedTasks = new AtomicInteger(0);

        try {
            // Start producing tiles in the background
            readPatchesProducer(roiContext, patchSize, readerPool, queue, submittedTasks);

            // Start consuming tiles on the main thread
            analysePatchesConsumer(queue, submittedTasks, readerPool, batchSize, patchSize, gMask, left, top, scale);

            gMask.dispose();
            return maskOut;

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
     * and puts valid tiles into the BlockingQueue.
     */
    private static void readPatchesProducer(RoiContext roiContext, int patchSize,
            ExecutorService readerPool, BlockingQueue<TileWorkUnit> queue,
            AtomicInteger submittedTasks) {

        double startX = roiContext.roi().getBoundsX();
        double startY = roiContext.roi().getBoundsY();
        int roiW = (int) roiContext.roi().getBoundsWidth();
        int roiH = (int) roiContext.roi().getBoundsHeight();
        ImagePlane plane = roiContext.roi().getImagePlane();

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
                        ROI patchROI = ROIs.createRectangleROI(absX, absY, patchSize, patchSize, plane);
                        RegionRequest patchRequest = RegionRequest.createInstance(roiContext.server().getPath(), 1.0,
                                patchROI);

                        BufferedImage patch = roiContext.server().readRegion(patchRequest);

                        if (isValidPatch(patch)) {
                            // .put() will wait automatically if the queue is full (backpressure)
                            queue.put(new TileWorkUnit(tileX, tileY, patch));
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
            Graphics2D gMask, int left, int top, double scale) throws InterruptedException {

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

            // We got a valid tile! Add it to our batch (Using record accessors .x(), .y(),
            // .patch())
            tileBatch.add(unit.patch());
            tileCoords.add(new int[] { unit.x(), unit.y() });
            processedTasks++;

            // If batch is full, run inference and clear the batch
            if (tileBatch.size() == batchSize) {
                processBatch(tileBatch, tileCoords, patchSize, gMask, left, top, scale);
                tileBatch.clear();
                tileCoords.clear();
            }
        }

        // AFTER THE LOOPS: Process any leftover tiles that didn't fill the final batch
        if (!tileBatch.isEmpty()) {
            processBatch(tileBatch, tileCoords, patchSize, gMask, left, top, scale);
            tileBatch.clear();
            tileCoords.clear();
        }
    }


}
