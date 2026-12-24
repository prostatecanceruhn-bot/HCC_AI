package qupath.ext.template.ui;

import javafx.application.Platform;
import javafx.concurrent.Task;
import javafx.fxml.FXML;
import javafx.fxml.FXMLLoader;
import javafx.scene.control.Button;
import javafx.scene.control.Label;
import javafx.scene.control.ProgressIndicator;
import javafx.scene.layout.VBox;
import javafx.stage.FileChooser;
import qupath.ext.template.classes.PatchResult;
import qupath.ext.template.classes.RoiContext;
import qupath.ext.template.inference.AuxiliaryInferenceRunner;
import qupath.ext.template.inference.DualUnetInferenceRunner;
import qupath.ext.template.inference.OnnxModelManager;
import qupath.ext.template.inference.PatchClassifierInferenceRunner;
import qupath.ext.template.utils.ImageProcessingUtils;
import qupath.ext.template.utils.MaskPostProcessor;
import qupath.ext.template.utils.PdfReportUtils;
import qupath.fx.dialogs.Dialogs;
import qupath.lib.gui.QuPathGUI;
import qupath.lib.gui.prefs.PathPrefs;
import qupath.lib.gui.viewer.QuPathViewer;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.ImageServer;
import qupath.lib.images.servers.PixelCalibration;
import qupath.lib.measurements.MeasurementList;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.objects.hierarchy.PathObjectHierarchy;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.ROIs;
import qupath.lib.roi.RoiTools;
import qupath.lib.roi.interfaces.ROI;

import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.security.CodeSource;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.ResourceBundle;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.stream.Collectors;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import ij.ImagePlus;

/**
 * JavaFX controller backing the extension's user interface defined in
 * {@code interface.fxml}.
 *
 * <p>
 * The controller is itself a {@link VBox} so that it can be loaded directly
 * as the root node of an FXML scene. It wires the UI controls to the HCC
 * detection pipeline: collecting the currently selected ROI, resolving the ONNX
 * model files, and orchestrating the multi-stage inference on a background
 * thread while keeping the UI responsive.
 * </p>
 */
public class InterfaceController extends VBox {

    private static final Logger logger = LoggerFactory.getLogger(InterfaceController.class);

    /** Localized strings for the UI, loaded from {@code strings.properties}. */
    private static final ResourceBundle resources = ResourceBundle.getBundle("qupath.ext.template.ui.strings");

    /**
     * Creates and returns a new controller instance, loading its FXML layout.
     *
     * @return a new instance of the interface controller
     * @throws IOException if reading the extension FXML files fails
     */
    public static InterfaceController createInstance() throws IOException {
        return new InterfaceController();
    }

    /**
     * Loads the controller's FXML definition.
     *
     * <p>
     * Fields annotated with {@code @FXML} map to UI elements declared in the
     * markup, while methods annotated with {@code @FXML} are bound to user
     * actions (e.g. button clicks). Using FXML keeps layout separate from logic
     * and allows CSS styling, although a purely programmatic layout would also
     * be valid.
     * </p>
     *
     * @throws IOException if the FXML cannot be read successfully
     */
    private InterfaceController() throws IOException {
        var url = InterfaceController.class.getResource("interface.fxml");
        FXMLLoader loader = new FXMLLoader(url, resources);
        loader.setRoot(this);
        loader.setController(this);
        loader.load();
    }

    // --- FXML UI Elements ---
    @FXML
    private Button maskBtn;
    @FXML
    private Button patchBtn;
    @FXML
    private ProgressIndicator loadingSpinner;
    @FXML
    private Label statusLabel;

    /**
     * Toggles the loading UI. Disables buttons so the user can't spam clicks,
     * and shows/hides the spinning loader.
     */
    private void setLoadingState(boolean isLoading, String message) {
        Platform.runLater(() -> {
            maskBtn.setDisable(isLoading);
            patchBtn.setDisable(isLoading);

            loadingSpinner.setVisible(isLoading);
            loadingSpinner.setManaged(isLoading);

            statusLabel.setText(message);
            statusLabel.setVisible(isLoading);
            statusLabel.setManaged(isLoading);
        });
    }

    /**
     * Retrieves the currently selected ROI together with its image server.
     *
     * <p>
     * The method validates that an image is open and that a selectable object
     * with a ROI exists, warning the user through notifications when either
     * condition is not met.
     * </p>
     *
     * @return a {@link RoiContext} bundling the server and ROI, or {@code null} if
     *         no valid selection exists
     */
    private RoiContext getSelectedRoiContext() {
        QuPathGUI qupath = QuPathGUI.getInstance();
        var viewer = qupath.getViewer();

        ImageData<BufferedImage> imageData = viewer.getImageData();
        if (imageData == null) {
            Dialogs.showWarningNotification("No image open", "Please open an image before running the extension.");
            return null;
        }

        ImageServer<BufferedImage> server = imageData.getServer();

        int fullWidth = server.getWidth();
        int fullHeight = server.getHeight();
        ROI roi = ROIs.createRectangleROI(0, 0, fullWidth, fullHeight, ImagePlane.getDefaultPlane());

        return new RoiContext(server, roi);

    }

    // For the Patch Classifier which supports multiple selections
    private RoiContext getCombinedRoiContext() {
        QuPathGUI qupath = QuPathGUI.getInstance();
        var viewer = qupath.getViewer();
        ImageData<BufferedImage> imageData = viewer.getImageData();

        if (imageData == null) {
            Dialogs.showWarningNotification("No image open", "Please open an image before running the extension.");
            return null;
        }

        List<PathObject> selectedObjects = imageData.getHierarchy().getAnnotationObjects().stream()
                .filter(PathObject::hasROI)
                .filter(po -> po.getPathClass() != null && po.getPathClass().getName().equals("Tumor"))
                .toList();

        if (selectedObjects.isEmpty()) {
            selectedObjects = viewer.getAllSelectedObjects().stream()
                    .filter(PathObject::hasROI).toList();
        }

        if (selectedObjects.isEmpty()) {
            Dialogs.showWarningNotification("No selection",
                    "Please select one or more ROIs (annotations) to act as the mask.");
            return null;
        }

        ROI combinedRoi = null;
        for (PathObject po : selectedObjects) {
            if (combinedRoi == null) {
                combinedRoi = po.getROI();
            } else {
                combinedRoi = RoiTools.union(combinedRoi, po.getROI());
            }
        }

        ImageServer<BufferedImage> server = imageData.getServer();
        return new RoiContext(server, combinedRoi);
    }

    /**
     * Resolves the on-disk location of an ONNX model file.
     *
     * <p>
     * A list of conventional locations is searched, covering packaged
     * distributions (a {@code models} folder beside the running JAR), the
     * QuPath user extensions directory, and the IDE project root. If the file
     * is not found in any of them, the user is prompted to select it manually
     * through a native file chooser.
     * </p>
     *
     * @param modelFileName    the name of the file (e.g.
     *                         {@code "auxiliary_network.onnx"})
     * @param extensionDirName the name of the extension folder (e.g.
     *                         {@code "UHN-QUPath-Extension"})
     * @return the resolved model file, or {@code null} if the user cancels the
     *         prompt
     */
    private File findModelFile(String modelFileName, String extensionDirName) {

        // Locate the directory the running JAR was loaded from; QuPath already resolved
        // this to run the extension.
        File jarDir = null;
        try {
            CodeSource codeSource = InterfaceController.class.getProtectionDomain().getCodeSource();
            if (codeSource != null) {
                jarDir = new File(codeSource.getLocation().toURI()).getParentFile();
            }
        } catch (Exception e) {
            // Fall through to the user prompt if the JAR location cannot be determined.
        }

        // Build a prioritised list of candidate locations to search.
        List<File> searchPaths = new ArrayList<>();

        // Scenario A: the 'models' folder ships alongside the JAR (typical for
        // distribution).
        if (jarDir != null) {
            searchPaths.add(new File(jarDir, "models/" + modelFileName));
            searchPaths.add(new File(jarDir, modelFileName));

            // Also check the parent in case the JAR lives in a subfolder.
            if (jarDir.getParentFile() != null) {
                searchPaths.add(new File(jarDir.getParentFile(), "models/" + modelFileName));
                searchPaths.add(new File(jarDir.getParentFile(), modelFileName));
            }
        }

        // Scenario B: the 'models' folder lives under the QuPath user extensions
        // directory.
        String userPathStr = PathPrefs.userPathProperty().get();
        if (userPathStr != null && !userPathStr.isBlank()) {
            File extDir = new File(userPathStr, "extensions");
            searchPaths.add(new File(extDir, "models/" + modelFileName));
            searchPaths.add(new File(extDir, modelFileName));
            searchPaths.add(new File(extDir, extensionDirName + "/models/" + modelFileName));
            searchPaths.add(new File(extDir, extensionDirName + "/" + modelFileName));
        }

        // Scenario C: running from the IDE, where the project root is the working
        // directory.
        searchPaths.add(new File("models/" + modelFileName));

        // Return the first candidate that actually exists on disk.
        for (File path : searchPaths) {
            if (path.exists()) {
                return path;
            }
        }

        // Fall back to a manual file picker so the user can locate the model
        // themselves.
        Dialogs.showWarningNotification("Model Not Found",
                "Could not find " + modelFileName + ". Please locate the file manually.");

        FileChooser fileChooser = new FileChooser();
        fileChooser.setTitle("Select " + modelFileName);
        fileChooser.getExtensionFilters().add(new FileChooser.ExtensionFilter("ONNX Model", "*.onnx"));

        // Start the picker in the JAR directory, the most likely place to find the
        // model.
        if (jarDir != null && jarDir.exists()) {
            fileChooser.setInitialDirectory(jarDir);
        }

        File chosenFile = fileChooser.showOpenDialog(QuPathGUI.getInstance().getStage());

        if (chosenFile == null) {
            return null; // User cancelled the selection.
        }

        return chosenFile;
    }

    /**
     * Loads the auxiliary ViT model and runs it to produce a coarse mask for the
     * supplied ROI.
     *
     * @param roicontext the ROI to classify
     * @return the auxiliary mask, or {@code null} if the model could not be found
     *         or inference failed
     */
    private BufferedImage getAuxiliaryMask(RoiContext roicontext) {

        File auxMaskModel = findModelFile("auxiliary_network.onnx", "UHN-QUPath-Extension");

        // Abort cleanly if the user dismissed the model-selection prompt.
        if (auxMaskModel == null) {
            return null;
        }

        try {
            OnnxModelManager.loadVITModel(auxMaskModel.getAbsolutePath());
            return AuxiliaryInferenceRunner.runAuxiliaryInference(roicontext, 1024, 1024);
        } catch (Exception e) {
            Dialogs.showErrorNotification("Model Load Error",
                    "Failed to load the ONNX model. Check console for details.");
            e.printStackTrace();
            return null;
        }
    }

    /**
     * Loads the DualUNet model and runs it on the preprocessed inputs to produce
     * the refined HCC mask.
     *
     * @param rgb       the padded RGB image
     * @param edge      the edge map
     * @param intensity the grayscale intensity map
     * @param auxMask   the coarse auxiliary mask
     * @return the refined mask, or {@code null} if the model could not be found or
     *         inference failed
     */
    private BufferedImage getFinalMask(BufferedImage rgb, BufferedImage edge, BufferedImage intensity,
            BufferedImage auxMask) {
        File dualUnetModel = findModelFile("dualunet.onnx", "UHN-QUPath-Extension");

        if (dualUnetModel == null) {
            return null;
        }

        try {
            OnnxModelManager.loadDualUnetModel(dualUnetModel.getAbsolutePath());
            return DualUnetInferenceRunner.runDualUnetInference(rgb, edge, intensity, auxMask);
        } catch (Exception e) {
            Dialogs.showErrorNotification("Model Load Error", "Failed to load DualUNet model.");
            e.printStackTrace();
            return null;
        }
    }

    /**
     * Loads the patch classifier model and runs it on the selected ROIs to produce
     * the classification overlay and statistics.
     *
     * @param roicontext the combined ROI to classify
     * @return the PatchResult containing the image and percentages, or {@code null}
     *         if the model could not be found or inference failed
     */
    private PatchResult getPatchClassificationResult(RoiContext roicontext) {
        File patchClassifierModel = findModelFile("patch_classifier.onnx", "UHN-QUPath-Extension");

        // Abort cleanly if the user dismissed the model-selection prompt.
        if (patchClassifierModel == null) {
            return null;
        }

        try {
            OnnxModelManager.loadPatchClassifierModel(patchClassifierModel.getAbsolutePath());
            return PatchClassifierInferenceRunner.runInference(roicontext);
        } catch (Exception e) {
            Dialogs.showErrorNotification("Model Load Error",
                    "Failed to load the patch classifier model. Check console for details.");
            e.printStackTrace();
            return null;
        }
    }

    /**
     * Computes the total calibrated area, in mm^2, of each PathClass represented
     * among the given annotations.
     *
     * @param annotations the annotations to measure
     * @param cal         the current image's pixel calibration
     * @return a map from classification name to total area in mm^2. Empty if the
     *         image has no micron pixel size calibration.
     */
    private static Map<String, Double> computeAreasByClassMm2(List<PathObject> annotations, PixelCalibration cal) {
        Map<String, Double> areasMm2 = new LinkedHashMap<>();

        if (!cal.hasPixelSizeMicrons()) {
            logger.warn("Image has no pixel size calibration in microns; skipping area-by-class computation.");
            return areasMm2;
        }

        for (PathObject annotation : annotations) {
            if (!annotation.hasROI()) {
                continue;
            }
            String label = annotation.getPathClass() != null
                    ? annotation.getPathClass().getName()
                    : "Unclassified";

            // getScaledArea(cal) returns area in the calibration's units (um^2 here);
            // 1 mm^2 = 1,000,000 um^2.
            double areaMm2 = annotation.getROI().getScaledArea(cal) / 1_000_000.0;

            areasMm2.merge(label, areaMm2, Double::sum);
        }

        return areasMm2;
    }

    /**
     * Entry point invoked when the user triggers the extension from the UI.
     *
     * <p>
     * The full HCC pipeline is executed on a background {@link Task} so the
     * JavaFX application thread stays responsive. The stages are:
     * </p>
     * <ol>
     * <li>resize and pad the ROI,</li>
     * <li>apply the BGR/RGB channel swap and derive edge and intensity maps,</li>
     * <li>generate the coarse auxiliary mask with the ViT model,</li>
     * <li>refine the mask with the DualUNet model,</li>
     * <li>crop the padding and convert the mask into QuPath annotations.</li>
     * </ol>
     * <p>
     * Intermediate images are shown in ImageJ windows and the resulting
     * annotations are added to the current image hierarchy. All UI updates are
     * marshalled back onto the JavaFX thread via {@link Platform#runLater}.
     * </p>
     */
    @FXML
    private void runMasking() {
        RoiContext roicontext = getSelectedRoiContext();

        if (roicontext == null) {
            return;
        }

        // Notify the user on the UI thread that processing has begun.
        Dialogs.showInfoNotification("Processing", "Running HCC pipeline... Please wait.");

        Task<Void> pipelineTask = new Task<>() {
            @Override
            protected Void call() throws Exception {

                long startTime = System.currentTimeMillis();

                // Turn ON the loader
                setLoadingState(true, "Generating ...");

                // Step 1: Start the ViT model on a SEPARATE background thread immediately!
                ExecutorService executor = Executors.newSingleThreadExecutor();
                Future<BufferedImage> auxMaskFuture = executor.submit(() -> {
                    return getAuxiliaryMask(roicontext);
                });

                // Step 1: resize and pad the ROI to the model's expected input size.
                BufferedImage resizedPaddedImg = ImageProcessingUtils.resizeAndPad(roicontext, 1024, 1024, 255);
                if (resizedPaddedImg == null) {
                    Platform.runLater(() -> {
                        Dialogs.showErrorNotification("Pipeline Error", "Image Resize/Padding failed. Aborting.");
                    });
                    return null;
                }

                // Reproduce the channel-swap quirk from the Python pipeline before feeding the
                // UNet.
                BufferedImage smurfImg = ImageProcessingUtils.swapRedAndBlue(resizedPaddedImg);

                // Step 2: derive the classical preprocessing inputs.
                BufferedImage edgesImg = ImageProcessingUtils.detectEdgesCanny(smurfImg, 100, 200);
                BufferedImage intensityMap = ImageProcessingUtils.convertToGrayscale(smurfImg);

                // Step 3: Wait for the ViT model to finish (it's probably already done by now!)
                BufferedImage auxMask;
                try {
                    auxMask = auxMaskFuture.get(); // This waits for the thread to finish if it isn't already
                } catch (Exception e) {
                    e.printStackTrace();
                    return null;
                }

                // The DualUNet depends on the auxiliary mask, so abort if it is missing.
                if (auxMask == null) {
                    Platform.runLater(() -> {
                        Dialogs.showErrorNotification("Pipeline Error", "Auxiliary mask generation failed. Aborting.");
                    });
                    return null;
                }

                executor.shutdown();

                // Step 4: refine the mask with the DualUNet.
                BufferedImage unetMask = getFinalMask(smurfImg, edgesImg, intensityMap, auxMask);

                if (unetMask == null) {
                    Platform.runLater(() -> {
                        Dialogs.showErrorNotification("Pipeline Error", "DualUNet inference failed. Aborting.");
                    });
                    return null;
                }

                // Step 5: strip the padding so the mask matches the original ROI aspect ratio.
                BufferedImage croppedFinalMask = MaskPostProcessor.cropPaddedMask(unetMask, roicontext, 1024);

                long endTime = System.currentTimeMillis();
                double duration = (endTime - startTime) / 60000.0;

                System.out.println("Pipeline completed in " + String.format("%.2f", duration) + " minutes.");

                // Marshal all view updates back onto the JavaFX application thread.
                Platform.runLater(() -> {
                    // Display every intermediate and final image for inspection.
                    // new ImagePlus("Resized Image", resizedPaddedImg).show();
                    // new ImagePlus("Edges image", edgesImg).show();
                    // new ImagePlus("Intensity map", intensityMap).show();
                    // new ImagePlus("Auxiliary Mask", auxMask).show();
                    // new ImagePlus("Unet Mask", unetMask).show();

                    if (croppedFinalMask != null) {
                        // new ImagePlus("Final HCC Mask", croppedFinalMask).show();

                        // Convert the mask into annotations and add them to the current image.
                        List<PathObject> newAnnotations = MaskPostProcessor
                                .createAnnotationsFromMask(croppedFinalMask, roicontext, 1024);
                        if (!newAnnotations.isEmpty()) {
                            QuPathGUI.getInstance().getViewer().getImageData().getHierarchy()
                                    .addObjects(newAnnotations);
                        }

                        Dialogs.showInfoNotification("Success", "Pipeline completed successfully!");
                    } else {
                        Dialogs.showErrorNotification("Failed", "Pipeline Failed.");
                    }
                });

                return null;
            }
        };

        // Turn OFF the loader if it succeeds
        pipelineTask.setOnSucceeded(e -> setLoadingState(false, ""));

        // Surface any uncaught exception from the background thread.
        pipelineTask.setOnFailed(e -> {
            setLoadingState(false, "");
            Throwable ex = pipelineTask.getException();
            logger.error("Pipeline Error", ex);
            Dialogs.showErrorNotification("Pipeline Error", "An error occurred during processing.");
        });

        // Run the pipeline on a daemon thread so it never blocks JVM shutdown.
        Thread thread = new Thread(pipelineTask);
        thread.setDaemon(true);
        thread.start();
    }

    @FXML
    private void runPatchClassifier() {
        RoiContext roiContext = getCombinedRoiContext();

        if (roiContext == null) {
            return;
        }

        // Turn ON the loader
        setLoadingState(true, "Classifying ...");

        Dialogs.showInfoNotification("Processing", "Running Patch Classifier... This may take a while.");

        Task<Void> task = new Task<>() {
            @Override
            protected Void call() throws Exception {
                PatchResult result = getPatchClassificationResult(roiContext);

                if (result != null && result.overlayImage() != null) {
                    Platform.runLater(() -> {
                        // Display the returned 1024x1024 BufferedImage directly in ImageJ
                        // new ImagePlus("Patch Classification Overlay", result.overlayImage()).show();

                        QuPathViewer viewer = QuPathGUI.getInstance().getViewer();
                        PathObjectHierarchy hierarchy = QuPathGUI.getInstance().getViewer().getImageData()
                                .getHierarchy();

                        // clears all annotations
                        hierarchy.clearAll();

                        hierarchy.getSelectionModel().clearSelection();

                        // If only removing tumor masks
                        // List<PathObject> oldTumorMasks = hierarchy.getAnnotationObjects().stream()
                        // .filter(po -> po.getPathClass() != null &&
                        // po.getPathClass().getName().equals("Tumor"))
                        // .toList();
                        // hierarchy.removeObjects(oldTumorMasks, true);

                        // Add the new topographical patch annotations
                        hierarchy.addObjects(result.annotations());
                        // Compute per-classification area in mm^2 before building the summary/report.
                        PixelCalibration cal = viewer.getImageData().getServer().getPixelCalibration();
                        Map<String, Double> areasByClassMm2 = computeAreasByClassMm2(result.annotations(), cal);
                        // populate the summary annotation with the percentages
                        PathObject summary = PathObjects.createAnnotationObject(
                                ROIs.createPointsROI(ImagePlane.getDefaultPlane()), PathClass.fromString("Summary"));
                        summary.setName("stats");

                        MeasurementList ml = summary.getMeasurementList();
                        ml.put("Viable Tumor (%)", round2(result.viablePct() * 100));
                        ml.put("Fibrosis (%)", round2(result.fibrosisPct() * 100));
                        ml.put("Necrosis (%)", round2(result.necrosisPct() * 100));
                        ml.put("Hemorrhage (%)", round2(result.hemPct() * 100));
                        ml.close();

                        summary.setLocked(true);
                        hierarchy.addObject(summary);

                        // Rebuild the Class list panel from whatever classes are actually in use
                        Set<PathClass> usedClasses = hierarchy.getAnnotationObjects().stream()
                                .map(PathObject::getPathClass)
                                .filter(Objects::nonNull)
                                .collect(Collectors.toCollection(LinkedHashSet::new));

                        QuPathGUI.getInstance().getAvailablePathClasses().setAll(usedClasses);

                        // Keep the stats in the tables, off the slide
                        viewer.getOverlayOptions().setPathClassHidden(PathClass.fromString("Summary"), true);

                        hierarchy.fireObjectMeasurementsChangedEvent(this, List.of(summary));

                        // PROMPT TO SAVE THE PDF REPORT ---
                        FileChooser fileChooser = new FileChooser();
                        fileChooser.setTitle("Save HCC Report");
                        fileChooser.getExtensionFilters().add(new FileChooser.ExtensionFilter("PDF Files", "*.pdf"));
                        // Default file name based on the current image
                        String currentImageName = viewer.getImageData().getServer().getMetadata().getName();
                        fileChooser.setInitialFileName(currentImageName + "_HCC_Report.pdf");

                        File saveFile = fileChooser.showSaveDialog(QuPathGUI.getInstance().getStage());

                        if (saveFile != null) {
                            try {
                                PdfReportUtils.generateReport(saveFile, currentImageName, result, areasByClassMm2);
                                Dialogs.showInfoNotification("Success", "Pipeline complete and PDF saved!");
                            } catch (IOException e) {
                                logger.error("Failed to generate PDF", e);
                                Dialogs.showErrorNotification("Export Error", "Failed to save the PDF report.");
                            }
                        } else {
                            Dialogs.showInfoNotification("Success", "Pipeline complete (Report not saved).");
                        }
                    });
                } else {
                    Platform.runLater(() -> Dialogs.showErrorNotification("Failed", "Patch classification failed."));
                }
                return null;
            }
        };

        task.setOnSucceeded(e -> setLoadingState(false, ""));

        task.setOnFailed(e -> {
            setLoadingState(false, "");
            Throwable ex = task.getException();
            logger.error("Patch Classifier Error", ex);
            Dialogs.showErrorNotification("Pipeline Error", "An error occurred during patch classification.");
        });

        Thread thread = new Thread(task);
        thread.setDaemon(true);
        thread.start();

    }

    /**
     * Rounds a value to two decimal places using standard half-up rounding.
     *
     * @param value the value to round
     * @return the value rounded to two decimal places
     */
    private static double round2(double value) {
        return Math.round(value * 100.0) / 100.0;
    }
}
