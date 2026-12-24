package qupath.ext.template.inference;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import java.util.concurrent.locks.ReentrantLock;

public class OnnxModelManager {
        /** Shared ONNX runtime environment used to create every session. */
    static OrtEnvironment env;

    /** Session for the auxiliary ViT classifier that produces the coarse mask. */
    static OrtSession vitSession;

    /**
     * Session for the DualUNet segmentation network that refines the final mask.
     */
    static OrtSession dualUnetSession;

    /**
     * Session for the 224x224 patch classifier.
     */
    static OrtSession patchClassifierSession;

    /**
     * Serializes access to the session loaders so models are only initialised once.
     */
    static final ReentrantLock lock = new ReentrantLock();


        /**
     * Loads the auxiliary ViT classifier from an ONNX file, preferring GPU
     * execution when CUDA is available and falling back to CPU otherwise.
     *
     * <p>
     * Thread-safe: the session is created only once, guarded by the class lock.
     * Note that this design assumes a single auxiliary model is ever loaded.
     * </p>
     *
     * @param onnxModelPath absolute path to the {@code .onnx} model file
     * @throws Exception if the session cannot be created
     */
    public static void loadVITModel(String onnxModelPath) throws Exception {
        lock.lock();
        try {
            if (vitSession == null) {
                env = OrtEnvironment.getEnvironment();
                OrtSession.SessionOptions opts = new OrtSession.SessionOptions();

                // Attempt CUDA first; silently fall back to CPU on any failure.
                try {
                    opts.addCUDA(0);
                    System.out.println("ONNX using CUDA GPU");
                } catch (Exception e) {
                    System.out.println("CUDA not available, using CPU.");
                }

                vitSession = env.createSession(onnxModelPath, opts);
                System.out.println("ONNX Model loaded successfully!");
            }
        } finally {
            lock.unlock();
        }
    }

    /**
     * Loads the DualUNet segmentation model from an ONNX file.
     *
     * <p>
     * Behaves like {@link #loadVITModel(String)}: CUDA is preferred, falling
     * back to CPU, and the session is initialised at most once under the class
     * lock.
     * </p>
     *
     * @param onnxModelPath absolute path to the {@code .onnx} model file
     * @throws Exception if the session cannot be created
     */
    public static void loadDualUnetModel(String onnxModelPath) throws Exception {
        lock.lock();
        try {
            if (dualUnetSession == null) {
                env = OrtEnvironment.getEnvironment();
                OrtSession.SessionOptions opts = new OrtSession.SessionOptions();

                // Attempt CUDA first; silently fall back to CPU on any failure.
                try {
                    opts.addCUDA(0);
                    System.out.println("ONNX using CUDA GPU");
                } catch (Exception e) {
                    System.out.println("CUDA not available, using CPU.");
                }

                dualUnetSession = env.createSession(onnxModelPath, opts);
                System.out.println("ONNX Model loaded successfully!");
            }
        } finally {
            lock.unlock();
        }
    }



    public static void loadPatchClassifierModel(String onnxModelPath) throws Exception {
        lock.lock();
        try {
            if (patchClassifierSession == null) {
                env = OrtEnvironment.getEnvironment();
                OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
                try {
                    opts.addCUDA(0);
                    System.out.println("Patch Classifier ONNX using CUDA GPU");
                } catch (Exception e) {
                    System.out.println("CUDA not available for Patch Classifier, using CPU.");
                }
                patchClassifierSession = env.createSession(onnxModelPath, opts);
                System.out.println("Patch Classifier Model loaded successfully!");
            }
        } finally {
            lock.unlock();
        }
    }

    public static OrtEnvironment getEnv() {
        if (env == null) env = OrtEnvironment.getEnvironment();
        return env;
    }


}
