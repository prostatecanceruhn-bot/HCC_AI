# QuPath extension for HCC

This [QuPath](https://qupath.github.io) 0.7.0 extension identifies the tumour bed on HCC whole-slide images and classifies its components. It runs ONNX models on the local computer, with CUDA when available and CPU otherwise.

**Research use only.** Installation and usage are described in the [main README](../README.md#qupath-extension).

## Build

Requires a Java 25 JDK.

```powershell
.\gradlew.bat shadowJar
```

The extension is the file ending in `-all.jar` in `build/libs/`. It bundles the libraries but not the models, which are not stored in Git.

## Code layout

Source files are in `src/main/java/qupath/ext/template/`.

| Path | Purpose |
| --- | --- |
| `DemoExtension.java` | Entry point: adds the menu item and preference |
| `ui/` | Window, buttons and the two workflows |
| `inference/` | Loads and runs the three ONNX models |
| `utils/` | Image preparation, mask processing and the PDF report |
