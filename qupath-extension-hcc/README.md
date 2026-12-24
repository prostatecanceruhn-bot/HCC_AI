# QuPath extension for HCC

A [QuPath](https://qupath.github.io) 0.7.0 extension that finds the tumour bed on HCC whole-slide images and classifies its tissue. The ONNX models run on the user's own computer, on an NVIDIA GPU when available and on the CPU otherwise.

**Research use only.** To install and use it, see the [main README](../README.md#install-the-qupath-extension-windows).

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
