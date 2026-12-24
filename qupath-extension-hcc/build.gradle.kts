plugins {
    // Support writing the extension in Groovy (remove this if you don't want to)
    groovy
    // To optionally create a shadow/fat jar that bundle up any non-core dependencies
    id("com.gradleup.shadow") version "8.3.5"
    // QuPath Gradle extension convention plugin
    id("qupath-conventions")
}


// group = "io.github.qupath"
// version = "0.1.0-SNAPSHOT"

// TODO: Configure your extension here (please change the defaults!)
qupathExtension {
    name = "qupath-extension-hcc"
    group = "io.github.qupath"
    version = "0.1.0-SNAPSHOT"
    description = "A simple QuPath extension"
    automaticModule = "io.github.qupath.extension.hcc"
}

// TODO: Define your dependencies here
dependencies {

    // Main dependencies for most QuPath extensions
    implementation(libs.bundles.qupath)
    implementation(libs.bundles.logging)
    implementation(libs.qupath.fxtras)

    implementation("com.microsoft.onnxruntime:onnxruntime_gpu:1.28.0")
    implementation("org.apache.pdfbox:pdfbox:2.0.37")
    implementation("com.github.dhorions:boxable:1.8.2")

    // For testing
    testImplementation(libs.bundles.qupath)
    testImplementation(libs.junit)

}
