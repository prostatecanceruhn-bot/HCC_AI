package qupath.ext.template;

import javafx.beans.property.BooleanProperty;
import javafx.scene.Scene;
import javafx.scene.control.MenuItem;
import javafx.stage.Stage;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.ext.template.ui.InterfaceController;
import qupath.fx.dialogs.Dialogs;
import qupath.fx.prefs.controlsfx.PropertyItemBuilder;
import qupath.lib.common.Version;
import qupath.lib.gui.QuPathGUI;
import qupath.lib.gui.extensions.QuPathExtension;
import qupath.lib.gui.prefs.PathPrefs;
import java.io.IOException;
import java.util.ResourceBundle;

/**
 * Entry point for the UHN QuPath extension.
 *
 * <p>
 * This class implements {@link QuPathExtension}, which is the contract QuPath
 * uses to discover and install third-party functionality. When QuPath starts up
 * it looks for implementations declared in
 * {@code /resources/META-INF/services/qupath.lib.gui.extensions.QuPathExtension}
 * and invokes {@link #installExtension(QuPathGUI)} for each one.
 * </p>
 *
 * <p>
 * The responsibilities of this extension are to:
 * </p>
 * <ul>
 * <li>register a persistent preference that can enable/disable the
 * extension,</li>
 * <li>add a menu item that opens the extension's JavaFX user interface,
 * and</li>
 * <li>report metadata (name, description, compatible QuPath version) to the
 * host.</li>
 * </ul>
 */
public class DemoExtension implements QuPathExtension {

    /**
     * Localized strings for the extension UI, loaded from
     * {@code strings.properties}.
     */
    private static final ResourceBundle resources = ResourceBundle.getBundle("qupath.ext.template.ui.strings");

    private static final Logger logger = LoggerFactory.getLogger(DemoExtension.class);

    /** Human-readable name shown in QuPath's menus and extension list. */
    private static final String EXTENSION_NAME = resources.getString("name");

    /**
     * Short description displayed under {@code Extensions > Installed extensions}.
     */
    private static final String EXTENSION_DESCRIPTION = resources.getString("description");

    /**
     * QuPath version this extension was built against. QuPath uses this to warn
     * the user when an extension appears to be incompatible with the running build.
     */
    private static final Version EXTENSION_QUPATH_VERSION = Version.parse("v0.5.0");

    /**
     * Persistent, user-editable preference that toggles the extension's menu item.
     * The value is stored across QuPath sessions and surfaced in the preferences
     * pane.
     */
    private static final BooleanProperty enableExtensionProperty = PathPrefs.createPersistentPreference(
            "enableExtension", true);

    /** Guards against registering the extension's menu items more than once. */
    private boolean isInstalled = false;

    /** Lazily created JavaFX stage that hosts the extension's UI. */
    private Stage stage;

    /**
     * Installs the extension into the running QuPath instance.
     *
     * <p>
     * Registration is idempotent: if the extension has already been installed
     * the request is ignored. Otherwise the preference and menu item are wired up.
     * </p>
     *
     * @param qupath the currently running QuPath GUI instance
     */
    @Override
    public void installExtension(QuPathGUI qupath) {
        if (isInstalled) {
            logger.debug("{} is already installed", getName());
            return;
        }
        isInstalled = true;
        addPreferenceToPane(qupath);
        addMenuItem(qupath);
    }

    /**
     * Registers the enable/disable preference in the QuPath preferences pane.
     *
     * <p>
     * The {@link PropertyItemBuilder} adapts the boolean property into a row
     * that the built-in preference sheet can render. The category determines which
     * section the entry appears under, and the description is shown as a tooltip.
     * </p>
     *
     * @param qupath the currently running QuPath GUI instance
     */
    private void addPreferenceToPane(QuPathGUI qupath) {
        var propertyItem = new PropertyItemBuilder<>(enableExtensionProperty, Boolean.class)
                .name(resources.getString("menu.enable"))
                .category("HCC algorithm")
                .description("Enable the HCC algorithm extension")
                .build();
        qupath.getPreferencePane()
                .getPropertySheet()
                .getItems()
                .add(propertyItem);
    }

    /**
     * Adds the extension's command to the QuPath menu bar.
     *
     * <p>
     * A menu entry is created under {@code Extensions > <name>} whose action
     * opens the extension UI. The entry is disabled whenever the
     * {@link #enableExtensionProperty} preference is set to {@code false}.
     * </p>
     *
     * @param qupath the QuPath GUI to extend
     */
    private void addMenuItem(QuPathGUI qupath) {
        var menu = qupath.getMenu("Extensions", false); // parent menu, no path segment for the extension
        MenuItem menuItem = new MenuItem(EXTENSION_NAME);
        menuItem.setOnAction(e -> createStage());
        menuItem.disableProperty().bind(enableExtensionProperty.not());
        menu.getItems().add(menuItem);
    }

    /**
     * Creates (once) and shows the extension's JavaFX stage.
     *
     * <p>
     * The stage is built from the FXML defined by {@link InterfaceController}
     * and parented to the main QuPath window so that it stays on top of the
     * application. Any failure to load the FXML is reported to the user and logged.
     * </p>
     */
    private void createStage() {
        if (stage == null) {
            try {
                stage = new Stage();
                Scene scene = new Scene(InterfaceController.createInstance());
                stage.initOwner(QuPathGUI.getInstance().getStage());
                stage.setTitle(resources.getString("stage.title"));
                stage.setScene(scene);
                stage.setResizable(false);
            } catch (IOException e) {
                Dialogs.showErrorMessage(resources.getString("error"), resources.getString("error.gui-loading-failed"));
                logger.error("Unable to load extension interface FXML", e);
            }
        }
        stage.show();
    }

    @Override
    public String getName() {
        return EXTENSION_NAME;
    }

    @Override
    public String getDescription() {
        return EXTENSION_DESCRIPTION;
    }

    @Override
    public Version getQuPathVersion() {
        return EXTENSION_QUPATH_VERSION;
    }
}
